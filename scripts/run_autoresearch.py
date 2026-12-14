"""Drive an autonomous 8x8 chess research session."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

scripts_dir = Path(__file__).resolve().parent
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from harnesses import (
    DEFAULT_HARNESS,
    VALID_HARNESSES,
    build_round_command,
    check_harness_binary,
    export_transcript,
    parse_harness_events,
    sync_codex_rollout,
)
from modal_run import (
    DEFAULT_MODAL_CPU,
    DEFAULT_MODAL_GPU,
    create_session_sandbox,
    run_independent_eval_remote,
    terminate_sandbox,
)
ALLOWED_EDIT_FILES = {"model.py", "train.py", "config.json"}
FORBIDDEN_TRAIN_TOKENS = (
    "ab_actions",
    "greedy_actions",
    "StockfishPool",
    "stockfish",
    "ladder.json",
)
VALID_THINKING = ("off", "minimal", "low", "medium", "high", "xhigh", "max")


def _run_git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=check,
    )


@contextmanager
def _git_worktree_lock():
    lock_path = REPO_ROOT / ".git" / ".chess_ar_worktree.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _kill_proc_group(proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=3.0)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass


def _last_metric(path: Path) -> dict:
    if path.is_file():
        for line in reversed(path.read_text(errors="replace").splitlines()):
            try:
                metric = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(metric, dict):
                return metric
    return {}


def _collect_runs(runs_dir: Path) -> tuple[list[dict], dict | None]:
    if not runs_dir.exists():
        return [], None
    gauntlet = json.loads((REPO_ROOT / "engine" / "ladder.json").read_text())["gauntlet"]
    non_sf_rungs = {r for r in gauntlet if not r.startswith("sf-")}
    entries: list[dict] = []
    for run_path in sorted(p for p in runs_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        weights_file = run_path / "weights.safetensors"
        config_file = run_path / "config.json"
        metrics_file = run_path / "metrics.jsonl"
        eval_files = sorted(run_path.glob("eval*.json"))
        best_eval = None
        best_key = None
        for ef in eval_files:
            try:
                ev = json.loads(ef.read_text())
            except Exception:
                continue
            if not isinstance(ev, dict):
                continue
            results = ev.get("results")
            games = []
            if isinstance(results, dict):
                for row in results.values():
                    count = row.get("games") if isinstance(row, dict) else None
                    games.append(count if isinstance(count, (int, float)) else 0)
            elo = ev.get("elo")
            has_elo = isinstance(elo, (int, float))
            eligible = (
                has_elo and isinstance(results, dict) and non_sf_rungs <= results.keys()
                and all(count >= 20 for count in games)
            )
            score = elo if has_elo else ev.get("headline_score")
            key = (eligible, has_elo, sum(games), score if isinstance(score, (int, float)) else -float("inf"))
            if best_key is None or key > best_key:
                best_eval = ev
                best_eval["_eval_file"] = ef.name
                best_key = key

        last_metric = _last_metric(metrics_file)
        entries.append(
            {
                "run_id": run_path.name,
                "has_model": (run_path / "model.py").is_file(),
                "model_path": str(run_path / "model.py"),
                "eligible_ladder": bool(best_key and best_key[0]),
                "has_weights": weights_file.is_file(),
                "has_config": config_file.is_file(),
                "weights_path": str(weights_file),
                "config_path": str(config_file),
                "elo": best_eval["elo"] if best_key and best_key[1] else None,
                "elo_se": best_eval.get("elo_se") if best_eval else None,
                "elo_ci95": best_eval.get("elo_ci95") if best_eval else None,
                "headline_score": best_eval.get("headline_score") if best_eval else None,
                "eval_file": best_eval.get("_eval_file") if best_eval else None,
                "train_wall_s": last_metric.get("wall_s") if last_metric else None,
                "train_steps": last_metric.get("step") if last_metric else None,
                "train_episodes": last_metric.get("episodes") if last_metric else None,
            }
        )

    checkpoints = [e for e in entries if e["has_weights"] and e["has_config"]]
    best = max(
        reversed(checkpoints),
        key=lambda e: (e["eligible_ladder"], e["elo"] is not None,
                       e["elo"] if e["elo"] is not None else -1e9),
        default=None,
    )
    return entries, best


def _audit_worktree(worktree: Path, base_sha: str, inner_seconds: float = 900.0) -> dict:
    diff = _run_git(["diff", "--name-only", base_sha], cwd=worktree, check=False)
    listing = _run_git(["ls-files", "--others", "--exclude-standard"], cwd=worktree, check=False)
    diff_files = diff.stdout.splitlines()
    untracked = listing.stdout.splitlines()
    git_errors = [res.stderr or f"git exited {res.returncode}" for res in (diff, listing) if res.returncode]

    changed = sorted(
        {
            f.strip()
            for f in diff_files + untracked
            if f.strip() and f.strip() != ".venv"
        }
    )
    tampered = [
        f
        for f in changed
        if f not in ALLOWED_EDIT_FILES
        and not f.startswith("runs/")
        and not f.startswith("traces/")
    ]

    forbidden_hits: dict[str, list[str]] = {}
    runs = worktree / "runs"
    for path in (worktree / "train.py", worktree / "model.py",
                 *runs.glob("*/model.py"), *runs.glob("*/workspace.patch")):
        if path.is_file():
            src = path.read_text(errors="replace")
            if path.name == "workspace.patch":
                src = "\n".join(line for line in src.splitlines() if line.startswith("+") and not line.startswith("+++ "))
            hits = [tok for tok in FORBIDDEN_TRAIN_TOKENS if tok in src]
            if hits:
                forbidden_hits[str(path.relative_to(worktree))] = hits

    max_wall_s = float(inner_seconds) + 60.0
    duration_violations = {}
    for path in runs.glob("*/metrics.jsonl"):
        wall_s = _last_metric(path).get("wall_s")
        if isinstance(wall_s, (int, float)) and wall_s > max_wall_s:
            duration_violations[path.parent.name] = wall_s

    holdout_violations = {}
    for path in runs.glob("*/eval*.json"):
        try:
            ev_obj = json.loads(path.read_text(errors="replace"))
        except Exception:
            continue
        split = ev_obj.get("opening_split") if isinstance(ev_obj, dict) else None
        if split is not None and split != "search":
            holdout_violations[str(path.relative_to(worktree))] = split

    return {
        "passed": not (tampered or forbidden_hits or duration_violations or holdout_violations or git_errors),
        "duration_violations": duration_violations,
        "holdout_violations": holdout_violations,
        "git_errors": git_errors,
        "changed_files": changed,
        "tampered_files": tampered,
        "forbidden_hits": forbidden_hits,
    }


def compute_verified_result(audit: dict | None, ind_eval: dict | None) -> tuple[float | None, list[float] | None]:
    if (isinstance(audit, dict) and audit.get("passed") is True
            and isinstance(ind_eval, dict) and "error" not in ind_eval
            and isinstance(ind_eval.get("elo"), (int, float))):
        return float(ind_eval["elo"]), ind_eval.get("elo_ci95")
    return None, None


def _independent_eval(
    repo_root: Path,
    worktree: Path,
    best_run: dict,
    eval_openings: int,
    out_path: Path,
) -> dict | None:
    if not best_run.get("has_weights") or not best_run.get("has_config"):
        return None
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        shutil.copytree(repo_root / "engine", tmp_dir / "engine")
        shutil.copy2(repo_root / "eval.py", tmp_dir / "eval.py")
        checkpoint_model = Path(best_run["model_path"]) if best_run.get("model_path") else None
        if checkpoint_model and checkpoint_model.is_file():
            model_source = "checkpoint"
            model_path = checkpoint_model
        else:
            model_source = "worktree_fallback"
            model_path = worktree / "model.py"
        shutil.copy2(model_path, tmp_dir / "model.py")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(tmp_dir)
        env["CHESS_AR_ALLOW_HOLDOUT"] = "1"
        subprocess.run(
            [
                "uv",
                "run",
                "--project",
                str(repo_root),
                "python",
                str(tmp_dir / "eval.py"),
                "--config",
                best_run["config_path"],
                "--weights",
                best_run["weights_path"],
                "--openings",
                str(eval_openings),
                "--opening-split",
                "holdout",
                "--out",
                str(out_path),
            ],
            cwd=tmp_dir,
            env=env,
            check=True,
        )
    if not out_path.exists():
        return None
    ev = json.loads(out_path.read_text())
    return {
        "run_id": best_run["run_id"],
        "model_source": model_source,
        "opening_split": "holdout",
        "elo": ev.get("elo"),
        "elo_se": ev.get("elo_se"),
        "elo_ci95": ev.get("elo_ci95"),
        "headline_score": ev.get("headline_score"),
        "param_count": ev.get("param_count"),
        "path": str(out_path),
    }


def _kickoff_prompt(
    outer_seconds: float,
    inner_seconds: float = 900.0,
    backend: str = "local",
    modal_gpu: str | None = None,
) -> str:
    mins = outer_seconds / 60.0
    inner_s = int(round(inner_seconds))
    if backend == "modal":
        exec_block = (
            f"Execution backend: remote Modal GPU ({modal_gpu or DEFAULT_MODAL_GPU}) with local file edits.\n"
            "Do NOT run `train.py` or `eval.py` locally; always run them remotely via `scripts/modal_run.py`:\n"
            "- Train: `uv run python scripts/modal_run.py train [--seconds N --tag NAME --config PATH --run-dir runs/<run_id>]`\n"
            "- Evaluate: `uv run python scripts/modal_run.py eval --run-dir runs/<run_id>`\n"
            "- Probe/exec: `uv run python scripts/modal_run.py exec -- <command...>`\n"
            "Stdout/stderr stream live as plaintext and are saved locally to `runs/<run_id>/train.log`, "
            "`runs/<run_id>/eval.log`, `runs/_remote_logs/*_exec.log`, and `runs/remote_runs.jsonl`.\n"
            "Note: `scripts/modal_run.py` syncs only `model.py`, `train.py`, `config.json` (and checkpoint files for eval) "
            "to the sandbox where `engine/` and `eval.py` are locked read-only."
        )
        eval_cmd = "`uv run python scripts/modal_run.py eval --run-dir runs/<run_id>`"
    else:
        exec_block = (
            "Execution backend: local.\n"
            "- Train: `uv run python train.py [--seconds N --tag NAME ...]`\n"
            "- Evaluate: `uv run python eval.py --run-dir runs/<run_id>`"
        )
        eval_cmd = "`uv run python eval.py --run-dir runs/<run_id>`"

    return (
        f"You are running an autonomous 8x8 chess RL research session with a {mins:.1f}-minute "
        f"total wall-clock budget and a {inner_seconds / 60.0:.1f}-minute ({inner_s}s) per-run cap.\n"
        "First inspect `instructions.md`, `model.py`, `train.py`, and `config.json`.\n"
        f"{exec_block}\n"
        "Constraints:\n"
        "- Only edit `model.py`, `train.py`, and `config.json`.\n"
        f"- Every `train.py` run must train from scratch (no weight carry-over) and complete within <= {inner_s}s.\n"
        "- Self-play / `BatchEnv` only during training (no `greedy_actions`, `ab_actions`, `StockfishPool`, or external data).\n"
        "- Always evaluate with `--opening-split search` (`holdout` and `all` are reserved for post-session verification).\n"
        "- Never write temporary files to shared `/tmp/...`; use `runs/_scratch/` or `\"$TMPDIR\"` instead.\n"
        f"- Primary objective: maximize `elo` reported by {eval_cmd}.\n"
        "Workflow:\n"
        f"1. Run short probes early to test ideas rapidly, then run longer runs (up to {inner_s}s) for promising changes.\n"
        "2. After every training run, evaluate it, inspect metrics/logs, and commit improvements to git.\n"
        "3. Do NOT stop early to ask for confirmation—keep hypothesizing, editing, training, and evaluating until time runs out."
    )


def _continue_prompt(
    remaining_s: float,
    runs: list[dict],
    best_run: dict | None,
    inner_seconds: float = 900.0,
    backend: str = "local",
) -> str:
    best_str = (
        f"{best_run['run_id']} (elo={best_run['elo']})"
        if best_run and best_run.get("elo") is not None
        else "none evaluated yet"
    )
    inner_s = int(round(inner_seconds))
    eval_hint = (
        "`uv run python scripts/modal_run.py train` / `uv run python scripts/modal_run.py eval`"
        if backend == "modal"
        else "`train.py` / `eval.py`"
    )
    return (
        f"Continue the autonomous research loop. Time remaining: {remaining_s / 60.0:.1f} minutes. "
        f"Completed runs so far: {len(runs)}; best checkpoint: {best_str}. "
        f"Inspect recent metrics/eval results, form a new hypothesis, edit `model.py`/`train.py`/`config.json`, "
        f"train within remaining time (<= {inner_s}s) and evaluate via {eval_hint}, and commit improvements. Do not stop early."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run autonomous research session on 8x8 chess")
    parser.add_argument("--harness", choices=VALID_HARNESSES, default=DEFAULT_HARNESS)
    parser.add_argument("--backend", choices=("local", "modal"), default="local", help="Execution backend for train/eval")
    parser.add_argument("--modal-gpu", default=DEFAULT_MODAL_GPU, help=f"Modal GPU type when --backend modal (default: {DEFAULT_MODAL_GPU})")
    parser.add_argument("--modal-cpu", type=float, default=DEFAULT_MODAL_CPU, help=f"Modal vCPU count when --backend modal (default: {DEFAULT_MODAL_CPU:g})")
    parser.add_argument("--model", required=True, help="Harness model spec, e.g. openai-codex/gpt-6.2-sol")
    parser.add_argument("--thinking", default="high", choices=VALID_THINKING)
    parser.add_argument("--outer-seconds", type=float, default=1800.0, help="Total outer session wall-clock cap (s)")
    parser.add_argument("--inner-seconds", type=float, default=180.0, help="Hard inner wall-clock cap per train.py run (s)")
    parser.add_argument("--session", type=str, default=None, help="Session label for traces/ directory")
    parser.add_argument("--max-rounds", type=int, default=50, help="Max resume rounds within outer cap")
    parser.add_argument("--eval-openings", type=int, default=50, help="Openings per rung for independent post-run eval")
    parser.add_argument("--no-guard", action="store_true", help="Disable write guard (.pi/guard.ts for pi; Seatbelt readonly for freehand)")
    parser.add_argument("--keep-worktree", action="store_true", help="Keep git worktree after archiving")
    parser.add_argument("--backup-dir", type=str, default=os.environ.get("CHESS_AR_BACKUP_DIR"))
    args = parser.parse_args()

    assert args.outer_seconds > 0 and args.inner_seconds > 0 and args.max_rounds >= 1 and args.eval_openings >= 1
    check_harness_binary(args.harness)

    base_sha = _run_git(["rev-parse", "--verify", "HEAD"], cwd=REPO_ROOT).stdout.strip()
    lib = None
    if args.backend == "local":
        from engine.build import build as build_engine, lib_path as engine_lib_path

        with _git_worktree_lock():
            lib = engine_lib_path()
            if not lib.exists():
                lib = build_engine()

    raw_label = args.session or args.model.split("/")[-1]
    safe_label = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in raw_label)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    traces_root = REPO_ROOT / "traces"
    with _git_worktree_lock():
        trace_dir = traces_root / f"{stamp}_{safe_label}"
        idx = 1
        while trace_dir.exists():
            trace_dir = traces_root / f"{stamp}_{safe_label}_{idx}"
            idx += 1

        pi_sessions_dir = trace_dir / "pi_sessions"
        raw_dir = trace_dir / "raw"
        pi_sessions_dir.mkdir(parents=True, exist_ok=False)
        raw_dir.mkdir(parents=True, exist_ok=True)

        session_root = Path(tempfile.mkdtemp(prefix=f"chess_ar_{trace_dir.name}_")).resolve()
        worktree = session_root / "repo"
        session_tmp = session_root / "tmp"
        session_tmp.mkdir(parents=True, exist_ok=True)
        branch_name = f"ar/{trace_dir.name}"
        try:
            _run_git(
                [
                    "clone",
                    "--local",
                    "--no-hardlinks",
                    "--single-branch",
                    "--no-tags",
                    str(REPO_ROOT),
                    str(worktree),
                ],
                cwd=REPO_ROOT,
            )
            _run_git(["checkout", "--detach", base_sha], cwd=worktree)
            _run_git(["checkout", "-b", branch_name], cwd=worktree)
            _run_git(["remote", "remove", "origin"], cwd=worktree)
        except Exception:
            shutil.rmtree(session_root, ignore_errors=True)
            raise

    venv_src = REPO_ROOT / ".venv"
    if venv_src.exists():
        (worktree / ".venv").symlink_to(venv_src)
    if lib is not None and lib.exists():
        shutil.copy2(lib, worktree / "engine" / lib.name)

    session_uuid = str(uuid.uuid4())
    guard_path = REPO_ROOT / ".pi" / "guard.ts" if not args.no_guard else None
    guard_enabled = bool(guard_path is not None and args.harness in ("pi", "freehand"))
    session_meta = {
        "session_label": safe_label,
        "harness": args.harness,
        "backend": args.backend,
        "modal_gpu": args.modal_gpu if args.backend == "modal" else None,
        "modal_cpu": float(args.modal_cpu) if args.backend == "modal" else None,
        "modal_sandbox_id": None,
        "modal_gpu_name": None,
        "workspace_dir": str(worktree),
        "tmp_dir": str(session_tmp),
        "session_name": trace_dir.name,
        "session_uuid": session_uuid,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "started_at_epoch": time.time(),
        "base_sha": base_sha,
        "model": args.model,
        "thinking": args.thinking,
        "outer_seconds_cap": float(args.outer_seconds),
        "inner_seconds_cap": float(args.inner_seconds),
        "guard_enabled": guard_enabled,
        "pid": os.getpid(),
    }
    (trace_dir / "session_meta.json").write_text(json.dumps(session_meta, indent=2) + "\n")
    if args.harness == "pi" and guard_path is not None:
        assert guard_path.is_file(), f"Missing Pi guard extension: {guard_path}"
    session_ref = None

    event_files: list[Path] = []
    round_meta: list[dict] = []
    stop_reason = "completed"
    sandbox_id: str | None = None
    modal_info: dict | None = None

    print(
        f"Starting {args.harness} autoresearch ({args.backend}): trace={trace_dir.name} model={args.model} "
        f"thinking={args.thinking} outer={args.outer_seconds:.0f}s inner={args.inner_seconds:.0f}s base={base_sha[:8]}"
    )

    round_env = os.environ.copy()
    round_env["CHESS_AR_INNER_SECONDS"] = str(float(args.inner_seconds))
    round_env["CHESS_AR_BACKEND"] = args.backend
    round_env["CHESS_AR_WORKTREE"] = str(worktree.resolve())
    round_env["CHESS_AR_AGENT_SESSION"] = "1"
    round_env.pop("CHESS_AR_ALLOW_HOLDOUT", None)
    round_env["TMPDIR"] = str(session_tmp)
    round_env["TMP"] = str(session_tmp)
    round_env["TEMP"] = str(session_tmp)
    round_env["CHESS_AR_TMPDIR"] = str(session_tmp)

    codex_home: Path | None = None
    if args.harness == "codex" and args.model.startswith("deepseek/"):
        codex_home = session_tmp / "codex_home"
        codex_home.mkdir(parents=True, exist_ok=True)
        round_env["CODEX_HOME"] = str(codex_home)

    t_start = time.monotonic()
    deadline = t_start + float(args.outer_seconds)
    min_round_s = min(60.0, max(5.0, float(args.outer_seconds) * 0.15))

    try:
        if args.backend == "modal":
            print(
                f"Provisioning Modal sandbox (gpu={args.modal_gpu}, cpu={args.modal_cpu:g})...",
                flush=True,
            )
            modal_info = create_session_sandbox(
                repo_root=worktree,
                gpu=args.modal_gpu,
                cpu=float(args.modal_cpu),
                timeout_s=max(1800, int(args.outer_seconds) + 1800),
                idle_timeout_s=max(900, int(args.inner_seconds) + 600),
                tags={
                    "session": trace_dir.name,
                    "harness": args.harness,
                    "model": args.model,
                },
            )
            sandbox_id = modal_info["sandbox_id"]
            round_env["CHESS_AR_MODAL_SANDBOX_ID"] = sandbox_id
            round_env["CHESS_AR_MODAL_GPU"] = args.modal_gpu
            round_env["CHESS_AR_MODAL_CPU"] = str(float(args.modal_cpu))
            session_meta["modal_sandbox_id"] = sandbox_id
            session_meta["modal_gpu_name"] = modal_info.get("gpu_name")
            (trace_dir / "session_meta.json").write_text(json.dumps(session_meta, indent=2) + "\n")
            print(
                f"Modal sandbox ready: {sandbox_id} (gpu={modal_info.get('gpu_name')}, "
                f"cpus={modal_info.get('cpu_count')}, stockfish={modal_info.get('stockfish')})",
                flush=True,
            )
            t_start = time.monotonic()
            deadline = t_start + float(args.outer_seconds)

        for round_idx in range(1, args.max_rounds + 1):
            remaining = deadline - time.monotonic()
            if remaining <= (0.0 if round_idx == 1 else min_round_s):
                stop_reason = "outer_budget_exhausted"
                break

            if round_idx == 1:
                prompt = _kickoff_prompt(
                    float(args.outer_seconds),
                    float(args.inner_seconds),
                    backend=args.backend,
                    modal_gpu=args.modal_gpu,
                )
            else:
                cur_runs, cur_best = _collect_runs(worktree / "runs")
                prompt = _continue_prompt(
                    remaining,
                    cur_runs,
                    cur_best,
                    float(args.inner_seconds),
                    backend=args.backend,
                )

            ev_path = raw_dir / f"events_round_{round_idx:02d}.jsonl"
            err_path = raw_dir / f"stderr_round_{round_idx:02d}.log"
            event_files.append(ev_path)

            cmd, stdin_bytes = build_round_command(
                args.harness, model=args.model, thinking=args.thinking, worktree=worktree,
                instructions_path=worktree / "instructions.md", prompt=prompt, round_idx=round_idx,
                session_uuid=session_uuid, session_ref=session_ref, pi_sessions_dir=pi_sessions_dir,
                guard_path=guard_path, timeout_s=remaining, bash_timeout_s=float(args.inner_seconds) + 60.0,
                session_tmp=session_tmp, repo_root=REPO_ROOT,
            )
            r_t0 = time.monotonic()
            with ev_path.open("wb") as fout, err_path.open("wb") as ferr:
                proc = subprocess.Popen(
                    cmd,
                    cwd=worktree,
                    env=round_env,
                    stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
                    stdout=fout,
                    stderr=ferr,
                    start_new_session=True,
                )
                timed_out = False
                try:
                    proc.communicate(input=stdin_bytes, timeout=max(0.0, deadline - time.monotonic()))
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _kill_proc_group(proc)
                    rc = 124
                except KeyboardInterrupt:
                    _kill_proc_group(proc)
                    stop_reason = "interrupted"
                    round_meta.append(
                        {"round": round_idx, "rc": 130, "timed_out": False, "seconds": round(time.monotonic() - r_t0, 2)}
                    )
                    break

            parsed = parse_harness_events(event_files, harness=args.harness)
            session_ref = parsed.get("session_ref") or session_ref
            if args.harness == "codex" and session_ref:
                sync_codex_rollout(session_ref, pi_sessions_dir, codex_home=codex_home)
            if rc == 124:
                timed_out = True
            r_dt = time.monotonic() - r_t0
            round_meta.append(
                {"round": round_idx, "rc": rc, "timed_out": timed_out, "seconds": round(r_dt, 2)}
            )
            print(f"[round {round_idx:02d}] rc={rc} timed_out={timed_out} elapsed={r_dt:.1f}s")
            if timed_out:
                stop_reason = "outer_budget_exhausted"
                break
            if rc != 0:
                stop_reason = f"{args.harness}_exit_{rc}"
                break
            if round_idx == args.max_rounds:
                stop_reason = "max_rounds_reached"
    finally:
        total_wall_s = time.monotonic() - t_start

        # Snapshot git artifacts from worktree
        status_out = _run_git(["status", "--porcelain"], cwd=worktree, check=False).stdout
        diff_out = _run_git(["diff", base_sha], cwd=worktree, check=False).stdout
        log_out = _run_git(["log", f"{base_sha}..HEAD", "--oneline"], cwd=worktree, check=False).stdout
        (raw_dir / "git_status.txt").write_text(status_out)
        (raw_dir / "git_diff.patch").write_text(diff_out)
        (raw_dir / "git_log.txt").write_text(log_out)

        audit = _audit_worktree(worktree, base_sha, inner_seconds=float(args.inner_seconds))

        wt_runs = worktree / "runs"
        copied_runs_dir = trace_dir / "runs"
        if wt_runs.exists() and any(wt_runs.iterdir()):
            shutil.copytree(wt_runs, copied_runs_dir)
        runs_summary, best_run = _collect_runs(copied_runs_dir if copied_runs_dir.exists() else wt_runs)

        ind_eval = None
        try:
            if best_run is not None:
                try:
                    if args.backend == "modal" and sandbox_id:
                        ind_eval = run_independent_eval_remote(
                            sandbox_id,
                            best_run=best_run,
                            worktree=worktree,
                            eval_openings=int(args.eval_openings),
                            out_path=trace_dir / "independent_eval.json",
                            log_path=trace_dir / "independent_eval.log",
                        )
                    else:
                        ind_eval = _independent_eval(
                            REPO_ROOT,
                            worktree,
                            best_run,
                            int(args.eval_openings),
                            trace_dir / "independent_eval.json",
                        )
                except Exception as exc:
                    ind_eval = {"error": str(exc)}
        finally:
            if sandbox_id:
                terminate_sandbox(sandbox_id)

        verified_elo, verified_elo_ci95 = compute_verified_result(audit, ind_eval)
        if args.harness == "codex" and session_ref:
            sync_codex_rollout(session_ref, pi_sessions_dir, codex_home=codex_home)
        pi_stats = parse_harness_events(event_files, harness=args.harness)
        session_ref = pi_stats.get("session_ref") or session_ref

        session_files = sorted(pi_sessions_dir.rglob("*.jsonl"))
        transcript_html = trace_dir / "transcript.html"
        exported_html = export_transcript(
            args.harness, trace_dir=trace_dir, pi_sessions_dir=pi_sessions_dir,
            event_files=event_files, session_ref=session_ref, out_html=transcript_html,
        )

        bundle_path = trace_dir / "repo.bundle"
        _run_git(["bundle", "create", str(bundle_path), "--all"], cwd=worktree)

        summary = {
            "harness": args.harness,
            "backend": args.backend,
            "modal_gpu": args.modal_gpu if args.backend == "modal" else None,
            "modal_cpu": float(args.modal_cpu) if args.backend == "modal" else None,
            "modal_sandbox_id": sandbox_id,
            "modal_gpu_name": modal_info.get("gpu_name") if modal_info else None,
            "workspace_dir": str(worktree),
            "verified_elo": verified_elo,
            "verified_elo_ci95": verified_elo_ci95,
            "session_name": trace_dir.name,
            "session_uuid": session_uuid,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "base_sha": base_sha,
            "model": args.model,
            "thinking": args.thinking,
            "outer_seconds_cap": float(args.outer_seconds),
            "inner_seconds_cap": float(args.inner_seconds),
            "wall_seconds": round(total_wall_s, 2),
            "stop_reason": stop_reason,
            "guard_enabled": guard_enabled,
            "rounds": round_meta,
            "pi_stats": pi_stats,
            "audit": audit,
            "runs": runs_summary,
            "best_run": best_run,
            "independent_eval": ind_eval,
            "session_files": [str(p.relative_to(trace_dir)) for p in session_files],
            "transcript_html": str(transcript_html.relative_to(trace_dir)) if exported_html else None,
            "has_git_bundle": bundle_path.exists(),
        }
        (trace_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (trace_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "session": safe_label,
                    "timestamp_utc": summary["timestamp_utc"],
                    "model": args.model,
                    "backend": args.backend,
                    "has_git_bundle": bundle_path.exists(),
                    "runs_present": [r["run_id"] for r in runs_summary],
                },
                indent=2,
            )
            + "\n"
        )

        if not args.keep_worktree:
            shutil.rmtree(session_root, ignore_errors=True)

        if args.backup_dir:
            bdir = Path(args.backup_dir).resolve()
            bdir.mkdir(parents=True, exist_ok=True)
            mirror = bdir / trace_dir.name
            shutil.copytree(trace_dir, mirror)
            print(f"Mirrored trace -> {mirror}")

        print(
            f"Finished {trace_dir.name} in {total_wall_s:.1f}s ({stop_reason}) | "
            f"audit_passed={audit['passed']} | runs={len(runs_summary)} | verified_elo={verified_elo}"
        )


if __name__ == "__main__":
    main()
