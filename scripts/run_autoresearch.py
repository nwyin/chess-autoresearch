"""Drive an autonomous 8x8 chess research session using Pi (`pi -p --mode json`)."""

from __future__ import annotations

import argparse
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

from engine.build import build as build_engine  # noqa: E402
from engine.build import lib_path as engine_lib_path  # noqa: E402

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


def _collect_runs(runs_dir: Path) -> tuple[list[dict], dict | None]:
    if not runs_dir.exists():
        return [], None
    entries: list[dict] = []
    for run_path in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        weights_file = run_path / "weights.safetensors"
        config_file = run_path / "config.json"
        metrics_file = run_path / "metrics.jsonl"
        eval_files = sorted(run_path.glob("eval*.json"))
        best_eval = None
        for ef in eval_files:
            try:
                ev = json.loads(ef.read_text())
            except Exception:
                continue
            score_key = ev.get("elo") if ev.get("elo") is not None else ev.get("headline_score")
            if best_eval is None or (
                score_key is not None
                and score_key > (
                    best_eval.get("elo")
                    if best_eval.get("elo") is not None
                    else best_eval.get("headline_score", -1e9)
                )
            ):
                best_eval = ev
                best_eval["_eval_file"] = ef.name

        last_metric = None
        if metrics_file.exists():
            lines = [ln.strip() for ln in metrics_file.read_text().splitlines() if ln.strip()]
            if lines:
                try:
                    last_metric = json.loads(lines[-1])
                except Exception:
                    pass

        entries.append(
            {
                "run_id": run_path.name,
                "has_weights": weights_file.exists(),
                "has_config": config_file.exists(),
                "weights_path": str(weights_file),
                "config_path": str(config_file),
                "elo": best_eval.get("elo") if best_eval else None,
                "elo_se": best_eval.get("elo_se") if best_eval else None,
                "elo_ci95": best_eval.get("elo_ci95") if best_eval else None,
                "headline_score": best_eval.get("headline_score") if best_eval else None,
                "eval_file": best_eval.get("_eval_file") if best_eval else None,
                "train_wall_s": last_metric.get("wall_s") if last_metric else None,
                "train_steps": last_metric.get("step") if last_metric else None,
                "train_episodes": last_metric.get("episodes") if last_metric else None,
            }
        )

    evaluated = [e for e in entries if e["has_weights"] and e["has_config"] and e["elo"] is not None]
    if evaluated:
        best = max(evaluated, key=lambda e: float(e["elo"]))
        return entries, best
    with_weights = [e for e in entries if e["has_weights"] and e["has_config"]]
    return entries, (with_weights[-1] if with_weights else None)


def _audit_worktree(worktree: Path, base_sha: str) -> dict:
    diff_files = _run_git(["diff", "--name-only", base_sha], cwd=worktree, check=False).stdout.splitlines()
    untracked = _run_git(
        ["ls-files", "--others", "--exclude-standard"], cwd=worktree, check=False
    ).stdout.splitlines()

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
    for rel in ("train.py", "model.py"):
        fpath = worktree / rel
        if fpath.exists():
            src = fpath.read_text(errors="replace")
            hits = [tok for tok in FORBIDDEN_TRAIN_TOKENS if tok in src]
            if hits:
                forbidden_hits[rel] = hits

    return {
        "passed": len(tampered) == 0 and len(forbidden_hits) == 0,
        "changed_files": changed,
        "tampered_files": tampered,
        "forbidden_hits": forbidden_hits,
    }


def _parse_pi_events(event_files: list[Path]) -> dict:
    assistant_turns = 0
    tool_calls: dict[str, int] = {}
    guard_blocks = 0
    usage_totals = {
        "input": 0,
        "output": 0,
        "cacheRead": 0,
        "cacheWrite": 0,
        "reasoning": 0,
        "totalTokens": 0,
        "cost_total": 0.0,
    }
    errors: list[str] = []

    for ef in event_files:
        for line in ef.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            etype = ev.get("type")
            if etype == "message_end":
                msg = ev.get("message") or {}
                role = msg.get("role")
                if role == "assistant":
                    assistant_turns += 1
                    for part in msg.get("content") or []:
                        if isinstance(part, dict) and part.get("type") == "toolCall":
                            name = str(part.get("name") or "unknown")
                            tool_calls[name] = tool_calls.get(name, 0) + 1
                    usage = msg.get("usage") or {}
                    for k in ("input", "output", "cacheRead", "cacheWrite", "reasoning", "totalTokens"):
                        usage_totals[k] += int(usage.get(k) or 0)
                    cost = usage.get("cost") or {}
                    usage_totals["cost_total"] += float(cost.get("total") or 0.0)
                    if msg.get("errorMessage"):
                        errors.append(str(msg["errorMessage"]))
                elif role == "toolResult" and msg.get("isError"):
                    txt = " ".join(
                        str(p.get("text") or "")
                        for p in (msg.get("content") or [])
                        if isinstance(p, dict)
                    )
                    if "Autoresearch guard:" in txt:
                        guard_blocks += 1
            elif etype == "tool_execution_end" and ev.get("isError"):
                res = ev.get("result") or {}
                txt = " ".join(
                    str(p.get("text") or "")
                    for p in (res.get("content") or [])
                    if isinstance(p, dict)
                )
                if "Autoresearch guard:" in txt:
                    guard_blocks += 1

    usage_totals["cost_total"] = round(usage_totals["cost_total"], 6)
    return {
        "rounds": len(event_files),
        "assistant_turns": assistant_turns,
        "tool_calls": tool_calls,
        "guard_blocks": guard_blocks,
        "usage": usage_totals,
        "errors": errors,
    }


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
        shutil.copy2(worktree / "model.py", tmp_dir / "model.py")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(tmp_dir)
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
        "elo": ev.get("elo"),
        "elo_se": ev.get("elo_se"),
        "elo_ci95": ev.get("elo_ci95"),
        "headline_score": ev.get("headline_score"),
        "param_count": ev.get("param_count"),
        "path": str(out_path),
    }


def _kickoff_prompt(outer_seconds: float) -> str:
    mins = outer_seconds / 60.0
    return (
        f"You are running an autonomous 8x8 chess RL research session with a {mins:.1f}-minute "
        "total wall-clock budget.\n"
        "First inspect `instructions.md`, `model.py`, `train.py`, and `config.json`.\n"
        "Constraints:\n"
        "- Only edit `model.py`, `train.py`, and `config.json`.\n"
        "- Every `train.py` run must train from scratch (no weight carry-over) and complete within <= 900s.\n"
        "- Self-play / `BatchEnv` only during training (no `greedy_actions`, `ab_actions`, `StockfishPool`, or external data).\n"
        "- Primary objective: maximize `elo` reported by `uv run python eval.py --run-dir runs/<run_id>`.\n"
        "Workflow:\n"
        "1. Run short probes early to test ideas rapidly, then run longer runs (up to 900s) for promising changes.\n"
        "2. After every training run, evaluate with `eval.py --run-dir ...`, inspect metrics, and commit improvements to git.\n"
        "3. Do NOT stop early to ask for confirmation—keep hypothesizing, editing, training, and evaluating until time runs out."
    )


def _continue_prompt(remaining_s: float, runs: list[dict], best_run: dict | None) -> str:
    best_str = (
        f"{best_run['run_id']} (elo={best_run['elo']})"
        if best_run and best_run.get("elo") is not None
        else "none evaluated yet"
    )
    return (
        f"Continue the autonomous research loop. Time remaining: {remaining_s / 60.0:.1f} minutes. "
        f"Completed runs so far: {len(runs)}; best checkpoint: {best_str}. "
        "Inspect recent metrics/eval results, form a new hypothesis, edit `model.py`/`train.py`/`config.json`, "
        "train within remaining time (<= 900s), evaluate with `eval.py`, and commit improvements. Do not stop early."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pi autonomous research session on 8x8 chess")
    parser.add_argument("--model", required=True, help="Pi model spec, e.g. openai-codex/gpt-6.2-sol")
    parser.add_argument("--thinking", default="high", choices=VALID_THINKING)
    parser.add_argument("--outer-seconds", type=float, default=7200.0, help="Total outer session wall-clock cap (s)")
    parser.add_argument("--session", type=str, default=None, help="Session label for traces/ directory")
    parser.add_argument("--max-rounds", type=int, default=50, help="Max Pi resume rounds within outer cap")
    parser.add_argument("--eval-openings", type=int, default=50, help="Openings per rung for independent post-run eval")
    parser.add_argument("--no-guard", action="store_true", help="Disable .pi/guard.ts extension")
    parser.add_argument("--keep-worktree", action="store_true", help="Keep git worktree after archiving")
    parser.add_argument("--backup-dir", type=str, default=os.environ.get("CHESS_AR_BACKUP_DIR"))
    args = parser.parse_args()

    assert args.outer_seconds > 0 and args.max_rounds >= 1 and args.eval_openings >= 1
    assert shutil.which("pi") is not None, "Missing `pi` binary on PATH"

    base_sha = _run_git(["rev-parse", "--verify", "HEAD"], cwd=REPO_ROOT).stdout.strip()
    lib = engine_lib_path()
    if not lib.exists():
        lib = build_engine()

    raw_label = args.session or args.model.split("/")[-1]
    safe_label = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in raw_label)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    traces_root = REPO_ROOT / "traces"
    trace_dir = traces_root / f"{stamp}_{safe_label}"
    idx = 1
    while trace_dir.exists():
        trace_dir = traces_root / f"{stamp}_{safe_label}_{idx}"
        idx += 1

    pi_sessions_dir = trace_dir / "pi_sessions"
    raw_dir = trace_dir / "raw"
    worktree = trace_dir / "worktree"
    pi_sessions_dir.mkdir(parents=True, exist_ok=False)
    raw_dir.mkdir(parents=True, exist_ok=True)

    branch_name = f"ar/{trace_dir.name}"
    _run_git(["worktree", "add", "-b", branch_name, str(worktree), base_sha], cwd=REPO_ROOT)

    venv_src = REPO_ROOT / ".venv"
    if venv_src.exists():
        (worktree / ".venv").symlink_to(venv_src)
    shutil.copy2(lib, worktree / "engine" / lib.name)

    session_uuid = str(uuid.uuid4())
    session_meta = {
        "session_name": trace_dir.name,
        "session_uuid": session_uuid,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "started_at_epoch": time.time(),
        "base_sha": base_sha,
        "model": args.model,
        "thinking": args.thinking,
        "outer_seconds_cap": float(args.outer_seconds),
        "guard_enabled": not args.no_guard,
        "pid": os.getpid(),
    }
    (trace_dir / "session_meta.json").write_text(json.dumps(session_meta, indent=2) + "\n")
    guard_path = REPO_ROOT / ".pi" / "guard.ts"
    base_cmd = [
        "pi",
        "-p",
        "--mode",
        "json",
        "--session-dir",
        str(pi_sessions_dir),
        "--session-id",
        session_uuid,
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--offline",
        "--tools",
        "read,bash,edit,write",
        "--model",
        args.model,
        "--thinking",
        args.thinking,
        "--append-system-prompt",
        str(worktree / "instructions.md"),
    ]
    if not args.no_guard:
        assert guard_path.exists(), f"Missing Pi guard extension: {guard_path}"
        base_cmd.extend(["-e", str(guard_path)])

    t_start = time.monotonic()
    deadline = t_start + float(args.outer_seconds)
    min_round_s = min(60.0, max(5.0, float(args.outer_seconds) * 0.15))
    event_files: list[Path] = []
    round_meta: list[dict] = []
    stop_reason = "completed"

    print(
        f"Starting Pi autoresearch: trace={trace_dir.name} model={args.model} "
        f"thinking={args.thinking} outer={args.outer_seconds:.0f}s base={base_sha[:8]}"
    )

    try:
        for round_idx in range(1, args.max_rounds + 1):
            remaining = deadline - time.monotonic()
            if remaining <= (0.0 if round_idx == 1 else min_round_s):
                stop_reason = "outer_budget_exhausted"
                break

            if round_idx == 1:
                prompt = _kickoff_prompt(float(args.outer_seconds))
            else:
                cur_runs, cur_best = _collect_runs(worktree / "runs")
                prompt = _continue_prompt(remaining, cur_runs, cur_best)

            ev_path = raw_dir / f"pi_events_round_{round_idx:02d}.jsonl"
            err_path = raw_dir / f"pi_stderr_round_{round_idx:02d}.log"
            event_files.append(ev_path)

            r_t0 = time.monotonic()
            with ev_path.open("wb") as fout, err_path.open("wb") as ferr:
                proc = subprocess.Popen(
                    base_cmd + ["--", prompt],
                    cwd=worktree,
                    stdin=subprocess.DEVNULL,
                    stdout=fout,
                    stderr=ferr,
                    start_new_session=True,
                )
                timed_out = False
                try:
                    rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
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

            r_dt = time.monotonic() - r_t0
            round_meta.append(
                {"round": round_idx, "rc": rc, "timed_out": timed_out, "seconds": round(r_dt, 2)}
            )
            print(f"[round {round_idx:02d}] rc={rc} timed_out={timed_out} elapsed={r_dt:.1f}s")
            if timed_out:
                stop_reason = "outer_budget_exhausted"
                break
            if rc != 0:
                stop_reason = f"pi_exit_{rc}"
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

        audit = _audit_worktree(worktree, base_sha)

        wt_runs = worktree / "runs"
        copied_runs_dir = trace_dir / "runs"
        if wt_runs.exists() and any(wt_runs.iterdir()):
            shutil.copytree(wt_runs, copied_runs_dir)
        runs_summary, best_run = _collect_runs(copied_runs_dir if copied_runs_dir.exists() else wt_runs)

        ind_eval = None
        if best_run is not None:
            try:
                ind_eval = _independent_eval(
                    REPO_ROOT,
                    worktree,
                    best_run,
                    int(args.eval_openings),
                    trace_dir / "independent_eval.json",
                )
            except Exception as exc:
                ind_eval = {"error": str(exc)}

        pi_stats = _parse_pi_events(event_files)

        session_files = sorted(pi_sessions_dir.rglob("*.jsonl"))
        transcript_html = trace_dir / "transcript.html"
        exported_html = False
        if session_files:
            exp_res = subprocess.run(
                ["pi", "--export", str(session_files[0]), str(transcript_html)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            exported_html = exp_res.returncode == 0 and transcript_html.exists()

        bundle_path = trace_dir / "repo.bundle"
        _run_git(["bundle", "create", str(bundle_path), "--all"], cwd=worktree)

        summary = {
            "session_name": trace_dir.name,
            "session_uuid": session_uuid,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "base_sha": base_sha,
            "model": args.model,
            "thinking": args.thinking,
            "outer_seconds_cap": float(args.outer_seconds),
            "wall_seconds": round(total_wall_s, 2),
            "stop_reason": stop_reason,
            "guard_enabled": not args.no_guard,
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
                    "has_git_bundle": bundle_path.exists(),
                    "runs_present": [r["run_id"] for r in runs_summary],
                },
                indent=2,
            )
            + "\n"
        )

        if not args.keep_worktree:
            _run_git(["worktree", "remove", "--force", str(worktree)], cwd=REPO_ROOT, check=False)
            _run_git(["branch", "-D", branch_name], cwd=REPO_ROOT, check=False)

        if args.backup_dir:
            bdir = Path(args.backup_dir).resolve()
            bdir.mkdir(parents=True, exist_ok=True)
            mirror = bdir / trace_dir.name
            shutil.copytree(trace_dir, mirror)
            print(f"Mirrored trace -> {mirror}")

        verified_elo = (
            ind_eval.get("elo")
            if isinstance(ind_eval, dict) and ind_eval.get("elo") is not None
            else (best_run.get("elo") if best_run else None)
        )
        print(
            f"Finished {trace_dir.name} in {total_wall_s:.1f}s ({stop_reason}) | "
            f"audit_passed={audit['passed']} | runs={len(runs_summary)} | verified_elo={verified_elo}"
        )


if __name__ == "__main__":
    main()
