"""Modal sandbox lifecycle and remote GPU CLI for chess-autoresearch (Option 2)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

import modal

MODAL_APP_NAME = "chess-autoresearch"
DEFAULT_MODAL_GPU = os.environ.get("CHESS_AR_MODAL_GPU", "L4")
DEFAULT_MODAL_CPU = float(os.environ.get("CHESS_AR_MODAL_CPU", "8.0"))
DEFAULT_MODAL_MEMORY_MB = 16384

ALLOWED_EDIT_FILES = ("model.py", "train.py", "config.json")
FROZEN_ENGINE_FILES = (
    "__init__.py",
    "build.py",
    "chess.c",
    "elo.py",
    "env.py",
    "ladder.json",
    "stockfish.py",
)

STOCKFISH_19_URL = (
    "https://github.com/official-stockfish/Stockfish/releases/download/"
    "sf_19/stockfish-linux-x86-64-universal.tar.gz"
)
PYTORCH_CU124_INDEX = "https://download.pytorch.org/whl/cu124"


def build_modal_image() -> modal.Image:
    """Build the standardized Linux CUDA + Stockfish 19 Modal container image."""
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("gcc", "g++", "make", "curl", "ca-certificates", "tar")
        .run_commands(
            f"curl -fsSL {STOCKFISH_19_URL} -o /tmp/sf19.tar.gz && "
            "tar -xzf /tmp/sf19.tar.gz -C /tmp && "
            "install -m 755 /tmp/stockfish/stockfish-linux-x86-64-universal /usr/local/bin/stockfish && "
            "rm -rf /tmp/sf19.tar.gz /tmp/stockfish && "
            "printf 'uci\\nquit\\n' | /usr/local/bin/stockfish | grep -q 'Stockfish 19'"
        )
        .pip_install("torch>=2.5.0", index_url=PYTORCH_CU124_INDEX)
        .pip_install("numpy>=1.26.0", "safetensors>=0.4.5")
    )


def ensure_modal_app() -> modal.App:
    return modal.App.lookup(MODAL_APP_NAME, create_if_missing=True)


def _rel_inside(root: Path, path: Path) -> str:
    root_r = root.resolve()
    path_r = path.resolve()
    try:
        return path_r.relative_to(root_r).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path {path} escapes worktree {root}") from exc


def _push_files(
    sb: modal.Sandbox,
    mapping: dict[str, Path],
    remote_root: str = "/workspace",
) -> None:
    if not mapping:
        return
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for rel_path, local_path in mapping.items():
            assert local_path.is_file(), f"Missing local file for sandbox sync: {local_path}"
            rel_norm = Path(rel_path).as_posix().lstrip("/")
            assert ".." not in Path(rel_norm).parts, f"Unsafe tar path: {rel_path}"
            data = local_path.read_bytes()
            info = tarfile.TarInfo(name=rel_norm)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = int(local_path.stat().st_mtime)
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            tf.addfile(info, io.BytesIO(data))

    payload = buf.getvalue()
    if remote_root == "/workspace":
        proc = sb.exec("tar", "-xf", "-", "-C", remote_root, text=False)
    else:
        proc = sb.exec(
            "bash",
            "-lc",
            f"mkdir -p {shlex.quote(remote_root)} && tar -xf - -C {shlex.quote(remote_root)}",
            text=False,
        )
    chunk_size = 262144
    for off in range(0, len(payload), chunk_size):
        proc.stdin.write(payload[off : off + chunk_size])
        proc.stdin.drain()
    proc.stdin.write_eof()
    proc.stdin.drain()
    out_bytes = proc.stdout.read()
    err_bytes = proc.stderr.read()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(
            f"Sandbox tar push failed (rc={rc}): "
            f"{err_bytes.decode('utf-8', errors='replace') or out_bytes.decode('utf-8', errors='replace')}"
        )


def _safe_extract_tar(tar_bytes: bytes, dest_root: Path) -> list[str]:
    dest_resolved = dest_root.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or member.ischr() or member.isblk() or member.isfifo():
                raise RuntimeError(f"Refusing unsafe tar member type: {member.name}")
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts or not member.name:
                raise RuntimeError(f"Refusing unsafe tar member path: {member.name}")
            target = (dest_resolved / rel).resolve()
            if target != dest_resolved and not target.is_relative_to(dest_resolved):
                raise RuntimeError(f"Refusing path traversal tar member: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(member)
                assert src_f is not None
                with src_f, target.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                extracted.append(rel.as_posix())
    return extracted


def _pull_path(
    sb: modal.Sandbox,
    remote_rel: str,
    dest_root: Path,
    *,
    remote_root: str = "/workspace",
    check: bool = True,
) -> list[str]:
    rel_norm = Path(remote_rel).as_posix().lstrip("/")
    assert ".." not in Path(rel_norm).parts, f"Unsafe remote path: {remote_rel}"
    proc = sb.exec("tar", "-cf", "-", "-C", remote_root, rel_norm, text=False)
    tar_bytes = proc.stdout.read()
    err_bytes = proc.stderr.read()
    rc = proc.wait()
    if rc != 0:
        if not check:
            return []
        raise RuntimeError(
            f"Sandbox tar pull failed for {remote_rel} (rc={rc}): "
            f"{err_bytes.decode('utf-8', errors='replace')}"
        )
    if not tar_bytes:
        return []
    return _safe_extract_tar(tar_bytes, dest_root)


def _exec_streaming(
    sb: modal.Sandbox,
    cmd: list[str],
    *,
    log_path: Path,
    timeout_s: int,
    env: dict[str, str] | None = None,
    workdir: str = "/workspace",
) -> tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    proc = sb.exec(*cmd, workdir=workdir, env=env, timeout=timeout_s, text=True, bufsize=1)
    lock = threading.Lock()
    with log_path.open("w", encoding="utf-8") as log_f:
        def _pump(reader, mirror) -> None:
            try:
                for line in reader:
                    with lock:
                        log_f.write(line)
                        log_f.flush()
                        mirror.write(line)
                        mirror.flush()
            except Exception:
                pass

        t_out = threading.Thread(target=_pump, args=(proc.stdout, sys.stdout), daemon=True)
        t_err = threading.Thread(target=_pump, args=(proc.stderr, sys.stderr), daemon=True)
        t_out.start()
        t_err.start()
        rc = proc.wait()
        t_out.join(timeout=10.0)
        t_err.join(timeout=10.0)
    wall_s = time.monotonic() - t0
    return int(rc if rc is not None else 1), wall_s


def create_session_sandbox(
    *,
    repo_root: Path,
    gpu: str = DEFAULT_MODAL_GPU,
    cpu: float = DEFAULT_MODAL_CPU,
    memory_mb: int = DEFAULT_MODAL_MEMORY_MB,
    timeout_s: int = 4500,
    idle_timeout_s: int = 1200,
    tags: dict[str, str] | None = None,
) -> dict:
    """Create and provision an isolated CUDA + Stockfish 19 Modal sandbox."""
    app = ensure_modal_app()
    merged_tags = {"project": MODAL_APP_NAME}
    if tags:
        merged_tags.update({str(k): str(v) for k, v in tags.items()})

    sb = modal.Sandbox.create(
        app=app,
        image=build_modal_image(),
        gpu=gpu,
        cpu=float(cpu),
        memory=int(memory_mb),
        timeout=int(timeout_s),
        idle_timeout=int(idle_timeout_s),
        block_network=True,
        workdir="/workspace",
        tags=merged_tags,
    )
    try:
        mapping: dict[str, Path] = {}
        for fname in FROZEN_ENGINE_FILES:
            src = repo_root / "engine" / fname
            assert src.is_file(), f"Missing frozen engine file: {src}"
            mapping[f"engine/{fname}"] = src
        eval_src = repo_root / "eval.py"
        assert eval_src.is_file(), f"Missing frozen eval.py: {eval_src}"
        mapping["eval.py"] = eval_src
        for rel in ALLOWED_EDIT_FILES:
            p = repo_root / rel
            if p.is_file():
                mapping[rel] = p

        _push_files(sb, mapping, remote_root="/workspace")

        build_proc = sb.exec(
            "bash",
            "-lc",
            "python engine/build.py && chmod -R a-w /workspace/engine /workspace/eval.py",
            workdir="/workspace",
            timeout=120,
            text=True,
        )
        build_out = build_proc.stdout.read()
        build_err = build_proc.stderr.read()
        build_rc = build_proc.wait()
        if build_rc != 0:
            raise RuntimeError(
                f"Remote engine build failed (rc={build_rc}): {build_out}\n{build_err}"
            )

        probe_code = (
            "import json, os, torch; "
            "from engine.env import BatchEnv; "
            "from engine.stockfish import find_stockfish; "
            "e = BatchEnv(batch_size=2, max_ply=20, seed=1); e.close(); "
            "print(json.dumps({"
            "'cuda': torch.cuda.is_available(), "
            "'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "
            "'cpu_count': os.cpu_count(), "
            "'stockfish': find_stockfish()"
            "}))"
        )
        probe_proc = sb.exec("python", "-c", probe_code, workdir="/workspace", timeout=60, text=True)
        probe_out = probe_proc.stdout.read()
        probe_err = probe_proc.stderr.read()
        probe_rc = probe_proc.wait()
        if probe_rc != 0:
            raise RuntimeError(
                f"Remote sandbox sanity probe failed (rc={probe_rc}): {probe_out}\n{probe_err}"
            )
        probe = json.loads(probe_out.strip().splitlines()[-1])
        assert probe.get("stockfish"), f"Stockfish missing inside sandbox: {probe}"
        if gpu:
            assert probe.get("cuda") is True, f"Expected CUDA GPU inside sandbox, got: {probe}"
        return {
            "sandbox_id": sb.object_id,
            "gpu": gpu,
            "gpu_name": probe.get("gpu_name"),
            "cpu": float(cpu),
            "cpu_count": probe.get("cpu_count"),
            "stockfish": probe.get("stockfish"),
        }
    except Exception:
        try:
            sb.terminate()
        except Exception:
            pass
        raise


def terminate_sandbox(sandbox_id: str | None) -> None:
    if not sandbox_id:
        return
    try:
        sb = modal.Sandbox.from_id(sandbox_id)
        sb.terminate()
    except Exception:
        pass


def run_independent_eval_remote(
    sandbox_id: str | None,
    *,
    best_run: dict,
    worktree: Path,
    eval_openings: int,
    out_path: Path,
    log_path: Path | None = None,
    gpu: str = DEFAULT_MODAL_GPU,
    cpu: float = DEFAULT_MODAL_CPU,
    repo_root: Path | None = None,
) -> dict | None:
    """Evaluate a checkpoint on holdout openings inside the locked Modal sandbox."""
    if not best_run.get("has_weights") or not best_run.get("has_config"):
        return None
    weights_path = Path(best_run["weights_path"])
    config_path = Path(best_run["config_path"])
    if not weights_path.is_file() or not config_path.is_file():
        return None

    checkpoint_model = Path(best_run["model_path"]) if best_run.get("model_path") else None
    if checkpoint_model and checkpoint_model.is_file():
        model_source = "checkpoint"
        model_path = checkpoint_model
    else:
        model_source = "worktree_fallback"
        model_path = worktree / "model.py"

    remote_dir = "/tmp/ind_eval"
    dest_log = log_path or out_path.with_suffix(".log")

    def _exec_ind_eval(sb: modal.Sandbox) -> dict | None:
        _push_files(
            sb,
            {
                "model.py": model_path,
                "config.json": config_path,
                "weights.safetensors": weights_path,
            },
            remote_root=remote_dir,
        )

        cmd = [
            "python",
            "-P",
            "-u",
            "/workspace/eval.py",
            "--config",
            f"{remote_dir}/config.json",
            "--weights",
            f"{remote_dir}/weights.safetensors",
            "--openings",
            str(int(eval_openings)),
            "--opening-split",
            "holdout",
            "--out",
            f"{remote_dir}/independent_eval.json",
        ]
        rc, _ = _exec_streaming(
            sb,
            cmd,
            log_path=dest_log,
            timeout_s=900,
            env={"PYTHONPATH": f"{remote_dir}:/workspace", "PYTHONSAFEPATH": "1", "CHESS_AR_ALLOW_HOLDOUT": "1"},
            workdir="/workspace",
        )
        if rc != 0:
            raise RuntimeError(f"Remote independent eval failed with rc={rc}; see {dest_log}")

        with tempfile.TemporaryDirectory(dir=os.environ.get("CHESS_AR_TMPDIR") or None) as tmp:
            tmp_path = Path(tmp)
            _pull_path(sb, "independent_eval.json", tmp_path, remote_root=remote_dir, check=True)
            pulled = tmp_path / "independent_eval.json"
            if not pulled.is_file():
                return None
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pulled, out_path)

        ev = json.loads(out_path.read_text(encoding="utf-8"))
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

    if sandbox_id:
        try:
            sb = modal.Sandbox.from_id(sandbox_id)
            return _exec_ind_eval(sb)
        except Exception as exc:
            msg = str(exc).lower()
            dead_markers = ("idle timeout", "finished", "terminated", "not found", "expired", "closed")
            if not any(m in msg for m in dead_markers):
                raise

    info = create_session_sandbox(
        repo_root=repo_root or worktree,
        gpu=gpu,
        cpu=float(cpu),
        timeout_s=1200,
        idle_timeout_s=300,
        tags={"mode": "ind_eval_fallback"},
    )
    ephemeral_sid = info["sandbox_id"]
    try:
        return _exec_ind_eval(modal.Sandbox.from_id(ephemeral_sid))
    finally:
        terminate_sandbox(ephemeral_sid)


def _resolve_worktree() -> Path:
    wt = Path(os.environ.get("CHESS_AR_WORKTREE") or Path.cwd()).resolve()
    return wt


def _filter_changed_extra_files(
    sb: modal.Sandbox,
    worktree: Path,
    extra_files: list[Path],
) -> list[Path]:
    """Return only checkpoint/config extra files missing remotely or differing in size."""
    if not extra_files:
        return []
    rel_map: list[tuple[str, Path, int]] = []
    for p in extra_files:
        if p.is_file():
            rel_map.append((_rel_inside(worktree, p), p, p.stat().st_size))
    if not rel_map:
        return []

    probe_code = (
        "import json, os, sys; "
        "print(json.dumps({r: (os.path.getsize(r) if os.path.isfile(r) else -1) for r in sys.argv[1:]}))"
    )
    try:
        proc = sb.exec(
            "python",
            "-c",
            probe_code,
            *[r for r, _, _ in rel_map],
            workdir="/workspace",
            timeout=30,
            text=True,
        )
        out = proc.stdout.read()
        rc = proc.wait()
        if rc != 0:
            return [p for _, p, _ in rel_map]
        remote_sizes = json.loads(out.strip().splitlines()[-1])
        return [p for r, p, sz in rel_map if remote_sizes.get(r) != sz]
    except Exception:
        return [p for _, p, _ in rel_map]


def _sync_editable_files(sb: modal.Sandbox, worktree: Path, extra_files: list[Path] | None = None) -> None:
    mapping: dict[str, Path] = {}
    for rel in ALLOWED_EDIT_FILES:
        p = worktree / rel
        if p.is_file():
            mapping[rel] = p
    if extra_files:
        for p in extra_files:
            rel = _rel_inside(worktree, p)
            if p.is_file():
                mapping[rel] = p
    _push_files(sb, mapping, remote_root="/workspace")


def _local_git_meta(worktree: Path, run_dir: Path, inner_cap: float) -> dict:
    def _git(*args: str) -> str:
        res = subprocess.run(["git", *args], cwd=worktree, capture_output=True, text=True, check=False)
        return res.stdout.strip() if res.returncode == 0 else ""

    dirty = bool(_git("status", "--porcelain"))
    if dirty:
        diff_res = subprocess.run(
            ["git", "diff", "HEAD"], cwd=worktree, capture_output=True, text=True, check=False
        )
        (run_dir / "workspace.patch").write_text(diff_res.stdout, encoding="utf-8")
    model_file = worktree / "model.py"
    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest() if model_file.is_file() else "",
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": dirty,
        "device": "modal",
        "train_seconds_cap": inner_cap,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _append_remote_index(worktree: Path, record: dict) -> None:
    idx_path = worktree / "runs" / "remote_runs.jsonl"
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    with idx_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _make_local_run_dir(worktree: Path, tag: str) -> Path:
    runs_base = worktree / "runs"
    runs_base.mkdir(parents=True, exist_ok=True)
    safe_tag = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in tag) or "run"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    cand = runs_base / f"{stamp}_{safe_tag}"
    idx = 1
    while cand.exists():
        cand = runs_base / f"{stamp}_{safe_tag}_{idx}"
        idx += 1
    cand.mkdir(parents=True, exist_ok=False)
    return cand


def _strip_flag(args: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == flag:
            i += 2
            continue
        if tok.startswith(flag + "="):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _with_sandbox(gpu: str, cpu: float, fn):
    env_sid = os.environ.get("CHESS_AR_MODAL_SANDBOX_ID")
    if env_sid:
        return fn(modal.Sandbox.from_id(env_sid), env_sid)
    wt = _resolve_worktree()
    info = create_session_sandbox(
        repo_root=wt,
        gpu=gpu,
        cpu=cpu,
        timeout_s=1800,
        idle_timeout_s=300,
        tags={"mode": "ephemeral"},
    )
    sid = info["sandbox_id"]
    try:
        return fn(modal.Sandbox.from_id(sid), sid)
    finally:
        terminate_sandbox(sid)


def _cmd_train(rest_args: list[str], gpu: str, cpu: float) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--tag", default=None)
    known, _ = parser.parse_known_args(rest_args)

    worktree = _resolve_worktree()
    cfg_path = (worktree / known.config).resolve()
    _rel_inside(worktree, cfg_path)
    assert cfg_path.is_file(), f"Missing config file: {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    inner_cap = float(os.environ.get("CHESS_AR_INNER_SECONDS", "180"))
    if known.seconds is not None:
        assert 0.0 < known.seconds <= inner_cap, (
            f"--seconds {known.seconds} exceeds hard cap {inner_cap}s"
        )

    tag = known.tag or str(cfg.get("tag") or "run")
    if known.run_dir:
        local_run_dir = (worktree / known.run_dir).resolve()
        rel_run_dir = _rel_inside(worktree, local_run_dir)
        local_run_dir.mkdir(parents=True, exist_ok=True)
    else:
        local_run_dir = _make_local_run_dir(worktree, tag)
        rel_run_dir = _rel_inside(worktree, local_run_dir)

    local_meta = _local_git_meta(worktree, local_run_dir, inner_cap)
    (local_run_dir / "git_meta.json").write_text(json.dumps(local_meta, indent=2) + "\n", encoding="utf-8")
    if (worktree / "model.py").is_file():
        shutil.copy2(worktree / "model.py", local_run_dir / "model.py")

    forwarded = _strip_flag(rest_args, "--run-dir")
    timeout_s = int(math.ceil(inner_cap)) + 60
    log_path = local_run_dir / "train.log"

    def _run(sb: modal.Sandbox, sid: str) -> int:
        extra = [cfg_path] if _rel_inside(worktree, cfg_path) != "config.json" else []
        _sync_editable_files(sb, worktree, extra_files=extra)
        remote_cmd = [
            "timeout",
            "-k",
            "10",
            str(timeout_s),
            "python",
            "-u",
            "train.py",
            "--run-dir",
            rel_run_dir,
            *forwarded,
        ]
        rc, wall_s = _exec_streaming(
            sb,
            remote_cmd,
            log_path=log_path,
            timeout_s=timeout_s + 30,
            env={
                "CHESS_AR_INNER_SECONDS": str(inner_cap),
                "CHESS_AR_AGENT_SESSION": "1",
                "CHESS_AR_ALLOW_HOLDOUT": "0",
            },
            workdir="/workspace",
        )
        with tempfile.TemporaryDirectory(dir=os.environ.get("CHESS_AR_TMPDIR") or None) as tmp:
            tmp_path = Path(tmp)
            pulled = _pull_path(sb, rel_run_dir, tmp_path, remote_root="/workspace", check=False)
            pulled_dir = tmp_path / rel_run_dir
            if pulled and pulled_dir.is_dir():
                remote_meta_file = pulled_dir / "git_meta.json"
                if remote_meta_file.is_file():
                    try:
                        rm = json.loads(remote_meta_file.read_text(encoding="utf-8"))
                        if rm.get("device"):
                            local_meta["device"] = rm["device"]
                            (local_run_dir / "git_meta.json").write_text(
                                json.dumps(local_meta, indent=2) + "\n", encoding="utf-8"
                            )
                    except Exception:
                        pass
                for item in pulled_dir.rglob("*"):
                    if not item.is_file():
                        continue
                    rel_item = item.relative_to(pulled_dir)
                    if rel_item.as_posix() in ("git_meta.json", "workspace.patch", "train.log"):
                        continue
                    dst = local_run_dir / rel_item
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dst)

        rec = {
            "kind": "train",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "sandbox_id": sid,
            "run_dir": rel_run_dir,
            "rc": rc,
            "wall_s": round(wall_s, 2),
            "log": _rel_inside(worktree, log_path),
            "command": remote_cmd,
        }
        _append_remote_index(worktree, rec)
        print(
            f"[modal] train rc={rc} wall={wall_s:.1f}s run_dir={rel_run_dir} "
            f"log={rec['log']}",
            flush=True,
        )
        return rc

    return _with_sandbox(gpu, cpu, _run)


def _cmd_eval(rest_args: list[str], gpu: str, cpu: float) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--opening-split", default="search")
    parser.add_argument("--out", default=None)
    known, _ = parser.parse_known_args(rest_args)

    if known.opening_split != "search" and os.environ.get("CHESS_AR_ALLOW_HOLDOUT") != "1":
        print(
            f"Autoresearch guard: --opening-split {known.opening_split!r} is reserved for post-session "
            "independent verification; use --opening-split search.",
            file=sys.stderr,
        )
        return 2

    worktree = _resolve_worktree()
    inner_cap = float(os.environ.get("CHESS_AR_INNER_SECONDS", "180"))
    timeout_s = max(600, int(math.ceil(inner_cap)) + 120)

    extra_files: list[Path] = []
    run_dir_rel: str | None = None
    if known.run_dir:
        rd = (worktree / known.run_dir).resolve()
        run_dir_rel = _rel_inside(worktree, rd)
        for fname in ("model.py", "config.json", "weights.safetensors"):
            cand = rd / fname
            if cand.is_file():
                extra_files.append(cand)
    if known.config:
        cp = (worktree / known.config).resolve()
        _rel_inside(worktree, cp)
        if cp.is_file():
            extra_files.append(cp)
    if known.weights and known.weights != "none":
        wp = (worktree / known.weights).resolve()
        _rel_inside(worktree, wp)
        if wp.is_file():
            extra_files.append(wp)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    forwarded = list(rest_args)
    out_rel: str | None = None
    if known.out:
        out_p = (worktree / known.out).resolve()
        out_rel = _rel_inside(worktree, out_p)
    elif not run_dir_rel:
        out_rel = f"runs/_remote_logs/eval_{stamp}.json"
        forwarded.extend(["--out", out_rel])

    if run_dir_rel:
        log_path = worktree / run_dir_rel / "eval.log"
    else:
        log_path = worktree / "runs" / "_remote_logs" / f"{stamp}_eval.log"

    def _run(sb: modal.Sandbox, sid: str) -> int:
        needed_extra = _filter_changed_extra_files(sb, worktree, extra_files)
        _sync_editable_files(sb, worktree, extra_files=needed_extra)
        py_path = (
            f"/workspace/{run_dir_rel}:/workspace"
            if run_dir_rel and (worktree / run_dir_rel / "model.py").is_file()
            else "/workspace"
        )
        remote_cmd = ["timeout", "-k", "10", str(timeout_s), "python", "-P", "-u", "/workspace/eval.py", *forwarded]
        rc, wall_s = _exec_streaming(
            sb,
            remote_cmd,
            log_path=log_path,
            timeout_s=timeout_s + 30,
            env={
                "PYTHONPATH": py_path,
                "PYTHONSAFEPATH": "1",
                "CHESS_AR_AGENT_SESSION": "1",
                "CHESS_AR_ALLOW_HOLDOUT": "0",
            },
            workdir="/workspace",
        )
        if out_rel:
            _pull_path(sb, out_rel, worktree, remote_root="/workspace", check=False)
        elif run_dir_rel:
            with tempfile.TemporaryDirectory(dir=os.environ.get("CHESS_AR_TMPDIR") or None) as tmp:
                tmp_path = Path(tmp)
                _pull_path(sb, run_dir_rel, tmp_path, remote_root="/workspace", check=False)
                pulled_dir = tmp_path / run_dir_rel
                if pulled_dir.is_dir():
                    for ef in pulled_dir.glob("eval*.json"):
                        dst = worktree / run_dir_rel / ef.name
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(ef, dst)

        rec = {
            "kind": "eval",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "sandbox_id": sid,
            "run_dir": run_dir_rel,
            "out": out_rel,
            "rc": rc,
            "wall_s": round(wall_s, 2),
            "log": _rel_inside(worktree, log_path),
            "command": remote_cmd,
        }
        _append_remote_index(worktree, rec)
        print(f"[modal] eval rc={rc} wall={wall_s:.1f}s log={rec['log']}", flush=True)
        return rc

    return _with_sandbox(gpu, cpu, _run)


def _cmd_exec(rest_args: list[str], gpu: str, cpu: float) -> int:
    cmd_args = list(rest_args)
    if cmd_args and cmd_args[0] == "--":
        cmd_args = cmd_args[1:]
    assert cmd_args, "modal_run.py exec requires a command after --"

    worktree = _resolve_worktree()
    inner_cap = float(os.environ.get("CHESS_AR_INNER_SECONDS", "180"))
    timeout_s = int(math.ceil(inner_cap)) + 60
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    log_path = worktree / "runs" / "_remote_logs" / f"{stamp}_exec.log"

    shell_cmd = cmd_args[0] if len(cmd_args) == 1 else shlex.join(cmd_args)

    def _run(sb: modal.Sandbox, sid: str) -> int:
        _sync_editable_files(sb, worktree)
        remote_cmd = ["timeout", "-k", "10", str(timeout_s), "bash", "-lc", shell_cmd]
        rc, wall_s = _exec_streaming(
            sb,
            remote_cmd,
            log_path=log_path,
            timeout_s=timeout_s + 30,
            env={
                "CHESS_AR_INNER_SECONDS": str(inner_cap),
                "PYTHONPATH": "/workspace",
                "CHESS_AR_AGENT_SESSION": "1",
                "CHESS_AR_ALLOW_HOLDOUT": "0",
            },
            workdir="/workspace",
        )
        rec = {
            "kind": "exec",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "sandbox_id": sid,
            "rc": rc,
            "wall_s": round(wall_s, 2),
            "log": _rel_inside(worktree, log_path),
            "command": shell_cmd,
        }
        _append_remote_index(worktree, rec)
        print(f"[modal] exec rc={rc} wall={wall_s:.1f}s log={rec['log']}", flush=True)
        return rc

    return _with_sandbox(gpu, cpu, _run)


def _cmd_build_image() -> int:
    app = ensure_modal_app()
    img = build_modal_image().build(app)
    print(f"Built Modal image: {img.object_id}")
    return 0


def _cmd_ls() -> int:
    app = ensure_modal_app()
    sandboxes = list(modal.Sandbox.list(app_id=app.app_id, tags={"project": MODAL_APP_NAME}))
    if not sandboxes:
        print("No active chess-autoresearch Modal sandboxes.")
        return 0
    for sb in sandboxes:
        try:
            tags = sb.get_tags()
        except Exception:
            tags = {}
        print(f"{sb.object_id} tags={json.dumps(tags)}")
    return 0


def _cmd_cleanup(sandbox_id: str | None) -> int:
    if sandbox_id:
        terminate_sandbox(sandbox_id)
        print(f"Terminated sandbox {sandbox_id}")
        return 0
    app = ensure_modal_app()
    sandboxes = list(modal.Sandbox.list(app_id=app.app_id, tags={"project": MODAL_APP_NAME}))
    count = 0
    for sb in sandboxes:
        try:
            sb.terminate()
            print(f"Terminated {sb.object_id}")
            count += 1
        except Exception as exc:
            print(f"Failed to terminate {sb.object_id}: {exc}", file=sys.stderr)
    print(f"Cleaned up {count} sandbox(es).")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remote Modal GPU runner for chess-autoresearch",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--gpu", default=DEFAULT_MODAL_GPU, help="Fallback Modal GPU if creating ephemeral sandbox")
    parser.add_argument("--cpu", type=float, default=DEFAULT_MODAL_CPU, help="Fallback Modal CPU count")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    sub.add_parser("train", help="Sync editable files, train remotely on Modal GPU, stream & save logs/artifacts")
    sub.add_parser("eval", help="Evaluate checkpoint remotely against locked eval.py + Stockfish 19")
    sub.add_parser("exec", help="Execute an arbitrary command remotely in the sandbox")
    sub.add_parser("build-image", help="Pre-build the chess-autoresearch Modal container image")
    sub.add_parser("ls", help="List active chess-autoresearch Modal sandboxes")
    cleanup_p = sub.add_parser("cleanup", help="Terminate active chess-autoresearch Modal sandboxes")
    cleanup_p.add_argument("--sandbox-id", default=None, help="Specific sandbox ID to terminate (default: all)")

    args, rest = parser.parse_known_args()
    if args.subcmd == "train":
        sys.exit(_cmd_train(rest, args.gpu, args.cpu))
    if args.subcmd == "eval":
        sys.exit(_cmd_eval(rest, args.gpu, args.cpu))
    if args.subcmd == "exec":
        sys.exit(_cmd_exec(rest, args.gpu, args.cpu))
    if args.subcmd == "build-image":
        sys.exit(_cmd_build_image())
    if args.subcmd == "ls":
        sys.exit(_cmd_ls())
    if args.subcmd == "cleanup":
        sys.exit(_cmd_cleanup(args.sandbox_id))


if __name__ == "__main__":
    main()
