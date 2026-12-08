"""Archive raw agent traces, git bundles, and run references without parsing or stripping."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _copy_raw(src: Path, dst_dir: Path) -> str:
    dst_dir.mkdir(parents=True, exist_ok=True)
    target = dst_dir / src.name
    idx = 1
    while target.exists():
        target = dst_dir / f"{src.stem}_{idx}{src.suffix}"
        idx += 1
    if src.is_dir():
        shutil.copytree(src, target)
    else:
        shutil.copy2(src, target)
    return str(target)


def archive_trace(
    session: str,
    raw_paths: list[Path],
    repo_root: Path,
    backup_dir: Path | None = None,
) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_session = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in session)
    out_dir = repo_root / "traces" / f"{stamp}_{safe_session}"
    idx = 1
    while out_dir.exists():
        out_dir = repo_root / "traces" / f"{stamp}_{safe_session}_{idx}"
        idx += 1
    out_dir.mkdir(parents=True, exist_ok=False)

    raw_dir = out_dir / "raw"
    copied = []
    for p in raw_paths:
        assert p.exists(), f"Missing raw trace path: {p}"
        copied.append(_copy_raw(p, raw_dir))

    # Snapshot git state cleanly if commits exist
    head_ok = (
        subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    bundle_path = out_dir / "repo.bundle"
    if head_ok:
        subprocess.run(
            ["git", "bundle", "create", str(bundle_path), "--all"],
            cwd=repo_root,
            check=True,
            capture_output=True,
        )
    status_out = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo_root, capture_output=True, text=True, check=False
    ).stdout
    diff_out = subprocess.run(
        ["git", "diff"], cwd=repo_root, capture_output=True, text=True, check=False
    ).stdout
    (out_dir / "git_status.txt").write_text(status_out)
    (out_dir / "git_diff.patch").write_text(diff_out)

    runs_dir = repo_root / "runs"
    run_names = sorted(p.name for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.exists() else []
    manifest = {
        "session": session,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "raw_sources": [str(p) for p in raw_paths],
        "copied_raw": copied,
        "has_git_bundle": bundle_path.exists(),
        "runs_present": run_names,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        mirror = backup_dir / out_dir.name
        shutil.copytree(out_dir, mirror)
        print(f"Mirrored trace -> {mirror}")

    print(f"Archived trace -> {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive raw agent trace + git bundle")
    parser.add_argument("--session", required=True, help="Session label")
    parser.add_argument("--raw", nargs="+", required=True, help="Raw trace file(s) or directory(ies)")
    parser.add_argument("--backup-dir", type=str, default=os.environ.get("CHESS_AR_BACKUP_DIR"))
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    raw_paths = [Path(p).resolve() for p in args.raw]
    bdir = Path(args.backup_dir).resolve() if args.backup_dir else None
    archive_trace(args.session, raw_paths, repo_root, bdir)


if __name__ == "__main__":
    main()
