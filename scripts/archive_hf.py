"""Archive chess-autoresearch trajectories privately to a Hugging Face Dataset."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dashboard import _collect_runs, _parse_iso_epoch, _parse_stamp_epoch, _safe_read_json  # noqa: E402
from harnesses import find_event_files, parse_harness_events  # noqa: E402

DEFAULT_REPO = os.environ.get("CHESS_AR_HF_REPO", "t14n/chess-autoresearch-traces")
DEFAULT_SETUP_TAG = "2h-selfplay-v1"


def _discover_sessions(traces_root: Path, requested: list[str] | None) -> list[Path]:
    if not traces_root.is_dir():
        return []
    if requested:
        dirs = []
        for name in requested:
            d = traces_root / name
            assert d.is_dir() and (d / "summary.json").is_file(), (
                f"Session {name!r} missing or incomplete (expected {d / 'summary.json'})"
            )
            dirs.append(d)
        return sorted(dirs, key=lambda p: p.name)
    return sorted(
        (d for d in traces_root.iterdir() if d.is_dir() and (d / "summary.json").is_file()),
        key=lambda p: p.name,
    )


def _pack_runs_tar_zst(runs_dir: Path, out_path: Path) -> bool:
    if not runs_dir.is_dir() or not any(runs_dir.iterdir()):
        return False
    with tarfile.open(out_path, "w:zst") as tf:
        tf.add(runs_dir, arcname="runs")
    return True


def _pack_raw_events_tar_zst(raw_dir: Path, out_path: Path) -> bool:
    if not raw_dir.is_dir():
        return False
    event_files = sorted(
        path
        for pattern in ("events_round_*.jsonl", "stderr_round_*.log", "pi_events_round_*.jsonl", "pi_stderr_round_*.log")
        for path in raw_dir.glob(pattern)
        if path.is_file()
    )
    if not event_files:
        return False
    with tarfile.open(out_path, "w:zst") as tf:
        for ef in event_files:
            tf.add(ef, arcname=f"raw/{ef.name}")
    return True


def _copy_if_file(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _build_session_and_run_rows(
    trace_dir: Path,
    setup_tag: str,
) -> tuple[dict, list[dict]]:
    summary = _safe_read_json(trace_dir / "summary.json") or {}
    meta = _safe_read_json(trace_dir / "session_meta.json") or {}
    ind_file = _safe_read_json(trace_dir / "independent_eval.json")

    name = trace_dir.name
    model = str(meta.get("model") or summary.get("model") or "unknown")
    harness = meta.get("harness") or summary.get("harness") or "pi"
    thinking = meta.get("thinking") or summary.get("thinking")
    base_sha = meta.get("base_sha") or summary.get("base_sha")
    started_at_utc = meta.get("started_at_utc") or summary.get("timestamp_utc")
    started_epoch = meta.get("started_at_epoch")
    if not isinstance(started_epoch, (int, float)):
        started_epoch = _parse_iso_epoch(started_at_utc) or _parse_stamp_epoch(name)

    audit = summary.get("audit") if isinstance(summary.get("audit"), dict) else {}
    event_files = find_event_files(trace_dir)
    if event_files:
        pi_stats = parse_harness_events(event_files, harness=harness)
    else:
        pi_stats = summary.get("pi_stats") if isinstance(summary.get("pi_stats"), dict) else {}
    usage = pi_stats.get("usage") if isinstance(pi_stats.get("usage"), dict) else {}
    cache_summary = pi_stats.get("cache_summary") if isinstance(pi_stats.get("cache_summary"), dict) else {}
    tool_calls = pi_stats.get("tool_calls") if isinstance(pi_stats.get("tool_calls"), dict) else {}
    best_run = summary.get("best_run") if isinstance(summary.get("best_run"), dict) else {}
    ind_summary = (
        summary.get("independent_eval") if isinstance(summary.get("independent_eval"), dict) else {}
    )

    verified = (audit.get("passed") is True and "error" not in ind_summary
                and isinstance(ind_summary.get("elo"), (int, float)))
    elo_ci = ind_summary.get("elo_ci95") if verified else None

    med_ms_per_move: float | None = None
    if isinstance(ind_file, dict) and isinstance(ind_file.get("results"), dict):
        ms_vals = [
            float(v["ms_per_move"])
            for v in ind_file["results"].values()
            if isinstance(v, dict) and isinstance(v.get("ms_per_move"), (int, float))
        ]
        if ms_vals:
            med_ms_per_move = round(statistics.median(ms_vals), 4)

    runs_items, _ = _collect_runs(
        [trace_dir / "runs", trace_dir / "raw" / "runs"],
        started_epoch,
        float(started_epoch or 0.0) + float(summary.get("wall_seconds") or 0.0),
    )

    run_rows: list[dict] = []
    evaluated_runs = 0
    for r in runs_items:
        ev = r.get("eval") if isinstance(r.get("eval"), dict) else None
        lm = r.get("latest_metric") if isinstance(r.get("latest_metric"), dict) else {}
        if ev is not None:
            evaluated_runs += 1
        r_ci = ev.get("elo_ci95") if ev else None
        rung_scores = {}
        if ev and isinstance(ev.get("results"), dict):
            rung_scores = {
                opp: info.get("score")
                for opp, info in ev["results"].items()
                if isinstance(info, dict)
            }
        run_rows.append(
            {
                "session_name": name,
                "setup_tag": setup_tag,
                "model": model,
                "harness": harness,
                "run_id": r["run_id"],
                "tag": r["tag"],
                "wall_min": r.get("wall_min"),
                "status": r.get("status"),
                "elo": ev.get("elo") if ev else None,
                "elo_se": ev.get("elo_se") if ev else None,
                "elo_ci95_lo": r_ci[0] if isinstance(r_ci, list) and len(r_ci) == 2 else None,
                "elo_ci95_hi": r_ci[1] if isinstance(r_ci, list) and len(r_ci) == 2 else None,
                "best_elo_so_far": r.get("best_elo_so_far"),
                "is_best": bool(r.get("is_best")),
                "param_count": ev.get("param_count") if ev else None,
                "headline_score": ev.get("headline_score") if ev else None,
                "train_wall_s": lm.get("wall_s"),
                "train_steps": lm.get("step"),
                "rand_winrate_cum": lm.get("rand_winrate_cum"),
                "config_json": json.dumps(r.get("config") or {}, sort_keys=True),
                "rung_scores_json": json.dumps(rung_scores, sort_keys=True),
            }
        )

    session_row = {
        "session_name": name,
        "setup_tag": setup_tag,
        "model": model,
        "harness": harness,
        "thinking": thinking,
        "base_sha": base_sha,
        "started_at_utc": started_at_utc,
        "timestamp_utc": summary.get("timestamp_utc"),
        "outer_seconds_cap": summary.get("outer_seconds_cap"),
        "inner_seconds_cap": summary.get("inner_seconds_cap"),
        "wall_seconds": summary.get("wall_seconds"),
        "stop_reason": summary.get("stop_reason"),
        "audit_passed": audit.get("passed"),
        "audit_issues": list(audit.get("issues") or []),
        "runs_count": len(runs_items) if runs_items else len(summary.get("runs") or []),
        "evaluated_runs": evaluated_runs,
        "best_run_id": best_run.get("run_id"),
        "best_run_elo": best_run.get("elo"),
        "verified_elo": ind_summary["elo"] if verified else None,
        "elo_se": ind_summary.get("elo_se") if verified else None,
        "elo_ci95_lo": elo_ci[0] if isinstance(elo_ci, list) and len(elo_ci) == 2 else None,
        "elo_ci95_hi": elo_ci[1] if isinstance(elo_ci, list) and len(elo_ci) == 2 else None,
        "headline_score": ind_summary.get("headline_score") or best_run.get("headline_score"),
        "param_count": ind_summary.get("param_count") or best_run.get("param_count"),
        "med_ms_per_move": med_ms_per_move,
        "rounds": pi_stats.get("rounds"),
        "assistant_turns": pi_stats.get("assistant_turns"),
        "total_tool_calls": sum(int(v) for v in tool_calls.values()) if tool_calls else 0,
        "guard_blocks": pi_stats.get("guard_blocks", 0),
        "total_tokens": usage.get("totalTokens"),
        "cost_usd": usage.get("cost_total"),
        "compaction_tokens": usage.get("compaction_tokens", 0),
        "context_edits": pi_stats.get("context_edits", 0),
        "cache_hit_pct": cache_summary.get("cache_hit_pct"),
        "cache_read_tokens": cache_summary.get("cache_read_tokens"),
        "cache_write_tokens": cache_summary.get("cache_write_tokens"),
        "uncached_input_tokens": cache_summary.get("uncached_input_tokens"),
        "cache_busts": cache_summary.get("cache_busts"),
        "ttl_misses": cache_summary.get("ttl_misses"),
        "has_transcript": (trace_dir / "transcript.html").is_file(),
        "has_git_bundle": (trace_dir / "repo.bundle").is_file(),
    }
    return session_row, run_rows


def _stage_session(trace_dir: Path, dst_session: Path) -> dict[str, int]:
    dst_session.mkdir(parents=True, exist_ok=True)
    for fname in (
        "summary.json",
        "session_meta.json",
        "manifest.json",
        "independent_eval.json",
        "transcript.html",
        "repo.bundle",
    ):
        _copy_if_file(trace_dir / fname, dst_session / fname)

    pi_dir = trace_dir / "pi_sessions"
    if pi_dir.is_dir():
        for pattern in ("*.jsonl", "context.json"):
            for jf in sorted(pi_dir.rglob(pattern)):
                if jf.is_file():
                    _copy_if_file(jf, dst_session / "pi_sessions" / jf.relative_to(pi_dir))

    raw_dir = trace_dir / "raw"
    for rname in ("git_diff.patch", "git_log.txt", "git_status.txt"):
        _copy_if_file(raw_dir / rname, dst_session / "raw" / rname)

    _pack_runs_tar_zst(trace_dir / "runs", dst_session / "runs.tar.zst")
    _pack_raw_events_tar_zst(raw_dir, dst_session / "raw_events.tar.zst")

    file_count = 0
    total_bytes = 0
    for f in dst_session.rglob("*"):
        if f.is_file():
            file_count += 1
            total_bytes += f.stat().st_size
    return {"files": file_count, "bytes": total_bytes}


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows),
        encoding="utf-8",
    )


def _ensure_bundle_gitattributes(repo: str, tmp_path: Path, vis_flag: str) -> None:
    attr_dir = tmp_path / "gitattr"
    attr_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "hf",
            "download",
            repo,
            ".gitattributes",
            "--type",
            "dataset",
            "--local-dir",
            str(attr_dir),
            "--quiet",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    attr_file = attr_dir / ".gitattributes"
    existing = attr_file.read_text(encoding="utf-8", errors="replace") if attr_file.is_file() else ""
    if "*.bundle filter=lfs" in existing:
        return
    rule = "*.bundle filter=lfs diff=lfs merge=lfs -text"
    new_text = (existing.rstrip("\n") + "\n" + rule + "\n") if existing.strip() else (rule + "\n")
    attr_file.write_text(new_text, encoding="utf-8")
    subprocess.run(
        [
            "hf",
            "upload",
            repo,
            str(attr_file),
            ".gitattributes",
            "--type",
            "dataset",
            vis_flag,
            "--commit-message",
            "Track *.bundle via Xet/LFS",
        ],
        cwd=REPO_ROOT,
        check=True,
    )


def _fetch_existing_indexes(repo: str, dst_dir: Path) -> tuple[list[dict], list[dict]]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "hf",
            "download",
            repo,
            "sessions.jsonl",
            "runs.jsonl",
            "--type",
            "dataset",
            "--local-dir",
            str(dst_dir),
            "--quiet",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return _load_jsonl(dst_dir / "sessions.jsonl"), _load_jsonl(dst_dir / "runs.jsonl")


def _build_readme(repo: str, sessions: list[dict]) -> str:
    ranked = sorted(
        sessions,
        key=lambda r: (
            r.get("verified_elo") is not None,
            float(r["verified_elo"]) if r.get("verified_elo") is not None else -float("inf"),
        ),
        reverse=True,
    )
    lines = [
        "---",
        "configs:",
        "  - config_name: sessions",
        "    default: true",
        "    data_files: sessions.jsonl",
        "  - config_name: runs",
        "    data_files: runs.jsonl",
        "task_categories:",
        "  - reinforcement-learning",
        "tags:",
        "  - chess",
        "  - autoresearch",
        "  - agent-trajectories",
        "---",
        "",
        f"# {repo}",
        "",
        "Archived 8x8 chess RL autonomous research trajectories across supported agent harnesses.",
        "",
        "## Sessions Scoreboard",
        "",
        "| Model | Setup | Verified Elo | 95% CI | Runs | Params | Audit | Wall (s) | Tokens | Session |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for s in ranked:
        elo = f"{s['verified_elo']:.1f}" if isinstance(s.get("verified_elo"), (int, float)) else "-"
        lo, hi = s.get("elo_ci95_lo"), s.get("elo_ci95_hi")
        ci = f"[{lo:.0f}, {hi:.0f}]" if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) else "-"
        audit = "PASS" if s.get("audit_passed") is True else ("FAIL" if s.get("audit_passed") is False else "-")
        wall = f"{s['wall_seconds']:.1f}" if isinstance(s.get("wall_seconds"), (int, float)) else "-"
        params = f"{s['param_count']:,}" if isinstance(s.get("param_count"), int) else "-"
        toks = f"{s['total_tokens']:,}" if isinstance(s.get("total_tokens"), int) else "-"
        sname = s["session_name"]
        lines.append(
            f"| `{s['model']}` | `{s.get('setup_tag', '')}` | **{elo}** | `{ci}` | "
            f"{s.get('runs_count', 0)} | {params} | {audit} | {wall} | {toks} | "
            f"[sessions/{sname}](sessions/{sname}/summary.json) |"
        )
    lines.extend(
        [
            "",
            "## Layout",
            "",
            "- `sessions.jsonl` — one summary row per session (default Dataset Viewer config).",
            "- `runs.jsonl` — one row per training/eval run across sessions (`games_raw` stripped).",
            "- `sweeps/` — multi-model sweep manifests (`sweep_*.json`).",
            "- `sessions/<session_name>/` — browsable session artifacts:",
            "  - `summary.json`, `session_meta.json`, `manifest.json`, `independent_eval.json`",
            "  - `transcript.html` (exported HTML trajectory)",
            "  - `pi_sessions/*.jsonl` (canonical Pi session logs)",
            "  - `raw/git_diff.patch`, `raw/git_log.txt`, `raw/git_status.txt`",
            "  - `repo.bundle` (full git bundle; verify via `git bundle verify repo.bundle`)",
            "  - `runs.tar.zst` (all `runs/<run_id>/` configs, `metrics.jsonl`, `eval.json`, `.safetensors` checkpoints)",
            "  - `raw_events.tar.zst` (`pi_events_round_*.jsonl` + stderr logs)",
            "",
            "Unpack compressed archives locally with:",
            "",
            "```sh",
            "tar --zstd -xf sessions/<session_name>/runs.tar.zst",
            "tar --zstd -xf sessions/<session_name>/raw_events.tar.zst",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _human_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):.2f} MB"


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive chess-autoresearch traces to Hugging Face")
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"HF dataset repo id (default: {DEFAULT_REPO})")
    parser.add_argument("--sessions", nargs="*", help="Specific trace dir names under traces/ (default: all completed)")
    parser.add_argument("--setup-tag", default=DEFAULT_SETUP_TAG, help=f"Experiment setup label (default: {DEFAULT_SETUP_TAG})")
    parser.add_argument("--public", action="store_true", help="Create/upload as public dataset (default: private)")
    parser.add_argument("--dry-run", action="store_true", help="Stage compressed files locally and print summary without uploading")
    parser.add_argument("--commit-message", default=None, help="Optional HF Hub commit message")
    args = parser.parse_args()

    traces_root = REPO_ROOT / "traces"
    session_dirs = _discover_sessions(traces_root, args.sessions)
    assert session_dirs, f"No completed trace directories (with summary.json) found under {traces_root}"

    with tempfile.TemporaryDirectory(prefix="chess_ar_hf_") as tmp:
        tmp_path = Path(tmp)
        staging = tmp_path / "staging"
        staging.mkdir(parents=True, exist_ok=True)

        existing_sessions: list[dict] = []
        existing_runs: list[dict] = []
        if not args.dry_run:
            existing_sessions, existing_runs = _fetch_existing_indexes(args.repo, tmp_path / "existing")

        sess_by_name = {r["session_name"]: r for r in existing_sessions if r.get("session_name")}
        runs_by_key = {
            (r["session_name"], r["run_id"]): r
            for r in existing_runs
            if r.get("session_name") and r.get("run_id")
        }

        total_staged_files = 0
        total_staged_bytes = 0
        for sdir in session_dirs:
            s_row, r_rows = _build_session_and_run_rows(sdir, args.setup_tag)
            sess_by_name[s_row["session_name"]] = s_row
            for rr in r_rows:
                runs_by_key[(rr["session_name"], rr["run_id"])] = rr
            stats = _stage_session(sdir, staging / "sessions" / sdir.name)
            total_staged_files += stats["files"]
            total_staged_bytes += stats["bytes"]
            print(
                f"Staged {sdir.name} ({s_row['model']}): {stats['files']} files, {_human_mb(stats['bytes'])}, "
                f"verified_elo={s_row['verified_elo']}, runs={len(r_rows)}",
                flush=True,
            )

        sweeps = sorted(traces_root.glob("sweep_*.json"))
        if sweeps:
            (staging / "sweeps").mkdir(parents=True, exist_ok=True)
            for sw in sweeps:
                shutil.copy2(sw, staging / "sweeps" / sw.name)
                total_staged_files += 1
                total_staged_bytes += sw.stat().st_size

        all_sessions = sorted(
            sess_by_name.values(),
            key=lambda r: str(r.get("started_at_utc") or r.get("session_name") or ""),
            reverse=True,
        )
        all_runs = sorted(
            runs_by_key.values(),
            key=lambda r: (str(r.get("session_name") or ""), float(r.get("wall_min") or 0.0), str(r.get("run_id") or "")),
        )

        _write_jsonl(staging / "sessions.jsonl", all_sessions)
        _write_jsonl(staging / "runs.jsonl", all_runs)
        (staging / "README.md").write_text(_build_readme(args.repo, all_sessions), encoding="utf-8")

        for meta_name in ("sessions.jsonl", "runs.jsonl", "README.md"):
            total_staged_files += 1
            total_staged_bytes += (staging / meta_name).stat().st_size

        print(
            f"\nTotal staged: {total_staged_files} files, {_human_mb(total_staged_bytes)} | "
            f"sessions.jsonl={len(all_sessions)} rows | runs.jsonl={len(all_runs)} rows",
            flush=True,
        )

        if args.dry_run:
            # Verify every .tar.zst archive can be read back cleanly.
            for zst_path in sorted(staging.rglob("*.tar.zst")):
                with tarfile.open(zst_path, "r:zst") as tf:
                    members = tf.getmembers()
                assert members, f"Empty archive: {zst_path}"
            print("[DRY-RUN] Verified all .tar.zst archives; skipping HF upload.", flush=True)
            return

        vis_flag = "--public" if args.public else "--private"
        subprocess.run(
            ["hf", "repos", "create", args.repo, "--type", "dataset", vis_flag, "--exist-ok"],
            cwd=REPO_ROOT,
            check=True,
        )
        _ensure_bundle_gitattributes(args.repo, tmp_path, vis_flag)
        msg = args.commit_message or (
            f"Archive {len(session_dirs)} trace session(s) [{args.setup_tag}] "
            f"({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})"
        )
        subprocess.run(
            [
                "hf",
                "upload",
                args.repo,
                str(staging),
                ".",
                "--type",
                "dataset",
                vis_flag,
                "--commit-message",
                msg,
            ],
            cwd=REPO_ROOT,
            check=True,
        )
        print(f"Uploaded to https://huggingface.co/datasets/{args.repo} ({'public' if args.public else 'private'})", flush=True)


if __name__ == "__main__":
    main()
