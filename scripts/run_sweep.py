"""Run autoresearch across models and harnesses sequentially or in parallel Modal waves."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

scripts_dir = Path(__file__).resolve().parent
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from harnesses import DEFAULT_HARNESS, VALID_HARNESSES
from modal_run import DEFAULT_MODAL_CPU, DEFAULT_MODAL_GPU, build_modal_image, ensure_modal_app

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODELS = [
    "openai-codex/gpt-6.2-sol",
    "openai-codex/gpt-6.2-astra",
    "openai-codex/gpt-6.1-sol",
    "openai-codex/gpt-6-sol",
    "openai-codex/gpt-6-astra",
    "openai-codex/gpt-5.6-sol",
]


def _safe_tag(tag: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in tag) or "sweep"


def _write_manifest(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def _extract_entry(model: str, rc: int, wall_s: float, trace_dir: Path | None) -> dict:
    entry: dict = {
        "model": model,
        "rc": rc,
        "wall_seconds_runner": round(wall_s, 2),
        "trace_name": trace_dir.name if trace_dir else None,
        "stop_reason": None,
        "verified_elo": None,
        "elo_ci95": None,
        "audit_passed": None,
        "runs_count": 0,
        "wall_seconds": None,
        "cost_usd": None,
        "total_tokens": None,
        "transcript_html": None,
        "has_git_bundle": False,
    }
    if trace_dir is None:
        return entry

    summary_path = trace_dir / "summary.json"
    if not summary_path.is_file():
        return entry
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8", errors="replace"))
    except (json.JSONDecodeError, OSError):
        return entry

    ind = summary.get("independent_eval") if isinstance(summary.get("independent_eval"), dict) else {}
    audit = summary.get("audit") if isinstance(summary.get("audit"), dict) else {}
    pi_stats = summary.get("pi_stats") if isinstance(summary.get("pi_stats"), dict) else {}
    usage = pi_stats.get("usage") if isinstance(pi_stats.get("usage"), dict) else {}

    verified = audit.get("passed") is True and "error" not in ind and isinstance(ind.get("elo"), (int, float))

    entry.update(
        {
            "stop_reason": summary.get("stop_reason"),
            "verified_elo": ind["elo"] if verified else None,
            "elo_ci95": ind.get("elo_ci95") if verified else None,
            "audit_passed": audit.get("passed"),
            "runs_count": len(summary.get("runs") or []),
            "wall_seconds": summary.get("wall_seconds"),
            "cost_usd": usage.get("cost_total"),
            "total_tokens": usage.get("totalTokens"),
            "transcript_html": (
                str(trace_dir / summary["transcript_html"]) if summary.get("transcript_html") else None
            ),
            "has_git_bundle": bool(summary.get("has_git_bundle")),
        }
    )
    return entry


def _print_scoreboard(results: list[dict], title: str = "Autoresearch Sweep Scoreboard") -> None:
    print(f"\n=== {title} ===", flush=True)
    header = (
        f"{'Wave':>4} {'Harness':<10} {'Model':<28} {'Trace':<30} "
        f"{'Elo':>8} {'95% CI':>15} {'Runs':>5} {'Audit':>6} {'Wall(s)':>9} {'Tokens':>10} {'Stop'}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in results:
        elo_s = f"{r['verified_elo']:.1f}" if isinstance(r.get("verified_elo"), (int, float)) else "-"
        ci = r.get("elo_ci95")
        ci_s = (
            f"[{ci[0]:.0f},{ci[1]:.0f}]"
            if isinstance(ci, list) and len(ci) == 2
            else "-"
        )
        audit_s = "PASS" if r.get("audit_passed") is True else ("FAIL" if r.get("audit_passed") is False else "-")
        wall_s = f"{r['wall_seconds']:.1f}" if isinstance(r.get("wall_seconds"), (int, float)) else f"{r['wall_seconds_runner']:.1f}"
        tok_s = str(r.get("total_tokens") or "-")
        stop_s = str(r.get("stop_reason") or f"rc={r['rc']}")
        trace_s = str(r.get("trace_name") or "-")[:29]
        harness_s = str(r.get("harness") or "-")[:9]
        wave_s = str(r.get("wave") or "-")
        print(
            f"{wave_s:>4} {harness_s:<10} {r['model']:<28} {trace_s:<30} {elo_s:>8} {ci_s:>15} "
            f"{r['runs_count']:>5} {audit_s:>6} {wall_s:>9} {tok_s:>10} {stop_s}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run autoresearch sweep across models and harnesses")
    parser.add_argument("--harness", choices=VALID_HARNESSES, default=DEFAULT_HARNESS)
    parser.add_argument(
        "--harnesses",
        nargs="+",
        choices=VALID_HARNESSES,
        default=None,
        help="Optional list of harnesses to sweep (overrides --harness)",
    )
    parser.add_argument("--backend", choices=("local", "modal"), default="local", help="Execution backend")
    parser.add_argument("--modal-gpu", default=DEFAULT_MODAL_GPU, help=f"Modal GPU type (default: {DEFAULT_MODAL_GPU})")
    parser.add_argument("--modal-cpu", type=float, default=DEFAULT_MODAL_CPU, help=f"Modal vCPUs (default: {DEFAULT_MODAL_CPU:g})")
    parser.add_argument("--workers", type=int, default=None, help="Concurrent workers per wave (default: 6 for modal, 1 for local)")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), help="Ordered list of models")
    parser.add_argument(
        "--jobs",
        nargs="+",
        default=None,
        help="Explicit HARNESS:MODEL job pairs (overrides --harness/--harnesses/--models)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of times to repeat the ordered job list (default: 1)",
    )
    parser.add_argument("--thinking", default="high", help="Harness thinking level (default: high)")
    parser.add_argument("--outer-seconds", type=float, default=1800.0, help="Outer wall-clock cap per model (s)")
    parser.add_argument("--inner-seconds", type=float, default=180.0, help="Inner hard cap per train.py run (s)")
    parser.add_argument("--eval-openings", type=int, default=50, help="Openings per rung for independent eval")
    parser.add_argument("--max-rounds", type=int, default=50, help="Max rounds per model")
    parser.add_argument("--sweep-tag", default="freehand_sol_astra", help="Manifest tag name")
    parser.add_argument("--backup-dir", default=os.environ.get("CHESS_AR_BACKUP_DIR"), help="Optional trace mirror dir")
    args = parser.parse_args()

    harnesses = list(args.harnesses) if args.harnesses else [args.harness]
    workers = int(args.workers) if args.workers is not None else (6 if args.backend == "modal" else 1)
    assert args.repeats >= 1, "--repeats must be >= 1"
    assert args.outer_seconds > 0 and args.inner_seconds > 0 and args.eval_openings >= 1 and args.max_rounds >= 1
    assert workers >= 1, "--workers must be >= 1"
    if args.backend == "local":
        assert workers == 1, "--workers > 1 is only allowed with --backend modal (local MLX/GPU is serial)"

    base_pairs: list[tuple[str, str]] = []
    if args.jobs:
        for spec in args.jobs:
            h, sep, m = spec.partition(":")
            assert sep == ":" and h in VALID_HARNESSES and m.strip(), (
                f"Invalid --jobs entry {spec!r}; expected HARNESS:MODEL with harness in {VALID_HARNESSES}"
            )
            base_pairs.append((h, m.strip()))
    else:
        assert args.models, "At least one model must be specified"
        for h in harnesses:
            for m in args.models:
                base_pairs.append((h, m))

    harnesses_planned = list(dict.fromkeys(h for h, _ in base_pairs))
    models_planned = list(dict.fromkeys(m for _, m in base_pairs))

    traces_root = REPO_ROOT / "traces"
    traces_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    manifest_path = traces_root / f"sweep_{stamp}_{_safe_tag(args.sweep_tag)}.json"

    jobs: list[tuple[int, int, str, str]] = []
    job_idx = 0
    for rep in range(1, int(args.repeats) + 1):
        for h, m in base_pairs:
            job_idx += 1
            jobs.append((job_idx, rep, h, m))

    waves = [jobs[i : i + workers] for i in range(0, len(jobs), workers)]

    manifest = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "finished_at_utc": None,
        "status": "running",
        "thinking": args.thinking,
        "harness": harnesses_planned[0],
        "harnesses_planned": harnesses_planned,
        "backend": args.backend,
        "modal_gpu": args.modal_gpu if args.backend == "modal" else None,
        "modal_cpu": float(args.modal_cpu) if args.backend == "modal" else None,
        "workers": workers,
        "repeats": int(args.repeats),
        "outer_seconds": float(args.outer_seconds),
        "inner_seconds": float(args.inner_seconds),
        "eval_openings": int(args.eval_openings),
        "max_rounds": int(args.max_rounds),
        "models_planned": models_planned,
        "jobs_planned": [
            {"job_index": idx, "repeat": rep, "harness": h, "model": m}
            for idx, rep, h, m in jobs
        ],
        "results": [],
    }
    _write_manifest(manifest_path, manifest)
    print(f"Sweep manifest -> {manifest_path}", flush=True)

    if args.backend == "modal":
        print(
            f"Pre-warming Modal image (gpu={args.modal_gpu}, cpu={args.modal_cpu:g}, "
            f"workers={workers}, waves={len(waves)})...",
            flush=True,
        )
        app = ensure_modal_app()
        img = build_modal_image().build(app)
        print(f"Modal image ready: {img.object_id}", flush=True)

    manifest_lock = threading.Lock()
    total_jobs = len(jobs)

    def _run_job(wave_idx: int, idx: int, rep: int, harness: str, model: str) -> dict:
        print(
            f"\n[wave {wave_idx}/{len(waves)} | r{rep} | {idx}/{total_jobs}] Starting {harness} / {model} "
            f"(backend={args.backend}, thinking={args.thinking}, outer={args.outer_seconds:.0f}s, inner={args.inner_seconds:.0f}s)...",
            flush=True,
        )
        session = f"{stamp}_{idx:02d}_{_safe_tag(harness)}_{_safe_tag(model)}"
        cmd = [
            "uv",
            "run",
            "python",
            "scripts/run_autoresearch.py",
            "--session",
            session,
            "--harness",
            harness,
            "--backend",
            args.backend,
            "--model",
            model,
            "--thinking",
            args.thinking,
            "--outer-seconds",
            str(args.outer_seconds),
            "--inner-seconds",
            str(args.inner_seconds),
            "--eval-openings",
            str(args.eval_openings),
            "--max-rounds",
            str(args.max_rounds),
        ]
        if args.backend == "modal":
            cmd.extend(["--modal-gpu", args.modal_gpu, "--modal-cpu", str(args.modal_cpu)])
        if args.backup_dir:
            cmd.extend(["--backup-dir", args.backup_dir])

        t0 = time.monotonic()
        res = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
        wall_s = time.monotonic() - t0
        if res.returncode != 0:
            print(
                f"[wave {wave_idx}/{len(waves)} | {idx}/{total_jobs}] WARNING: {harness}/{model} exited rc={res.returncode}",
                flush=True,
            )

        trace_dir = next((p for p in traces_root.glob(f"*_{session}") if p.is_dir()), None)
        entry = _extract_entry(model, res.returncode, wall_s, trace_dir)
        entry["harness"] = harness
        entry["backend"] = args.backend
        entry["wave"] = wave_idx
        entry["repeat"] = rep
        entry["job_index"] = idx

        with manifest_lock:
            manifest["results"].append(entry)
            manifest["results"].sort(key=lambda r: int(r.get("job_index") or 0))
            _write_manifest(manifest_path, manifest)

        print(
            f"[wave {wave_idx}/{len(waves)} | r{rep} | {idx}/{total_jobs}] Finished {harness} / {model}: "
            f"trace={entry['trace_name']} verified_elo={entry['verified_elo']} runs={entry['runs_count']} "
            f"audit={entry['audit_passed']} stop={entry['stop_reason']}",
            flush=True,
        )
        return entry

    for wave_idx, wave_jobs in enumerate(waves, start=1):
        print(
            f"\n=== Wave {wave_idx}/{len(waves)} ({len(wave_jobs)} job(s), workers={workers}) ===",
            flush=True,
        )
        wave_entries: list[dict] = []
        if workers == 1 or len(wave_jobs) == 1:
            for idx, rep, harness, model in wave_jobs:
                wave_entries.append(_run_job(wave_idx, idx, rep, harness, model))
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(wave_jobs))) as pool:
                futs = [pool.submit(_run_job, wave_idx, idx, rep, harness, model) for idx, rep, harness, model in wave_jobs]
                for fut in as_completed(futs):
                    wave_entries.append(fut.result())
        wave_entries.sort(key=lambda r: int(r.get("job_index") or 0))
        _print_scoreboard(wave_entries, title=f"Wave {wave_idx}/{len(waves)} Scoreboard")

    manifest["status"] = "completed"
    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_manifest(manifest_path, manifest)
    _print_scoreboard(manifest["results"])
    print(f"\nManifest saved -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
