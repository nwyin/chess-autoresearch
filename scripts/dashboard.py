"""Lightweight live HTTP dashboard for chess-autoresearch runs and Pi sessions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import py_compile
import re
import sys
import threading
import time
from typing import Callable
from urllib.parse import parse_qs, urlparse
import uuid
import webbrowser

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.elo import load_ladder  # noqa: E402
from harnesses import NormalizedEventTailer, find_event_files, lookup_usage_at  # noqa: E402

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
DASHBOARD_HTML = REPO_ROOT / "web" / "dashboard.html"


def _is_safe_name(value: str | None) -> bool:
    return bool(value and value not in (".", "..") and SAFE_NAME_RE.match(value))


def _safe_json_loads(raw: str) -> dict | None:
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def _safe_read_json(path: Path) -> dict | None:
    try:
        if not path.is_file():
            return None
        return _safe_json_loads(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None


def _parse_iso_epoch(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _parse_stamp_epoch(name: str) -> float | None:
    m = re.match(r"^(\d{8}_\d{6})(?:_|$)", name)
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group(1), "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _pid_alive(pid: int | None) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


_TAILER = NormalizedEventTailer()
_CACHE_LOCK = threading.Lock()
_SESSION_CACHE: dict[tuple[str, bool], tuple[tuple, dict]] = {}
_META_PID_CACHE: dict[Path, tuple[tuple[int, int] | None, int | None]] = {}
_WATCHER: _LiveWatcher | None = None
_CODE_FILES = (SCRIPTS_DIR / "dashboard.py", SCRIPTS_DIR / "harnesses.py")


def _stat_pair(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def _read_meta_pid(meta_path: Path, meta_stat: tuple[int, int] | None) -> int | None:
    if meta_stat is None:
        return None
    with _CACHE_LOCK:
        cached = _META_PID_CACHE.get(meta_path)
        if cached is not None and cached[0] == meta_stat:
            return cached[1]
    meta = _safe_read_json(meta_path)
    pid = meta.get("pid") if isinstance(meta, dict) and isinstance(meta.get("pid"), int) else None
    with _CACHE_LOCK:
        _META_PID_CACHE[meta_path] = (meta_stat, pid)
    return pid


def _runs_root_fingerprint(runs_root: Path, now: float) -> tuple:
    if not runs_root.is_dir():
        return ()
    entries: list[tuple] = []
    try:
        with os.scandir(runs_root) as it:
            subdirs = sorted(
                (e for e in it if e.is_dir(follow_symlinks=False) and _is_safe_name(e.name) and not e.name.startswith("_")),
                key=lambda e: e.name,
            )
    except OSError:
        return ()

    for sub in subdirs:
        files: list[tuple[str, int, int]] = []
        has_eval = False
        metrics_mtime: float | None = None
        try:
            with os.scandir(sub.path) as sit:
                for fe in sit:
                    name = fe.name
                    if name == "config.json" or name == "metrics.jsonl" or (
                        name.startswith("eval") and name.endswith(".json")
                    ):
                        try:
                            st = fe.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        files.append((name, st.st_size, st.st_mtime_ns))
                        if name.startswith("eval"):
                            has_eval = True
                        elif name == "metrics.jsonl":
                            metrics_mtime = st.st_mtime
        except OSError:
            continue
        files.sort()
        is_recent_training = (
            not has_eval and metrics_mtime is not None and (now - metrics_mtime) <= 30.0
        )
        entries.append((sub.name, tuple(files), is_recent_training))
    return tuple(entries)


def _session_run_roots(trace_dir: Path, meta: dict | None = None) -> list[Path]:
    roots: list[Path] = []
    if meta is None:
        meta = _safe_read_json(trace_dir / "session_meta.json")
    ws = meta.get("workspace_dir") if isinstance(meta, dict) else None
    if isinstance(ws, str) and ws.strip():
        ws_runs = Path(ws) / "runs"
        if ws_runs.is_dir():
            roots.append(ws_runs)
    roots.extend([trace_dir / "worktree" / "runs", trace_dir / "runs", trace_dir / "raw" / "runs"])
    return roots


def _session_fingerprint(trace_dir: Path, now: float) -> tuple:
    meta_path = trace_dir / "session_meta.json"
    meta_stat = _stat_pair(meta_path)
    summary_stat = _stat_pair(trace_dir / "summary.json")
    transcript_stat = _stat_pair(trace_dir / "transcript.html")
    ind_stat = _stat_pair(trace_dir / "independent_eval.json")

    pid_alive = None
    if meta_stat is not None and summary_stat is None:
        pid_alive = _pid_alive(_read_meta_pid(meta_path, meta_stat))

    events: list[tuple[str, str, int, int]] = []
    for group, directory, prefix in (
        ("root", trace_dir, "pi_events_round_"),
        ("raw", trace_dir / "raw", "pi_events_round_"),
        ("raw", trace_dir / "raw", "events_round_"),
        ("pi_sessions", trace_dir / "pi_sessions", "rollout-"),
    ):
        try:
            with os.scandir(directory) as it:
                for fe in it:
                    name = fe.name
                    if name.startswith(prefix) and name.endswith(".jsonl"):
                        try:
                            if fe.is_file():
                                st = fe.stat()
                                events.append((group, name, st.st_size, st.st_mtime_ns))
                        except OSError:
                            continue
        except OSError:
            continue
    events.sort()

    run_roots = tuple(_runs_root_fingerprint(r, now) for r in _session_run_roots(trace_dir))
    return (
        meta_stat,
        summary_stat,
        transcript_stat,
        ind_stat,
        pid_alive,
        tuple(events),
        run_roots,
    )


def _local_fingerprint(runs_root: Path, now: float) -> tuple:
    return _runs_root_fingerprint(runs_root, now)


def _compute_data_fingerprint(now: float) -> tuple:
    traces_root = REPO_ROOT / "traces"
    trace_fps: list[tuple[str, tuple]] = []
    if traces_root.is_dir():
        try:
            with os.scandir(traces_root) as it:
                dirs = sorted(
                    (e for e in it if e.is_dir() and _is_safe_name(e.name)),
                    key=lambda e: e.name,
                )
        except OSError:
            dirs = []
        for d in dirs:
            trace_fps.append((d.name, _session_fingerprint(Path(d.path), now)))
    local_fp = _local_fingerprint(REPO_ROOT / "runs", now)
    return (tuple(trace_fps), local_fp)


class _LiveWatcher:
    """Background filesystem watcher driving SSE updates and server auto-reload."""

    def __init__(
        self,
        poll_interval: float = 0.5,
        watch_code: bool = False,
        on_server_reload: Callable[[], None] | None = None,
    ) -> None:
        self.boot_id = uuid.uuid4().hex[:12]
        self.poll_interval = poll_interval
        self.watch_code = watch_code
        self.on_server_reload = on_server_reload
        self.data_rev = 0
        self.html_rev = 0
        self.reload_server = False
        self._cond = threading.Condition()
        self._stopped = False
        self._last_data_fp: tuple | None = None
        self._last_html_stat: tuple[int, int] | None = _stat_pair(DASHBOARD_HTML)
        self._last_code_stats: dict[Path, tuple[int, int] | None] = {
            p: _stat_pair(p) for p in _CODE_FILES
        }
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._last_data_fp = _compute_data_fingerprint(time.time())
        self._last_html_stat = _stat_pair(DASHBOARD_HTML)
        self._last_code_stats = {p: _stat_pair(p) for p in _CODE_FILES}
        self._thread = threading.Thread(target=self._run, name="dashboard-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    def snapshot_revs(self) -> tuple[int, int]:
        with self._cond:
            return self.data_rev, self.html_rev

    def wait_for_change(
        self, last_data_rev: int, last_html_rev: int, timeout: float = 15.0
    ) -> tuple[bool, int, int, bool]:
        deadline = time.monotonic() + timeout
        with self._cond:
            while (
                not self._stopped
                and self.data_rev == last_data_rev
                and self.html_rev == last_html_rev
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)
            changed = (self.data_rev != last_data_rev) or (self.html_rev != last_html_rev)
            return changed, self.data_rev, self.html_rev, self._stopped

    def _run(self) -> None:
        while True:
            with self._cond:
                if self._stopped:
                    return
            try:
                now = time.time()
                data_fp = _compute_data_fingerprint(now)
                html_stat = _stat_pair(DASHBOARD_HTML)
                data_changed = data_fp != self._last_data_fp
                html_changed = html_stat != self._last_html_stat

                if data_changed or html_changed:
                    with self._cond:
                        if self._stopped:
                            return
                        if data_changed:
                            self._last_data_fp = data_fp
                            self.data_rev += 1
                        if html_changed:
                            self._last_html_stat = html_stat
                            self.html_rev += 1
                        self._cond.notify_all()

                if self.watch_code:
                    changed_code: list[Path] = []
                    for p in _CODE_FILES:
                        cur_stat = _stat_pair(p)
                        if cur_stat != self._last_code_stats.get(p):
                            self._last_code_stats[p] = cur_stat
                            if cur_stat is not None:
                                changed_code.append(p)
                    if changed_code:
                        compile_ok = True
                        for p in changed_code:
                            try:
                                py_compile.compile(str(p), doraise=True)
                            except py_compile.PyCompileError as exc:
                                print(
                                    f"[dashboard] skipping reload due to syntax error in {p.name}: {exc.msg}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                compile_ok = False
                                break
                        if compile_ok:
                            self.reload_server = True
                            self.stop()
                            if self.on_server_reload is not None:
                                self.on_server_reload()
                            return
            except Exception as exc:
                print(f"[dashboard] watcher error: {exc}", file=sys.stderr, flush=True)

            with self._cond:
                if self._stopped:
                    return
                self._cond.wait(timeout=self.poll_interval)


def _read_latest_metric(metrics_path: Path) -> tuple[dict | None, float | None]:
    """Read only the tail of metrics.jsonl and return (last_valid_record, mtime)."""
    try:
        st = metrics_path.stat()
        size = st.st_size
        if size <= 0:
            return None, st.st_mtime
        read_bytes = min(size, 8192)
        with metrics_path.open("rb") as fh:
            fh.seek(size - read_bytes)
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None, None

    for line in reversed(tail.splitlines()):
        line = line.strip()
        if not line:
            continue
        parsed = _safe_json_loads(line)
        if parsed is not None and "step" in parsed:
            return parsed, st.st_mtime
    return None, st.st_mtime


def _strip_eval(ev: dict | None) -> dict | None:
    if ev is None:
        return None
    stripped_results: dict[str, dict] = {}
    raw_results = ev.get("results")
    if isinstance(raw_results, dict):
        for opp, info in raw_results.items():
            if isinstance(info, dict):
                stripped_results[opp] = {k: v for k, v in info.items() if k != "games_raw"}
    return {
        "timestamp_utc": ev.get("timestamp_utc"),
        "param_count": ev.get("param_count"),
        "elo": ev.get("elo"),
        "elo_se": ev.get("elo_se"),
        "elo_ci95": ev.get("elo_ci95"),
        "headline_score": ev.get("headline_score"),
        "results": stripped_results,
    }


def _best_eval(rdir: Path, opponents: set[str]) -> tuple[dict | None, Path | None]:
    best = None
    best_path = None
    best_rank = None
    for path in sorted(rdir.glob("eval*.json")):
        ev = _safe_read_json(path)
        if not ev or "error" in ev:
            continue
        results = ev.get("results") or {}
        if not isinstance(results, dict):
            continue
        elo = ev.get("elo")
        rated = type(elo) in (int, float)
        if not rated and not results:
            continue
        rank = (rated, opponents.issubset(results), elo if rated else 0, len(results))
        if best_rank is None or rank > best_rank:
            best, best_path, best_rank = ev, path, rank
    return best, best_path


def _ladder_opponents() -> set[str]:
    return {name for name in load_ladder()["gauntlet"] if not name.startswith("sf")}


def _compact_config(cfg: dict | None) -> dict | None:
    if cfg is None:
        return None
    keys = (
        "tag",
        "max_seconds",
        "hidden_dim",
        "num_blocks",
        "lr",
        "batch_size",
        "rollout_steps",
        "envs",
        "epochs",
        "ent_coef",
        "vf_coef",
    )
    out = {k: cfg[k] for k in keys if k in cfg}
    return out or cfg


def _discover_run_dirs(run_roots: list[Path]) -> dict[str, Path]:
    """Return map run_id -> Path across roots, preferring directories with eval artifacts or newer mtime."""
    chosen: dict[str, Path] = {}
    for root in run_roots:
        if not root.is_dir():
            continue
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir() or not _is_safe_name(entry.name) or entry.name.startswith("_"):
                continue
            prev = chosen.get(entry.name)
            if prev is None:
                chosen[entry.name] = entry
                continue
            prev_eval = any(prev.glob("eval*.json"))
            cur_eval = any(entry.glob("eval*.json"))
            if cur_eval and not prev_eval:
                chosen[entry.name] = entry
            elif cur_eval == prev_eval:
                try:
                    if entry.stat().st_mtime > prev.stat().st_mtime:
                        chosen[entry.name] = entry
                except OSError:
                    pass
    return chosen


def _collect_runs(
    run_roots: list[Path],
    started_epoch: float | None,
    now: float,
    usage_timeline: list[dict] | None = None,
) -> tuple[list[dict], float | None]:
    run_dirs = _discover_run_dirs(run_roots)
    if not run_dirs:
        return [], started_epoch

    raw_items: list[dict] = []
    earliest_epoch: float | None = None

    opponents = _ladder_opponents()
    for run_id, rdir in run_dirs.items():
        cfg = _compact_config(_safe_read_json(rdir / "config.json"))
        ev_raw, eval_path = _best_eval(rdir, opponents)
        ev = _strip_eval(ev_raw)
        latest_metric, metrics_mtime = _read_latest_metric(rdir / "metrics.jsonl")

        try:
            dir_stat = rdir.stat()
            dir_epoch = getattr(dir_stat, "st_birthtime", None) or dir_stat.st_mtime
        except OSError:
            dir_epoch = now

        eval_epoch: float | None = None
        if ev is not None and eval_path is not None:
            eval_epoch = _parse_iso_epoch(ev.get("timestamp_utc"))
            if eval_epoch is None:
                try:
                    eval_epoch = eval_path.stat().st_mtime
                except OSError:
                    eval_epoch = dir_epoch

        stamp_epoch = _parse_stamp_epoch(run_id)
        # Approximate start of the training run for standalone local sessions.
        if latest_metric and isinstance(latest_metric.get("wall_s"), (int, float)) and metrics_mtime:
            train_start_epoch = max(0.0, metrics_mtime - float(latest_metric["wall_s"]))
        elif stamp_epoch is not None:
            train_start_epoch = stamp_epoch
        else:
            train_start_epoch = dir_epoch

        if earliest_epoch is None or train_start_epoch < earliest_epoch:
            earliest_epoch = train_start_epoch

        point_epoch = eval_epoch or metrics_mtime or dir_epoch
        if ev is not None:
            status = "evaluated"
        elif metrics_mtime is not None and (now - metrics_mtime) <= 30.0:
            status = "training"
        else:
            status = "incomplete"

        tag = (cfg or {}).get("tag")
        if not tag and "_" in run_id:
            parts = run_id.split("_", 2)
            tag = parts[2] if len(parts) == 3 else run_id

        raw_items.append(
            {
                "run_id": run_id,
                "tag": tag or run_id,
                "status": status,
                "point_epoch": point_epoch,
                "train_start_epoch": train_start_epoch,
                "config": cfg,
                "eval": ev,
                "latest_metric": latest_metric,
                "metrics_mtime": metrics_mtime,
                "has_metrics": (rdir / "metrics.jsonl").is_file(),
            }
        )

    anchor_epoch = started_epoch if started_epoch is not None else earliest_epoch
    for item in raw_items:
        pe = item["point_epoch"]
        tokens, cost = lookup_usage_at(usage_timeline or [], pe)
        item["cum_tokens"] = tokens
        item["cum_cost_usd"] = round(cost, 6) if isinstance(cost, float) else cost
        if anchor_epoch is not None and pe is not None:
            item["wall_min"] = round(max(0.0, (pe - anchor_epoch) / 60.0), 3)
            item["train_start_min"] = round(
                max(0.0, (item["train_start_epoch"] - anchor_epoch) / 60.0), 3
            )
        else:
            item["wall_min"] = 0.0
            item["train_start_min"] = 0.0

    raw_items.sort(key=lambda r: (r["point_epoch"], r["run_id"]))

    best_elo: float | None = None
    best_run_id: str | None = None
    for item in raw_items:
        ev = item.get("eval")
        elo = ev.get("elo") if ev else None
        is_best = False
        if isinstance(elo, (int, float)):
            if best_elo is None or float(elo) > best_elo:
                best_elo = float(elo)
                best_run_id = item["run_id"]
                is_best = True
        item["is_best"] = is_best
        item["best_elo_so_far"] = round(best_elo, 2) if best_elo is not None else None
        item["best_run_so_far"] = best_run_id

    return raw_items, anchor_epoch


def _load_trace_session(trace_dir: Path, now: float, include_runs: bool) -> dict:
    meta = _safe_read_json(trace_dir / "session_meta.json")
    summary = _safe_read_json(trace_dir / "summary.json")
    has_transcript = (trace_dir / "transcript.html").is_file()

    name = trace_dir.name
    model = (meta or summary or {}).get("model")
    thinking = (meta or summary or {}).get("thinking")
    outer_cap = (meta or summary or {}).get("outer_seconds_cap")
    started_utc = (meta or summary or {}).get("started_at_utc") or (summary or {}).get("timestamp_utc")
    started_epoch = (meta or {}).get("started_at_epoch")
    if not isinstance(started_epoch, (int, float)):
        started_epoch = _parse_iso_epoch(started_utc) or _parse_stamp_epoch(name)

    harness = str((meta or summary or {}).get("harness") or "pi")
    has_events = bool(find_event_files(trace_dir))
    pi_live = _TAILER.snapshot(trace_dir, harness=harness)

    if summary is not None:
        status = "done"
    elif meta is not None and _pid_alive(meta.get("pid")):
        status = "live"
    elif pi_live["last_event_epoch"] and (now - pi_live["last_event_epoch"]) <= 45.0:
        status = "live"
    else:
        status = "stopped"

    if summary is not None and isinstance(summary.get("wall_seconds"), (int, float)):
        elapsed_s = float(summary["wall_seconds"])
    elif summary is not None and isinstance(summary.get("elapsed_s"), (int, float)):
        elapsed_s = float(summary["elapsed_s"])
    elif started_epoch is not None:
        if status == "live":
            elapsed_s = max(0.0, now - float(started_epoch))
        elif pi_live["last_event_epoch"]:
            elapsed_s = max(0.0, float(pi_live["last_event_epoch"]) - float(started_epoch))
        else:
            elapsed_s = 0.0
    else:
        elapsed_s = 0.0

    runs: list[dict] = []
    if include_runs:
        run_roots = _session_run_roots(trace_dir, meta)
        runs, anchor_epoch = _collect_runs(
            run_roots, started_epoch, now, usage_timeline=pi_live.get("usage_timeline")
        )
        if started_epoch is None and anchor_epoch is not None:
            started_epoch = anchor_epoch
    else:
        # Lightweight summary scan when listing non-active sessions for dropdown.
        run_dirs = _discover_run_dirs(_session_run_roots(trace_dir, meta))
        eval_count = 0
        best_elo: float | None = None
        opponents = _ladder_opponents()
        for rdir in run_dirs.values():
            ev, _ = _best_eval(rdir, opponents)
            if ev is not None:
                eval_count += 1
                elo = ev.get("elo")
                if isinstance(elo, (int, float)) and (best_elo is None or float(elo) > best_elo):
                    best_elo = float(elo)
        summary_runs_count = len(run_dirs)
        summary_eval_count = eval_count
        summary_best_elo = best_elo

    if include_runs:
        summary_runs_count = len(runs)
        summary_eval_count = sum(1 for r in runs if r.get("eval") is not None)
        summary_best_elo = next(
            (r["best_elo_so_far"] for r in reversed(runs) if r.get("best_elo_so_far") is not None),
            None,
        )

    stats = pi_live
    usage = pi_live["usage"]
    cost_total = usage.get("cost_total")
    if not has_events and summary:
        pi_stats = summary.get("pi_stats")
        if isinstance(pi_stats, dict):
            stats = pi_stats
            usage = stats.get("usage") or {}
            cost_total = usage.get("cost_total")
        elif isinstance(summary.get("tokens"), dict):
            stats = summary
            usage = summary["tokens"]
            cost_total = summary.get("cost_usd") or usage.get("cost_total")
    tool_calls = stats.get("tool_calls")
    if not isinstance(tool_calls, dict):
        tool_calls = {}
    activity = pi_live["current_activity"] or ("waiting" if status == "live" else "stopped")
    if summary is not None:
        activity = str(summary.get("stop_reason") or "completed")

    audit_info = (summary or {}).get("audit")
    audit_info = audit_info if isinstance(audit_info, dict) else {}
    audit_passed = audit_info.get("passed", (summary or {}).get("audit_passed"))
    ind_eval = (summary or {}).get("independent_eval")
    verified_elo = None
    if audit_passed is True and isinstance(ind_eval, dict) and "error" not in ind_eval:
        if type(ind_eval.get("elo")) in (int, float):
            verified_elo = ind_eval["elo"]

    out = {
        "session_name": name,
        "kind": "trace",
        "status": status,
        "model": model or "unknown",
        "harness": harness,
        "thinking": thinking,
        "started_at_utc": started_utc,
        "started_at_epoch": started_epoch,
        "elapsed_s": round(elapsed_s, 1),
        "outer_seconds_cap": outer_cap,
        "has_transcript": has_transcript,
        "transcript_url": f"/traces/{name}/transcript.html" if has_transcript else None,
        "runs_count": summary_runs_count,
        "evaluated_count": summary_eval_count,
        "best_elo": round(summary_best_elo, 2) if summary_best_elo is not None else None,
        "rounds": stats.get("rounds", 0),
        "assistant_turns": stats.get("assistant_turns", 0),
        "tool_calls": tool_calls,
        "total_tool_calls": stats.get("total_tool_calls", sum(tool_calls.values())),
        "guard_blocks": stats.get("guard_blocks", 0),
        "context_edits": stats.get("context_edits", 0),
        "context_reverts": stats.get("context_reverts", 0),
        "tokens": usage,
        "cache": stats.get("cache_summary"),
        "cost_usd": round(float(cost_total or 0), 6),
        "current_activity": activity,
        "audit_passed": audit_passed,
        "verified_elo": verified_elo,
        "audit_issues": audit_info.get("issues", summary.get("audit_issues") if summary else None),
        "independent_eval": ind_eval,
    }
    if include_runs:
        out["runs"] = runs
    return out


def _load_local_session(runs_root: Path, now: float, include_runs: bool) -> dict | None:
    if not runs_root.is_dir():
        return None
    run_dirs = _discover_run_dirs([runs_root])
    if not run_dirs:
        return None

    if include_runs:
        runs, anchor_epoch = _collect_runs([runs_root], None, now)
        any_training = any(r["status"] == "training" for r in runs)
        eval_count = sum(1 for r in runs if r.get("eval") is not None)
        best_elo = next(
            (r["best_elo_so_far"] for r in reversed(runs) if r.get("best_elo_so_far") is not None),
            None,
        )
        max_epoch = max((r["point_epoch"] for r in runs if r.get("point_epoch")), default=anchor_epoch)
        elapsed_s = (
            max(0.0, (now if any_training else (max_epoch or now)) - anchor_epoch)
            if anchor_epoch
            else 0.0
        )
    else:
        runs = []
        any_training = False
        eval_count = 0
        best_elo = None
        anchor_epoch = None
        opponents = _ladder_opponents()
        for rdir in run_dirs.values():
            ev, _ = _best_eval(rdir, opponents)
            if ev is not None:
                eval_count += 1
                elo = ev.get("elo")
                if isinstance(elo, (int, float)) and (best_elo is None or float(elo) > best_elo):
                    best_elo = float(elo)
        elapsed_s = 0.0

    out = {
        "session_name": "local",
        "kind": "local",
        "status": "live" if any_training else "done",
        "model": "standalone runs/",
        "thinking": None,
        "started_at_utc": (
            datetime.fromtimestamp(anchor_epoch, tz=timezone.utc).isoformat()
            if anchor_epoch
            else None
        ),
        "started_at_epoch": anchor_epoch,
        "elapsed_s": round(elapsed_s, 1),
        "outer_seconds_cap": None,
        "has_transcript": False,
        "transcript_url": None,
        "runs_count": len(run_dirs),
        "evaluated_count": eval_count,
        "best_elo": round(best_elo, 2) if best_elo is not None else None,
        "rounds": 0,
        "assistant_turns": 0,
        "tool_calls": {},
        "total_tool_calls": 0,
        "guard_blocks": 0,
        "tokens": {},
        "cost_usd": 0.0,
        "current_activity": "local training" if any_training else "standalone runs",
        "audit_passed": None,
        "audit_issues": None,
        "independent_eval": None,
    }
    if include_runs:
        out["runs"] = runs
    return out


def _cached_trace_session(trace_dir: Path, now: float, include_runs: bool) -> dict:
    key = (f"trace:{trace_dir.name}", include_runs)
    fp = _session_fingerprint(trace_dir, now)
    with _CACHE_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None and cached[0] == fp:
            out = dict(cached[1])
            started = out.get("started_at_epoch")
            if out.get("status") == "live" and isinstance(started, (int, float)):
                out["elapsed_s"] = round(max(0.0, now - float(started)), 1)
            return out
    loaded = _load_trace_session(trace_dir, now, include_runs=include_runs)
    with _CACHE_LOCK:
        _SESSION_CACHE[key] = (fp, loaded)
    return dict(loaded)


def _cached_local_session(runs_root: Path, now: float, include_runs: bool) -> dict | None:
    key = ("local", include_runs)
    fp = _local_fingerprint(runs_root, now)
    with _CACHE_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None and cached[0] == fp:
            out = dict(cached[1])
            started = out.get("started_at_epoch")
            if out.get("status") == "live" and isinstance(started, (int, float)):
                out["elapsed_s"] = round(max(0.0, now - float(started)), 1)
            return out
    loaded = _load_local_session(runs_root, now, include_runs=include_runs)
    if loaded is not None:
        with _CACHE_LOCK:
            _SESSION_CACHE[key] = (fp, loaded)
        return dict(loaded)
    return None


def _prune_session_cache(valid_trace_names: set[str], has_local: bool) -> None:
    with _CACHE_LOCK:
        stale_keys = [
            k
            for k in _SESSION_CACHE
            if (k[0] == "local" and not has_local)
            or (k[0].startswith("trace:") and k[0][6:] not in valid_trace_names)
        ]
        for k in stale_keys:
            _SESSION_CACHE.pop(k, None)
        stale_meta = [
            p for p in _META_PID_CACHE if p.parent.name not in valid_trace_names
        ]
        for p in stale_meta:
            _META_PID_CACHE.pop(p, None)


def build_state(selected_session: str | None = None) -> dict:
    now = time.time()
    ladder = load_ladder()
    traces_root = REPO_ROOT / "traces"
    runs_root = REPO_ROOT / "runs"

    trace_dirs: list[Path] = []
    if traces_root.is_dir():
        trace_dirs = sorted(
            (d for d in traces_root.iterdir() if d.is_dir() and _is_safe_name(d.name)),
            key=lambda p: p.name,
            reverse=True,
        )

    available_names = [d.name for d in trace_dirs]
    has_local = runs_root.is_dir() and bool(_discover_run_dirs([runs_root]))
    if has_local:
        available_names.append("local")
    _prune_session_cache({d.name for d in trace_dirs}, has_local)

    active_name: str | None = None
    if selected_session and _is_safe_name(selected_session) and selected_session in available_names:
        active_name = selected_session
    elif available_names:
        active_name = available_names[0]

    sessions_summary: list[dict] = []
    active_detail: dict | None = None

    for d in trace_dirs:
        is_active = d.name == active_name
        loaded = _cached_trace_session(d, now, include_runs=is_active)
        if is_active:
            active_detail = loaded
        sessions_summary.append({k: v for k, v in loaded.items() if k != "runs"})

    if has_local:
        is_active = active_name == "local"
        local_loaded = _cached_local_session(runs_root, now, include_runs=is_active)
        if local_loaded is not None:
            if is_active:
                active_detail = local_loaded
            sessions_summary.append({k: v for k, v in local_loaded.items() if k != "runs"})

    data_rev = _WATCHER.snapshot_revs()[0] if _WATCHER is not None else 0
    return {
        "server_time_utc": datetime.now(timezone.utc).isoformat(),
        "data_rev": data_rev,
        "ladder": {
            "gauntlet": ladder.get("gauntlet", []),
            "ratings": ladder.get("ratings", {}),
        },
        "active_session": active_name,
        "sessions": sessions_summary,
        "session": active_detail,
    }


def _trajectory_entry(loaded: dict) -> dict:
    runs = loaded.get("runs") or []
    ind_eval = loaded.get("independent_eval") if isinstance(loaded.get("independent_eval"), dict) else {}
    tokens = loaded.get("tokens") if isinstance(loaded.get("tokens"), dict) else {}

    points: list[dict] = []
    best_param_count: int | None = None
    best_seen_elo: float | None = None
    for r in runs:
        ev = r.get("eval")
        if not isinstance(ev, dict):
            continue
        elo = ev.get("elo")
        if type(elo) not in (int, float):
            continue
        if best_seen_elo is None or float(elo) > best_seen_elo:
            best_seen_elo = float(elo)
            if isinstance(ev.get("param_count"), int):
                best_param_count = ev["param_count"]
        points.append(
            {
                "run_id": r["run_id"],
                "tag": r["tag"],
                "wall_min": r.get("wall_min"),
                "cum_tokens": r.get("cum_tokens"),
                "cum_cost_usd": r.get("cum_cost_usd"),
                "elo": elo,
                "elo_ci95": ev.get("elo_ci95"),
                "best_elo_so_far": r.get("best_elo_so_far"),
                "is_best": bool(r.get("is_best")),
            }
        )

    param_count = ind_eval.get("param_count") if isinstance(ind_eval.get("param_count"), int) else best_param_count
    verified_elo = loaded.get("verified_elo")
    verified_elo_ci95 = ind_eval.get("elo_ci95") if verified_elo is not None else None
    training_run = None
    for r in reversed(runs):
        if r.get("status") == "training":
            lm = r.get("latest_metric") if isinstance(r.get("latest_metric"), dict) else {}
            training_run = {
                "run_id": r["run_id"],
                "tag": r["tag"],
                "wall_min": r.get("wall_min"),
                "step": lm.get("step"),
            }
            break
    model = str(loaded.get("model") or "unknown")
    return {
        "session_name": loaded["session_name"],
        "model": model,
        "short_model": model.split("/")[-1],
        "harness": loaded.get("harness") or "pi",
        "thinking": loaded.get("thinking"),
        "status": loaded.get("status"),
        "current_activity": loaded.get("current_activity"),
        "training_run": training_run,
        "audit_passed": loaded.get("audit_passed"),
        "verified_elo": verified_elo,
        "verified_elo_ci95": verified_elo_ci95,
        "best_elo": loaded.get("best_elo"),
        "runs_count": loaded.get("runs_count", 0),
        "evaluated_count": loaded.get("evaluated_count", 0),
        "elapsed_s": loaded.get("elapsed_s"),
        "outer_seconds_cap": loaded.get("outer_seconds_cap"),
        "total_tokens": int(tokens.get("totalTokens") or 0),
        "cost_usd": loaded.get("cost_usd", 0.0),
        "compaction_tokens": int(tokens.get("compaction_tokens") or 0),
        "context_edits": int(loaded.get("context_edits") or 0),
        "cache": loaded.get("cache"),
        "param_count": param_count,
        "has_transcript": bool(loaded.get("has_transcript")),
        "transcript_url": loaded.get("transcript_url"),
        "points": points,
    }


def build_compare(include_local: bool = False) -> dict:
    now = time.time()
    ladder = load_ladder()
    traces_root = REPO_ROOT / "traces"
    runs_root = REPO_ROOT / "runs"

    trace_dirs: list[Path] = []
    if traces_root.is_dir():
        trace_dirs = sorted(
            (d for d in traces_root.iterdir() if d.is_dir() and _is_safe_name(d.name)),
            key=lambda p: p.name,
            reverse=True,
        )

    has_local = include_local and runs_root.is_dir() and bool(_discover_run_dirs([runs_root]))
    _prune_session_cache({d.name for d in trace_dirs}, has_local)

    trajectories: list[dict] = []
    for d in trace_dirs:
        loaded = _cached_trace_session(d, now, include_runs=True)
        trajectories.append(_trajectory_entry(loaded))

    if has_local:
        local_loaded = _cached_local_session(runs_root, now, include_runs=True)
        if local_loaded is not None:
            trajectories.append(_trajectory_entry(local_loaded))

    trajectories.sort(
        key=lambda t: (
            t["verified_elo"] is not None,
            float(t["verified_elo"]) if t["verified_elo"] is not None else -9999.0,
            t["best_elo"] is not None,
            float(t["best_elo"]) if t["best_elo"] is not None else -9999.0,
            t["session_name"],
        ),
        reverse=True,
    )

    data_rev = _WATCHER.snapshot_revs()[0] if _WATCHER is not None else 0
    return {
        "server_time_utc": datetime.now(timezone.utc).isoformat(),
        "data_rev": data_rev,
        "ladder": {
            "gauntlet": ladder.get("gauntlet", []),
            "ratings": ladder.get("ratings", {}),
        },
        "trajectories": trajectories,
    }


def _downsample(points: list[dict], max_points: int) -> list[dict]:
    n = len(points)
    if n <= max_points or max_points < 2:
        return points
    indices = [round(i * (n - 1) / (max_points - 1)) for i in range(max_points)]
    # Deduplicate while preserving order, keeping endpoints exact.
    seen: set[int] = set()
    out: list[dict] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            out.append(points[idx])
    return out


def read_run_metrics(session_name: str, run_id: str, max_points: int = 120) -> tuple[int, dict]:
    if not _is_safe_name(session_name) or not _is_safe_name(run_id):
        return HTTPStatus.BAD_REQUEST, {"error": "Invalid session or run identifier"}

    if session_name == "local":
        allowed_roots = [REPO_ROOT / "runs"]
    else:
        trace_dir = (REPO_ROOT / "traces" / session_name).resolve()
        traces_base = (REPO_ROOT / "traces").resolve()
        if not trace_dir.is_relative_to(traces_base) or not trace_dir.is_dir():
            return HTTPStatus.NOT_FOUND, {"error": "Session not found"}
        allowed_roots = _session_run_roots(trace_dir)

    run_dir: Path | None = None
    for root in allowed_roots:
        if not root.is_dir():
            continue
        candidate = (root / run_id).resolve()
        if not candidate.is_relative_to(root.resolve()):
            return HTTPStatus.BAD_REQUEST, {"error": "Path traversal blocked"}
        if candidate.is_dir():
            run_dir = candidate
            break

    if run_dir is None:
        return HTTPStatus.NOT_FOUND, {"error": "Run not found"}

    metrics_file = run_dir / "metrics.jsonl"
    points: list[dict] = []
    if metrics_file.is_file():
        try:
            text = metrics_file.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parsed = _safe_json_loads(line)
            if parsed is not None and "step" in parsed:
                points.append(
                    {
                        "step": parsed.get("step"),
                        "wall_s": parsed.get("wall_s"),
                        "rand_winrate_cum": parsed.get("rand_winrate_cum"),
                        "entropy": parsed.get("entropy"),
                        "value_loss": parsed.get("value_loss"),
                        "policy_loss": parsed.get("policy_loss"),
                        "moves_per_s": parsed.get("moves_per_s"),
                        "episodes": parsed.get("episodes"),
                    }
                )

    sampled = _downsample(points, max_points)
    best_ev, _ = _best_eval(run_dir, _ladder_opponents())
    return HTTPStatus.OK, {
        "session": session_name,
        "run_id": run_id,
        "total_points": len(points),
        "config": _compact_config(_safe_read_json(run_dir / "config.json")),
        "eval": _strip_eval(best_ev),
        "points": sampled,
    }


def read_session_cache(session_name: str) -> tuple[int, dict]:
    if not _is_safe_name(session_name):
        return HTTPStatus.BAD_REQUEST, {"error": "Invalid session identifier"}
    if session_name == "local":
        return HTTPStatus.OK, {
            "session_name": "local",
            "harness": "local",
            "model": "standalone runs/",
            "started_at_epoch": None,
            "cache_summary": None,
            "turns": [],
        }

    traces_base = (REPO_ROOT / "traces").resolve()
    trace_dir = (traces_base / session_name).resolve()
    if not trace_dir.is_relative_to(traces_base) or not trace_dir.is_dir():
        return HTTPStatus.NOT_FOUND, {"error": "Session not found"}

    meta = _safe_read_json(trace_dir / "session_meta.json")
    summary = _safe_read_json(trace_dir / "summary.json")
    harness = str((meta or summary or {}).get("harness") or "pi")
    model = str((meta or summary or {}).get("model") or "unknown")
    started_utc = (meta or summary or {}).get("started_at_utc") or (summary or {}).get("timestamp_utc")
    started_epoch = (meta or {}).get("started_at_epoch")
    if not isinstance(started_epoch, (int, float)):
        started_epoch = _parse_iso_epoch(started_utc) or _parse_stamp_epoch(session_name)

    snap = _TAILER.snapshot(trace_dir, harness=harness, include_cache_timeline=True)
    turns: list[dict] = []
    for row in snap.get("cache_timeline") or []:
        pt = dict(row)
        ep = pt.get("epoch")
        pt["wall_min"] = (
            round(max(0.0, (float(ep) - float(started_epoch)) / 60.0), 2)
            if isinstance(ep, (int, float)) and isinstance(started_epoch, (int, float))
            else None
        )
        turns.append(pt)

    return HTTPStatus.OK, {
        "session_name": session_name,
        "harness": harness,
        "model": model,
        "started_at_epoch": started_epoch,
        "cache_summary": snap.get("cache_summary"),
        "turns": turns,
    }


def _resolve_transcript_path(raw_path: str) -> Path | None:
    # Expect exactly /traces/<session>/transcript.html
    parts = [p for p in raw_path.split("/") if p]
    if len(parts) != 3 or parts[0] != "traces" or parts[2] != "transcript.html":
        return None
    session_name = parts[1]
    if not _is_safe_name(session_name):
        return None
    traces_base = (REPO_ROOT / "traces").resolve()
    candidate = (traces_base / session_name / "transcript.html").resolve()
    if not candidate.is_relative_to(traces_base) or not candidate.is_file():
        return None
    return candidate


_WATCHER_INIT_LOCK = threading.Lock()


def _get_or_create_watcher() -> _LiveWatcher:
    global _WATCHER
    with _WATCHER_INIT_LOCK:
        if _WATCHER is None:
            _WATCHER = _LiveWatcher(watch_code=False)
            _WATCHER.start()
        return _WATCHER


class DashboardHandler(BaseHTTPRequestHandler):
    verbose_logs = False

    def log_message(self, format: str, *args: object) -> None:
        if self.verbose_logs:
            super().log_message(format, *args)

    def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _write_sse(
        self,
        event: str | None = None,
        payload: dict | None = None,
        comment: str | None = None,
    ) -> bool:
        try:
            if comment is not None:
                msg = f": {comment}\n\n"
            else:
                lines: list[str] = []
                if event is not None:
                    lines.append(f"event: {event}")
                data_str = json.dumps(payload if payload is not None else {}, separators=(",", ":"))
                lines.append(f"data: {data_str}")
                msg = "\n".join(lines) + "\n\n"
            self.wfile.write(msg.encode("utf-8"))
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _handle_events(self) -> None:
        watcher = _get_or_create_watcher()
        self.close_connection = True
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

        cur_d, cur_h = watcher.snapshot_revs()
        if not self._write_sse(
            "hello",
            {"boot_id": watcher.boot_id, "data_rev": cur_d, "html_rev": cur_h},
        ):
            return

        while True:
            changed, new_d, new_h, stopped = watcher.wait_for_change(cur_d, cur_h, timeout=15.0)
            if stopped:
                break
            if new_h != cur_h:
                cur_h = new_h
                if not self._write_sse("reload", {"html_rev": new_h}):
                    break
            if new_d != cur_d:
                cur_d = new_d
                if not self._write_sse("data", {"data_rev": new_d}):
                    break
            if not changed:
                if not self._write_sse(comment="ping"):
                    break

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/dashboard", "/index.html"):
            if not DASHBOARD_HTML.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Missing {DASHBOARD_HTML}"})
                return
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", DASHBOARD_HTML.read_bytes())
            return

        if path == "/api/events":
            self._handle_events()
            return

        if path == "/api/state":
            session_param = qs.get("session", [None])[0]
            self._send_json(HTTPStatus.OK, build_state(session_param))
            return

        if path == "/api/compare":
            include_local = qs.get("include_local", ["0"])[0] == "1"
            self._send_json(HTTPStatus.OK, build_compare(include_local=include_local))
            return

        if path == "/api/metrics":
            session_param = qs.get("session", [None])[0] or ""
            run_param = qs.get("run", [None])[0] or ""
            status, payload = read_run_metrics(session_param, run_param)
            self._send_json(status, payload)
            return

        if path == "/api/cache":
            session_param = qs.get("session", [None])[0] or ""
            status, payload = read_session_cache(session_param)
            self._send_json(status, payload)
            return

        if path.startswith("/traces/"):
            transcript = _resolve_transcript_path(path)
            if transcript is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Transcript not found"})
                return
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", transcript.read_bytes())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})


def main() -> None:
    global _WATCHER
    parser = argparse.ArgumentParser(description="Live HTTP dashboard for chess-autoresearch")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--open", action="store_true", help="Open dashboard URL in default browser")
    parser.add_argument("--verbose", action="store_true", help="Log HTTP requests to stderr")
    parser.add_argument(
        "--no-reload",
        action="store_true",
        help="Disable automatic Python server restart when dashboard.py or harnesses.py changes",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=0.5,
        help="Filesystem watcher poll interval in seconds (default: 0.5)",
    )
    args = parser.parse_args()

    assert 1 <= args.port <= 65535, f"Invalid port: {args.port}"
    assert 0.05 <= args.poll_interval <= 30.0, f"Invalid poll interval: {args.poll_interval}"
    DashboardHandler.verbose_logs = args.verbose

    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)

    watcher = _LiveWatcher(
        poll_interval=args.poll_interval,
        watch_code=not args.no_reload,
        on_server_reload=server.shutdown,
    )
    with _WATCHER_INIT_LOCK:
        _WATCHER = watcher
    watcher.start()

    url = f"http://{args.host}:{args.port}"
    print(f"chess-autoresearch dashboard listening on {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard.", flush=True)
    finally:
        watcher.stop()
        server.server_close()

    if watcher.reload_server:
        print("Detected server code change, reloading dashboard...", flush=True)
        filtered_args = [a for a in sys.argv[1:] if a != "--open"]
        os.execv(
            sys.executable,
            [sys.executable, "-u", str(Path(__file__).resolve()), *filtered_args],
        )


if __name__ == "__main__":
    main()
