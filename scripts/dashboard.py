"""Lightweight live HTTP dashboard for chess-autoresearch runs and Pi sessions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse
import webbrowser

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.elo import load_ladder  # noqa: E402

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


def _format_tool_activity(tool_name: str, args: object) -> str:
    if not isinstance(args, dict):
        return tool_name
    if tool_name == "bash":
        cmd = str(args.get("command") or "").strip().splitlines()[0] if args.get("command") else ""
        return f"bash: {cmd[:80]}" if cmd else "bash"
    if tool_name in ("edit", "write", "read"):
        path = str(args.get("path") or args.get("file_path") or "").strip()
        return f"{tool_name}: {path[-60:]}" if path else tool_name
    return tool_name


class _EventTailer:
    """Incremental thread-safe tailer for Pi JSONL event logs per trace directory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, dict] = {}

    def _new_state(self) -> dict:
        return {
            "offsets": {},  # file_path_str -> byte offset
            "rounds": set(),
            "assistant_turns": 0,
            "tool_calls": {},
            "guard_blocks": 0,
            "usage": {
                "input": 0,
                "output": 0,
                "cacheRead": 0,
                "cacheWrite": 0,
                "reasoning": 0,
                "totalTokens": 0,
                "cost_total": 0.0,
            },
            "current_activity": None,
            "last_event_epoch": None,
        }

    def _ingest_event(self, state: dict, ev: dict, mtime: float) -> None:
        state["last_event_epoch"] = max(state["last_event_epoch"] or 0.0, mtime)
        etype = ev.get("type")
        if etype == "message_end":
            msg = ev.get("message") or {}
            if msg.get("role") == "assistant":
                state["assistant_turns"] += 1
                for part in msg.get("content") or []:
                    if isinstance(part, dict) and part.get("type") == "toolCall":
                        name = str(part.get("name") or "unknown")
                        state["tool_calls"][name] = state["tool_calls"].get(name, 0) + 1
                usage = msg.get("usage") or {}
                for k in ("input", "output", "cacheRead", "cacheWrite", "reasoning", "totalTokens"):
                    state["usage"][k] += int(usage.get(k) or 0)
                cost = usage.get("cost") or {}
                state["usage"]["cost_total"] = round(
                    state["usage"]["cost_total"] + float(cost.get("total") or 0.0), 6
                )
        elif etype == "tool_execution_start":
            tool_name = str(ev.get("toolName") or "tool")
            state["current_activity"] = _format_tool_activity(tool_name, ev.get("args"))
        elif etype == "tool_execution_end":
            if ev.get("isError"):
                res = ev.get("result") or {}
                txt = " ".join(
                    str(p.get("text") or "")
                    for p in (res.get("content") or [])
                    if isinstance(p, dict)
                )
                if "Autoresearch guard:" in txt:
                    state["guard_blocks"] += 1
            state["current_activity"] = "thinking"
        elif etype == "agent_end":
            state["current_activity"] = "idle"

    def snapshot(self, trace_dir: Path) -> dict:
        key = str(trace_dir)
        event_files = sorted((trace_dir / "raw").glob("pi_events_round_*.jsonl"))
        if not event_files:
            event_files = sorted(trace_dir.glob("pi_events_round_*.jsonl"))
        with self._lock:
            state = self._sessions.get(key)
            if state is None:
                state = self._new_state()
                self._sessions[key] = state

            # Detect any reset/truncation first.
            reset_needed = False
            for ef in event_files:
                try:
                    size = ef.stat().st_size
                except OSError:
                    continue
                prev = state["offsets"].get(str(ef), 0)
                if size < prev:
                    reset_needed = True
                    break
            if reset_needed:
                state = self._new_state()
                self._sessions[key] = state

            for ef in event_files:
                state["rounds"].add(ef.name)
                ef_key = str(ef)
                offset = state["offsets"].get(ef_key, 0)
                try:
                    st = ef.stat()
                    if st.st_size <= offset:
                        continue
                    with ef.open("rb") as fh:
                        fh.seek(offset)
                        chunk = fh.read()
                except OSError:
                    continue
                nl_idx = chunk.rfind(b"\n")
                if nl_idx == -1:
                    continue
                complete = chunk[: nl_idx + 1]
                state["offsets"][ef_key] = offset + len(complete)
                for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    ev = _safe_json_loads(line)
                    if ev is not None:
                        self._ingest_event(state, ev, st.st_mtime)

            return {
                "rounds": len(state["rounds"]),
                "assistant_turns": state["assistant_turns"],
                "tool_calls": dict(state["tool_calls"]),
                "total_tool_calls": sum(state["tool_calls"].values()),
                "guard_blocks": state["guard_blocks"],
                "usage": dict(state["usage"]),
                "current_activity": state["current_activity"],
                "last_event_epoch": state["last_event_epoch"],
            }


_TAILER = _EventTailer()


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
    """Return map run_id -> Path across roots, preferring directories with eval.json or newer mtime."""
    chosen: dict[str, Path] = {}
    for root in run_roots:
        if not root.is_dir():
            continue
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir() or not _is_safe_name(entry.name):
                continue
            prev = chosen.get(entry.name)
            if prev is None:
                chosen[entry.name] = entry
                continue
            prev_eval = (prev / "eval.json").is_file()
            cur_eval = (entry / "eval.json").is_file()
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
) -> tuple[list[dict], float | None]:
    run_dirs = _discover_run_dirs(run_roots)
    if not run_dirs:
        return [], started_epoch

    raw_items: list[dict] = []
    earliest_epoch: float | None = None

    for run_id, rdir in run_dirs.items():
        cfg = _compact_config(_safe_read_json(rdir / "config.json"))
        ev_raw = _safe_read_json(rdir / "eval.json")
        ev = _strip_eval(ev_raw)
        latest_metric, metrics_mtime = _read_latest_metric(rdir / "metrics.jsonl")

        try:
            dir_stat = rdir.stat()
            dir_epoch = getattr(dir_stat, "st_birthtime", None) or dir_stat.st_mtime
        except OSError:
            dir_epoch = now

        eval_epoch: float | None = None
        if ev is not None:
            eval_epoch = _parse_iso_epoch(ev.get("timestamp_utc"))
            if eval_epoch is None:
                try:
                    eval_epoch = (rdir / "eval.json").stat().st_mtime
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
        if anchor_epoch is not None and pe is not None:
            item["wall_min"] = round(max(0.0, (pe - anchor_epoch) / 60.0), 3)
            item["train_start_min"] = round(
                max(0.0, (item["train_start_epoch"] - anchor_epoch) / 60.0), 3
            )
        else:
            item["wall_min"] = 0.0
            item["train_start_min"] = 0.0

    raw_items.sort(key=lambda r: (r["wall_min"], r["run_id"]))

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

    pi_live = _TAILER.snapshot(trace_dir)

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
        run_roots = [trace_dir / "worktree" / "runs", trace_dir / "runs", trace_dir / "raw" / "runs"]
        runs, anchor_epoch = _collect_runs(run_roots, started_epoch, now)
        if started_epoch is None and anchor_epoch is not None:
            started_epoch = anchor_epoch
    else:
        # Lightweight summary scan when listing non-active sessions for dropdown.
        run_dirs = _discover_run_dirs([trace_dir / "worktree" / "runs", trace_dir / "runs", trace_dir / "raw" / "runs"])
        eval_count = 0
        best_elo: float | None = None
        for rdir in run_dirs.values():
            ev = _safe_read_json(rdir / "eval.json")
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

    # Prefer summary.json totals once finalized, otherwise live Pi event tail.
    pi_stats = summary.get("pi_stats") if summary is not None else None
    if summary is not None and isinstance(pi_stats, dict):
        usage = pi_stats.get("usage") or {}
        rounds = pi_stats.get("rounds", pi_live["rounds"])
        assistant_turns = pi_stats.get("assistant_turns", pi_live["assistant_turns"])
        tool_calls = pi_stats.get("tool_calls", pi_live["tool_calls"])
        total_tool_calls = sum(tool_calls.values()) if isinstance(tool_calls, dict) else pi_live["total_tool_calls"]
        guard_blocks = pi_stats.get("guard_blocks", pi_live["guard_blocks"])
        cost_total = float(usage.get("cost_total") or 0.0)
        activity = str(summary.get("stop_reason") or "completed")
    elif summary is not None and isinstance(summary.get("tokens"), dict):
        usage = summary["tokens"]
        rounds = summary.get("rounds", pi_live["rounds"])
        assistant_turns = summary.get("assistant_turns", pi_live["assistant_turns"])
        tool_calls = summary.get("tool_calls", pi_live["tool_calls"])
        total_tool_calls = sum(tool_calls.values()) if isinstance(tool_calls, dict) else pi_live["total_tool_calls"]
        guard_blocks = summary.get("guard_blocks", pi_live["guard_blocks"])
        cost_total = float(summary.get("cost_usd") or usage.get("cost_total") or 0.0)
        activity = str(summary.get("stop_reason") or "completed")
    else:
        usage = pi_live["usage"]
        rounds = pi_live["rounds"]
        assistant_turns = pi_live["assistant_turns"]
        tool_calls = pi_live["tool_calls"]
        total_tool_calls = pi_live["total_tool_calls"]
        guard_blocks = pi_live["guard_blocks"]
        cost_total = float(usage.get("cost_total") or 0.0)
        activity = pi_live["current_activity"] or ("waiting" if status == "live" else "stopped")

    audit_info = summary.get("audit") if summary and isinstance(summary.get("audit"), dict) else {}

    out = {
        "session_name": name,
        "kind": "trace",
        "status": status,
        "model": model or "unknown",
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
        "rounds": rounds,
        "assistant_turns": assistant_turns,
        "tool_calls": tool_calls,
        "total_tool_calls": total_tool_calls,
        "guard_blocks": guard_blocks,
        "tokens": usage,
        "cost_usd": round(cost_total, 4),
        "current_activity": activity,
        "audit_passed": audit_info.get("passed", summary.get("audit_passed") if summary else None),
        "audit_issues": audit_info.get("issues", summary.get("audit_issues") if summary else None),
        "independent_eval": summary.get("independent_eval") if summary else None,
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
        for rdir in run_dirs.values():
            ev = _safe_read_json(rdir / "eval.json")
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

    active_name: str | None = None
    if selected_session and _is_safe_name(selected_session) and selected_session in available_names:
        active_name = selected_session
    elif available_names:
        active_name = available_names[0]

    sessions_summary: list[dict] = []
    active_detail: dict | None = None

    for d in trace_dirs:
        is_active = d.name == active_name
        loaded = _load_trace_session(d, now, include_runs=is_active)
        if is_active:
            active_detail = loaded
        sessions_summary.append({k: v for k, v in loaded.items() if k != "runs"})

    if has_local:
        is_active = active_name == "local"
        local_loaded = _load_local_session(runs_root, now, include_runs=is_active)
        if local_loaded is not None:
            if is_active:
                active_detail = local_loaded
            sessions_summary.append({k: v for k, v in local_loaded.items() if k != "runs"})

    return {
        "server_time_utc": datetime.now(timezone.utc).isoformat(),
        "ladder": {
            "gauntlet": ladder.get("gauntlet", []),
            "ratings": ladder.get("ratings", {}),
        },
        "active_session": active_name,
        "sessions": sessions_summary,
        "session": active_detail,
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
        allowed_roots = [trace_dir / "worktree" / "runs", trace_dir / "runs", trace_dir / "raw" / "runs"]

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
    return HTTPStatus.OK, {
        "session": session_name,
        "run_id": run_id,
        "total_points": len(points),
        "config": _compact_config(_safe_read_json(run_dir / "config.json")),
        "eval": _strip_eval(_safe_read_json(run_dir / "eval.json")),
        "points": sampled,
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

        if path == "/api/state":
            session_param = qs.get("session", [None])[0]
            self._send_json(HTTPStatus.OK, build_state(session_param))
            return

        if path == "/api/metrics":
            session_param = qs.get("session", [None])[0] or ""
            run_param = qs.get("run", [None])[0] or ""
            status, payload = read_run_metrics(session_param, run_param)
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
    parser = argparse.ArgumentParser(description="Live HTTP dashboard for chess-autoresearch")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--open", action="store_true", help="Open dashboard URL in default browser")
    parser.add_argument("--verbose", action="store_true", help="Log HTTP requests to stderr")
    args = parser.parse_args()

    assert 1 <= args.port <= 65535, f"Invalid port: {args.port}"
    DashboardHandler.verbose_logs = args.verbose

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"chess-autoresearch dashboard listening on {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
