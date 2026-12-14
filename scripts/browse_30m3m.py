#!/usr/bin/env python3
"""Local post-hoc transcript, artifact, run, and diff browser for the 51 primary 30/3 runs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
TRACES_ROOT = REPO_ROOT / "traces"
HTML_PATH = REPO_ROOT / "web" / "browse_30m3m.html"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from harnesses import _error_text, _parse_epoch, find_event_files, parse_harness_events

PRIMARY_MANIFESTS: tuple[tuple[str, str, str], ...] = (
    ("gpt6", "r1", "sweep_20261209_232218_730765_modal_30m3m_k5_r1.json"),
    ("gpt6", "r2", "sweep_20261210_002632_366163_modal_30m3m_k5_r2.json"),
    ("gpt6", "r12", "sweep_20261212_135908_541824_modal_30m3m_astra63_k2.json"),
    ("gpt6", "r3", "sweep_20261213_025045_222562_modal_30m3m_astra63_r3.json"),
    ("gem4", "r12", "sweep_20261210_134042_776903_modal_30m3m_gemini_k2.json"),
    ("gem4", "r2", "sweep_20261210_143314_778737_modal_30m3m_gemini_k2_agy_r2_redo.json"),
    ("deepseek", "r12", "sweep_20261214_182555_888465_modal_30m3m_deepseek_v41_flash_1214_k2.json"),
)

OMITTED_SESSIONS: frozenset[str] = frozenset(
    {
        "20261210_141133_20261210_134042_776903_11_agy_gemini-4-neon-high",
        "20261210_141133_20261210_134042_776903_12_agy_gemini-4-carbon-high",
    }
)

IGNORED_RUN_DIRS: frozenset[str] = frozenset({"_remote_logs", "_scratch"})
MAX_FILE_BYTES = 512 * 1024
BLOCKED_EXTENSIONS: frozenset[str] = frozenset({".safetensors", ".bundle", ".pt", ".pth", ".bin", ".png", ".jpg"})


def _short_model(raw: str) -> str:
    name = raw.split("/")[-1]
    if name.endswith("-high"):
        name = name[:-5]
    return name


def _safe_read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None


def _parse_stamp_epoch(name: str) -> float | None:
    m = re.match(r"^(\d{8})_(\d{6})", name or "")
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _parse_iso_epoch(val: Any) -> float | None:
    if not isinstance(val, str) or not val.strip():
        return None
    try:
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _clip(text: Any, limit: int = 200000) -> str:
    if text is None:
        return ""
    s = str(text)
    if len(s) <= limit:
        return s
    return s[: limit // 2] + f"\n\n... [clipped {len(s) - limit:,} chars] ...\n\n" + s[-limit // 2 :]


def _flatten_content_blocks(blocks: Any) -> tuple[str, str, list[dict[str, Any]]]:
    """Return (text, thinking, tool_calls) from structured content lists."""
    if isinstance(blocks, str):
        return blocks, "", []
    if not isinstance(blocks, list):
        return "", "", []
    texts: list[str] = []
    thinks: list[str] = []
    calls: list[dict[str, Any]] = []
    for b in blocks:
        if isinstance(b, str):
            texts.append(b)
            continue
        if not isinstance(b, dict):
            continue
        bt = b.get("type")
        if bt in ("text", "input_text", "output_text"):
            if b.get("text"):
                texts.append(str(b["text"]))
        elif bt in ("thinking", "reasoning"):
            t = b.get("thinking") or b.get("text") or b.get("summary")
            if isinstance(t, list):
                t = "\n".join(str(x) for x in t)
            if t:
                thinks.append(str(t))
        elif bt in ("toolCall", "tool_use"):
            calls.append(
                {
                    "id": b.get("id") or b.get("toolCallId") or "",
                    "name": b.get("name") or "tool",
                    "args": b.get("arguments") if "arguments" in b else b.get("input"),
                }
            )
    return "\n".join(texts).strip(), "\n".join(thinks).strip(), calls


def _format_args(args: Any) -> str:
    if args is None or args == "":
        return ""
    if isinstance(args, dict):
        if isinstance(args.get("command"), str) and set(args.keys()) <= {"command", "timeout", "timeoutS"}:
            return args["command"]
        if isinstance(args.get("CommandLine"), str) and len(args) <= 5:
            return args["CommandLine"]
        return json.dumps(args, indent=2, ensure_ascii=False)
    return str(args)


def _format_usage(u: Any) -> dict[str, Any] | None:
    if not isinstance(u, dict) or not u:
        return None
    inp = int(u.get("input", 0) or 0)
    out = int(u.get("output", 0) or 0)
    cread = int(u.get("cacheRead", 0) or 0)
    cwrite = int(u.get("cacheWrite", 0) or 0)
    tot = int(u.get("totalTokens", inp + out + cread + cwrite) or 0)
    cost = u.get("cost")
    cost_tot = float(cost.get("total", 0.0) or 0.0) if isinstance(cost, dict) else float(u.get("cost_total", 0.0) or 0.0)
    return {
        "input": inp,
        "output": out,
        "cacheRead": cread,
        "cacheWrite": cwrite,
        "totalTokens": tot,
        "cost": round(cost_tot, 6),
    }


def _parse_freehand_transcript(td: Path) -> list[dict[str, Any]]:
    journals = sorted((td / "pi_sessions").rglob("journal.jsonl")) if (td / "pi_sessions").is_dir() else []
    events: list[dict[str, Any]] = []
    if journals:
        tool_by_id: dict[str, dict[str, Any]] = {}
        pending_calls: dict[str, dict[str, Any]] = {}
        for jpath in journals:
            for line in jpath.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                etype = ev.get("type")
                ts = ev.get("ts")
                if etype == "user":
                    text, _, _ = _flatten_content_blocks(ev.get("content"))
                    events.append(
                        {
                            "kind": "user",
                            "role": "user",
                            "round": 1,
                            "ts": ts,
                            "title": "Prompt",
                            "text": _clip(text),
                        }
                    )
                elif etype == "assistant":
                    text, thinking, calls = _flatten_content_blocks(ev.get("content"))
                    usage = _format_usage(ev.get("usage"))
                    if text or thinking or not calls:
                        events.append(
                            {
                                "kind": "assistant",
                                "role": "assistant",
                                "round": 1,
                                "ts": ts,
                                "title": f"Assistant ({ev.get('stopReason') or 'turn'})",
                                "text": _clip(text),
                                "thinking": _clip(thinking),
                                "duration_ms": ev.get("durationMs"),
                                "usage": usage,
                            }
                        )
                    for c in calls:
                        cid = c["id"]
                        rec = {
                            "kind": "tool",
                            "role": "tool",
                            "round": 1,
                            "ts": ts,
                            "tool_name": c["name"],
                            "title": c["name"],
                            "tool_input": _clip(_format_args(c["args"])),
                            "tool_output": "",
                            "is_error": False,
                            "duration_ms": None,
                            "usage": usage if not (text or thinking) else None,
                        }
                        events.append(rec)
                        if cid:
                            pending_calls[cid] = rec
                            tool_by_id[cid] = rec
                elif etype == "tool_result":
                    cid = ev.get("toolCallId") or ""
                    out_text, _, _ = _flatten_content_blocks(ev.get("content"))
                    rec = pending_calls.pop(cid, None) or tool_by_id.get(cid)
                    if rec is not None:
                        rec["tool_output"] = _clip(out_text)
                        rec["is_error"] = bool(ev.get("isError"))
                        rec["duration_ms"] = ev.get("durationMs")
                    else:
                        events.append(
                            {
                                "kind": "tool",
                                "role": "tool",
                                "round": 1,
                                "ts": ts,
                                "tool_name": ev.get("toolName") or "tool",
                                "title": ev.get("toolName") or "tool",
                                "tool_input": "",
                                "tool_output": _clip(out_text),
                                "is_error": bool(ev.get("isError")),
                                "duration_ms": ev.get("durationMs"),
                            }
                        )
        if events:
            return _index_events(events)

    # Fallback to raw events_round_*.jsonl
    for r_idx, epath in enumerate(find_event_files(td), start=1):
        pending_tool: dict[str, dict[str, Any]] = {}
        for line in epath.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            etype = ev.get("type")
            if etype == "tool_start":
                cid = ev.get("callId") or ""
                rec = {
                    "kind": "tool",
                    "role": "tool",
                    "round": r_idx,
                    "ts": ev.get("ts"),
                    "tool_name": ev.get("name") or "bash",
                    "title": ev.get("name") or "bash",
                    "tool_input": _clip(ev.get("command") or ""),
                    "tool_output": "",
                    "is_error": False,
                    "duration_ms": None,
                }
                events.append(rec)
                if cid:
                    pending_tool[cid] = rec
            elif etype == "tool_end":
                cid = ev.get("callId") or ""
                rec = pending_tool.pop(cid, None)
                if rec is not None:
                    rec["tool_output"] = _clip(ev.get("output") or "")
                    rec["exit_code"] = ev.get("exitCode")
                    rec["is_error"] = ev.get("exitCode") not in (None, 0)
                    rec["duration_ms"] = ev.get("durationMs")
            elif etype == "result":
                events.append(
                    {
                        "kind": "result",
                        "role": "system",
                        "round": r_idx,
                        "ts": ev.get("ts"),
                        "title": f"Result ({ev.get('status') or 'done'})",
                        "text": _clip(ev.get("reply") or ""),
                    }
                )
    return _index_events(events)


def _parse_pi_transcript(td: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for r_idx, epath in enumerate(find_event_files(td), start=1):
        tool_calls: dict[str, dict[str, Any]] = {}
        with epath.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"message_update"' in line or '"tool_execution_update"' in line:
                    continue
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                etype = ev.get("type")
                if etype == "tool_execution_start":
                    cid = ev.get("toolCallId") or ""
                    rec = tool_calls.get(cid)
                    if rec is not None and not rec.get("tool_input"):
                        rec["tool_input"] = _clip(_format_args(ev.get("args")))
                elif etype == "message_end":
                    msg = ev.get("message")
                    if not isinstance(msg, dict):
                        continue
                    role = msg.get("role")
                    ts = msg.get("timestamp")
                    if role == "user":
                        text, _, _ = _flatten_content_blocks(msg.get("content"))
                        events.append(
                            {
                                "kind": "user",
                                "role": "user",
                                "round": r_idx,
                                "ts": ts,
                                "title": "Prompt",
                                "text": _clip(text),
                            }
                        )
                    elif role == "assistant":
                        text, thinking, calls = _flatten_content_blocks(msg.get("content"))
                        usage = _format_usage(msg.get("usage"))
                        if text or thinking or not calls:
                            events.append(
                                {
                                    "kind": "assistant",
                                    "role": "assistant",
                                    "round": r_idx,
                                    "ts": ts,
                                    "title": f"Assistant ({msg.get('stopReason') or 'turn'})",
                                    "text": _clip(text),
                                    "thinking": _clip(thinking),
                                    "duration_ms": msg.get("durationMs"),
                                    "usage": usage,
                                }
                            )
                        for c in calls:
                            cid = c["id"]
                            rec = {
                                "kind": "tool",
                                "role": "tool",
                                "round": r_idx,
                                "ts": ts,
                                "tool_name": c["name"],
                                "title": c["name"],
                                "tool_input": _clip(_format_args(c["args"])),
                                "tool_output": "",
                                "is_error": False,
                                "duration_ms": None,
                                "usage": usage if not (text or thinking) else None,
                            }
                            events.append(rec)
                            if cid:
                                tool_calls[cid] = rec
                    elif role == "toolResult":
                        cid = msg.get("toolCallId") or ""
                        out_text, _, _ = _flatten_content_blocks(msg.get("content"))
                        rec = tool_calls.pop(cid, None)
                        if rec is not None:
                            rec["tool_output"] = _clip(out_text)
                            rec["is_error"] = bool(msg.get("isError"))
                            rec["duration_ms"] = msg.get("durationMs")
                        else:
                            events.append(
                                {
                                    "kind": "tool",
                                    "role": "tool",
                                    "round": r_idx,
                                    "ts": ts,
                                    "tool_name": msg.get("toolName") or "tool",
                                    "title": msg.get("toolName") or "tool",
                                    "tool_input": "",
                                    "tool_output": _clip(out_text),
                                    "is_error": bool(msg.get("isError")),
                                    "duration_ms": msg.get("durationMs"),
                                }
                            )
    return _index_events(events)


def _parse_codex_transcript(td: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for r_idx, epath in enumerate(find_event_files(td), start=1):
        with epath.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                etype = ev.get("type")
                if etype == "item.completed":
                    it = ev.get("item")
                    if not isinstance(it, dict):
                        continue
                    itype = it.get("type")
                    if itype == "agent_message":
                        events.append(
                            {
                                "kind": "assistant",
                                "role": "assistant",
                                "round": r_idx,
                                "ts": None,
                                "title": "Assistant",
                                "text": _clip(it.get("text") or ""),
                                "thinking": "",
                            }
                        )
                    elif itype == "reasoning":
                        events.append(
                            {
                                "kind": "assistant",
                                "role": "assistant",
                                "round": r_idx,
                                "ts": None,
                                "title": "Reasoning",
                                "text": "",
                                "thinking": _clip(it.get("text") or ""),
                            }
                        )
                    elif itype == "command_execution":
                        ec = it.get("exit_code")
                        events.append(
                            {
                                "kind": "tool",
                                "role": "tool",
                                "round": r_idx,
                                "ts": None,
                                "tool_name": "command_execution",
                                "title": "command_execution",
                                "tool_input": _clip(it.get("command") or ""),
                                "tool_output": _clip(it.get("aggregated_output") or ""),
                                "exit_code": ec,
                                "is_error": ec not in (None, 0) or it.get("status") == "failed",
                            }
                        )
                    elif itype == "error":
                        events.append(
                            {
                                "kind": "result",
                                "role": "system",
                                "round": r_idx,
                                "ts": None,
                                "title": "Error",
                                "text": _clip(it.get("message") or str(it)),
                                "is_error": True,
                            }
                        )
                elif etype == "turn.completed":
                    events.append(
                        {
                            "kind": "result",
                            "role": "system",
                            "round": r_idx,
                            "ts": None,
                            "title": "Round complete",
                            "text": "",
                            "usage": _format_usage(ev.get("usage")),
                        }
                    )
    return _index_events(events)


def _parse_agy_transcript(td: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for r_idx, epath in enumerate(find_event_files(td), start=1):
        response_chunks: dict[int, list[str]] = {}
        response_done: dict[int, dict[str, Any]] = {}
        tool_done: set[int] = set()
        tool_last: dict[int, dict[str, Any]] = {}
        raw_events: list[dict[str, Any]] = []
        with epath.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(ev, dict):
                    continue
                raw_events.append(ev)
                if ev.get("event") == "step_update":
                    su = ev.get("step_update")
                    if not isinstance(su, dict):
                        continue
                    idx = su.get("step_index")
                    stype = su.get("step_type")
                    if isinstance(idx, int) and stype == "agent_response":
                        if su.get("text_delta"):
                            response_chunks.setdefault(idx, []).append(str(su["text_delta"]))
                        if su.get("state") == "DONE":
                            response_done[idx] = su
                    elif isinstance(idx, int) and stype == "tool":
                        tool_last[idx] = su
                        if su.get("state") == "DONE":
                            tool_done.add(idx)

        emitted_resp: set[int] = set()
        emitted_tool: set[int] = set()
        for ev in raw_events:
            kind = ev.get("event") or ev.get("type") or "event"
            if kind == "step_update":
                su = ev.get("step_update")
                if not isinstance(su, dict):
                    continue
                idx = su.get("step_index")
                stype = su.get("step_type")
                state = su.get("state")
                if stype == "system_message":
                    continue
                if stype == "user_input":
                    if su.get("text_delta"):
                        events.append(
                            {
                                "kind": "user",
                                "role": "user",
                                "round": r_idx,
                                "ts": None,
                                "title": f"Prompt (round {r_idx})",
                                "text": _clip(str(su["text_delta"])),
                            }
                        )
                    continue
                if stype == "agent_response":
                    if state != "DONE" and idx in response_done:
                        continue
                    if isinstance(idx, int):
                        if idx in emitted_resp:
                            continue
                        emitted_resp.add(idx)
                        content = "".join(response_chunks.get(idx, [])) or str(su.get("text_delta") or "")
                        done_su = response_done.get(idx, su)
                    else:
                        content = str(su.get("text_delta") or "")
                        done_su = su
                    dur_s = done_su.get("duration_seconds")
                    events.append(
                        {
                            "kind": "assistant",
                            "role": "assistant",
                            "round": r_idx,
                            "ts": None,
                            "title": f"Assistant (step {idx})",
                            "text": _clip(content),
                            "thinking": "",
                            "duration_ms": int(float(dur_s) * 1000) if isinstance(dur_s, (int, float)) else None,
                            "usage": _format_usage(done_su.get("usage")),
                        }
                    )
                elif stype == "tool":
                    if state != "DONE" and isinstance(idx, int) and idx in tool_done:
                        continue
                    if isinstance(idx, int):
                        if idx in emitted_tool:
                            continue
                        emitted_tool.add(idx)
                        su = tool_last.get(idx, su)
                    ti = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                    tname = su.get("tool_name") or ti.get("name") or "tool"
                    params = ti.get("parameters") if isinstance(ti.get("parameters"), dict) else {}
                    err_txt = _error_text(ti.get("error")) if ti.get("error") else ""
                    out_txt = str(ti.get("output") or "")
                    if err_txt:
                        out_txt = (out_txt + "\nERROR: " + err_txt).strip()
                    dur_s = su.get("duration_seconds")
                    events.append(
                        {
                            "kind": "tool",
                            "role": "tool",
                            "round": r_idx,
                            "ts": None,
                            "tool_name": tname,
                            "title": f"{tname} (step {idx})",
                            "tool_input": _clip(_format_args(params)),
                            "tool_output": _clip(out_txt),
                            "is_error": bool(err_txt),
                            "duration_ms": int(float(dur_s) * 1000) if isinstance(dur_s, (int, float)) else None,
                        }
                    )
            elif kind == "result":
                res = ev.get("result") if isinstance(ev.get("result"), dict) else ev
                events.append(
                    {
                        "kind": "result",
                        "role": "system",
                        "round": r_idx,
                        "ts": None,
                        "title": f"Result ({res.get('status') or 'done'}, round {r_idx})",
                        "text": _clip(res.get("error") or res.get("response") or ""),
                        "is_error": bool(res.get("error")),
                    }
                )
    return _index_events(events)


def _index_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for idx, ev in enumerate(events):
        ev["idx"] = idx
    return events


def parse_normalized_transcript(td: Path, harness: str) -> list[dict[str, Any]]:
    if harness == "freehand":
        return _parse_freehand_transcript(td)
    if harness == "pi":
        return _parse_pi_transcript(td)
    if harness == "codex":
        return _parse_codex_transcript(td)
    if harness == "agy":
        return _parse_agy_transcript(td)
    return []


def _load_session_runs(td: Path, sm: dict[str, Any], best_run_id: str | None, started_epoch: float | None) -> list[dict[str, Any]]:
    sm_by_id = {str(r.get("run_id")): r for r in sm.get("runs", []) if r.get("run_id")}
    runs_dir = td / "runs"
    run_ids: list[str] = []
    seen: set[str] = set()
    if runs_dir.is_dir():
        for d in sorted(runs_dir.iterdir()):
            if d.is_dir() and d.name not in IGNORED_RUN_DIRS and not d.name.startswith("."):
                run_ids.append(d.name)
                seen.add(d.name)
    for rid in sm_by_id:
        if rid not in seen:
            run_ids.append(rid)
            seen.add(rid)

    out: list[dict[str, Any]] = []
    for rid in run_ids:
        rdir = runs_dir / rid
        meta = sm_by_id.get(rid, {})
        ev_json = _safe_read_json(rdir / "eval.json") if (rdir / "eval.json").is_file() else None
        cfg_json = _safe_read_json(rdir / "config.json") if (rdir / "config.json").is_file() else None
        elo = meta.get("elo")
        ci95 = meta.get("elo_ci95")
        param_count = ev_json.get("param_count") if isinstance(ev_json, dict) else None
        gauntlet = {}
        ms_vals = []
        ts_epoch = None
        if isinstance(ev_json, dict):
            if elo is None:
                elo = ev_json.get("elo")
            if ci95 is None:
                ci95 = ev_json.get("elo_ci95")
            ts_epoch = _parse_iso_epoch(ev_json.get("timestamp_utc"))
            res = ev_json.get("results") or {}
            if isinstance(res, dict):
                for opp in ev_json.get("opponents") or list(res.keys()):
                    ov = res.get(opp)
                    if isinstance(ov, dict) and ov.get("score") is not None:
                        gauntlet[opp] = round(float(ov["score"]), 1)
                    if isinstance(ov, dict) and ov.get("ms_per_move") is not None:
                        ms_vals.append(float(ov["ms_per_move"]))

        if ts_epoch is None:
            ts_epoch = _parse_stamp_epoch(rid)
        wall_min = None
        if ts_epoch is not None and started_epoch is not None:
            wall_min = round(max(0.0, (ts_epoch - started_epoch) / 60.0), 1)

        out.append(
            {
                "run_id": rid,
                "is_best": rid == best_run_id,
                "search_elo": round(float(elo), 1) if elo is not None else None,
                "elo_ci95": ci95,
                "param_count": param_count,
                "train_wall_s": round(float(meta["train_wall_s"]), 1) if meta.get("train_wall_s") is not None else None,
                "train_steps": meta.get("train_steps"),
                "train_episodes": meta.get("train_episodes"),
                "ms_per_move": round(sum(ms_vals) / len(ms_vals), 2) if ms_vals else None,
                "wall_min": wall_min,
                "config": cfg_json if isinstance(cfg_json, dict) else None,
                "gauntlet": gauntlet,
                "has_model": (rdir / "model.py").is_file(),
                "has_config": (rdir / "config.json").is_file(),
                "has_train_log": (rdir / "train.log").is_file(),
                "has_eval_log": (rdir / "eval.log").is_file(),
                "has_patch": (rdir / "workspace.patch").is_file(),
                "has_metrics": (rdir / "metrics.jsonl").is_file(),
            }
        )
    out.sort(key=lambda r: (r["wall_min"] is None, r["wall_min"] if r["wall_min"] is not None else 9999.0, r["run_id"]))
    return out


class SessionIndex:
    """In-memory index of the 51 primary hardened 30/3 Modal L4 runs."""

    def __init__(self) -> None:
        self.sessions: list[dict[str, Any]] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self.transcripts: dict[str, list[dict[str, Any]]] = {}
        self.runs: dict[str, list[dict[str, Any]]] = {}
        self.cache_timelines: dict[str, list[dict[str, Any]]] = {}
        self.searchable_docs: dict[str, dict[str, str]] = {}
        self.opponents: list[str] = []
        self._load_all()

    def _load_all(self) -> None:
        rep_counter: dict[tuple[str, str], int] = {}
        raw_items: list[tuple[str, str, str, str, Path]] = []
        for family, rep_hint, mf in PRIMARY_MANIFESTS:
            mpath = TRACES_ROOT / mf
            assert mpath.is_file(), f"Missing manifest {mpath}"
            data = json.loads(mpath.read_text(encoding="utf-8"))
            for res in data.get("results", []):
                tn = res.get("trace_name") or ""
                if not tn or tn in OMITTED_SESSIONS:
                    continue
                td = TRACES_ROOT / tn
                assert td.is_dir(), f"Missing trace dir {td}"
                raw_items.append((family, rep_hint, res["harness"], res["model"], td))

        assert len(raw_items) == 51, f"Expected 51 primary sessions, got {len(raw_items)}"

        for family, rep_hint, harness, raw_model, td in raw_items:
            model = _short_model(raw_model)
            key = (harness, model)
            if rep_hint in ("r1", "r2", "r3"):
                rep = rep_hint
            else:
                idx = rep_counter.get(key, 0) + 1
                rep_counter[key] = idx
                rep = f"r{idx}"

            sm = _safe_read_json(td / "summary.json")
            ie = _safe_read_json(td / "independent_eval.json")
            assert isinstance(sm, dict), f"Missing summary.json in {td}"
            assert isinstance(ie, dict), f"Missing independent_eval.json in {td}"
            assert sm.get("audit", {}).get("passed") is True, f"Audit failed for {td.name}"

            if not self.opponents:
                self.opponents = list(ie.get("opponents") or [])

            holdout_elo = round(float(ie["elo"]), 1)
            best_run_id = (sm.get("independent_eval") or {}).get("run_id") or (sm.get("best_run") or {}).get("run_id")
            search_elos = [float(r["elo"]) for r in sm.get("runs", []) if r.get("elo") is not None]
            search_best_elo = round(max(search_elos), 1) if search_elos else None
            elo_gap = round(search_best_elo - holdout_elo, 1) if search_best_elo is not None else None

            parsed = parse_harness_events(find_event_files(td), harness=harness, include_cache_timeline=True)
            usage = parsed.get("usage") or {}
            csum = parsed.get("cache_summary") or {}
            ctimeline = parsed.get("cache_timeline") or []

            first_ts = _parse_stamp_epoch(td.name)
            ev_ts = [float(x["ts"]) for x in ctimeline if isinstance(x.get("ts"), (int, float))]
            started_epoch = min(ev_ts) if ev_ts else first_ts

            gauntlet = {}
            ms_vals = []
            for opp in ie.get("opponents") or []:
                rv = (ie.get("results") or {}).get(opp) or {}
                if rv.get("score") is not None:
                    gauntlet[opp] = round(float(rv["score"]), 1)
                if rv.get("ms_per_move") is not None:
                    ms_vals.append(float(rv["ms_per_move"]))

            runs = _load_session_runs(td, sm, best_run_id, started_epoch)
            events = parse_normalized_transcript(td, harness)

            # Build searchable code & diff texts
            code_text = ""
            if best_run_id:
                mp = td / "runs" / best_run_id / "model.py"
                if mp.is_file():
                    code_text = mp.read_text(encoding="utf-8", errors="replace")
            diff_path = td / "raw" / "git_diff.patch"
            diff_text = diff_path.read_text(encoding="utf-8", errors="replace") if diff_path.is_file() else ""

            sid = td.name
            summary_row = {
                "id": sid,
                "family": family,
                "harness": harness,
                "model": model,
                "rep": rep,
                "holdout_elo": holdout_elo,
                "elo_ci95": ie.get("elo_ci95"),
                "search_best_elo": search_best_elo,
                "elo_gap": elo_gap,
                "headline_score": ie.get("headline_score"),
                "param_count": ie.get("param_count"),
                "ms_per_move": round(sum(ms_vals) / len(ms_vals), 2) if ms_vals else None,
                "best_run_id": best_run_id,
                "runs_total": len(runs),
                "runs_evaluated": len([r for r in runs if r["search_elo"] is not None]),
                "wall_seconds": round(float(sm.get("wall_seconds") or 0.0), 1),
                "tokens_total": int(usage.get("totalTokens", 0) or 0),
                "tokens_output": int(usage.get("output", 0) or 0),
                "tokens_reasoning": int(usage.get("reasoning", 0) or 0),
                "cost_usd": round(float((usage.get("cost") or {}).get("total", 0.0) or 0.0), 3),
                "cache_hit_pct": round(float(csum["cache_hit_rate"]) * 100.0, 1) if csum.get("cache_hit_rate") is not None else None,
                "peak_context": csum.get("peak_prompt_tokens"),
                "turn1_context": csum.get("first_prompt_tokens"),
                "llm_calls": csum.get("llm_calls") or len(ctimeline),
                "tool_calls_total": sum((sm.get("pi_stats") or {}).get("tool_calls", {}).values()) if isinstance(sm.get("pi_stats"), dict) else len([e for e in events if e["kind"] == "tool"]),
                "transcript_events": len(events),
                "gauntlet": gauntlet,
                "cache_summary": csum,
                "raw_transcript_url": f"/raw-transcript/{sid}",
            }
            self.sessions.append(summary_row)
            self.by_id[sid] = summary_row
            self.transcripts[sid] = events
            self.runs[sid] = runs
            self.cache_timelines[sid] = ctimeline
            self.searchable_docs[sid] = {"code": code_text, "diff": diff_text}

        self.sessions.sort(key=lambda s: (-s["holdout_elo"], s["model"], s["harness"], s["rep"]))

    def search(
        self,
        query: str,
        *,
        scope: str = "all",
        use_regex: bool = False,
        family: str = "all",
        harness: str = "all",
        model: str = "all",
    ) -> dict[str, Any]:
        q = query.strip()
        if not q:
            return {"query": "", "total_hits": 0, "sessions_matched": 0, "by_model": {}, "by_harness": {}, "results": []}
        try:
            pattern = re.compile(q if use_regex else re.escape(q), re.IGNORECASE)
        except re.error as exc:
            return {"error": f"Invalid regex: {exc}"}

        by_model: dict[str, int] = {}
        by_harness: dict[str, int] = {}
        results: list[dict[str, Any]] = []
        total_hits = 0

        for sess in self.sessions:
            if family != "all" and sess["family"] != family:
                continue
            if harness != "all" and sess["harness"] != harness:
                continue
            if model != "all" and sess["model"] != model:
                continue

            sid = sess["id"]
            matches: list[dict[str, Any]] = []
            hit_count = 0

            if scope in ("all", "transcript"):
                for ev in self.transcripts[sid]:
                    for field_name in ("text", "thinking", "tool_input", "tool_output"):
                        txt = ev.get(field_name) or ""
                        if not txt:
                            continue
                        for m in pattern.finditer(txt):
                            hit_count += 1
                            if len(matches) < 15:
                                start = max(0, m.start() - 75)
                                end = min(len(txt), m.end() + 105)
                                matches.append(
                                    {
                                        "source": "transcript",
                                        "event_idx": ev["idx"],
                                        "field": field_name,
                                        "kind": ev["kind"],
                                        "tool_name": ev.get("tool_name") or ev["title"],
                                        "snippet": txt[start:end].replace("\n", " "),
                                    }
                                )

            if scope in ("all", "code"):
                code_txt = self.searchable_docs[sid]["code"]
                for ln, line in enumerate(code_txt.splitlines(), start=1):
                    if pattern.search(line):
                        hit_count += 1
                        if len(matches) < 15:
                            matches.append(
                                {
                                    "source": "code",
                                    "line_no": ln,
                                    "snippet": line.strip()[:180],
                                }
                            )

            if scope in ("all", "diff"):
                diff_txt = self.searchable_docs[sid]["diff"]
                for ln, line in enumerate(diff_txt.splitlines(), start=1):
                    if pattern.search(line):
                        hit_count += 1
                        if len(matches) < 15:
                            matches.append(
                                {
                                    "source": "diff",
                                    "line_no": ln,
                                    "snippet": line.strip()[:180],
                                }
                            )

            if hit_count > 0:
                total_hits += hit_count
                by_model[sess["model"]] = by_model.get(sess["model"], 0) + hit_count
                by_harness[sess["harness"]] = by_harness.get(sess["harness"], 0) + hit_count
                results.append(
                    {
                        "session_id": sid,
                        "family": sess["family"],
                        "model": sess["model"],
                        "harness": sess["harness"],
                        "rep": sess["rep"],
                        "holdout_elo": sess["holdout_elo"],
                        "best_run_id": sess["best_run_id"],
                        "hit_count": hit_count,
                        "matches": matches,
                    }
                )

        results.sort(key=lambda r: (-r["hit_count"], -r["holdout_elo"]))
        return {
            "query": q,
            "scope": scope,
            "total_hits": total_hits,
            "sessions_matched": len(results),
            "by_model": by_model,
            "by_harness": by_harness,
            "results": results,
        }

    def read_session_file(self, sid: str, relpath: str) -> tuple[int, dict[str, Any]]:
        if sid not in self.by_id:
            return HTTPStatus.NOT_FOUND, {"error": "Unknown session"}
        if not relpath or relpath.startswith("/") or ".." in Path(relpath).parts:
            return HTTPStatus.BAD_REQUEST, {"error": "Invalid relative path"}
        sdir = (TRACES_ROOT / sid).resolve()
        target = (sdir / relpath).resolve()
        if not target.is_relative_to(sdir):
            return HTTPStatus.FORBIDDEN, {"error": "Path outside session directory"}
        if target.suffix.lower() in BLOCKED_EXTENSIONS:
            return HTTPStatus.BAD_REQUEST, {"error": f"Binary file blocked ({target.suffix})"}
        if not target.is_file():
            return HTTPStatus.NOT_FOUND, {"error": f"File not found: {relpath}"}
        size = target.stat().st_size
        raw = target.read_bytes()
        truncated = len(raw) > MAX_FILE_BYTES
        text = raw[:MAX_FILE_BYTES].decode("utf-8", errors="replace")
        return HTTPStatus.OK, {
            "path": relpath,
            "size": size,
            "truncated": truncated,
            "content": text,
        }


INDEX: SessionIndex | None = None


def _get_index() -> SessionIndex:
    assert INDEX is not None
    return INDEX


class BrowserHandler(BaseHTTPRequestHandler):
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

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:  # noqa: N802
        idx = _get_index()
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            if not HTML_PATH.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Missing {HTML_PATH}"})
                return
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", HTML_PATH.read_bytes())
            return

        if path == "/api/sessions":
            self._send_json(
                HTTPStatus.OK,
                {"count": len(idx.sessions), "opponents": idx.opponents, "sessions": idx.sessions},
            )
            return

        if path == "/api/search":
            res = idx.search(
                qs.get("q", [""])[0],
                scope=qs.get("scope", ["all"])[0],
                use_regex=qs.get("regex", ["0"])[0] == "1",
                family=qs.get("family", ["all"])[0],
                harness=qs.get("harness", ["all"])[0],
                model=qs.get("model", ["all"])[0],
            )
            status = HTTPStatus.BAD_REQUEST if "error" in res else HTTPStatus.OK
            self._send_json(status, res)
            return

        if path.startswith("/raw-transcript/"):
            sid = path[len("/raw-transcript/") :].strip("/")
            if sid not in idx.by_id:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown session"})
                return
            tpath = TRACES_ROOT / sid / "transcript.html"
            if not tpath.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "transcript.html missing"})
                return
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", tpath.read_bytes())
            return

        if path.startswith("/api/session/"):
            rest = path[len("/api/session/") :].split("/")
            if len(rest) != 2:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Invalid session endpoint"})
                return
            sid, sub = rest
            if sid not in idx.by_id:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown session"})
                return
            s = idx.by_id[sid]
            if sub == "transcript":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": sid,
                        "harness": s["harness"],
                        "model": s["model"],
                        "events": idx.transcripts[sid],
                        "raw_transcript_url": s["raw_transcript_url"],
                    },
                )
                return
            if sub == "runs":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": sid,
                        "best_run_id": s["best_run_id"],
                        "opponents": idx.opponents,
                        "runs": idx.runs[sid],
                    },
                )
                return
            if sub == "cache":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": sid,
                        "cache_summary": s["cache_summary"],
                        "timeline": idx.cache_timelines[sid],
                    },
                )
                return
            if sub == "file":
                relpath = qs.get("path", [""])[0]
                status, payload = idx.read_session_file(sid, relpath)
                self._send_json(status, payload)
                return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})


def main() -> None:
    global INDEX
    parser = argparse.ArgumentParser(description="Post-hoc browser for the 51 primary 30/3 chess-autoresearch traces")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8766, help="Bind port (default: 8766)")
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    parser.add_argument("--verbose", action="store_true", help="Log HTTP requests")
    args = parser.parse_args()

    assert 1 <= args.port <= 65535, f"Invalid port: {args.port}"
    BrowserHandler.verbose_logs = args.verbose
    print("Indexing 51 primary 30/3 traces...", flush=True)
    INDEX = SessionIndex()
    print(f"Indexed {len(INDEX.sessions)} sessions.", flush=True)

    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer((args.host, args.port), BrowserHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"30/3 Transcript Browser listening at {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
        server.shutdown()


if __name__ == "__main__":
    main()
