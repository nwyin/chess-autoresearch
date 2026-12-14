"""Round commands, normalized JSONL event streams and transcript exports."""
from __future__ import annotations

import copy
from datetime import datetime
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading

VALID_HARNESSES = ("freehand", "pi", "codex", "claude", "agy")
DEFAULT_HARNESS = "freehand"

_FREEHAND_READONLY_REL = (
    "engine",
    "eval.py",
    "instructions.md",
    "scripts",
    ".pi",
    "Makefile",
    "pyproject.toml",
    "README.md",
    "uv.lock",
)


def empty_usage() -> dict:
    return dict(input=0, output=0, cacheRead=0, cacheWrite=0, reasoning=0,
                totalTokens=0, cost_total=0.0, compaction_tokens=0, compaction_cost=0.0)


def _round_key(path):
    match = re.search(r"_round_(\d+)$", path.stem)
    return (int(match[1]) if match else 0, str(path))


def find_event_files(trace_dir: Path) -> list[Path]:
    raw = trace_dir / "raw"
    files = {}
    for directory, pattern in ((trace_dir, "pi_events_round_*.jsonl"),
                               (raw, "pi_events_round_*.jsonl"), (raw, "events_round_*.jsonl")):
        for path in directory.glob(pattern):
            if path.is_file():
                files[path.name.removeprefix("pi_")] = path
    return sorted(files.values(), key=_round_key)


def _validate(harness):
    if harness not in VALID_HARNESSES:
        raise ValueError(f"Unknown harness: {harness}")


def _resolve_freehand_cmd() -> list[str]:
    override = os.environ.get("PI_FREEHAND_BIN")
    if override:
        resolved = shutil.which(override) or (override if Path(override).is_file() else None)
        assert resolved, f"PI_FREEHAND_BIN={override!r} not executable or not found"
        return [resolved]
    for name in ("fh", "pi-freehand"):
        found = shutil.which(name)
        if found:
            return [found]
    bun = shutil.which("bun")
    cli_ts = Path(os.environ.get("PI_FREEHAND_DIR", str(Path.home() / "projects" / "pi-freehand"))) / "src" / "cli.ts"
    assert bun and cli_ts.is_file(), (
        "pi-freehand (`fh`) not found on PATH and fallback ~/projects/pi-freehand/src/cli.ts + bun missing"
    )
    return [bun, "run", str(cli_ts)]


def _resolve_agy_cmd() -> list[str]:
    override = os.environ.get("AGY_BIN")
    if override:
        resolved = shutil.which(override) or (override if Path(override).is_file() else None)
        assert resolved, f"AGY_BIN={override!r} not executable or not found"
        return [resolved]
    found = shutil.which("agy")
    if found:
        return [found]
    for candidate in (
        Path.home() / ".local" / "bin" / "agy",
        Path.home() / ".antigravity" / "bin" / "agy",
        Path.home() / ".gemini" / "antigravity-cli" / "bin" / "agy",
    ):
        if candidate.is_file():
            return [str(candidate)]
    raise AssertionError("agy executable missing from PATH and ~/.local/bin/agy")


def check_harness_binary(harness: str) -> str:
    _validate(harness)
    if harness == "freehand":
        return _resolve_freehand_cmd()[0]
    if harness == "agy":
        return _resolve_agy_cmd()[0]
    path = shutil.which(harness)
    assert path, f"{harness} executable missing from PATH"
    return path


def build_round_command(harness, *, model, thinking, worktree, instructions_path, prompt,
                        round_idx, session_uuid, session_ref, pi_sessions_dir, guard_path,
                        timeout_s: float | None = None,
                        bash_timeout_s: float = 960.0,
                        session_tmp: Path | None = None,
                        repo_root: Path | None = None) -> tuple[list[str], bytes | None]:
    _validate(harness)
    if harness == "pi":
        cmd = ["pi", "-p", "--mode", "json", "--session-dir", str(pi_sessions_dir),
               "--session-id", session_uuid, "--no-extensions", "--no-mcp", "--no-skills",
               "--no-prompt-templates", "--no-context-files", "--offline", "--tools",
               "read,bash,edit,write", "--model", model, "--thinking", thinking,
               "--append-system-prompt", str(instructions_path)]
        if guard_path:
            cmd.extend(["-e", str(guard_path)])
        return cmd + ["--", prompt], None
    first = round_idx == 1
    if harness == "claude":
        return (["claude", "-p", "--verbose", "--output-format", "stream-json",
                 "--permission-mode", "bypassPermissions", "--model", model, "--effort", thinking,
                 "--append-system-prompt-file", str(instructions_path),
                 "--session-id" if first else "--resume", session_uuid, prompt], None)
    if harness == "freehand":
        wt_resolved = Path(worktree).resolve()
        cmd = [
            *_resolve_freehand_cmd(),
            "-p",
            "-",
            "--mode",
            "json",
            "--json-no-deltas",
            "--session-dir",
            str(pi_sessions_dir),
            "--session-id",
            session_uuid,
            "--no-skills",
            "--no-context-files",
            "--no-snapshots",
            "--bash-timeout",
            str(max(30, int(round(bash_timeout_s)))),
            "--cache-retention",
            "short",
            "--model",
            model,
            "--thinking",
            thinking,
            "--append-system-prompt",
            str(instructions_path),
            "--cwd",
            str(wt_resolved),
        ]
        if timeout_s is not None:
            cmd.extend(["--timeout", str(max(5, int(timeout_s)))])
        if guard_path is not None and sys.platform == "darwin":
            cmd.extend(["-b", "seatbelt"])
            for rel in _FREEHAND_READONLY_REL:
                target = wt_resolved / rel
                if target.exists():
                    cmd.extend(["--readonly-path", str(target)])
            uv_cache = Path(os.environ.get("UV_CACHE_DIR") or (Path.home() / ".cache" / "uv"))
            if session_tmp is not None:
                writable_paths = [str(session_tmp.resolve()), str(uv_cache)]
            else:
                writable_paths = ["/tmp", "/private/var/folders", str(uv_cache)]
            for wp in writable_paths:
                cmd.extend(["--writable-path", wp])

            deny_reads: list[Path] = [
                Path.home() / ".optmem",
                Path.home() / ".codex" / "sessions",
                Path.home() / ".pi" / "agent" / "sessions",
            ]
            if repo_root is not None:
                rr = Path(repo_root).resolve()
                deny_reads.append(rr / ".git")
                traces_dir = rr / "traces"
                cur_trace = Path(pi_sessions_dir).resolve().parent if pi_sessions_dir else None
                if traces_dir.is_dir():
                    for child in sorted(traces_dir.iterdir()):
                        if cur_trace is None or child.resolve() != cur_trace:
                            deny_reads.append(child)
            for dr in deny_reads:
                if dr.exists():
                    cmd.extend(["--deny-read-path", str(dr)])
        else:
            cmd.extend(["-b", "local"])
        return cmd, prompt.encode("utf-8")

    if harness == "agy":
        agy_model = model.removeprefix("agy/").removeprefix("antigravity/")
        body = prompt
        if first:
            body = (
                "You are a subagent. Don't run memo.\n\n"
                + Path(instructions_path).read_text(encoding="utf-8")
                + "\n\n"
                + prompt
            )
        cmd = [
            *_resolve_agy_cmd(),
            "-p",
            body,
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
            "--dangerously-skip-permissions",
            "--model",
            agy_model,
        ]
        if thinking and thinking != "off":
            cmd.extend(["--effort", thinking])
        if not first and session_ref:
            cmd.extend(["--conversation", session_ref])
        if timeout_s is not None:
            cmd.extend(["--print-timeout", f"{max(5, int(timeout_s))}s"])
        return cmd, None

    is_deepseek = model.startswith("deepseek/")
    codex_model = model.removeprefix("openai-codex/").removeprefix("deepseek/")
    if is_deepseek:
        assert os.environ.get("DEEPSEEK_API_KEY"), (
            "DEEPSEEK_API_KEY must be set in the environment when running codex with deepseek/* models"
        )
    body = prompt
    if first:
        body = (
            "You are a subagent. Don't run memo.\n\n"
            + Path(instructions_path).read_text(encoding="utf-8")
            + "\n\n"
            + prompt
        )
    cmd = ["codex", "exec"]
    if not first:
        cmd.append("resume")
    cmd.extend(["--json", "--ignore-user-config", "--dangerously-bypass-approvals-and-sandbox"])
    if is_deepseek:
        cmd.extend([
            "-c", 'model_provider="deepseek"',
            "-c", 'model_providers.deepseek.name="DeepSeek"',
            "-c", 'model_providers.deepseek.base_url="https://api.deepseek.com/v1"',
            "-c", 'model_providers.deepseek.env_key="DEEPSEEK_API_KEY"',
            "-c", 'model_providers.deepseek.wire_api="responses"',
            "-c", "model_context_window=1048576",
            "-c", "model_auto_compact_token_limit=900000",
        ])
    if thinking and thinking != "off":
        cmd.extend(["-c", f'model_reasoning_effort="{thinking}"'])
    cmd.extend(["-m", codex_model])
    cmd.extend(["-C", str(Path(worktree).resolve())] if first else [session_ref or "--last"])
    cmd.append("-")
    return cmd, body.encode("utf-8")


def _codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))


def _parse_epoch(stamp, fallback: float) -> float:
    if isinstance(stamp, (int, float)) and not isinstance(stamp, bool):
        epoch = float(stamp)
        return epoch / 1000.0 if epoch > 1e11 else epoch
    if isinstance(stamp, str):
        text = stamp.strip()
        if text:
            try:
                epoch = float(text)
                return epoch / 1000.0 if epoch > 1e11 else epoch
            except ValueError:
                pass
            try:
                return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
            except ValueError:
                pass
    return fallback


def find_codex_rollout(session_ref: str | None, pi_sessions_dir: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if pi_sessions_dir is not None and pi_sessions_dir.is_dir():
        if session_ref:
            candidates.extend(p for p in pi_sessions_dir.rglob(f"*{session_ref}*.jsonl") if p.is_file())
        if not candidates:
            candidates.extend(p for p in pi_sessions_dir.rglob("rollout-*.jsonl") if p.is_file())
    if session_ref:
        sessions_root = _codex_home() / "sessions"
        if sessions_root.is_dir():
            candidates.extend(p for p in sessions_root.rglob(f"*{session_ref}*.jsonl") if p.is_file())
    if not candidates:
        return None
    return max(set(candidates), key=lambda p: (p.stat().st_size, p.stat().st_mtime))


def sync_codex_rollout(
    session_ref: str | None,
    pi_sessions_dir: Path,
    *,
    codex_home: Path | None = None,
) -> Path | None:
    if not session_ref:
        return None
    sessions_root = (codex_home or _codex_home()) / "sessions"
    if not sessions_root.is_dir():
        return None
    matches = [p for p in sessions_root.rglob(f"*{session_ref}*.jsonl") if p.is_file()]
    if not matches:
        return None
    src = max(matches, key=lambda p: (p.stat().st_mtime, p.stat().st_size))
    pi_sessions_dir.mkdir(parents=True, exist_ok=True)
    dst = pi_sessions_dir / src.name
    tmp = pi_sessions_dir / f".{src.name}.tmp"
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    return dst


def _tokens(raw, read_key, write_key, *, separate_cache=False):
    counts = dict(input=raw.get("input_tokens", 0), output=raw.get("output_tokens", 0),
                  cacheRead=raw.get(read_key, 0), cacheWrite=raw.get(write_key, 0),
                  reasoning=raw.get("reasoning_output_tokens", 0))
    counts["totalTokens"] = counts["input"] + counts["output"]
    if separate_cache:
        counts["totalTokens"] += counts["cacheRead"] + counts["cacheWrite"]
    return counts


def _blocks(content):
    return [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []


def _error_text(value):
    if isinstance(value, dict):
        return str(value.get("message") or value)
    return str(value)


def summarize_cache(cache_timeline: list[dict]) -> dict:
    prompt_tokens = 0
    cache_read = 0
    cache_write = 0
    uncached_in = 0
    peak_ctx = 0
    busts = 0
    ttl_misses = 0
    compactions = 0
    context_edits = 0
    edit_kept_pcts: list[float] = []
    notable: list[dict] = []

    for row in cache_timeline:
        prompt_tokens += int(row.get("ctx_tokens") or 0)
        cache_read += int(row.get("cache_read") or 0)
        cache_write += int(row.get("cache_write") or 0)
        uncached_in += int(row.get("uncached_in") or 0)
        peak_ctx = max(peak_ctx, int(row.get("ctx_tokens") or 0))
        kind = row.get("interaction")
        if kind == "cache_bust":
            busts += 1
        elif kind == "ttl_miss":
            ttl_misses += 1
        elif kind == "post_compaction":
            compactions += 1
        elif kind == "post_context_edit":
            context_edits += 1
            if isinstance(row.get("prefix_kept_pct"), (int, float)):
                edit_kept_pcts.append(float(row["prefix_kept_pct"]))
        if kind in ("post_compaction", "post_context_edit", "ttl_miss", "cache_bust"):
            notable.append(
                {
                    "turn": row.get("turn"),
                    "epoch": row.get("epoch"),
                    "gap_s": row.get("gap_s"),
                    "interaction": kind,
                    "ctx_tokens": row.get("ctx_tokens"),
                    "prev_ctx": row.get("prev_ctx"),
                    "cache_read": row.get("cache_read"),
                    "uncached_in": row.get("uncached_in"),
                    "hit_pct": row.get("hit_pct"),
                    "prefix_kept_pct": row.get("prefix_kept_pct"),
                    "compaction_meta": row.get("compaction_meta"),
                    "context_edit_meta": row.get("context_edit_meta"),
                }
            )

    return {
        "prompt_tokens": prompt_tokens,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "uncached_input_tokens": uncached_in,
        "cache_hit_pct": round(100.0 * cache_read / prompt_tokens, 2) if prompt_tokens > 0 else None,
        "peak_ctx_tokens": peak_ctx,
        "llm_calls": len(cache_timeline),
        "cache_busts": busts,
        "ttl_misses": ttl_misses,
        "compactions": compactions,
        "context_edits": context_edits,
        "context_edit_prefix_kept_avg_pct": (
            round(sum(edit_kept_pcts) / len(edit_kept_pcts), 1) if edit_kept_pcts else None
        ),
        "notable_events": notable,
    }


class _Trace:
    def __init__(self, harness):
        _validate(harness)
        self.cache_timeline: list[dict] = []
        self._prev_ctx = 0
        self._prev_epoch: float | None = None
        self._pending_compaction: dict | None = None
        self._pending_ctx_edit: dict | None = None
        self.data = dict(harness=harness, rounds=0, assistant_turns=0, tool_calls={},
                         total_tool_calls=0, guard_blocks=0, context_edits=0, context_reverts=0,
                         usage=empty_usage(), cache_summary=summarize_cache([]), errors=[],
                         current_activity=None, last_event_epoch=None, session_ref=None,
                         usage_timeline=[])
        self.consume = getattr(self, "_" + harness)
        self.freehand_counts = {}
        self.codex_counts = {}
        self.agy_counts = {}
        self.freehand_assistant_usage = False
        self.claude_assistant_usage = False
        self.agy_step_usage = False
        self._agy_seen_tools: set[tuple[int, int]] = set()
        self._agy_seen_responses: set[tuple[int, int]] = set()
        self._agy_seen_usage: set[tuple[int, int]] = set()
        self.files = {}

    def _record_cache_turn(self, *, uncached_in: int, cache_read: int, cache_write: int,
                           output: int, cost_usd: float) -> None:
        ctx = int(uncached_in) + int(cache_read) + int(cache_write)
        if ctx <= 0:
            return
        epoch = self.data["last_event_epoch"]
        gap_s = (
            round(max(0.0, float(epoch) - float(self._prev_epoch)), 1)
            if isinstance(epoch, (int, float)) and isinstance(self._prev_epoch, (int, float))
            else 0.0
        )
        hit_pct = round(100.0 * cache_read / ctx, 1)
        overlap_denom = min(ctx, self._prev_ctx)
        prefix_kept_pct = (
            round(min(100.0, 100.0 * cache_read / overlap_denom), 1)
            if overlap_denom > 0
            else None
        )
        if self._prev_ctx == 0:
            interaction = "cold_start"
        elif self._pending_compaction is not None:
            interaction = "post_compaction"
        elif self._pending_ctx_edit is not None:
            interaction = "post_context_edit"
        elif self._prev_ctx >= 4000 and cache_read < 0.5 * overlap_denom:
            interaction = "ttl_miss" if gap_s >= 240.0 else "cache_bust"
        elif hit_pct >= 70.0 or (overlap_denom > 0 and cache_read >= 0.85 * overlap_denom):
            interaction = "hit"
        else:
            interaction = "partial_hit"

        row: dict = {
            "turn": len(self.cache_timeline) + 1,
            "epoch": epoch,
            "gap_s": gap_s,
            "ctx_tokens": ctx,
            "cache_read": int(cache_read),
            "cache_write": int(cache_write),
            "uncached_in": int(uncached_in),
            "output": int(output),
            "hit_pct": hit_pct,
            "prev_ctx": self._prev_ctx,
            "prefix_kept_pct": prefix_kept_pct,
            "cost_usd": round(float(cost_usd), 6),
            "interaction": interaction,
        }
        if self._pending_compaction is not None:
            row["compaction_meta"] = self._pending_compaction
        if self._pending_ctx_edit is not None:
            row["context_edit_meta"] = self._pending_ctx_edit
        self.cache_timeline.append(row)
        self._prev_ctx = ctx
        self._prev_epoch = epoch
        self._pending_compaction = None
        self._pending_ctx_edit = None

    def tool(self, name):
        calls = self.data["tool_calls"]
        calls[name] = calls.get(name, 0) + 1
        self.data["total_tool_calls"] += 1

    def _apply_highwater_delta(self, store: dict, counts: dict) -> dict:
        previous = store.setdefault(self.data["session_ref"], {})
        deltas = {}
        for key, amount in counts.items():
            old = previous.get(key, 0)
            previous[key] = max(amount, old)
            deltas[key] = previous[key] - old
        return deltas

    def record(self, counts):
        usage = self.data["usage"]
        for key, amount in counts.items():
            usage[key] += amount
        usage["cost_total"] = round(float(usage["cost_total"]), 6)
        usage["compaction_cost"] = round(float(usage["compaction_cost"]), 6)
        self.data["usage_timeline"].append(dict(epoch=self.data["last_event_epoch"],
                                                total_tokens=usage["totalTokens"],
                                                cost_usd=usage["cost_total"]))

    def event(self, ev, mtime):
        msg = ev.get("message")
        stamp = msg.get("timestamp") if isinstance(msg, dict) else None
        if stamp is None:
            stamp = ev.get("timestamp")
        if stamp is None:
            stamp = ev.get("ts")
        self.data["last_event_epoch"] = _parse_epoch(stamp, mtime)
        self.consume(ev, ev.get("event") if ev.get("type") is None else ev.get("type"))

    def _pi(self, ev, kind):
        msg = ev.get("message") or {}
        if kind == "message_end" and msg.get("role") == "assistant":
            self.data["assistant_turns"] += 1
            self.data["current_activity"] = "assistant"
            for block in _blocks(msg.get("content")):
                if block.get("type") == "toolCall":
                    self.tool(block.get("name") or "unknown")
            if msg.get("errorMessage"):
                self.data["errors"].append(str(msg["errorMessage"]))
            raw = msg.get("usage")
        elif kind == "compaction_end":
            res = ev.get("result") or {}
            raw = res.get("usage") or ev.get("usage")
            if isinstance(res, dict) and not ev.get("aborted"):
                self._pending_compaction = {
                    "tokens_before": res.get("tokensBefore"),
                    "est_after": res.get("estimatedTokensAfter"),
                }
        elif kind in ("tool_execution_start", "tool_execution_end"):
            self.data["current_activity"] = ev.get("toolName") or kind
            if kind == "tool_execution_end" and ev.get("isError"):
                content = (ev.get("result") or {}).get("content")
                texts = [content] if isinstance(content, str) else [
                    b.get("text", "") for b in _blocks(content)]
                if any("Autoresearch guard:" in text for text in texts):
                    self.data["guard_blocks"] += 1
            return
        else:
            return
        if raw:
            counts = {k: int(raw.get(k) or 0) for k in ("input", "output", "cacheRead", "cacheWrite",
                                                        "reasoning", "totalTokens")}
            counts["cost_total"] = float((raw.get("cost") or {}).get("total") or 0.0)
            if kind == "compaction_end":
                counts.update(compaction_tokens=counts["totalTokens"], compaction_cost=counts["cost_total"])
            else:
                self._record_cache_turn(
                    uncached_in=counts["input"],
                    cache_read=counts["cacheRead"],
                    cache_write=counts["cacheWrite"],
                    output=counts["output"],
                    cost_usd=counts["cost_total"],
                )
            self.record(counts)

    def _codex(self, ev, kind):
        if kind == "thread.started":
            self.data["session_ref"] = ev.get("thread_id")
        elif kind in ("item.started", "item.completed"):
            item = ev.get("item") or {}
            name = item.get("type")
            self.data["current_activity"] = item.get("command") or item.get("tool") or name
            if kind == "item.completed":
                if name in ("command_execution", "mcp_tool_call", "file_change"):
                    self.tool(name)
                elif name == "agent_message":
                    self.data["assistant_turns"] += 1
        elif kind == "turn.completed":
            counts = _tokens(ev.get("usage") or {}, "cached_input_tokens", "cache_write_input_tokens")
            counts["input"] = max(0, counts["input"] - counts["cacheRead"] - counts["cacheWrite"])
            deltas = self._apply_highwater_delta(self.codex_counts, counts)
            self._record_cache_turn(
                uncached_in=int(deltas.get("input") or 0),
                cache_read=int(deltas.get("cacheRead") or 0),
                cache_write=int(deltas.get("cacheWrite") or 0),
                output=int(deltas.get("output") or 0),
                cost_usd=float(deltas.get("cost_total") or 0.0),
            )
            self.record(deltas)
        elif kind in ("error", "turn.failed"):
            self.data["errors"].append(_error_text(ev.get("error") or ev.get("message") or kind))

    def _claude(self, ev, kind):
        if kind == "system" and ev.get("session_id"):
            self.data["session_ref"] = ev["session_id"]
        elif kind == "assistant":
            msg = ev.get("message") or {}
            self.data["assistant_turns"] += 1
            self.data["current_activity"] = "assistant"
            for block in _blocks(msg.get("content")):
                if block.get("type") == "tool_use":
                    name = block.get("name") or "unknown"
                    self.tool(name)
                    self.data["current_activity"] = name
            if msg.get("usage"):
                counts = _tokens(msg["usage"], "cache_read_input_tokens", "cache_creation_input_tokens",
                                 separate_cache=True)
                self._record_cache_turn(
                    uncached_in=counts["input"],
                    cache_read=counts["cacheRead"],
                    cache_write=counts["cacheWrite"],
                    output=counts["output"],
                    cost_usd=0.0,
                )
                self.record(counts)
                self.claude_assistant_usage = True
        elif kind == "result":
            counts = {}
            if not self.claude_assistant_usage:
                counts = _tokens(ev.get("usage") or {}, "cache_read_input_tokens",
                                 "cache_creation_input_tokens", separate_cache=True)
            counts["cost_total"] = ev.get("total_cost_usd", 0.0)
            if not self.claude_assistant_usage:
                self._record_cache_turn(
                    uncached_in=counts.get("input", 0),
                    cache_read=counts.get("cacheRead", 0),
                    cache_write=counts.get("cacheWrite", 0),
                    output=counts.get("output", 0),
                    cost_usd=float(counts["cost_total"] or 0.0),
                )
            elif self.cache_timeline:
                self.cache_timeline[-1]["cost_usd"] = round(
                    self.cache_timeline[-1]["cost_usd"] + float(counts["cost_total"] or 0.0), 6
                )
            self.record(counts)
            if ev.get("is_error"):
                self.data["errors"].append(_error_text(ev.get("result") or ev.get("errors") or "result error"))

    def _freehand(self, ev, kind):
        if kind == "session":
            self.data["session_ref"] = ev.get("dir") or ev.get("id")
        elif kind == "assistant_end":
            self.data["assistant_turns"] += 1
            self.data["current_activity"] = "assistant"
            if ev.get("errorMessage"):
                self.data["errors"].append(str(ev["errorMessage"]))
            raw = ev.get("usage")
            if isinstance(raw, dict):
                counts = {
                    k: int(raw.get(k) or 0)
                    for k in ("input", "output", "cacheRead", "cacheWrite", "reasoning")
                }
                counts["totalTokens"] = int(raw.get("totalTokens") or (counts["input"] + counts["output"]))
                counts["cost_total"] = float((raw.get("cost") or {}).get("total") or 0.0)
                self._record_cache_turn(
                    uncached_in=counts["input"],
                    cache_read=counts["cacheRead"],
                    cache_write=counts["cacheWrite"],
                    output=counts["output"],
                    cost_usd=counts["cost_total"],
                )
                self.record(counts)
                self.freehand_assistant_usage = True
        elif kind == "model_call":
            self.data["assistant_turns"] += 1
        elif kind == "tool_start":
            name = ev.get("name") or "bash"
            self.tool(name)
            detail = str(ev.get("command") or (ev.get("args") or {}).get("command") or "").strip().splitlines()
            preview = detail[0][:80] if detail else ""
            self.data["current_activity"] = f"{name}: {preview}" if preview else name
        elif kind == "tool_end":
            self.data["current_activity"] = "thinking"
        elif kind == "context_edit":
            self.data["context_edits"] += 1
            self._pending_ctx_edit = {
                "when": ev.get("when"),
                "items_before": ev.get("itemsBefore"),
                "items_after": ev.get("itemsAfter"),
                "bytes_before": ev.get("bytesBefore"),
                "bytes_after": ev.get("bytesAfter"),
            }
        elif kind == "context_revert":
            self.data["context_reverts"] += 1
        elif kind == "error":
            self.data["errors"].append(_error_text(ev.get("message") or ev))
        elif kind == "result":
            self.data["session_ref"] = ev.get("sessionDir") or ev.get("sessionId") or self.data["session_ref"]
            self.data["current_activity"] = "idle"
            if not self.freehand_assistant_usage:
                if isinstance(ev.get("usage"), dict):
                    raw = ev["usage"]
                    counts = _tokens(raw, "cached_tokens", "cache_write_tokens")
                    counts["cost_total"] = float(raw.get("cost_usd") or 0.0)
                else:
                    toks = ev.get("tokens") if isinstance(ev.get("tokens"), dict) else {}
                    counts = {
                        k: int(toks.get(k) or 0)
                        for k in ("input", "output", "cacheRead", "cacheWrite", "reasoning")
                    }
                    counts["totalTokens"] = counts["input"] + counts["output"]
                    counts["cost_total"] = float(ev.get("costUsd") or 0.0)
                deltas = self._apply_highwater_delta(self.freehand_counts, counts)
                self._record_cache_turn(
                    uncached_in=int(deltas.get("input") or 0),
                    cache_read=int(deltas.get("cacheRead") or 0),
                    cache_write=int(deltas.get("cacheWrite") or 0),
                    output=int(deltas.get("output") or 0),
                    cost_usd=float(deltas.get("cost_total") or 0.0),
                )
                self.record(deltas)

    @staticmethod
    def _agy_usage_counts(raw: dict) -> dict:
        counts = _tokens(raw, "cache_read_tokens", "cache_write_tokens", separate_cache=True)
        counts["reasoning"] = int(raw.get("thinking_tokens") or raw.get("reasoning_output_tokens") or 0)
        counts["cost_total"] = float(raw.get("cost_usd") or 0.0)
        return counts

    def _agy(self, ev, kind):
        ev_kind = ev.get("event") or kind
        round_num = self.data["rounds"]
        if ev_kind == "init":
            init_payload = ev.get("init") if isinstance(ev.get("init"), dict) else {}
            conv_id = ev.get("conversation_id") or init_payload.get("conversation_id")
            if conv_id:
                self.data["session_ref"] = conv_id
            return
        if ev_kind == "step_update":
            su = ev.get("step_update")
            if not isinstance(su, dict):
                return
            conv_id = su.get("conversation_id")
            if conv_id:
                self.data["session_ref"] = conv_id
            step_type = su.get("step_type")
            state = su.get("state")
            step_idx = su.get("step_index")
            step_key = (round_num, int(step_idx)) if isinstance(step_idx, int) else None

            if step_type == "tool":
                ti = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                name = su.get("tool_name") or ti.get("name") or "unknown"
                params = ti.get("parameters") if isinstance(ti.get("parameters"), dict) else {}
                cmd_preview = str(params.get("CommandLine") or params.get("command") or "").strip().splitlines()
                preview = cmd_preview[0][:80] if cmd_preview else ""
                self.data["current_activity"] = f"{name}: {preview}" if preview else name
                if state == "DONE":
                    if step_key is None or step_key not in self._agy_seen_tools:
                        self.tool(name)
                        if step_key is not None:
                            self._agy_seen_tools.add(step_key)
                    if ti.get("error"):
                        self.data["errors"].append(_error_text(ti["error"]))
                    self.data["current_activity"] = "thinking"
            elif step_type == "agent_response" and state == "DONE":
                if step_key is None or step_key not in self._agy_seen_responses:
                    self.data["assistant_turns"] += 1
                    if step_key is not None:
                        self._agy_seen_responses.add(step_key)
                self.data["current_activity"] = "assistant"

            raw = su.get("usage")
            if state == "DONE" and isinstance(raw, dict):
                if step_key is not None and step_key in self._agy_seen_usage:
                    return
                if step_key is not None:
                    self._agy_seen_usage.add(step_key)
                counts = self._agy_usage_counts(raw)
                if step_type != "checkpoint":
                    self._record_cache_turn(
                        uncached_in=counts["input"],
                        cache_read=counts["cacheRead"],
                        cache_write=counts["cacheWrite"],
                        output=counts["output"],
                        cost_usd=counts["cost_total"],
                    )
                self.record(counts)
                self.agy_step_usage = True
            return
        if ev_kind == "result":
            res = ev.get("result") if isinstance(ev.get("result"), dict) else ev
            conv_id = res.get("conversation_id") or ev.get("conversation_id")
            if conv_id:
                self.data["session_ref"] = conv_id
            self.data["current_activity"] = "idle"
            status = res.get("status")
            if (status and status != "SUCCESS") or res.get("error"):
                self.data["errors"].append(_error_text(res.get("error") or status))
            if not self.agy_step_usage and isinstance(res.get("usage"), dict):
                counts = self._agy_usage_counts(res["usage"])
                deltas = self._apply_highwater_delta(self.agy_counts, counts)
                self._record_cache_turn(
                    uncached_in=int(deltas.get("input") or 0),
                    cache_read=int(deltas.get("cacheRead") or 0),
                    cache_write=int(deltas.get("cacheWrite") or 0),
                    output=int(deltas.get("output") or 0),
                    cost_usd=float(deltas.get("cost_total") or 0.0),
                )
                self.record(deltas)

    def read(self, path, stat):
        new = path not in self.files
        if new:
            self.data["rounds"] += 1
            self.claude_assistant_usage = False
            self.freehand_assistant_usage = False
            self.agy_step_usage = False
        offset = 0 if new else self.files[path][1]
        with path.open("rb") as stream:
            stream.seek(offset)
            while offset < stat.st_size:
                line = stream.readline(stat.st_size - offset)
                if not line:
                    break
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    if not line.endswith(b"\n"):
                        break  # Retry a partially written JSON object on the next poll.
                else:
                    if isinstance(event, dict):
                        self.event(event, stat.st_mtime)
                offset += len(line)
        self.files[path] = (stat.st_dev, offset, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _apply_codex_rollout(trace: _Trace, rollout_path: Path) -> None:
    try:
        st = rollout_path.stat()
    except OSError:
        return
    acc = _Trace("codex")
    seen_tot: tuple[int, ...] | None = None
    prev_tot: tuple[int, ...] | None = None
    calls = 0

    with rollout_path.open("rb") as stream:
        for line in stream:
            try:
                ev = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(ev, dict):
                continue
            ev_type = ev.get("type")
            if ev_type == "compacted":
                acc._pending_compaction = {"source": "rollout_compacted"}
                continue
            if ev_type != "event_msg":
                continue
            payload = ev.get("payload")
            if not isinstance(payload, dict):
                continue
            ptype = payload.get("type")
            if ptype == "context_compacted":
                acc._pending_compaction = {"source": "context_compacted"}
                continue
            if ptype != "token_count":
                continue
            info = payload.get("info")
            if not isinstance(info, dict):
                continue

            tot_raw = info.get("total_token_usage") if isinstance(info.get("total_token_usage"), dict) else None
            last_raw = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), dict) else None
            tot_tuple = None
            if tot_raw is not None:
                tot_tuple = tuple(
                    int(tot_raw.get(k) or 0)
                    for k in (
                        "input_tokens",
                        "cached_input_tokens",
                        "cache_write_input_tokens",
                        "output_tokens",
                        "reasoning_output_tokens",
                        "total_tokens",
                    )
                )
                if tot_tuple == seen_tot or tot_tuple[5] == 0:
                    continue
                seen_tot = tot_tuple

            if last_raw is not None:
                in_tot = int(last_raw.get("input_tokens") or 0)
                c_read = int(last_raw.get("cached_input_tokens") or 0)
                c_write = int(last_raw.get("cache_write_input_tokens") or 0)
                out_tot = int(last_raw.get("output_tokens") or 0)
                reas = int(last_raw.get("reasoning_output_tokens") or 0)
                tot = int(last_raw.get("total_tokens") or (in_tot + out_tot))
            elif tot_tuple is not None:
                base = prev_tot or (0, 0, 0, 0, 0, 0)
                in_tot = max(0, tot_tuple[0] - base[0])
                c_read = max(0, tot_tuple[1] - base[1])
                c_write = max(0, tot_tuple[2] - base[2])
                out_tot = max(0, tot_tuple[3] - base[3])
                reas = max(0, tot_tuple[4] - base[4])
                tot = max(0, tot_tuple[5] - base[5]) or (in_tot + out_tot)
            else:
                continue

            if tot_tuple is not None:
                prev_tot = tot_tuple
            if tot <= 0 and (in_tot + out_tot) <= 0:
                continue

            uncached = max(0, in_tot - c_read - c_write)
            acc.data["last_event_epoch"] = _parse_epoch(ev.get("timestamp"), st.st_mtime)
            acc._record_cache_turn(
                uncached_in=uncached,
                cache_read=c_read,
                cache_write=c_write,
                output=out_tot,
                cost_usd=0.0,
            )
            acc.record(
                {
                    "input": uncached,
                    "output": out_tot,
                    "cacheRead": c_read,
                    "cacheWrite": c_write,
                    "reasoning": reas,
                    "totalTokens": tot,
                    "cost_total": 0.0,
                }
            )
            calls += 1

    if calls >= 1:
        trace.data["usage"] = acc.data["usage"]
        trace.data["usage_timeline"] = acc.data["usage_timeline"]
        trace.cache_timeline = acc.cache_timeline
        if acc.data["last_event_epoch"] is not None:
            cur_last = trace.data.get("last_event_epoch")
            trace.data["last_event_epoch"] = (
                max(float(cur_last), float(acc.data["last_event_epoch"]))
                if isinstance(cur_last, (int, float))
                else acc.data["last_event_epoch"]
            )


def parse_harness_events(event_files: list[Path], harness: str = "pi", *, include_cache_timeline: bool = False) -> dict:
    trace = _Trace(harness)
    ordered = sorted(set(event_files), key=_round_key)
    for path in ordered:
        trace.read(path, path.stat())
    if harness == "codex" and ordered:
        first_p = ordered[0]
        trace_dir = first_p.parent.parent if first_p.parent.name == "raw" else first_p.parent
        rollout = find_codex_rollout(trace.data.get("session_ref"), trace_dir / "pi_sessions")
        if rollout is not None:
            _apply_codex_rollout(trace, rollout)
    trace.data["cache_summary"] = summarize_cache(trace.cache_timeline)
    if include_cache_timeline:
        trace.data["cache_timeline"] = list(trace.cache_timeline)
    return trace.data


class NormalizedEventTailer:
    def __init__(self):
        self._lock = threading.Lock()
        self._traces = {}
        self._rollout_fps = {}

    def snapshot(self, trace_dir: Path, harness: str = "pi", *, include_cache_timeline: bool = False) -> dict:
        key = (str(trace_dir.resolve()), harness)
        with self._lock:
            trace = self._traces.get(key)
            paths = find_event_files(trace_dir)
            stats = {p: p.stat() for p in paths}
            # Replay if files rotated, changed out of order, or were truncated.
            if trace and list(trace.files) == paths[:len(trace.files)]:
                for path, (dev, _, ino, size, mtime) in trace.files.items():
                    st = stats.get(path)
                    if (st is None or (dev, ino) != (st.st_dev, st.st_ino) or st.st_size < size
                            or (st.st_mtime_ns != mtime and
                                (st.st_size == size or path != next(reversed(trace.files))))):
                        trace = None
                        break
            else:
                trace = None
            if trace is None:
                trace = self._traces[key] = _Trace(harness)
                self._rollout_fps.pop(key, None)
            updated = False
            for path, stat in stats.items():
                if path not in trace.files or trace.files[path][3:] != (stat.st_size, stat.st_mtime_ns):
                    trace.read(path, stat)
                    updated = True
            rollout_changed = False
            if harness == "codex":
                rollout = find_codex_rollout(trace.data.get("session_ref"), trace_dir / "pi_sessions")
                if rollout is not None:
                    try:
                        rst = rollout.stat()
                        rfp = (str(rollout), rst.st_size, rst.st_mtime_ns)
                    except OSError:
                        rfp = None
                    if rfp is not None and (updated or self._rollout_fps.get(key) != rfp):
                        _apply_codex_rollout(trace, rollout)
                        self._rollout_fps[key] = rfp
                        rollout_changed = True
            if updated or rollout_changed or "cache_summary" not in trace.data:
                trace.data["cache_summary"] = summarize_cache(trace.cache_timeline)
            snap = copy.deepcopy(trace.data)
            if include_cache_timeline:
                snap["cache_timeline"] = copy.deepcopy(trace.cache_timeline)
            return snap


def lookup_usage_at(usage_timeline: list[dict], epoch: float | None) -> tuple[int | None, float | None]:
    if not usage_timeline:
        return None, None
    best = None
    for point in usage_timeline:
        if (epoch is None or point["epoch"] <= epoch) and (best is None or point["epoch"] >= best["epoch"]):
            best = point
    return (best["total_tokens"], best["cost_usd"]) if best else (0, 0.0)


def export_transcript(harness, *, trace_dir, pi_sessions_dir, event_files, session_ref, out_html) -> bool:
    _validate(harness)
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    cmd = None
    if harness == "pi" and pi_sessions_dir:
        sessions = sorted(Path(pi_sessions_dir).rglob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        matching = [p for p in sessions if session_ref and session_ref in p.stem]
        if matching or sessions:
            cmd = ["pi", "--export", str((matching or sessions)[-1]), str(out_html)]
    elif harness == "freehand":
        target = Path(session_ref) if session_ref and Path(session_ref).exists() else None
        if target is None and pi_sessions_dir:
            journals = sorted(Path(pi_sessions_dir).rglob("journal.jsonl"), key=lambda p: p.stat().st_mtime)
            if journals:
                target = journals[-1]
        if target is not None:
            cmd = [*_resolve_freehand_cmd(), "export", str(target), str(out_html)]
    if cmd:
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if out_html.is_file():
                return True
        except (OSError, subprocess.CalledProcessError):
            pass
    paths = event_files if event_files is not None else find_event_files(Path(trace_dir))
    with out_html.open("w", encoding="utf-8") as output:
        output.write('<!doctype html><html lang="en"><meta charset="utf-8"><title>Transcript</title>'
                     '<style>body{font:16px system-ui;max-width:72rem;margin:2rem auto;padding:0 1rem}'
                     'pre{white-space:pre-wrap;overflow-wrap:anywhere}article{border-top:1px solid #bbb;'
                     'padding:1rem 0}summary{cursor:pointer}</style>'
                     f'<h1>{html.escape(harness)} transcript</h1>')
        for path in sorted(set(paths), key=_round_key):
            output.write(f'<section><h2>{html.escape(path.stem)}</h2>')
            if harness == "agy":
                _write_agy_round_html(path, output)
                output.write('</section>')
                continue
            with path.open("rb") as stream:
                for line in stream:
                    try:
                        ev = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if not isinstance(ev, dict):
                        continue
                    if harness == "codex" and ev.get("type") == "item.started":
                        continue
                    msg = ev.get("message") or ev.get("item") or ev
                    if isinstance(msg, dict):
                        label = msg.get("role") or msg.get("type") or "event"
                        if harness == "codex" and msg.get("type") == "command_execution":
                            cmd_str = str(msg.get("command") or "")
                            ec = msg.get("exit_code")
                            out = str(msg.get("aggregated_output") or "")
                            if len(out) > 8000:
                                out = out[:4000] + "\n... [truncated; see Event details] ...\n" + out[-2000:]
                            content = f"$ {cmd_str}\n[exit={ec}]"
                            if out:
                                content += f"\n{out}"
                        elif harness == "codex" and msg.get("type") == "file_change" and isinstance(msg.get("changes"), list):
                            content = "\n".join(
                                f"{c.get('kind', 'edit')}: {c.get('path', '')}"
                                for c in msg["changes"]
                                if isinstance(c, dict)
                            )
                        else:
                            content = msg.get("text") or msg.get("command") or msg.get("content")
                        if isinstance(content, list):
                            content = "\n".join(str(b.get("text") or b.get("name") or "")
                                                for b in _blocks(content))
                    else:
                        label, content = ev.get("type", "event"), msg
                    raw = html.escape(json.dumps(ev, indent=2, ensure_ascii=False))
                    output.write(f'<article><strong>{html.escape(str(label))}</strong>')
                    if content:
                        output.write(f'<pre>{html.escape(str(content))}</pre>')
                    output.write(f'<details><summary>Event details</summary><pre>{raw}</pre></details></article>')
            output.write('</section>')
        output.write('</html>')
    return out_html.is_file()


def _truncate_output(text: str, limit: int = 8000) -> str:
    if len(text) <= limit:
        return text
    return text[:4000] + "\n... [truncated; see Event details] ...\n" + text[-2000:]


def _write_agy_round_html(path: Path, output) -> None:
    response_chunks: dict[int, list[str]] = {}
    response_events: dict[int, dict] = {}
    tool_done: set[int] = set()
    raw_events: list[dict] = []
    with path.open("rb") as stream:
        for line in stream:
            try:
                ev = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if isinstance(ev, dict):
                raw_events.append(ev)
                if ev.get("event") == "step_update":
                    su = ev.get("step_update")
                    if isinstance(su, dict):
                        idx = su.get("step_index")
                        stype = su.get("step_type")
                        if isinstance(idx, int) and stype == "agent_response":
                            if su.get("text_delta"):
                                response_chunks.setdefault(idx, []).append(str(su["text_delta"]))
                            if su.get("state") == "DONE":
                                response_events[idx] = ev
                        elif isinstance(idx, int) and stype == "tool" and su.get("state") == "DONE":
                            tool_done.add(idx)

    emitted_responses: set[int] = set()
    for ev in raw_events:
        kind = ev.get("event") or ev.get("type") or "event"
        if kind == "step_update":
            su = ev.get("step_update")
            if not isinstance(su, dict):
                continue
            idx = su.get("step_index")
            stype = su.get("step_type")
            state = su.get("state")
            if stype == "user_input":
                continue
            if stype == "agent_response":
                if state != "DONE" and idx in response_events:
                    continue
                if isinstance(idx, int):
                    if idx in emitted_responses:
                        continue
                    emitted_responses.add(idx)
                    content = "".join(response_chunks.get(idx, [])) or None
                else:
                    content = su.get("text_delta")
                label = "assistant"
            elif stype == "tool":
                if state != "DONE" and isinstance(idx, int) and idx in tool_done:
                    continue
                ti = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                tname = su.get("tool_name") or ti.get("name") or "tool"
                params = ti.get("parameters") if isinstance(ti.get("parameters"), dict) else {}
                label = f"tool: {tname}"
                parts = []
                if params:
                    parts.append(json.dumps(params, ensure_ascii=False))
                if ti.get("output"):
                    parts.append(_truncate_output(str(ti["output"])))
                if ti.get("error"):
                    parts.append(f"ERROR: {_error_text(ti['error'])}")
                content = "\n".join(parts) if parts else None
            else:
                label = str(stype or "step_update")
                content = None
        elif kind == "result":
            res = ev.get("result") if isinstance(ev.get("result"), dict) else ev
            label = f"result ({res.get('status', 'UNKNOWN')})"
            content = res.get("error") or res.get("response")
        else:
            label = str(kind)
            content = None
        raw = html.escape(json.dumps(ev, indent=2, ensure_ascii=False))
        output.write(f'<article><strong>{html.escape(str(label))}</strong>')
        if content:
            output.write(f'<pre>{html.escape(str(content))}</pre>')
        output.write(f'<details><summary>Event details</summary><pre>{raw}</pre></details></article>')
