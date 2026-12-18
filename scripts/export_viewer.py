"""Export sanitized static JSON payloads for docs/ (51 hardened 30/3 runs)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACES_ROOT = REPO_ROOT / "traces"
OUT_DIR = REPO_ROOT / "docs"
HF_DATASET_BASE = "https://huggingface.co/datasets/t14n/chess-autoresearch-30m3m/blob/main/sessions"
MAX_OUTER_SECONDS_CAP = 1800.0
MAX_WALL_MIN = 30.0

SWEEPS = (
    ("gpt6", TRACES_ROOT / "sweep_20261209_232218_730765_modal_30m3m_k5_r1.json"),
    ("gpt6", TRACES_ROOT / "sweep_20261210_002632_366163_modal_30m3m_k5_r2.json"),
    ("gem4", TRACES_ROOT / "sweep_20261210_134042_776903_modal_30m3m_gemini_k2.json"),
    ("gem4", TRACES_ROOT / "sweep_20261210_143314_778737_modal_30m3m_gemini_k2_agy_r2_redo.json"),
    ("gpt6", TRACES_ROOT / "sweep_20261212_135908_541824_modal_30m3m_astra63_k2.json"),
    ("gpt6", TRACES_ROOT / "sweep_20261213_025045_222562_modal_30m3m_astra63_r3.json"),
    ("deepseek", TRACES_ROOT / "sweep_20261214_182555_888465_modal_30m3m_deepseek_v41_flash_1214_k2.json"),
)
EXCLUDED_STOP_REASONS = {"agy_exit_3"}


def _annotate_session_meta(obj: dict, family: str) -> None:
    obj["family"] = family
    sm = str(obj.get("short_model") or obj.get("model") or "").split("/")[-1]
    if sm.endswith("-high"):
        sm = sm[:-5]
    if sm == "deepseek-flash":
        obj["short_model"] = "deepseek-v4.1-flash-1214"
        obj["model_badge"] = "1214"
    elif "short_model" not in obj or not obj["short_model"]:
        obj["short_model"] = sm

sb_map: dict[str, str] = {}


def _anon_sb(match: re.Match[str]) -> str:
    val = match.group(0)
    if val.startswith("sb-redacted-"):
        return val
    if val not in sb_map:
        sb_map[val] = f"sb-redacted-{len(sb_map) + 1:03d}"
    return sb_map[val]


RX_SB = re.compile(r"(?<![A-Za-z0-9_-])sb-[A-Za-z0-9]{10,}(?![A-Za-z0-9_-])")
RX_VAR = re.compile(r"(?:/private)?/var/folders/[A-Za-z0-9_]+/[A-Za-z0-9_]+(?:/T)?")
RX_EMAIL = re.compile(r"tau@taus-MacBook-Air\.local")
RX_HOST = re.compile(r"taus-MacBook-Air(?:\.local)?", re.I)
RX_REPO = re.compile(r"/Users/tau/projects/chess-autoresearch")
RX_USER = re.compile(r'/Users/tau(?=[/"\'\s:,;)\]}]|$)')
RX_AGY_ENV = re.compile(r"ANTIGRAVITY_(?:AGENTAPI_EXE|SOURCE_METADATA)=[^\r\n]*")

FAIL_CHECKS = {
    "users_tau": re.compile(r"/users/tau", re.I),
    "hostname": re.compile(r"taus-macbook|macbook-air|tau@", re.I),
    "codex_ids": re.compile(r"creator_user_id|creator_account_id|user-GqiGql|dda6e096"),
    "optmem": re.compile(r"optmem", re.I),
    "mac_tmp": re.compile(r"(?:/private)?/var/folders/"),
    "pilot_r0": re.compile(r"210512_879469"),
    "unredacted_modal": re.compile(r"(?<![A-Za-z0-9_-])sb-(?!redacted-)[A-Za-z0-9]{10,}(?![A-Za-z0-9_-])"),
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "hf_token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "gh_token": re.compile(r"\bgh[po]_[A-Za-z0-9]{20,}"),
    "bearer_token": re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}"),
    "antigravity_env": re.compile(r"ANTIGRAVITY_"),
    "personal_name": re.compile(r"tommynguyen", re.I),
    "gmail": re.compile(r"@gmail(?:\.com)?", re.I),
}


def redact_str(s: str) -> str:
    s = RX_EMAIL.sub("agent@localhost", s)
    s = RX_HOST.sub("localhost", s)
    s = RX_REPO.sub("/workspace/chess-autoresearch", s)
    s = RX_USER.sub("/home/user", s)
    s = RX_VAR.sub("/tmp", s)
    s = RX_AGY_ENV.sub("[REDACTED_AGY_ENV]", s)
    s = RX_SB.sub(_anon_sb, s)
    return s


def _clamp_cap_and_elapsed(obj: dict) -> None:
    cap = obj.get("outer_seconds_cap")
    assert isinstance(cap, (int, float)) and float(cap) <= MAX_OUTER_SECONDS_CAP, (
        f"Expected outer_seconds_cap <= {MAX_OUTER_SECONDS_CAP}, got {cap!r} for {obj.get('session_name')}"
    )
    elapsed = obj.get("elapsed_s")
    if isinstance(elapsed, (int, float)) and float(elapsed) > MAX_OUTER_SECONDS_CAP:
        obj["elapsed_s"] = MAX_OUTER_SECONDS_CAP


def _clamp_point_time(pt: dict) -> dict:
    out = dict(pt)
    for k in ("wall_min", "t_min"):
        v = out.get(k)
        if isinstance(v, (int, float)) and float(v) > MAX_WALL_MIN:
            out[k] = MAX_WALL_MIN
    return out


def scrub_obj(obj):
    if isinstance(obj, str):
        return redact_str(obj)
    if isinstance(obj, list):
        return [scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {redact_str(k) if isinstance(k, str) else k: scrub_obj(v) for k, v in obj.items()}
    return obj


def rewrite_transcript_url(sid: str, has_transcript: bool) -> str | None:
    if not has_transcript:
        return None
    return f"{HF_DATASET_BASE}/{sid}/transcript.html"


METRIC_KEYS = ("step", "wall_s", "rand_winrate_cum", "entropy", "value_loss")


def downsample_points(points: list[dict], max_points: int = 80) -> list[dict]:
    if len(points) > max_points:
        n = len(points)
        step = (n - 1) / (max_points - 1)
        idxs = sorted({0, n - 1, *(round(i * step) for i in range(max_points))})
        points = [points[i] for i in idxs]
    slim: list[dict] = []
    for p in points:
        row: dict[str, int | float | None] = {}
        for k in METRIC_KEYS:
            if k not in p:
                continue
            v = p[k]
            if k == "step" and isinstance(v, (int, float)):
                row[k] = int(v)
            elif isinstance(v, float):
                row[k] = round(v, 4)
            else:
                row[k] = v
        slim.append(row)
    return slim


def main() -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    sys.path.insert(0, str(REPO_ROOT))
    import dashboard as db  # noqa: PLC0415

    family_by_sid: dict[str, str] = {}
    for fam, sp in SWEEPS:
        for item in json.loads(sp.read_text(encoding="utf-8"))["results"]:
            if item.get("stop_reason") not in EXCLUDED_STOP_REASONS:
                family_by_sid[item["trace_name"]] = fam
    hardened_sids = sorted(family_by_sid.keys())
    assert len(hardened_sids) == 51, f"Expected 51 hardened sessions, got {len(hardened_sids)}"
    sid_set = set(hardened_sids)

    cmp_full = db.build_compare(include_local=False)
    trajs = []
    for t in cmp_full["trajectories"]:
        sid = t.get("session_name")
        if sid not in sid_set:
            continue
        cap = t.get("outer_seconds_cap")
        if isinstance(cap, (int, float)) and float(cap) > MAX_OUTER_SECONDS_CAP:
            continue
        assert t.get("audit_passed") is True, f"Audit failed for {sid}"
        assert isinstance(t.get("verified_elo"), (int, float)), f"Missing verified_elo for {sid}"
        t_copy = dict(t)
        _clamp_cap_and_elapsed(t_copy)
        if isinstance(t_copy.get("training_run"), dict):
            t_copy["training_run"] = _clamp_point_time(t_copy["training_run"])
        t_copy["points"] = [_clamp_point_time(p) for p in (t_copy.get("points") or [])]
        t_copy["transcript_url"] = rewrite_transcript_url(sid, bool(t_copy.get("has_transcript")))
        _annotate_session_meta(t_copy, family_by_sid[sid])
        trajs.append(t_copy)
    assert len(trajs) == 51, f"Expected 51 trajectories in compare, got {len(trajs)}"
    assert sum(int(t.get("runs_count") or 0) for t in trajs) == 598, "Expected 598 total runs in compare"

    compare_payload = {
        "server_time_utc": cmp_full.get("server_time_utc"),
        "data_rev": cmp_full.get("data_rev"),
        "ladder": cmp_full.get("ladder"),
        "trajectories": trajs,
    }

    by_session: dict[str, dict] = {}
    session_summaries: list[dict] = []
    ladder = cmp_full.get("ladder")
    caches_payload: dict[str, dict] = {}
    metrics_payload: dict[str, dict[str, dict]] = {}

    for sid in hardened_sids:
        st = db.build_state(sid)
        sess = dict(st["session"])
        assert sess.get("audit_passed") is True, f"Audit failed for {sid}"
        assert isinstance(sess.get("verified_elo"), (int, float)), f"Missing verified_elo for {sid}"
        _clamp_cap_and_elapsed(sess)
        sess["runs"] = [_clamp_point_time(r) for r in (sess.get("runs") or [])]
        sess["transcript_url"] = rewrite_transcript_url(sid, bool(sess.get("has_transcript")))
        _annotate_session_meta(sess, family_by_sid[sid])
        by_session[sid] = sess

        if not session_summaries:
            for s in st.get("sessions", []):
                if s.get("session_name") in sid_set:
                    cap = s.get("outer_seconds_cap")
                    if isinstance(cap, (int, float)) and float(cap) > MAX_OUTER_SECONDS_CAP:
                        continue
                    s_copy = dict(s)
                    _clamp_cap_and_elapsed(s_copy)
                    s_copy["transcript_url"] = rewrite_transcript_url(
                        s["session_name"], bool(s_copy.get("has_transcript"))
                    )
                    _annotate_session_meta(s_copy, family_by_sid[s["session_name"]])
                    session_summaries.append(s_copy)

        _, cache_data = db.read_session_cache(sid)
        if isinstance(cache_data, dict) and isinstance(cache_data.get("turns"), list):
            cache_data = dict(cache_data)
            cache_data["turns"] = [_clamp_point_time(t) for t in cache_data["turns"]]
        caches_payload[sid] = cache_data

        run_map: dict[str, dict] = {}
        for r in sess.get("runs") or []:
            rid = r.get("run_id")
            if not rid:
                continue
            code, mp = db.read_run_metrics(sid, rid)
            if code == 200 and mp.get("points"):
                run_map[rid] = {"points": downsample_points(mp["points"], max_points=80)}
        metrics_payload[sid] = run_map

    assert len(session_summaries) == 51, f"Expected 51 session summaries, got {len(session_summaries)}"
    assert sum(len(s.get("runs") or []) for s in by_session.values()) == 598, "Expected 598 runs in by_session"

    # Verify strict <= 30m cap & clamping invariants across all exported payloads.
    for t in compare_payload["trajectories"]:
        assert float(t["outer_seconds_cap"]) <= MAX_OUTER_SECONDS_CAP
        assert (t.get("elapsed_s") or 0) <= MAX_OUTER_SECONDS_CAP
        for p in t.get("points") or []:
            assert (p.get("wall_min") or 0) <= MAX_WALL_MIN
            assert (p.get("t_min") or 0) <= MAX_WALL_MIN
    for s in session_summaries:
        assert float(s["outer_seconds_cap"]) <= MAX_OUTER_SECONDS_CAP
        assert (s.get("elapsed_s") or 0) <= MAX_OUTER_SECONDS_CAP
    for s in by_session.values():
        assert float(s["outer_seconds_cap"]) <= MAX_OUTER_SECONDS_CAP
        assert (s.get("elapsed_s") or 0) <= MAX_OUTER_SECONDS_CAP
        for r in s.get("runs") or []:
            assert (r.get("wall_min") or 0) <= MAX_WALL_MIN
            assert (r.get("t_min") or 0) <= MAX_WALL_MIN
    for c in caches_payload.values():
        for turn in (c or {}).get("turns") or []:
            assert (turn.get("wall_min") or 0) <= MAX_WALL_MIN
            assert (turn.get("t_min") or 0) <= MAX_WALL_MIN

    sessions_payload = {
        "ladder": ladder,
        "sessions": session_summaries,
        "by_session": by_session,
    }

    outputs = {
        "compare.json": scrub_obj(compare_payload),
        "sessions.json": scrub_obj(sessions_payload),
        "caches.json": scrub_obj(caches_payload),
        "metrics.json": scrub_obj(metrics_payload),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    for fname, data in outputs.items():
        raw = json.dumps(data, separators=(",", ":"))
        for cname, rx in FAIL_CHECKS.items():
            m = rx.search(raw)
            assert not m, f"PII/leak check {cname!r} triggered in {fname}: {m.group(0)!r}"
        out_path = OUT_DIR / fname
        out_path.write_text(raw, encoding="utf-8")
        total_bytes += len(raw.encode("utf-8"))
        print(f"Wrote {out_path.name}: {len(raw.encode('utf-8')) / 1024:.1f} KB")

    print(f"Total viewer JSON size: {total_bytes / 1024:.1f} KB (sb redacted: {len(sb_map)})")


if __name__ == "__main__":
    main()
