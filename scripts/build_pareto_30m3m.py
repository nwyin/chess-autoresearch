"""Compute unified API pricing, model×harness interactions, and Pareto frontiers across 51 hardened 30m/3m sessions."""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from browse_30m3m import OMITTED_SESSIONS, PRIMARY_MANIFESTS  # noqa: E402

# Unified API-equivalent pricing per 1M tokens: (input, cacheRead, cacheWrite, output).
# Source: @earendil-works/pi-ai provider catalogs (all 51 sessions have peak_ctx_tokens <= 244,960 < 272k long-context cutoff).
API_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-6.3-astra": {"input": 8.0, "cacheRead": 0.4, "cacheWrite": 10.0, "output": 40.0},
    "gpt-6.2-astra": {"input": 8.0, "cacheRead": 0.4, "cacheWrite": 10.0, "output": 40.0},
    "gpt-6-astra": {"input": 10.0, "cacheRead": 1.0, "cacheWrite": 12.5, "output": 50.0},
    "gpt-6.2-sol": {"input": 2.0, "cacheRead": 0.1, "cacheWrite": 2.5, "output": 10.0},
    "gpt-6.1-sol": {"input": 2.0, "cacheRead": 0.1, "cacheWrite": 2.5, "output": 10.0},
    "gemini-4-neon": {"input": 3.0, "cacheRead": 0.15, "cacheWrite": 0.0, "output": 15.0},
    "gemini-4-carbon": {"input": 4.0, "cacheRead": 0.2, "cacheWrite": 0.0, "output": 20.0},
    # DeepSeek-V4.1-Flash off-peak (default; sweep ran 18:25-19:27 UTC); peak = 2x.
    "deepseek-flash": {"input": 0.15, "cacheRead": 0.003, "cacheWrite": 0.0, "output": 0.60},
}
DEEPSEEK_PEAK_PRICING_PER_1M = {"input": 0.30, "cacheRead": 0.006, "cacheWrite": 0.0, "output": 1.20}

MODEL_FAMILY: dict[str, str] = {
    "gpt-6.3-astra": "gpt6",
    "gpt-6.2-astra": "gpt6",
    "gpt-6-astra": "gpt6",
    "gpt-6.2-sol": "gpt6",
    "gpt-6.1-sol": "gpt6",
    "gemini-4-neon": "gem4",
    "gemini-4-carbon": "gem4",
    "deepseek-flash": "deepseek",
}


def normalize_model(raw: str) -> str:
    name = (
        raw.replace("openai-codex/", "")
        .replace("openrouter/google/", "")
        .replace("google-ai-ultra/", "")
        .replace("deepseek/", "")
    )
    if name.endswith("-high"):
        name = name[:-5]
    return name


def calc_cost_usd(usage: dict, price: dict[str, float]) -> float:
    return (
        int(usage.get("input") or 0) * price["input"]
        + int(usage.get("cacheRead") or 0) * price["cacheRead"]
        + int(usage.get("cacheWrite") or 0) * price["cacheWrite"]
        + int(usage.get("output") or 0) * price["output"]
    ) / 1_000_000.0


def compute_pareto(cells: list[dict], x_key: str) -> list[dict]:
    ordered = sorted(cells, key=lambda c: (float(c[x_key]), -float(c["elo_mean"])))
    front: list[dict] = []
    best_elo = -float("inf")
    for cell in ordered:
        if float(cell["elo_mean"]) > best_elo:
            front.append(cell)
            best_elo = float(cell["elo_mean"])
    return front


def _cell_stats(vals: list[float]) -> dict:
    n = len(vals)
    mean = sum(vals) / n
    sd = statistics.stdev(vals) if n >= 2 else 0.0
    return {"mean": mean, "sd": sd, "min": min(vals), "max": max(vals), "vals": vals}


def main() -> None:
    traces_root = REPO_ROOT / "traces"
    seen_sessions: set[str] = set()
    sessions: list[dict] = []

    for family, rep_hint, mf in PRIMARY_MANIFESTS:
        manifest = json.loads((traces_root / mf).read_text(encoding="utf-8"))
        for r in manifest.get("results") or []:
            tname = r.get("trace_name")
            if not tname or tname in OMITTED_SESSIONS:
                continue
            assert tname not in seen_sessions, f"Duplicate canonical session: {tname}"
            seen_sessions.add(tname)

            s = json.loads((traces_root / tname / "summary.json").read_text(encoding="utf-8"))
            audit = s.get("audit") or {}
            ind = s.get("independent_eval") or {}
            assert audit.get("passed") is True, f"Audit failed for {tname}"
            assert "error" not in ind and isinstance(ind.get("elo"), (int, float)), f"Missing ind eval for {tname}"
            verified_elo = float(ind["elo"])

            model = normalize_model(s["model"])
            harness = s["harness"]
            assert model in API_PRICING_PER_1M, f"Missing pricing for {model}"

            u = (s.get("pi_stats") or {}).get("usage") or {}
            cs = (s.get("pi_stats") or {}).get("cache_summary") or {}
            peak_ctx = int(cs.get("peak_ctx_tokens") or 0)
            assert peak_ctx < 272_000, f"Unexpected >272k peak_ctx={peak_ctx} in {tname}"

            inp = int(u.get("input") or 0)
            cr = int(u.get("cacheRead") or 0)
            cw = int(u.get("cacheWrite") or 0)
            out = int(u.get("output") or 0)
            reas = int(u.get("reasoning") or 0)
            tot = int(u.get("totalTokens") or (inp + cr + cw + out))
            reported_cost = float(u.get("cost_total") or 0.0)

            api_cost_offpeak = calc_cost_usd(u, API_PRICING_PER_1M[model])
            api_cost_peak = (
                calc_cost_usd(u, DEEPSEEK_PEAK_PRICING_PER_1M)
                if model == "deepseek-flash"
                else api_cost_offpeak
            )

            # Verify formula agrees with @earendil-works/pi-ai metered billing where present
            if reported_cost > 0 and model != "deepseek-flash" and "openrouter" not in s["model"]:
                assert abs(reported_cost - api_cost_offpeak) <= 0.01, (
                    f"Pricing mismatch for {tname}: reported={reported_cost}, computed={api_cost_offpeak}"
                )

            best = s.get("best_run") or {}
            rep_idx = r.get("repeat")
            rep_label = f"r{rep_idx}" if isinstance(rep_idx, int) else rep_hint

            sessions.append(
                {
                    "session_name": tname,
                    "family": MODEL_FAMILY[model],
                    "model": model,
                    "raw_model": s["model"],
                    "harness": harness,
                    "replicate": rep_label,
                    "verified_elo": round(verified_elo, 1),
                    "elo_ci95": ind.get("elo_ci95"),
                    "param_count": ind.get("param_count"),
                    "best_run_id": best.get("run_id"),
                    "runs_count": len(s.get("runs") or []),
                    "wall_seconds": s.get("wall_seconds"),
                    "input_tokens": inp,
                    "cache_read_tokens": cr,
                    "cache_write_tokens": cw,
                    "output_tokens": out,
                    "reasoning_tokens": reas,
                    "total_tokens": tot,
                    "cache_hit_pct": cs.get("cache_hit_pct"),
                    "peak_ctx_tokens": peak_ctx,
                    "llm_calls": int(cs.get("llm_calls") or 0),
                    "reported_cost_usd": round(reported_cost, 4),
                    "api_cost_usd": round(api_cost_offpeak, 4),
                    "api_cost_peak_usd": round(api_cost_peak, 4),
                }
            )

    assert len(sessions) == 51, f"Expected 51 canonical sessions, got {len(sessions)}"

    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in sessions:
        grouped.setdefault((row["model"], row["harness"]), []).append(row)

    cells: list[dict] = []
    for (model, harness), items in sorted(grouped.items()):
        elo_st = _cell_stats([x["verified_elo"] for x in items])
        tok_st = _cell_stats([float(x["total_tokens"]) for x in items])
        cost_st = _cell_stats([x["api_cost_usd"] for x in items])
        cost_pk_st = _cell_stats([x["api_cost_peak_usd"] for x in items])
        calls_st = _cell_stats([float(x["llm_calls"]) for x in items])
        runs_st = _cell_stats([float(x["runs_count"]) for x in items])
        hit_vals = [float(x["cache_hit_pct"]) for x in items if isinstance(x["cache_hit_pct"], (int, float))]
        cells.append(
            {
                "id": f"{model}::{harness}",
                "model": model,
                "family": MODEL_FAMILY[model],
                "harness": harness,
                "n": len(items),
                "elo_mean": round(elo_st["mean"], 2),
                "elo_sd": round(elo_st["sd"], 2),
                "elo_min": round(elo_st["min"], 1),
                "elo_max": round(elo_st["max"], 1),
                "tokens_mean": round(tok_st["mean"], 0),
                "tokens_sd": round(tok_st["sd"], 0),
                "tokens_m_mean": round(tok_st["mean"] / 1e6, 3),
                "api_cost_usd_mean": round(cost_st["mean"], 4),
                "api_cost_usd_sd": round(cost_st["sd"], 4),
                "api_cost_peak_usd_mean": round(cost_pk_st["mean"], 4),
                "calls_mean": round(calls_st["mean"], 1),
                "runs_mean": round(runs_st["mean"], 1),
                "cache_hit_pct_mean": round(sum(hit_vals) / len(hit_vals), 2) if hit_vals else None,
                "sessions": [x["session_name"] for x in items],
            }
        )

    assert len(cells) == 24, f"Expected 24 model×harness cells, got {len(cells)}"

    cost_front_offpeak = compute_pareto(cells, "api_cost_usd_mean")
    cost_front_peak = compute_pareto(cells, "api_cost_peak_usd_mean")
    token_front = compute_pareto(cells, "tokens_mean")

    cost_offpeak_ids = {c["id"] for c in cost_front_offpeak}
    cost_peak_ids = {c["id"] for c in cost_front_peak}
    token_ids = {c["id"] for c in token_front}

    for c in cells:
        c["on_cost_pareto_offpeak"] = c["id"] in cost_offpeak_ids
        c["on_cost_pareto_peak"] = c["id"] in cost_peak_ids
        c["on_token_pareto"] = c["id"] in token_ids

    # Build model × harness interaction table (relative to freehand baseline)
    model_order = [
        "gpt-6.3-astra",
        "gpt-6.2-astra",
        "gpt-6-astra",
        "gpt-6.2-sol",
        "gpt-6.1-sol",
        "gemini-4-neon",
        "deepseek-flash",
        "gemini-4-carbon",
    ]
    interactions: list[dict] = []
    by_model = {m: {c["harness"]: c for c in cells if c["model"] == m} for m in model_order}
    for m in model_order:
        hmap = by_model[m]
        fh = hmap.get("freehand")
        entry = {"model": m, "family": MODEL_FAMILY[m], "harnesses": {}}
        for h in ("freehand", "pi", "codex", "agy"):
            c = hmap.get(h)
            if c is None:
                continue
            row = {
                "n": c["n"],
                "elo_mean": c["elo_mean"],
                "elo_sd": c["elo_sd"],
                "tokens_m": c["tokens_m_mean"],
                "api_cost_usd": c["api_cost_usd_mean"],
                "api_cost_peak_usd": c["api_cost_peak_usd_mean"],
                "calls_mean": c["calls_mean"],
                "runs_mean": c["runs_mean"],
                "on_cost_pareto": c["on_cost_pareto_offpeak"],
                "on_token_pareto": c["on_token_pareto"],
            }
            if fh is not None:
                row["elo_delta_vs_freehand"] = round(c["elo_mean"] - fh["elo_mean"], 2)
                row["tokens_ratio_vs_freehand"] = round(c["tokens_mean"] / fh["tokens_mean"], 3)
                row["cost_ratio_vs_freehand"] = round(c["api_cost_usd_mean"] / fh["api_cost_usd_mean"], 3)
            entry["harnesses"][h] = row
        interactions.append(entry)

    payload = {
        "schema_version": 1,
        "sessions_count": len(sessions),
        "cells_count": len(cells),
        "models_count": len(model_order),
        "pricing_per_1m_tokens": API_PRICING_PER_1M,
        "deepseek_peak_pricing_per_1m_tokens": DEEPSEEK_PEAK_PRICING_PER_1M,
        "sessions": sessions,
        "cells": cells,
        "pareto_frontiers": {
            "cost_offpeak": [c["id"] for c in cost_front_offpeak],
            "cost_peak": [c["id"] for c in cost_front_peak],
            "tokens": [c["id"] for c in token_front],
        },
        "model_harness_interactions": interactions,
    }

    out_path = REPO_ROOT / "results" / "pareto_30m3m.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(sessions)} sessions, {len(cells)} cells)")

    print("\n=== COST PARETO FRONTIER (DeepSeek off-peak) ===")
    for c in cost_front_offpeak:
        print(f"  {c['model']:16s} {c['harness']:9s} Elo={c['elo_mean']:6.1f} Cost=${c['api_cost_usd_mean']:6.3f} Tok={c['tokens_m_mean']:5.2f}M")

    print("\n=== TOKEN PARETO FRONTIER ===")
    for c in token_front:
        print(f"  {c['model']:16s} {c['harness']:9s} Elo={c['elo_mean']:6.1f} Tok={c['tokens_m_mean']:5.2f}M Cost=${c['api_cost_usd_mean']:6.3f}")


if __name__ == "__main__":
    main()
