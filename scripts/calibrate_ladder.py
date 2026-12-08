"""Calibrate and freeze the 9-rung Elo ladder into engine/ladder.json."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.elo import DEFAULT_LADDER_PATH, expected_score, fit_ladder_elo  # noqa: E402
from engine.env import generate_2ply_openings  # noqa: E402
from engine.stockfish import find_stockfish  # noqa: E402
from eval import run_engine_match  # noqa: E402

GAUNTLET = [
    "random",
    "greedy-e60",
    "greedy-e30",
    "greedy-1ply",
    "ab-d1-e25",
    "ab-d1",
    "ab-d2",
    "ab-d3",
    "sf-n1000",
]

ANCHOR_TARGETS = {
    "sf-elo1320": 1320.0,
    "sf-elo1600": 1600.0,
    "sf-elo1900": 1900.0,
}


def main() -> None:
    assert find_stockfish() is not None, "Stockfish binary required on PATH to calibrate ladder"

    ply1, ply2 = generate_2ply_openings()
    perm = np.random.default_rng(0).permutation(ply1.size)
    p1_100, p2_100 = ply1[perm[:100]], ply2[perm[:100]]
    p1_50, p2_50 = ply1[perm[:50]], ply2[perm[:50]]

    c99_rungs = GAUNTLET[:-1]
    pairs: list[tuple[str, str, int]] = []
    for i in range(len(c99_rungs)):
        if i + 1 < len(c99_rungs):
            pairs.append((c99_rungs[i + 1], c99_rungs[i], 100))
        if i + 2 < len(c99_rungs):
            pairs.append((c99_rungs[i + 2], c99_rungs[i], 100))

    sf_pairs = [
        ("sf-elo1320", "greedy-1ply"),
        ("sf-elo1320", "ab-d1-e25"),
        ("sf-elo1320", "ab-d1"),
        ("sf-elo1320", "ab-d2"),
        ("sf-elo1600", "ab-d1"),
        ("sf-elo1600", "ab-d2"),
        ("sf-elo1600", "ab-d3"),
        ("sf-elo1600", "sf-elo1320"),
        ("sf-elo1900", "ab-d2"),
        ("sf-elo1900", "ab-d3"),
        ("sf-elo1900", "sf-elo1600"),
        ("sf-n1000", "ab-d2"),
        ("sf-n1000", "ab-d3"),
        ("sf-n1000", "sf-elo1900"),
    ]
    for a, b in sf_pairs:
        pairs.append((a, b, 50))

    all_names = list(GAUNTLET) + list(ANCHOR_TARGETS.keys())
    pair_results: list[tuple[str, str, float, int]] = []
    match_records: list[dict] = []

    t0 = time.perf_counter()
    for idx, (side_a, side_b, n_op) in enumerate(pairs):
        p1 = p1_100 if n_op == 100 else p1_50
        p2 = p2_100 if n_op == 100 else p2_50
        res = run_engine_match(side_a, side_b, p1, p2, max_ply=200, seed=500 + idx)
        pair_results.append((side_a, side_b, float(res["score_points"]), int(res["games"])))
        match_records.append(res)
        print(
            f"[{idx + 1:2d}/{len(pairs)}] {side_a:<11s} vs {side_b:<11s} | "
            f"{res['games']:3d}g score={res['score']:5.2f} "
            f"({res['wins']}/{res['draws']}/{res['losses']}) {res['seconds']:.2f}s"
        )

    ratings = fit_ladder_elo(all_names, pair_results, ANCHOR_TARGETS)
    elapsed = time.perf_counter() - t0

    print(f"\nCalibrated ratings in {elapsed:.1f}s:")
    for name in all_names:
        tag = f" (target {ANCHOR_TARGETS[name]:.0f})" if name in ANCHOR_TARGETS else ""
        print(f"  {name:<12s}: {ratings[name]:7.1f}{tag}")

    for i in range(len(GAUNTLET) - 1):
        a, b = GAUNTLET[i], GAUNTLET[i + 1]
        assert ratings[a] < ratings[b], f"Non-monotonic ladder: {a}={ratings[a]} >= {b}={ratings[b]}"

    print("\nFit residuals (observed - predicted %):")
    for rec in match_records:
        a, b = rec["side_a"], rec["side_b"]
        pred = 100.0 * expected_score(ratings[a], ratings[b])
        obs = float(rec["score"])
        print(f"  {a:<11s} vs {b:<11s}: obs={obs:5.1f}% pred={pred:5.1f}% diff={obs - pred:+5.1f}%")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scale": "Stockfish UCI_Elo anchored Bradley-Terry MLE",
        "gauntlet": GAUNTLET,
        "calibration_anchors": list(ANCHOR_TARGETS.keys()),
        "anchor_targets": ANCHOR_TARGETS,
        "ratings": ratings,
        "matches": match_records,
    }
    DEFAULT_LADDER_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {DEFAULT_LADDER_PATH}")


if __name__ == "__main__":
    main()
