"""Bradley-Terry / Elo MLE calibration and rating estimation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ELO_SCALE = 400.0
LN10_OVER_400 = math.log(10.0) / ELO_SCALE
DEFAULT_LADDER_PATH = Path(__file__).resolve().parent / "ladder.json"


def expected_score(r_a: float, r_b: float) -> float:
    """Standard logistic Elo expected score for A against B."""
    diff = (r_b - r_a) / ELO_SCALE
    if diff > 50.0:
        return 0.0
    if diff < -50.0:
        return 1.0
    return 1.0 / (1.0 + math.pow(10.0, diff))


def estimate_elo(
    matches: list[tuple[float, float, int]],
    prior_std: float = 800.0,
) -> dict:
    """1D damped Newton-Raphson MLE for a policy against fixed-Elo anchors.

    Args:
        matches: Sequence of (anchor_elo, score_points, n_games) where
            score_points = wins + 0.5 * draws.
        prior_std: Weak Gaussian prior std (Elo) keeping extreme 0%/100% scores finite.
    """
    assert matches, "Need at least one match to estimate Elo"
    total_games = sum(int(n) for _, _, n in matches)
    assert total_games > 0, "Total games must be positive"
    assert prior_std > 0.0

    mu0 = sum(float(r) * int(n) for r, _, n in matches) / float(total_games)
    inv_var = 1.0 / (prior_std * prior_std)
    k = LN10_OVER_400

    r = mu0
    hess = -inv_var
    for _ in range(100):
        grad = -(r - mu0) * inv_var
        hess = -inv_var
        for anchor_r, score, n in matches:
            assert n > 0
            p = expected_score(r, float(anchor_r))
            grad += k * (float(score) - float(n) * p)
            hess -= (k * k) * float(n) * p * (1.0 - p)
        delta = -grad / hess
        if delta > 200.0:
            delta = 200.0
        elif delta < -200.0:
            delta = -200.0
        r += delta
        if abs(delta) < 1e-6:
            break

    se = 1.0 / math.sqrt(-hess)
    ci_half = 1.96 * se
    return {
        "elo": round(r, 1),
        "se": round(se, 1),
        "ci95_half": round(ci_half, 1),
        "ci95": [round(r - ci_half, 1), round(r + ci_half, 1)],
        "games": total_games,
    }


def fit_ladder_elo(
    names: list[str],
    pair_results: list[tuple[str, str, float, int]],
    anchor_targets: dict[str, float],
) -> dict[str, float]:
    """Fit joint Bradley-Terry MLE ratings across all players and align to anchors."""
    assert len(names) >= 2
    assert pair_results, "Need pairwise match results"
    assert anchor_targets, "Need at least one anchor target to fix the Elo offset"

    idx = {nm: i for i, nm in enumerate(names)}
    for nm in anchor_targets:
        assert nm in idx, f"Anchor {nm!r} missing from names"

    n_players = len(names)
    k = LN10_OVER_400
    r = np.zeros((n_players,), dtype=np.float64)
    ridge = 1e-6

    for _ in range(100):
        g = -ridge * r
        info = np.eye(n_players, dtype=np.float64) * ridge
        for a, b, score_a, n_games in pair_results:
            ia, ib = idx[a], idx[b]
            assert ia != ib and n_games > 0
            p = expected_score(float(r[ia]), float(r[ib]))
            diff_s = float(score_a) - float(n_games) * p
            g[ia] += k * diff_s
            g[ib] -= k * diff_s
            w = (k * k) * float(n_games) * p * (1.0 - p)
            info[ia, ia] += w
            info[ib, ib] += w
            info[ia, ib] -= w
            info[ib, ia] -= w

        step = np.linalg.solve(info, g)
        max_step = float(np.max(np.abs(step)))
        if max_step > 200.0:
            step = step * (200.0 / max_step)
        r += step
        r -= float(np.mean(r))
        if max_step < 1e-6:
            break

    shift = float(np.mean([float(anchor_targets[nm]) - float(r[idx[nm]]) for nm in anchor_targets]))
    r += shift
    return {nm: round(float(r[idx[nm]]), 1) for nm in names}


def load_ladder(path: Path | None = None) -> dict:
    """Load the frozen calibrated ladder metadata from engine/ladder.json."""
    target = path or DEFAULT_LADDER_PATH
    assert target.exists(), f"Missing calibrated ladder file: {target}"
    return json.loads(target.read_text())
