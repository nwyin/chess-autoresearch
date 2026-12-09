"""Evaluate a pure 1-forward-pass PolicyNet against 8x8 chess opponents and calibrated Elo."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from engine.elo import DEFAULT_LADDER_PATH, estimate_elo, load_ladder
from engine.env import (
    STATUS_BLACK_WIN,
    STATUS_NAMES,
    STATUS_ONGOING,
    STATUS_WHITE_WIN,
    BatchEnv,
    generate_2ply_openings,
)
from engine.stockfish import StockfishPool, find_stockfish
from model import PolicyNet, count_params, get_device, load_weights


def _count_params(model: PolicyNet) -> int:
    return count_params(model)


def _load_weights(model: PolicyNet, path: str, device: torch.device | str | None = None) -> None:
    load_weights(model, path, device=device)


def parse_opponent(name: str) -> tuple[str, int, int, float]:
    if name in ("random", "greedy-1ply"):
        return name, 0, 0, 0.0
    m = re.fullmatch(r"greedy-e(\d+)", name)
    if m:
        pct = int(m.group(1))
        if not (0 < pct < 100):
            raise ValueError(f"Epsilon percentage must be in (0, 100), got {pct}")
        return "greedy-1ply", 0, 0, pct / 100.0
    m = re.fullmatch(r"ab-d(\d+)", name)
    if m:
        depth = int(m.group(1))
        if depth < 1:
            raise ValueError(f"Invalid alpha-beta depth in opponent {name!r}")
        return "ab", depth, 0, 0.0
    m = re.fullmatch(r"ab-d(\d+)-e(\d+)", name)
    if m:
        depth, pct = int(m.group(1)), int(m.group(2))
        if depth < 1 or not (0 < pct < 100):
            raise ValueError(f"Invalid alpha-beta epsilon spec {name!r}")
        return "ab", depth, 0, pct / 100.0
    m = re.fullmatch(r"ab-n(\d+)", name)
    if m:
        nodes = int(m.group(1))
        if nodes < 1:
            raise ValueError(f"Invalid alpha-beta node budget in opponent {name!r}")
        return "ab", 16, nodes, 0.0
    m = re.fullmatch(r"ab-d(\d+)-n(\d+)", name)
    if m:
        depth, nodes = int(m.group(1)), int(m.group(2))
        if depth < 1 or nodes < 1:
            raise ValueError(f"Invalid alpha-beta spec in opponent {name!r}")
        return "ab", depth, nodes, 0.0
    m = re.fullmatch(r"sf-d(\d+)", name)
    if m:
        depth = int(m.group(1))
        if depth < 1:
            raise ValueError(f"Invalid Stockfish depth in opponent {name!r}")
        return "sf_depth", depth, 0, 0.0
    m = re.fullmatch(r"sf-n(\d+)", name)
    if m:
        nodes = int(m.group(1))
        if nodes < 1:
            raise ValueError(f"Invalid Stockfish node budget in opponent {name!r}")
        return "sf_nodes", 0, nodes, 0.0
    m = re.fullmatch(r"sf-elo(\d+)", name)
    if m:
        elo = int(m.group(1))
        if not (1320 <= elo <= 3190):
            raise ValueError(f"Stockfish UCI_Elo must be in [1320, 3190], got {elo}")
        return "sf_elo", elo, 15, 0.0
    raise ValueError(
        f"Unknown opponent {name!r}; expected random, greedy-1ply, greedy-e<PCT>, "
        "ab-d<K>, ab-d<K>-e<PCT>, ab-n<N>, ab-d<K>-n<N>, sf-d<K>, sf-n<N>, or sf-elo<1320..3190>"
    )


def _select_engine_actions(
    env: BatchEnv,
    spec: tuple[str, int, int, float],
    mask: np.ndarray,
    opp_rng: np.random.Generator,
    sf_pool: StockfishPool | None = None,
) -> np.ndarray:
    kind, arg1, arg2, eps = spec
    if kind == "random":
        return env.random_actions()
    if kind == "greedy-1ply":
        base = env.greedy_actions()
    elif kind == "ab":
        base = env.ab_actions(depth=arg1, max_nodes=arg2, mask=mask)
    elif kind == "sf_depth":
        assert sf_pool is not None
        base = sf_pool.batch_actions(env, mask, depth=arg1)
    elif kind == "sf_nodes":
        assert sf_pool is not None
        base = sf_pool.batch_actions(env, mask, nodes=arg2)
    else:
        assert sf_pool is not None
        base = sf_pool.batch_actions(env, mask, movetime_ms=arg2)

    if eps > 0.0:
        rand_act = env.random_actions()
        use_rand = opp_rng.random(env.batch_size) < eps
        return np.where(use_rand, rand_act, base)
    return base


def _score_games(
    final_status: np.ndarray,
    seat_a: np.ndarray,
    n_games: int,
) -> tuple[int, int, int, dict[str, int]]:
    wins = draws = losses = 0
    term_counts: dict[str, int] = {}
    for i in range(n_games):
        st = int(final_status[i])
        st_name = STATUS_NAMES[st]
        term_counts[st_name] = term_counts.get(st_name, 0) + 1
        sa = int(seat_a[i])
        if st == STATUS_WHITE_WIN:
            if sa == 0:
                wins += 1
            else:
                losses += 1
        elif st == STATUS_BLACK_WIN:
            if sa == 1:
                wins += 1
            else:
                losses += 1
        else:
            draws += 1
    return wins, draws, losses, term_counts


def run_engine_match(
    side_a: str,
    side_b: str,
    ply1: np.ndarray,
    ply2: np.ndarray,
    max_ply: int = 200,
    seed: int = 123,
) -> dict:
    """Run a deterministic color-paired match between two engine specs."""
    spec_a = parse_opponent(side_a)
    spec_b = parse_opponent(side_b)
    n_openings = int(ply1.size)
    n_games = 2 * n_openings
    p1_paired = np.concatenate([ply1, ply1])
    p2_paired = np.concatenate([ply2, ply2])
    seat_a = np.concatenate(
        [np.zeros(n_openings, dtype=np.int8), np.ones(n_openings, dtype=np.int8)]
    )

    pools: dict[str, StockfishPool] = {}
    for label, (kind, arg1, _, _) in ((side_a, spec_a), (side_b, spec_b)):
        if kind.startswith("sf_") and label not in pools:
            pools[label] = StockfishPool(elo=arg1 if kind == "sf_elo" else None)

    rng_a = np.random.default_rng(seed + 10007)
    rng_b = np.random.default_rng(seed + 20011)
    env = BatchEnv(batch_size=n_games, max_ply=max_ply, seed=seed)
    t0 = time.perf_counter()
    try:
        env.reset_openings(p1_paired, p2_paired)
        while True:
            _, _, stm_np, status_np = env.observe()
            active = status_np == STATUS_ONGOING
            if not np.any(active):
                break
            need_a = active & (stm_np == seat_a)
            need_b = active & (stm_np != seat_a)
            acts = np.zeros((n_games,), dtype=np.int32)
            if np.any(need_a):
                acts = np.where(
                    need_a,
                    _select_engine_actions(env, spec_a, need_a, rng_a, pools.get(side_a)),
                    acts,
                )
            if np.any(need_b):
                acts = np.where(
                    need_b,
                    _select_engine_actions(env, spec_b, need_b, rng_b, pools.get(side_b)),
                    acts,
                )
            env.step(acts)
        _, _, _, final_status = env.observe()
    finally:
        for pool in pools.values():
            pool.close()
        env.close()
    dt = time.perf_counter() - t0

    wins, draws, losses, term_counts = _score_games(final_status, seat_a, n_games)
    score_pts = wins + 0.5 * draws
    return {
        "side_a": side_a,
        "side_b": side_b,
        "games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_points": score_pts,
        "score": round(100.0 * score_pts / n_games, 2),
        "seconds": round(dt, 3),
        "terminations": term_counts,
    }


def play_match(
    policy: PolicyNet,
    opponent: str,
    ply1: np.ndarray,
    ply2: np.ndarray,
    max_ply: int = 200,
    seed: int = 123,
) -> dict:
    spec = parse_opponent(opponent)
    opp_kind, arg1, _, _ = spec
    n_openings = int(ply1.size)
    n_games = 2 * n_openings

    # First half: policy plays White (0); second half: policy plays Black (1)
    p1_paired = np.concatenate([ply1, ply1])
    p2_paired = np.concatenate([ply2, ply2])
    policy_seat = np.concatenate(
        [np.zeros(n_openings, dtype=np.int8), np.ones(n_openings, dtype=np.int8)]
    )

    env = BatchEnv(batch_size=n_games, max_ply=max_ply, seed=seed)
    sf_pool: StockfishPool | None = None
    if opp_kind.startswith("sf_"):
        sf_pool = StockfishPool(elo=arg1 if opp_kind == "sf_elo" else None)
    opp_rng = np.random.default_rng(seed + 10007)

    move_histories: list[list[int]] = [[int(p1_paired[i]), int(p2_paired[i])] for i in range(n_games)]
    plies = np.full((n_games,), 2, dtype=np.int32)

    fwd_time_s = 0.0
    fwd_moves = 0
    device = next(policy.parameters()).device

    try:
        policy.eval()
        env.reset_openings(p1_paired, p2_paired)
        while True:
            obs_np, mask_np, stm_np, status_np = env.observe()
            active = status_np == STATUS_ONGOING
            if not np.any(active):
                break

            need_policy = active & (stm_np == policy_seat)
            need_opp = active & (stm_np != policy_seat)
            actions = np.zeros((n_games,), dtype=np.int32)

            if np.any(need_policy):
                idx = np.flatnonzero(need_policy)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    obs_t = torch.from_numpy(obs_np[idx]).to(device)
                    mask_t = torch.from_numpy(mask_np[idx].astype(bool)).to(device)
                    logits = policy(obs_t)
                    masked = logits.masked_fill(~mask_t, -1e9)
                    pol_act = masked.argmax(dim=-1)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                fwd_time_s += time.perf_counter() - t0
                fwd_moves += int(idx.size)

                pol_np = pol_act.cpu().numpy().astype(np.int32)
                for pos, i in enumerate(idx):
                    a = int(pol_np[pos])
                    assert mask_np[i, a] == 1, f"Illegal policy move {a} in game {i}"
                    actions[i] = a

            if np.any(need_opp):
                opp_act = _select_engine_actions(env, spec, need_opp, opp_rng, sf_pool)
                actions = np.where(need_opp, opp_act, actions)

            for i in np.flatnonzero(active):
                move_histories[i].append(int(actions[i]))
                plies[i] += 1

            env.step(actions)

        _, _, _, final_status = env.observe()
    finally:
        if sf_pool is not None:
            sf_pool.close()
        env.close()

    wins, draws, losses, term_counts = _score_games(final_status, policy_seat, n_games)
    games_raw = []
    for i in range(n_games):
        st = int(final_status[i])
        st_name = STATUS_NAMES[st]
        seat = int(policy_seat[i])
        if st == STATUS_WHITE_WIN:
            outcome = 1.0 if seat == 0 else 0.0
        elif st == STATUS_BLACK_WIN:
            outcome = 1.0 if seat == 1 else 0.0
        else:
            outcome = 0.5
        games_raw.append(
            {
                "game_id": i,
                "opening_id": i % n_openings,
                "policy_seat": "white" if seat == 0 else "black",
                "outcome": outcome,
                "status": st_name,
                "plies": int(plies[i]),
                "moves": move_histories[i],
            }
        )

    score = 100.0 * (wins + 0.5 * draws) / n_games
    return {
        "opponent": opponent,
        "games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": round(score, 2),
        "avg_plies": round(float(np.mean(plies)), 2),
        "ms_per_move": round(1000.0 * fwd_time_s / max(fwd_moves, 1), 4),
        "terminations": term_counts,
        "games_raw": games_raw,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 1-fwd PolicyNet vs calibrated Elo ladder")
    parser.add_argument("--run-dir", type=str, default=None, help="Run directory containing config.json + weights.safetensors")
    parser.add_argument("--weights", type=str, default=None, help="Path to weights.safetensors, or 'none' for random init")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--opponents",
        type=str,
        default="ladder",
        help="'ladder' for calibrated 9-rung gauntlet, or comma-separated opponent specs",
    )
    parser.add_argument("--openings", type=int, default=50, help="Number of 2-ply openings (each played as W and B)")
    parser.add_argument("--opening-split", choices=["search", "holdout", "all"], default="search")
    parser.add_argument("--max-ply", type=int, default=200)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if (
        os.environ.get("CHESS_AR_AGENT_SESSION") == "1"
        and os.environ.get("CHESS_AR_ALLOW_HOLDOUT") != "1"
        and args.opening_split != "search"
    ):
        print(
            f"Autoresearch guard: --opening-split {args.opening_split!r} is reserved for post-session "
            "independent verification; use --opening-split search.",
            file=sys.stderr,
        )
        sys.exit(2)

    ladder_ratings: dict[str, float] = {}
    if args.opponents.strip() == "ladder":
        ladder = load_ladder()
        opponents = list(ladder["gauntlet"])
        ladder_ratings = {k: float(v) for k, v in ladder["ratings"].items()}
        if find_stockfish() is None:
            skipped = [o for o in opponents if o.startswith("sf-")]
            if skipped:
                print(f"[WARN] stockfish not found on PATH; skipping {skipped}")
                opponents = [o for o in opponents if not o.startswith("sf-")]
    else:
        opponents = [o.strip() for o in args.opponents.split(",") if o.strip()]
        if DEFAULT_LADDER_PATH.exists():
            ladder = load_ladder()
            ladder_ratings = {k: float(v) for k, v in ladder["ratings"].items()}

    assert opponents, "Must specify at least one opponent"
    for opp in opponents:
        parse_opponent(opp)

    cfg_path = Path(args.config) if args.config else (
        Path(args.run_dir) / "config.json" if args.run_dir else Path("config.json")
    )
    cfg = json.loads(cfg_path.read_text())

    device = get_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    policy = PolicyNet(channels=int(cfg["channels"]), num_blocks=int(cfg["num_blocks"])).to(device)
    weights_spec = args.weights
    if weights_spec is None and args.run_dir:
        weights_spec = str(Path(args.run_dir) / "weights.safetensors")
    if weights_spec and weights_spec != "none":
        _load_weights(policy, weights_spec, device=device)
    policy.eval()

    ply1, ply2 = generate_2ply_openings()
    perm = np.random.default_rng(0).permutation(ply1.size)
    if args.opening_split == "search":
        pool = perm[:200]
    elif args.opening_split == "holdout":
        pool = perm[200:]
    else:
        pool = perm
    n_op = min(int(args.openings), int(pool.size))
    sel = pool[:n_op]
    ply1, ply2 = ply1[sel], ply2[sel]

    results = {}
    elo_matches: list[tuple[float, float, int]] = []
    for opp in opponents:
        res = play_match(policy, opp, ply1, ply2, max_ply=int(args.max_ply), seed=int(args.seed))
        results[opp] = res
        anc_str = f"({ladder_ratings[opp]:6.1f})" if opp in ladder_ratings else "        "
        print(
            f"vs {opp:<11s} {anc_str} | games={res['games']:3d} "
            f"W/D/L={res['wins']:3d}/{res['draws']:3d}/{res['losses']:3d} "
            f"score={res['score']:5.2f} avg_ply={res['avg_plies']:5.1f} ms/move={res['ms_per_move']:.4f}"
        )
        if opp in ladder_ratings:
            score_pts = float(res["wins"]) + 0.5 * float(res["draws"])
            elo_matches.append((ladder_ratings[opp], score_pts, int(res["games"])))

    headline = round(float(np.mean([r["score"] for r in results.values()])), 2)
    elo_info = estimate_elo(elo_matches) if elo_matches else None
    param_count = _count_params(policy)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "opening_split": args.opening_split,
        "openings": int(sel.size),
        "opponents": opponents,
        "seed": int(args.seed),
        "weights": weights_spec or "none",
        "param_count": param_count,
        "elo": elo_info["elo"] if elo_info else None,
        "elo_se": elo_info["se"] if elo_info else None,
        "elo_ci95": elo_info["ci95"] if elo_info else None,
        "ladder_anchors": {opp: ladder_ratings[opp] for opp in opponents if opp in ladder_ratings},
        "headline_score": headline,
        "results": results,
    }
    if elo_info:
        print(
            f"elo={elo_info['elo']:.1f} +/- {elo_info['ci95_half']:.1f} "
            f"(95% CI: [{elo_info['ci95'][0]:.1f}, {elo_info['ci95'][1]:.1f}]) | "
            f"games={elo_info['games']} | headline_score={headline:.2f} | params={param_count:,}"
        )
    else:
        print(f"headline_score={headline:.2f} params={param_count:,}")

    if args.out:
        out_path = Path(args.out)
    elif args.run_dir:
        out_dir = Path(args.run_dir)
        out_path = out_dir / "eval.json"
        idx = 1
        while out_path.exists():
            out_path = out_dir / f"eval_{idx}.json"
            idx += 1
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = Path("runs") / f"eval_{stamp}.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
