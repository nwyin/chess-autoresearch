"""Live end-to-end verification for 8x8 FIDE rules, speed, Stockfish, MLX train/eval, and trace backup."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine import BatchEnv, StockfishPool, find_stockfish, generate_2ply_openings, perft, perft_fen  # noqa: E402
from engine.env import STATUS_BLACK_WIN, STATUS_ONGOING, STATUS_WHITE_WIN  # noqa: E402
from eval import parse_opponent  # noqa: E402
from scripts.backup_trace import archive_trace  # noqa: E402


def _permuted_openings(count: int) -> tuple[np.ndarray, np.ndarray]:
    ply1, ply2 = generate_2ply_openings()
    assert ply1.size == 400
    perm = np.random.default_rng(0).permutation(ply1.size)
    n = min(count, int(ply1.size))
    return ply1[perm[:n]], ply2[perm[:n]]


def verify_perft() -> None:
    start_expected = {1: 20, 2: 400, 3: 8902, 4: 197281, 5: 4865609}
    t0 = time.perf_counter()
    for d, exp in start_expected.items():
        got = perft(d)
        assert got == exp, f"startpos perft({d})={got} != {exp}"

    cpw_cases = [
        (
            "Kiwipete",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - ",
            {1: 48, 2: 2039, 3: 97862, 4: 4085603},
        ),
        (
            "Pos3",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            {1: 14, 2: 191, 3: 2812, 4: 43238, 5: 674624},
        ),
        (
            "Pos4",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            {1: 6, 2: 264, 3: 9467, 4: 422333},
        ),
        (
            "Pos5",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            {1: 44, 2: 1486, 3: 62379, 4: 2103487},
        ),
        (
            "Pos6",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            {1: 46, 2: 2079, 3: 89890, 4: 3894594},
        ),
    ]
    for name, fen, expected in cpw_cases:
        for d, exp in expected.items():
            got = perft_fen(fen, d)
            assert got == exp, f"{name} perft({d})={got} != {exp}"
    dt = time.perf_counter() - t0
    print(f"[PASS] all 6 CPW perft suites exact in {dt:.2f}s")

    # Custom FEN invariant checks:
    assert perft_fen("3k4/3Q4/3K4/8/8/8/8/8 b - - 0 1", 1) == 0  # checkmate
    assert perft_fen("k7/8/1Q6/2K5/8/8/8/8 b - - 0 1", 1) == 0  # stalemate
    assert perft_fen("r6k/8/8/8/8/8/R7/K7 w - - 0 1", 1) == 8  # absolute pin
    assert perft_fen("5k2/P7/8/8/8/8/8/5K2 w - - 0 1", 1) == 9  # 4-way white promo + 5 K
    assert perft_fen("5k2/8/8/8/8/8/p7/5K2 b - - 0 1", 1) == 9  # 4-way black promo + 5 K

    # FEN/UCI round-trip & 4672 action bijectivity check
    env = BatchEnv(batch_size=1, max_ply=50, seed=1)
    try:
        assert env.get_fen(0) == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"):
            _, mask, _, _ = env.observe()
            legal = np.flatnonzero(mask[0])
            seen_uci = {env.action_to_uci(0, int(a)) for a in legal}
            assert len(seen_uci) == legal.size
            for a in legal:
                assert env.uci_to_action(0, env.action_to_uci(0, int(a))) == int(a)
            act = env.uci_to_action(0, uci)
            env.step(np.array([act], dtype=np.int32))
        assert env.get_fen(0) == "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"
    finally:
        env.close()
    print("[PASS] custom FEN invariants + FEN/UCI round-trip")


def _run_engine_match(
    side_a: str,
    side_b: str,
    ply1: np.ndarray,
    ply2: np.ndarray,
    seed: int,
) -> tuple[float, int, int, int, float]:
    n_op = int(ply1.size)
    n_games = 2 * n_op
    p1 = np.concatenate([ply1, ply1])
    p2 = np.concatenate([ply2, ply2])
    seat_a = np.concatenate([np.zeros(n_op, dtype=np.int8), np.ones(n_op, dtype=np.int8)])

    spec_a = parse_opponent(side_a)
    spec_b = parse_opponent(side_b)

    pools: dict[str, StockfishPool] = {}
    for label, (kind, arg1, _) in ((side_a, spec_a), (side_b, spec_b)):
        if kind.startswith("sf_") and label not in pools:
            pools[label] = StockfishPool(elo=arg1 if kind == "sf_elo" else None)

    def select(env: BatchEnv, label: str, spec: tuple[str, int, int], mask: np.ndarray) -> np.ndarray:
        kind, arg1, arg2 = spec
        if kind == "random":
            return env.random_actions()
        if kind == "greedy-1ply":
            return env.greedy_actions()
        if kind == "ab":
            return env.ab_actions(depth=arg1, max_nodes=arg2, mask=mask)
        pool = pools[label]
        if kind == "sf_depth":
            return pool.batch_actions(env, mask, depth=arg1)
        if kind == "sf_nodes":
            return pool.batch_actions(env, mask, nodes=arg2)
        return pool.batch_actions(env, mask, movetime_ms=arg2)

    env = BatchEnv(batch_size=n_games, max_ply=200, seed=seed)
    t0 = time.perf_counter()
    try:
        env.reset_openings(p1, p2)
        while True:
            _, _, stm, status = env.observe()
            active = status == STATUS_ONGOING
            if not np.any(active):
                break
            need_a = active & (stm == seat_a)
            need_b = active & (stm != seat_a)
            acts = np.zeros((n_games,), dtype=np.int32)
            if np.any(need_a):
                acts = np.where(need_a, select(env, side_a, spec_a, need_a), acts)
            if np.any(need_b):
                acts = np.where(need_b, select(env, side_b, spec_b, need_b), acts)
            env.step(acts)
        _, _, _, final_st = env.observe()
    finally:
        for pool in pools.values():
            pool.close()
        env.close()
    dt = time.perf_counter() - t0

    wins = draws = losses = 0
    for i in range(n_games):
        st = int(final_st[i])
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
    score = 100.0 * (wins + 0.5 * draws) / n_games
    return score, wins, draws, losses, dt


def verify_rollout_speed_and_greedy() -> None:
    batch_size = 512
    steps = 200
    env = BatchEnv(batch_size=batch_size, max_ply=200, seed=7)
    t0 = time.perf_counter()
    try:
        for _ in range(steps):
            env.observe()
            acts = env.random_actions()
            _, done, _ = env.step(acts)
            if np.any(done):
                env.reset(done)
    finally:
        env.close()
    dt = time.perf_counter() - t0
    mps = (batch_size * steps) / dt
    print(f"[PASS] C+ctypes batched random rollout: {mps:,.0f} moves/s ({batch_size}x{steps} in {dt:.3f}s)")
    assert mps > 200_000, f"Unexpectedly slow rollout: {mps:.0f} moves/s"

    ply1, ply2 = _permuted_openings(100)
    score, w, d, l, mdt = _run_engine_match("greedy-1ply", "random", ply1, ply2, seed=99)
    print(f"[PASS] greedy-1ply vs random (200 games): score={score:.1f}/100 (W/D/L={w}/{d}/{l}) in {mdt:.2f}s")
    assert score > 90.0, f"greedy-1ply score too low: {score}"


def verify_alpha_beta() -> None:
    ply1, ply2 = _permuted_openings(100)
    checks = [
        ("ab-d2", "greedy-1ply", 80.0, 101),
        ("ab-d3", "ab-d2", 55.0, 102),
        ("ab-n600", "greedy-1ply", 75.0, 103),
    ]
    for side_a, side_b, min_score, seed in checks:
        score, w, d, l, dt = _run_engine_match(side_a, side_b, ply1, ply2, seed=seed)
        print(
            f"[PASS] {side_a} vs {side_b} (200 games): "
            f"score={score:.1f}/100 (W/D/L={w}/{d}/{l}) in {dt:.2f}s"
        )
        assert score > min_score, f"{side_a} vs {side_b} score too low: {score:.2f} <= {min_score}"


def verify_stockfish() -> None:
    sf_bin = find_stockfish()
    if not sf_bin:
        print("[SKIP] stockfish binary not found on PATH")
        return

    ply1_20, ply2_20 = _permuted_openings(20)
    score1, w1, d1, l1, dt1 = _run_engine_match("sf-n1000", "ab-d2", ply1_20, ply2_20, seed=201)
    print(
        f"[PASS] sf-n1000 vs ab-d2 (40 games): "
        f"score={score1:.1f}/100 (W/D/L={w1}/{d1}/{l1}) in {dt1:.2f}s"
    )
    assert score1 > 65.0, f"sf-n1000 vs ab-d2 score too low: {score1:.2f}"

    ply1_10, ply2_10 = _permuted_openings(10)
    score2, w2, d2, l2, dt2 = _run_engine_match("sf-elo1320", "greedy-1ply", ply1_10, ply2_10, seed=202)
    print(
        f"[PASS] sf-elo1320 vs greedy-1ply (20 games): "
        f"score={score2:.1f}/100 (W/D/L={w2}/{d2}/{l2}) in {dt2:.2f}s"
    )
    assert score2 > 75.0, f"sf-elo1320 vs greedy-1ply score too low: {score2:.2f}"


def verify_mlx_smoke_and_trace() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        run_dir = tmp_path / "smoke_run"
        subprocess.run(
            ["uv", "run", "python", "train.py", "--seconds", "60", "--run-dir", str(run_dir)],
            cwd=REPO_ROOT,
            check=True,
        )
        assert (run_dir / "weights.safetensors").exists()
        assert (run_dir / "metrics.jsonl").exists()
        assert (run_dir / "config.json").exists()

        eval_out = run_dir / "eval.json"
        subprocess.run(
            ["uv", "run", "python", "eval.py", "--run-dir", str(run_dir), "--out", str(eval_out)],
            cwd=REPO_ROOT,
            check=True,
        )
        ev = json.loads(eval_out.read_text())
        rand_res = ev["results"]["random"]
        rand_score = rand_res["score"]
        greedy_score = ev["results"]["greedy-1ply"]["score"]
        ab_score = ev["results"]["ab-d2"]["score"]
        print(
            f"[PASS] 60s MLX train + eval: vs_random={rand_score:.2f} "
            f"(W/D/L={rand_res['wins']}/{rand_res['draws']}/{rand_res['losses']}) "
            f"vs_greedy={greedy_score:.2f} vs_ab-d2={ab_score:.2f}"
        )
        assert rand_score > 52.5 and rand_res["wins"] >= 15 and rand_res["wins"] > 2.5 * rand_res["losses"], (
            f"60s starter policy failed to beat random convincingly: {rand_res}"
        )

        raw_file = tmp_path / "sample_transcript.jsonl"
        raw_file.write_text('{"turn": 1, "note": "smoke"}\n')
        backup_dir = tmp_path / "backup_mirror"
        trace_dir = archive_trace("verify_smoke", [raw_file], REPO_ROOT, backup_dir)
        try:
            assert (trace_dir / "raw" / "sample_transcript.jsonl").exists()
            assert (trace_dir / "manifest.json").exists()
            assert (backup_dir / trace_dir.name / "raw" / "sample_transcript.jsonl").exists()
            assert (trace_dir / "repo.bundle").exists(), "Expected repo.bundle in archived trace"
            subprocess.run(
                ["git", "bundle", "verify", str(trace_dir / "repo.bundle")],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
            )
        finally:
            if trace_dir.exists():
                shutil.rmtree(trace_dir)
        print("[PASS] raw trace backup + mirror check")


def main() -> None:
    verify_perft()
    verify_rollout_speed_and_greedy()
    verify_alpha_beta()
    verify_stockfish()
    verify_mlx_smoke_and_trace()
    print("ALL VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()
