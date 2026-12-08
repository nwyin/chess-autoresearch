"""Live end-to-end verification for engine rules, speed, MLX train/eval, and trace backup."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine import BatchEnv, generate_2ply_openings, perft, perft_fen  # noqa: E402
from engine.env import STATUS_BLACK_WIN, STATUS_ONGOING, STATUS_WHITE_WIN  # noqa: E402
from eval import parse_opponent  # noqa: E402
from scripts.backup_trace import archive_trace  # noqa: E402


def verify_perft() -> None:
    expected = {1: 10, 2: 100, 3: 1212, 4: 14332, 5: 191846, 6: 2549164}
    t0 = time.perf_counter()
    for d, exp in expected.items():
        got = perft(d)
        assert got == exp, f"perft({d})={got} != {exp}"
    dt = time.perf_counter() - t0
    print(f"[PASS] startpos perft(1..6) exact in {dt:.2f}s")

    # Custom FEN invariant checks:
    # 1. Checkmate position: White Q on d5, K on d4, Black K on d6 (mate -> 0 legal moves)
    assert perft_fen("3k2/3Q2/3K2/6/6/6 b - - 0 1", 1) == 0
    # 2. Stalemate position: Black K on a6, White Q on b4, White K on c3 (0 legal moves, stalemate)
    assert perft_fen("k5/6/1Q4/2K3/6/6 b - - 0 1", 1) == 0
    # 3. Absolute pin: White K on a1, White R on a2, Black R on a6, Black K on f6 -> R on a2 can move a3/a4/a5/xa6 (4) + K moves b1/b2 (2) = 6
    assert perft_fen("r4k/6/6/6/R5/K5 w - - 0 1", 1) == 6
    # 4. White pawn promotion on a5->a6 (generates Q, R, N = 3) + White K on f1 (3) = 6 moves
    assert perft_fen("5k/P5/6/6/6/5K w - - 0 1", 1) == 6
    # 5. Black pawn promotion on a2->a1 (generates q, r, n = 3) + Black K on f6 (3) = 6 moves
    assert perft_fen("5k/6/6/6/p5/5K b - - 0 1", 1) == 6
    print("[PASS] custom FEN checkmate / stalemate / pin / promotion invariants")


def verify_rollout_speed_and_greedy() -> None:
    batch_size = 512
    steps = 200
    env = BatchEnv(batch_size=batch_size, max_ply=200, seed=7)
    t0 = time.perf_counter()
    for _ in range(steps):
        env.observe()
        acts = env.random_actions()
        _, done, _ = env.step(acts)
        if np.any(done):
            env.reset(done)
    dt = time.perf_counter() - t0
    env.close()
    mps = (batch_size * steps) / dt
    print(f"[PASS] C+ctypes batched random rollout: {mps:,.0f} moves/s ({batch_size}x{steps} in {dt:.3f}s)")
    assert mps > 50_000, f"Unexpectedly slow rollout: {mps:.0f} moves/s"

    # Seat-paired greedy-1ply vs random over all 100 2-ply openings (200 games)
    ply1, ply2 = generate_2ply_openings()
    assert ply1.size == 100
    n_op = int(ply1.size)
    n_games = 2 * n_op
    p1 = np.concatenate([ply1, ply1])
    p2 = np.concatenate([ply2, ply2])
    greedy_seat = np.concatenate([np.zeros(n_op, dtype=np.int8), np.ones(n_op, dtype=np.int8)])

    genv = BatchEnv(batch_size=n_games, max_ply=200, seed=99)
    genv.reset_openings(p1, p2)
    while True:
        _, _, stm, status = genv.observe()
        active = status == STATUS_ONGOING
        if not np.any(active):
            break
        g_act = genv.greedy_actions()
        r_act = genv.random_actions()
        acts = np.where(stm == greedy_seat, g_act, r_act)
        genv.step(acts)
    _, _, _, final_st = genv.observe()
    genv.close()

    pts = 0.0
    for i in range(n_games):
        st = int(final_st[i])
        seat = int(greedy_seat[i])
        if st == STATUS_WHITE_WIN:
            pts += 1.0 if seat == 0 else 0.0
        elif st == STATUS_BLACK_WIN:
            pts += 1.0 if seat == 1 else 0.0
        else:
            pts += 0.5
    score = 100.0 * pts / n_games
    print(f"[PASS] greedy-1ply vs random (200 games): score={score:.1f}/100")
    assert score > 90.0, f"greedy-1ply score too low: {score}"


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

    kind_a, depth_a, nodes_a = parse_opponent(side_a)
    kind_b, depth_b, nodes_b = parse_opponent(side_b)

    def select(env: BatchEnv, kind: str, depth: int, max_nodes: int, mask: np.ndarray) -> np.ndarray:
        if kind == "random":
            return env.random_actions()
        if kind == "greedy-1ply":
            return env.greedy_actions()
        return env.ab_actions(depth=depth, max_nodes=max_nodes, mask=mask)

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
                acts = np.where(need_a, select(env, kind_a, depth_a, nodes_a, need_a), acts)
            if np.any(need_b):
                acts = np.where(need_b, select(env, kind_b, depth_b, nodes_b, need_b), acts)
            env.step(acts)
        _, _, _, final_st = env.observe()
    finally:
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


def verify_alpha_beta() -> None:
    ply1, ply2 = generate_2ply_openings()
    checks = [
        ("ab-d2", "greedy-1ply", 80.0, 101),
        ("ab-d3", "ab-d2", 55.0, 102),
        ("ab-n400", "greedy-1ply", 75.0, 103),
    ]
    for side_a, side_b, min_score, seed in checks:
        score, w, d, l, dt = _run_engine_match(side_a, side_b, ply1, ply2, seed=seed)
        print(
            f"[PASS] {side_a} vs {side_b} (200 games): "
            f"score={score:.1f}/100 (W/D/L={w}/{d}/{l}) in {dt:.2f}s"
        )
        assert score > min_score, f"{side_a} vs {side_b} score too low: {score:.2f} <= {min_score}"


def verify_mlx_smoke_and_trace() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        run_dir = tmp_path / "smoke_run"
        subprocess.run(
            ["uv", "run", "python", "train.py", "--seconds", "45", "--run-dir", str(run_dir)],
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
        print(
            f"[PASS] 45s MLX train + eval: vs_random={rand_score:.2f} "
            f"(W/D/L={rand_res['wins']}/{rand_res['draws']}/{rand_res['losses']}) "
            f"vs_greedy={greedy_score:.2f}"
        )
        assert rand_score > 58.0 and rand_res["wins"] > 3 * rand_res["losses"], (
            f"45s starter policy failed to beat random convincingly: {rand_res}"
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
            # Clean up synthetic verification trace directory
            import shutil

            if trace_dir.exists():
                shutil.rmtree(trace_dir)
        print("[PASS] raw trace backup + mirror check")


def main() -> None:
    verify_perft()
    verify_rollout_speed_and_greedy()
    verify_alpha_beta()
    verify_mlx_smoke_and_trace()
    print("ALL VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()
