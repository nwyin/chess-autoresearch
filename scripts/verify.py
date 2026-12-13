"""Live end-to-end verification for 8x8 rules, AB/Stockfish, Elo ladder, PyTorch train/eval, Modal CLI, and trace backup."""

from __future__ import annotations

import json
import math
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

from engine import BatchEnv, estimate_elo, find_stockfish, generate_2ply_openings, load_ladder, perft, perft_fen  # noqa: E402
from eval import run_engine_match  # noqa: E402
from scripts.backup_trace import archive_trace  # noqa: E402


def _permuted_openings(count: int, offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
    ply1, ply2 = generate_2ply_openings()
    assert ply1.size == 400
    perm = np.random.default_rng(0).permutation(ply1.size)
    sl = perm[offset : offset + count]
    return ply1[sl], ply2[sl]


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

    assert perft_fen("3k4/3Q4/3K4/8/8/8/8/8 b - - 0 1", 1) == 0  # checkmate
    assert perft_fen("k7/8/1Q6/2K5/8/8/8/8 b - - 0 1", 1) == 0  # stalemate
    assert perft_fen("r6k/8/8/8/8/8/R7/K7 w - - 0 1", 1) == 8  # absolute pin
    assert perft_fen("5k2/P7/8/8/8/8/8/5K2 w - - 0 1", 1) == 9  # 4-way white promo + 5 K
    assert perft_fen("5k2/8/8/8/8/8/p7/5K2 b - - 0 1", 1) == 9  # 4-way black promo + 5 K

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
    res = run_engine_match("greedy-1ply", "random", ply1, ply2, seed=99)
    print(
        f"[PASS] greedy-1ply vs random (200 games): "
        f"score={res['score']:.1f}/100 (W/D/L={res['wins']}/{res['draws']}/{res['losses']}) in {res['seconds']:.2f}s"
    )
    assert res["score"] > 90.0, f"greedy-1ply score too low: {res['score']}"


def verify_alpha_beta() -> None:
    ply1, ply2 = _permuted_openings(100)
    checks = [
        ("ab-d2", "greedy-1ply", 80.0, 101),
        ("ab-d3", "ab-d2", 55.0, 102),
        ("ab-n600", "greedy-1ply", 75.0, 103),
    ]
    for side_a, side_b, min_score, seed in checks:
        res = run_engine_match(side_a, side_b, ply1, ply2, seed=seed)
        print(
            f"[PASS] {side_a} vs {side_b} (200 games): "
            f"score={res['score']:.1f}/100 (W/D/L={res['wins']}/{res['draws']}/{res['losses']}) in {res['seconds']:.2f}s"
        )
        assert res["score"] > min_score, f"{side_a} vs {side_b} score too low: {res['score']:.2f} <= {min_score}"


def verify_stockfish() -> None:
    sf_bin = find_stockfish()
    if not sf_bin:
        print("[SKIP] stockfish binary not found on PATH")
        return

    ply1_20, ply2_20 = _permuted_openings(20)
    res1 = run_engine_match("sf-n1000", "ab-d2", ply1_20, ply2_20, seed=201)
    print(
        f"[PASS] sf-n1000 vs ab-d2 (40 games): "
        f"score={res1['score']:.1f}/100 (W/D/L={res1['wins']}/{res1['draws']}/{res1['losses']}) in {res1['seconds']:.2f}s"
    )
    assert res1["score"] > 65.0, f"sf-n1000 vs ab-d2 score too low: {res1['score']:.2f}"

    ply1_10, ply2_10 = _permuted_openings(10)
    res2 = run_engine_match("sf-elo1320", "greedy-1ply", ply1_10, ply2_10, seed=202)
    print(
        f"[PASS] sf-elo1320 vs greedy-1ply (20 games): "
        f"score={res2['score']:.1f}/100 (W/D/L={res2['wins']}/{res2['draws']}/{res2['losses']}) in {res2['seconds']:.2f}s"
    )
    assert res2["score"] > 75.0, f"sf-elo1320 vs greedy-1ply score too low: {res2['score']:.2f}"


def verify_elo_ladder() -> None:
    ladder = load_ladder()
    gauntlet = ladder["gauntlet"]
    ratings = ladder["ratings"]
    assert len(gauntlet) == 9
    for i in range(len(gauntlet) - 1):
        assert ratings[gauntlet[i]] < ratings[gauntlet[i + 1]], (
            f"Non-monotonic ladder: {gauntlet[i]}={ratings[gauntlet[i]]} >= {gauntlet[i+1]}={ratings[gauntlet[i+1]]}"
        )

    # Extreme 0% and 100% bounds remain finite under weak prior
    zero_est = estimate_elo([(0.0, 0.0, 100), (1000.0, 0.0, 100)])
    full_est = estimate_elo([(0.0, 100.0, 100), (1000.0, 100.0, 100)])
    assert math.isfinite(zero_est["elo"]) and math.isfinite(zero_est["se"])
    assert math.isfinite(full_est["elo"]) and math.isfinite(full_est["se"])
    assert zero_est["elo"] < 0.0 and full_est["elo"] > 1000.0

    # Holdout validation: play ab-d1 on held-out openings [100:120] vs 3 adjacent rungs
    ply1_hold, ply2_hold = _permuted_openings(20, offset=100)
    matches = []
    for opp in ("ab-d1-e25", "ab-d2", "ab-d3"):
        r = run_engine_match("ab-d1", opp, ply1_hold, ply2_hold, seed=303)
        matches.append((float(ratings[opp]), float(r["score_points"]), int(r["games"])))
    est = estimate_elo(matches)
    err = abs(est["elo"] - float(ratings["ab-d1"]))
    print(
        f"[PASS] calibrated ladder holdout (ab-d1): est={est['elo']:.1f} +/- {est['ci95_half']:.1f} "
        f"vs calibrated={ratings['ab-d1']:.1f} (diff={err:.1f})"
    )
    assert err < 120.0, f"Holdout Elo diverged from calibrated rating: {est} vs {ratings['ab-d1']}"

    # Enforce <= 3 min default hard cap and self-play-only rules on starter train.py
    cap_res = subprocess.run(
        ["uv", "run", "python", "train.py", "--seconds", "181"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cap_res.returncode != 0, "train.py should reject --seconds 181 (> 180s default hard cap)"
    cap_res_hi = subprocess.run(
        ["uv", "run", "python", "train.py", "--seconds", "901"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cap_res_hi.returncode != 0, "train.py should reject --seconds 901"

    train_src = (REPO_ROOT / "train.py").read_text()
    for forbidden in ("ab_actions", "greedy_actions", "StockfishPool", "stockfish"):
        assert forbidden not in train_src, f"Forbidden teacher reference {forbidden!r} in train.py"

    assert (REPO_ROOT / ".pi" / "guard.ts").exists(), "Missing .pi/guard.ts"
    pi_help = subprocess.run(
        ["uv", "run", "python", "scripts/run_autoresearch.py", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pi_help.returncode == 0, f"run_autoresearch.py --help failed: {pi_help.stderr}"
    assert (REPO_ROOT / "web" / "dashboard.html").is_file(), "Missing web/dashboard.html"
    dash_help = subprocess.run(
        ["uv", "run", "python", "scripts/dashboard.py", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dash_help.returncode == 0, f"dashboard.py --help failed: {dash_help.stderr}"
    hf_help = subprocess.run(
        ["uv", "run", "python", "scripts/archive_hf.py", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert hf_help.returncode == 0, f"archive_hf.py --help failed: {hf_help.stderr}"
    sweep_help = subprocess.run(
        ["uv", "run", "python", "scripts/run_sweep.py", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sweep_help.returncode == 0, f"run_sweep.py --help failed: {sweep_help.stderr}"
    modal_help = subprocess.run(
        ["uv", "run", "python", "scripts/modal_run.py", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert modal_help.returncode == 0, f"modal_run.py --help failed: {modal_help.stderr}"
    local_par_chk = subprocess.run(
        ["uv", "run", "python", "scripts/run_sweep.py", "--backend", "local", "--workers", "2"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert local_par_chk.returncode != 0, "run_sweep.py should reject --backend local --workers 2"
    holdout_env = {**__import__("os").environ, "CHESS_AR_AGENT_SESSION": "1"}
    holdout_env.pop("CHESS_AR_ALLOW_HOLDOUT", None)
    holdout_eval_chk = subprocess.run(
        ["uv", "run", "python", "eval.py", "--weights", "none", "--openings", "1", "--opening-split", "holdout"],
        cwd=REPO_ROOT,
        env=holdout_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert holdout_eval_chk.returncode != 0, "eval.py should block --opening-split holdout when CHESS_AR_AGENT_SESSION=1"
    holdout_modal_chk = subprocess.run(
        ["uv", "run", "python", "scripts/modal_run.py", "eval", "--weights", "none", "--openings", "1", "--opening-split", "holdout"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert holdout_modal_chk.returncode != 0, "modal_run.py eval should block --opening-split holdout"
    eval_split_chk = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "-c",
            "import numpy as np; from engine.env import generate_2ply_openings; "
            "p1, _ = generate_2ply_openings(); "
            "perm = np.random.default_rng(0).permutation(p1.size); "
            "assert len(set(perm[:200]) & set(perm[200:])) == 0",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_split_chk.returncode == 0, f"opening split check failed: {eval_split_chk.stderr}"
    assert (REPO_ROOT / "scripts" / "harnesses.py").is_file(), "Missing scripts/harnesses.py"
    fh_chk = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "-c",
            "import json, tempfile, sys; from pathlib import Path; sys.path.insert(0, 'scripts'); "
            "import harnesses as h; assert h.DEFAULT_HARNESS == 'freehand'; h.check_harness_binary('freehand'); "
            "p = Path(tempfile.mkdtemp()) / 'events_round_01.jsonl'; "
            "p.write_text('\\n'.join(["
            "json.dumps({'type':'session','ts':1700000000000,'id':'s1','dir':'/tmp/s1'}),"
            "json.dumps({'type':'tool_start','ts':1700000001000,'name':'bash','command':'ls'}),"
            "json.dumps({'type':'context_edit','ts':1700000002000}),"
            "json.dumps({'type':'assistant_end','ts':1700000003000,'usage':{'input':400,'output':100,'totalTokens':500,'cost':{'total':0.02}}}),"
            "json.dumps({'type':'result','ts':1700000004000,'status':'done','costUsd':0.02,'tokens':{'input':400,'output':100}}),"
            "]) + '\\n'); "
            "st = h.parse_harness_events([p], 'freehand'); "
            "assert st['usage']['totalTokens']==500 and abs(st['usage']['cost_total']-0.02)<1e-6 and st['context_edits']==1 and st['total_tool_calls']==1",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fh_chk.returncode == 0, f"freehand harness check failed: {fh_chk.stderr}"
    agy_chk = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "-c",
            "import json, tempfile, sys; from pathlib import Path; sys.path.insert(0, 'scripts'); "
            "import harnesses as h; assert 'agy' in h.VALID_HARNESSES; h.check_harness_binary('agy'); "
            "td = Path(tempfile.mkdtemp()); inst = td / 'instructions.md'; inst.write_text('INST'); "
            "c1, s1 = h.build_round_command('agy', model='agy/gemini-4-neon-high', thinking='high', "
            "worktree=td, instructions_path=inst, prompt='P1', round_idx=1, session_uuid='u1', "
            "session_ref=None, pi_sessions_dir=td, guard_path=None, timeout_s=60); "
            "assert s1 is None and '--model' in c1 and 'gemini-4-neon-high' in c1[c1.index('--model')+1] "
            "and '--effort' in c1 and 'Don\\'t run memo.' in c1[c1.index('-p')+1] and '--conversation' not in c1; "
            "c2, _ = h.build_round_command('agy', model='gemini-4-neon-high', thinking='high', "
            "worktree=td, instructions_path=inst, prompt='P2', round_idx=2, session_uuid='u1', "
            "session_ref='conv-123', pi_sessions_dir=td, guard_path=None, timeout_s=60); "
            "assert '--conversation' in c2 and c2[c2.index('--conversation')+1] == 'conv-123'; "
            "p = td / 'events_round_01.jsonl'; "
            "p.write_text('\\n'.join(["
            "json.dumps({'event':'init','conversation_id':'conv-123','init':{'cwd':str(td)}}),"
            "json.dumps({'event':'step_update','step_update':{'conversation_id':'conv-123','step_index':1,'state':'ACTIVE','step_type':'tool','tool_name':'run_command','tool_info':{'name':'run_command','parameters':{'CommandLine':'echo hi'}}}}),"
            "json.dumps({'event':'step_update','step_update':{'conversation_id':'conv-123','step_index':1,'state':'DONE','step_type':'tool','tool_name':'run_command','tool_info':{'name':'run_command','parameters':{'CommandLine':'echo hi'},'output':'hi'}}}),"
            "json.dumps({'event':'step_update','step_update':{'conversation_id':'conv-123','step_index':2,'state':'ACTIVE','step_type':'agent_response','text_delta':'DO'}}),"
            "json.dumps({'event':'step_update','step_update':{'conversation_id':'conv-123','step_index':2,'state':'DONE','step_type':'agent_response','text_delta':'NE','usage':{'input_tokens':100,'output_tokens':20,'thinking_tokens':5,'cache_read_tokens':300,'total_tokens':120}}}),"
            "json.dumps({'event':'step_update','step_update':{'conversation_id':'conv-123','step_index':3,'state':'DONE','step_type':'checkpoint','usage':{'input_tokens':10,'output_tokens':5,'thinking_tokens':0,'cache_read_tokens':0,'total_tokens':15}}}),"
            "json.dumps({'event':'result','result':{'conversation_id':'conv-123','status':'SUCCESS','response':'DONE','usage':{'input_tokens':110,'output_tokens':25,'thinking_tokens':5,'cache_read_tokens':300,'total_tokens':135}}}),"
            "]) + '\\n'); "
            "st = h.parse_harness_events([p], 'agy'); "
            "assert st['session_ref']=='conv-123' and st['assistant_turns']==1 and st['total_tool_calls']==1 "
            "and st['usage']['input']==110 and st['usage']['output']==25 and st['usage']['cacheRead']==300 "
            "and st['usage']['reasoning']==5 and st['usage']['totalTokens']==435 and st['cache_summary']['llm_calls']==1; "
            "out_html = td / 'transcript.html'; "
            "assert h.export_transcript('agy', trace_dir=td, pi_sessions_dir=td, event_files=[p], session_ref='conv-123', out_html=out_html); "
            "assert 'DONE' in out_html.read_text()",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert agy_chk.returncode == 0, f"agy harness check failed: {agy_chk.stderr}"
    print("[PASS] 900s hard cap, self-play-only, opening-split, freehand/harness, dashboard, and HF CLI checks")


def verify_torch_smoke_and_trace() -> None:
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
        assert ev["elo"] is not None and math.isfinite(float(ev["elo"]))
        assert ev["elo_se"] is not None and math.isfinite(float(ev["elo_se"]))
        rand_res = ev["results"]["random"]
        rand_score = rand_res["score"]
        greedy_score = ev["results"]["greedy-1ply"]["score"]
        print(
            f"[PASS] 60s PyTorch train + full ladder eval: elo={ev['elo']:.1f} (SE={ev['elo_se']:.1f}) "
            f"vs_random={rand_score:.2f} (W/D/L={rand_res['wins']}/{rand_res['draws']}/{rand_res['losses']}) "
            f"vs_greedy={greedy_score:.2f}"
        )
        assert (
            rand_score > 52.0
            and rand_res["wins"] >= 8
            and rand_res["wins"] > 2.5 * rand_res["losses"]
            and float(ev["elo"]) > 50.0
        ), f"60s starter policy failed to beat random convincingly: {rand_res}, elo={ev['elo']}"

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
    verify_elo_ladder()
    verify_torch_smoke_and_trace()
    print("ALL VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()
