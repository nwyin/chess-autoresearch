# chess-autoresearch

Minimal, hackable 8x8 Standard Chess testbed in **C99 + MLX + Python** driven by **pi-freehand** (`fh`) and **Pi** (`pi`) for studying autonomous research runs and agent trajectories.

## Quickstart

```sh
uv sync
make build        # compiles engine/chess.c -> engine/libchess.dylib
make verify       # CPW perft, rollout speed, AB + Stockfish + Elo ladder checks, 60s MLX train + eval
make train        # runs starter PPO training (<= 900s cap) -> runs/<timestamp>_<tag>/
make eval         # evaluates across calibrated 9-rung Elo ladder -> elo +/- 95% CI
make calibrate    # recalibrates engine/ladder.json against Stockfish UCI_Elo anchors
make autoresearch HARNESS=freehand MODEL=openai-codex/gpt-6.2-sol OUTER_SECONDS=7200
make sweep HARNESS=freehand OUTER_SECONDS=7200
make dashboard    # starts live HTTP dashboard on http://127.0.0.1:8765
make archive-hf   # packs traces/ and uploads privately to HF Dataset repo
```

## Layout

- `engine/chess.c`, `engine/env.py`, `engine/stockfish.py`, `engine/elo.py`, `engine/ladder.json` — frozen C99 bitboard engine, batched rollouts, `random`, `greedy-*`, multithreaded `ab-*` alpha-beta search, Stockfish UCI pool (`sf-*`), and Stockfish-anchored 9-rung Bradley-Terry Elo ladder.
- `model.py`, `train.py`, `config.json` — starter `PolicyNet` (1 forward pass per move, NHWC `(B, 8, 8, 19) -> (B, 4672)`) and self-play MLX PPO trainer (`<= 900s` hard ceiling, from scratch).
- `eval.py` — deterministic color-paired evaluator (`--opening-split search|holdout|all` across disjoint 200/200 2-ply pools, `100` games per rung across the calibrated ladder by default), computes anchored `elo` + 95% CI using frozen `_count_params`/`_load_weights` and writes `eval.json`.
- `instructions.md` — minimal task prompt (rules, shapes, 2h outer / <=15m inner / self-play-only constraints, `elo` objective).
- `.pi/guard.ts`, `scripts/harnesses.py`, `scripts/run_autoresearch.py` — harness-agnostic runner (`--harness freehand|pi|codex|claude`, defaulting to `pi-freehand` / `fh` with macOS Seatbelt readonly guard, plus `pi` `.pi/guard.ts`) in an isolated git worktree with normalized event/compaction/context-edit accounting, HTML transcript export, checkpoint `model.py` + duration/forbidden-token audit, and blind `--opening-split holdout` independent re-evaluation.
- `scripts/dashboard.py`, `web/dashboard.html` — zero-dependency live HTTP dashboard (`make dashboard`) plotting Elo vs. Wall Clock, Cumulative Tokens, and Cost (`$`), frontier ratchet, ladder anchors, harness telemetry, and training curves.
- `scripts/run_sweep.py` — sequential multi-model Pi sweep orchestrator writing `traces/sweep_*.json` manifests.
- `scripts/archive_hf.py` — standalone Hugging Face Dataset archiver (`make archive-hf`) packing `runs/` & raw events with zstd while keeping transcripts, diffs, and `repo.bundle` browsable.
- `scripts/backup_trace.py` — harness-agnostic raw trace & git-bundle archiver into `traces/` (plus optional mirror via `CHESS_AR_BACKUP_DIR`).
