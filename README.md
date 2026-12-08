# chess-autoresearch

Minimal, hackable 8x8 Standard Chess testbed in **C99 + MLX + Python** for studying autonomous research runs and agent behavior.

## Quickstart

```sh
uv sync
make build     # compiles engine/chess.c -> engine/libchess.dylib
make verify    # CPW perft, rollout speed, AB + Stockfish + Elo ladder checks, 60s MLX train + eval
make train     # runs starter PPO training (<= 900s cap) -> runs/<timestamp>_<tag>/
make eval      # evaluates across calibrated 9-rung Elo ladder -> elo +/- 95% CI
make calibrate # recalibrates engine/ladder.json against Stockfish UCI_Elo anchors
```

## Layout

- `engine/chess.c`, `engine/env.py`, `engine/stockfish.py`, `engine/elo.py`, `engine/ladder.json` — frozen C99 bitboard engine, batched rollouts, `random`, `greedy-*`, multithreaded `ab-*` alpha-beta search, Stockfish UCI pool (`sf-*`), and Stockfish-anchored 9-rung Bradley-Terry Elo ladder.
- `model.py`, `train.py`, `config.json` — starter `PolicyNet` (1 forward pass per move, NHWC `(B, 8, 8, 19) -> (B, 4672)`) and self-play MLX PPO trainer (`<= 900s` hard ceiling, from scratch).
- `eval.py` — deterministic color-paired evaluator (`100` games per rung across the calibrated ladder by default), computes anchored `elo` + 95% CI and writes `eval.json`.
- `instructions.md` — minimal task prompt (rules, shapes, 2h outer / <=15m inner / self-play-only constraints, `elo` objective).
- `scripts/backup_trace.py` — harness-agnostic raw trace & git-bundle archiver into `traces/` (plus optional mirror via `CHESS_AR_BACKUP_DIR`).
