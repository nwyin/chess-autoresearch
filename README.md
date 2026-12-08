# chess-autoresearch

Minimal, hackable 8x8 Standard Chess testbed in **C99 + MLX + Python** for studying autonomous research runs and agent behavior.

## Quickstart

```sh
uv sync
make build     # compiles engine/chess.c -> engine/libchess.dylib
make verify    # CPW perft(1..5), rollout speed, AB + Stockfish checks, 60s MLX train + eval
make train     # runs starter PPO training -> runs/<timestamp>_<tag>/
make eval      # evaluates latest weights or pass --run-dir runs/<id>
```

## Layout

- `engine/chess.c`, `engine/env.py`, `engine/stockfish.py` — frozen C99 bitboard engine, batched rollouts, `random`, `greedy-1ply`, multithreaded `ab-d<K>` / `ab-n<N>` alpha-beta search, optional Stockfish UCI pool (`sf-d<K>`, `sf-n<N>`, `sf-elo<E>`), and 2-ply opening generator (400 openings).
- `model.py`, `train.py`, `config.json` — starter `PolicyNet` (1 forward pass per move, NHWC `(B, 8, 8, 19) -> (B, 4672)`) and MLX PPO trainer.
- `eval.py` — deterministic seat-paired evaluator (`--opponents random,greedy-1ply,ab-d2` by default, or `sf-*`), writes raw `eval.json` with per-game move lists.
- `instructions.md` — minimal task prompt (rules, shapes, 1-fwd contract, commands).
- `scripts/backup_trace.py` — harness-agnostic raw trace & git-bundle archiver into `traces/` (plus optional mirror via `CHESS_AR_BACKUP_DIR`).
