# chess-autoresearch

Minimal, hackable 6x6 Los Alamos Chess testbed in **C99 + MLX + Python** for studying autonomous research runs and agent behavior.

## Quickstart

```sh
uv sync
make build     # compiles engine/losalamos.c -> engine/liblosalamos.dylib
make verify    # perft(1..6), FEN checks, rollout speed, 45s MLX train + eval smoke
make train     # runs starter PPO training -> runs/<timestamp>_<tag>/
make eval      # evaluates latest weights or pass --run-dir runs/<id>
```

## Layout

- `engine/losalamos.c`, `engine/env.py` — frozen C99 bitboard engine, batched rollouts, `random` and `greedy-1ply` opponents, 2-ply opening generator.
- `model.py`, `train.py`, `config.json` — starter `PolicyNet` (1 forward pass per move, NHWC `(B, 6, 6, 12) -> (B, 1332)`) and MLX PPO trainer.
- `eval.py` — deterministic seat-paired evaluator against `random` and `greedy-1ply`, writes raw `eval.json` with per-game move lists.
- `instructions.md` — minimal task prompt (rules, shapes, 1-fwd contract, commands).
- `scripts/backup_trace.py` — harness-agnostic raw trace & git-bundle archiver into `traces/` (plus optional mirror via `CHESS_AR_BACKUP_DIR`).
