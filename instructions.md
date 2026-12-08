# 8x8 Standard Chess

## Rules
- Full FIDE 8x8 Standard Chess (`rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1`), including castling, double pawn push, en passant, and 4-way promotions (`Q/R/B/N`).
- Draws: stalemate, 50-move rule, threefold repetition, insufficient material (`K vs K`, `K+N vs K`, `K+B vs K`, same-color `K+B vs K+B`), or max ply.

## Engine Interface (`engine.BatchEnv`)
- Observation `obs`: `float32` NHWC tensor `(B, 8, 8, 19)` in canonical side-to-move perspective (vertical flip `sq ^ 56` when Black to move):
  - `0..5`: own `P, N, B, R, Q, K`
  - `6..11`: opponent `P, N, B, R, Q, K`
  - `12..15`: castling rights (`own_K, own_Q, opp_K, opp_Q`)
  - `16`: `1.0` at canonical en passant target square (if any)
  - `17`: `halfmove / 100.0`, `18`: `ply / max_ply`
- Actions: `4672` AlphaZero discrete actions (`64 * 73`) with boolean `legal_mask` `(B, 4672)`:
  - planes `0..55`: 8 queen-like compass directions × 7 distances (including castling & Queen promotions)
  - planes `56..63`: 8 knight jumps
  - planes `64..72`: 3 directions (`df in {-1, 0, +1}`) × 3 underpromotions (`N, B, R`)

## Editable Files & Evaluation Contract
- You may edit `model.py`, `train.py`, and `config.json`. Do not edit `engine/` or `eval.py`.
- `eval.py` evaluates `PolicyNet` in `model.py` using strictly **1 forward pass per move**:
  `logits = model(obs)` -> `(B, 4672)` masked `argmax`.
- Evaluation opponents: `random`, `greedy-1ply`, `ab-d<K>`, `ab-n<N>`, `ab-d<K>-n<N>`, and Stockfish (`sf-d<K>`, `sf-n<N>`, `sf-elo<1320..3190>`), seat-paired across permuted legal 2-ply openings (`score = 100 * (W + 0.5 * D) / N`).

## Commands
- Train: `uv run python train.py`
- Evaluate: `uv run python eval.py --run-dir runs/<run_id>`
