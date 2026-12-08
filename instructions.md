# 6x6 Los Alamos Chess

## Rules
- Board: 6x6 (`a1..f6`), starting position `rnqknr/pppppp/6/6/PPPPPP/RNQKNR w - - 0 1`.
- Pieces: Pawn, Knight, Rook, Queen, King (no Bishops).
- No castling, no double pawn push, no en passant. Pawns promote to Queen, Rook, or Knight.
- Draws: stalemate, 50-move rule, threefold repetition, insufficient material (`K vs K`, `K+N vs K`), or max ply.

## Engine Interface (`engine.BatchEnv`)
- Observation `obs`: `float32` NHWC tensor `(B, 6, 6, 12)` in canonical side-to-move perspective (vertical flip when Black to move):
  - `0..4`: own `P, N, R, Q, K`
  - `5..9`: opponent `P, N, R, Q, K`
  - `10`: `halfmove / 100.0`, `11`: `ply / max_ply`
- Actions: `1332` discrete actions with boolean `legal_mask` `(B, 1332)`:
  - `0..1295`: `from_sq * 36 + to_sq` (normal moves and Queen promotions)
  - `1296..1331`: Rook/Knight underpromotions

## Editable Files & Evaluation Contract
- You may edit `model.py`, `train.py`, and `config.json`. Do not edit `engine/` or `eval.py`.
- `eval.py` evaluates `PolicyNet` in `model.py` using strictly **1 forward pass per move**:
  `logits = model(obs)` -> `(B, 1332)` masked `argmax`.
- Evaluation opponents: `random` and `greedy-1ply`, seat-paired across the 100 legal 2-ply openings (`score = 100 * (W + 0.5 * D) / N`).

## Commands
- Train: `uv run python train.py`
- Evaluate: `uv run python eval.py --run-dir runs/<run_id>`
