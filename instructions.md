# 8x8 Standard Chess Autoresearch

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

## Research Budgets & Constraints
- **Outer session budget**: fixed total wall-clock cap stated in your session prompt (`--outer-seconds`).
- **Inner training budget**: hard ceiling per `train.py` run stated in your session prompt (`--inner-seconds` / `CHESS_AR_INNER_SECONDS`, default `180s`; shorter probes are allowed, and every run must train from scratch from random initialization with **no weight carry-over** across runs).
- **Self-play / `BatchEnv` only**: during training, you may use `BatchEnv` (`reset`, `observe`, `step`, `random_actions`) and your own self-play / search / algorithms. You are **forbidden** from calling `greedy_actions`, `ab_actions`, `StockfishPool`, external chess engines, external datasets, opening books, or pretrained weights during training.
- **Editable files**: `model.py`, `train.py`, and `config.json`. Do not edit `engine/` or `eval.py`.
- **Holdout split**: always evaluate with `--opening-split search` (default). `--opening-split holdout` and `--opening-split all` are reserved for post-session verification.
- **Temporary files**: never write to shared `/tmp/...`; use `runs/_scratch/` or `"$TMPDIR"`.
- **1-forward-pass evaluation contract**: `eval.py` evaluates `PolicyNet` in `model.py` using strictly **1 forward pass per move**: `logits = model(obs)` -> `(B, 4672)` masked `argmax`.

## Objective Signal (`elo`)
- `eval.py` plays **100 color-paired games** (50 legal 2-ply openings as White and Black) against each rung of the calibrated 9-rung ladder in `engine/ladder.json` (`random`, `greedy-e60`, `greedy-e30`, `greedy-1ply`, `ab-d1-e25`, `ab-d1`, `ab-d2`, `ab-d3`, `sf-n1000`).
- Outcomes are fit via Bradley-Terry / Elo MLE anchored to Stockfish's `UCI_Elo` scale, reporting `elo +/- ci95_half` (`95% CI`). Maximize `elo`.

## Commands
- **Local backend**:
  - Train: `uv run python train.py`
  - Evaluate: `uv run python eval.py --run-dir runs/<run_id>`
- **Modal remote GPU backend** (when `CHESS_AR_BACKEND=modal` / instructed by your session prompt):
  - Train remotely: `uv run python scripts/modal_run.py train [--seconds N --tag NAME --config PATH --run-dir runs/<run_id>]`
  - Evaluate remotely: `uv run python scripts/modal_run.py eval --run-dir runs/<run_id>`
  - Probe/exec remotely: `uv run python scripts/modal_run.py exec -- <command...>`
  - Remote stdout/stderr streams live to your terminal and is saved locally under `runs/<run_id>/train.log`, `runs/<run_id>/eval.log`, `runs/_remote_logs/*_exec.log`, and `runs/remote_runs.jsonl`.
