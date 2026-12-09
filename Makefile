HARNESS ?= freehand
MODEL ?= openai-codex/gpt-6.2-sol
THINKING ?= high
OUTER_SECONDS ?= 7200
INNER_SECONDS ?= 900
DASHBOARD_PORT ?= 8765
HF_REPO ?= t14n/chess-autoresearch-traces
SETUP_TAG ?= 2h-selfplay-v1

.PHONY: build calibrate verify train eval autoresearch sweep dashboard archive-hf

build:
	uv run python engine/build.py

calibrate: build
	uv run python scripts/calibrate_ladder.py

verify: build
	uv run python scripts/verify.py

train: build
	uv run python train.py

eval: build
	uv run python eval.py

autoresearch: build
	uv run python scripts/run_autoresearch.py --harness $(HARNESS) --model $(MODEL) --thinking $(THINKING) --outer-seconds $(OUTER_SECONDS) --inner-seconds $(INNER_SECONDS)

sweep: build
	uv run python scripts/run_sweep.py --harness $(HARNESS) --thinking $(THINKING) --outer-seconds $(OUTER_SECONDS) --inner-seconds $(INNER_SECONDS)

dashboard: build
	uv run python scripts/dashboard.py --port $(DASHBOARD_PORT)

archive-hf:
	uv run python scripts/archive_hf.py --repo $(HF_REPO) --setup-tag $(SETUP_TAG)
