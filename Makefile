MODEL ?= openai-codex/gpt-6.2-sol
THINKING ?= high
OUTER_SECONDS ?= 7200
DASHBOARD_PORT ?= 8765

.PHONY: build calibrate verify train eval autoresearch dashboard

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
	uv run python scripts/run_autoresearch.py --model $(MODEL) --thinking $(THINKING) --outer-seconds $(OUTER_SECONDS)

dashboard: build
	uv run python scripts/dashboard.py --port $(DASHBOARD_PORT)
