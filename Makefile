HARNESS ?= freehand
BACKEND ?= local
MODAL_GPU ?= L4
MODAL_CPU ?= 8
WORKERS ?= 1
MODAL_WORKERS ?= 6
MODEL ?= openai-codex/gpt-6.2-sol
THINKING ?= high
OUTER_SECONDS ?= 1800
INNER_SECONDS ?= 180
DASHBOARD_PORT ?= 8765
BROWSE_PORT ?= 8766
HF_REPO ?= t14n/chess-autoresearch-traces
SETUP_TAG ?= 2h-selfplay-v1

.PHONY: build calibrate verify train eval autoresearch sweep sweep-modal modal-image modal-ls modal-cleanup dashboard browse archive-hf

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
	uv run python scripts/run_autoresearch.py --harness $(HARNESS) --backend $(BACKEND) --modal-gpu $(MODAL_GPU) --modal-cpu $(MODAL_CPU) --model $(MODEL) --thinking $(THINKING) --outer-seconds $(OUTER_SECONDS) --inner-seconds $(INNER_SECONDS)

sweep: build
	uv run python scripts/run_sweep.py --harness $(HARNESS) --backend $(BACKEND) --modal-gpu $(MODAL_GPU) --modal-cpu $(MODAL_CPU) --workers $(WORKERS) --thinking $(THINKING) --outer-seconds $(OUTER_SECONDS) --inner-seconds $(INNER_SECONDS)

sweep-modal:
	uv run python scripts/run_sweep.py --backend modal --modal-gpu $(MODAL_GPU) --modal-cpu $(MODAL_CPU) --workers $(MODAL_WORKERS) --harnesses freehand codex pi --models openai-codex/gpt-6.2-sol openai-codex/gpt-6.1-sol openai-codex/gpt-6-astra openai-codex/gpt-6.2-astra --thinking $(THINKING) --outer-seconds $(OUTER_SECONDS) --inner-seconds $(INNER_SECONDS)

modal-image:
	uv run python scripts/modal_run.py build-image

modal-ls:
	uv run python scripts/modal_run.py ls

modal-cleanup:
	uv run python scripts/modal_run.py cleanup

dashboard: build
	uv run python scripts/dashboard.py --port $(DASHBOARD_PORT)

browse:
	uv run python scripts/browse_30m3m.py --port $(BROWSE_PORT)

archive-hf:
	uv run python scripts/archive_hf.py --repo $(HF_REPO) --setup-tag $(SETUP_TAG)
