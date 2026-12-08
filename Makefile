.PHONY: build calibrate verify train eval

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
