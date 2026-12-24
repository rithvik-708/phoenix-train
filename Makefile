# Laptop-safe defaults: at most 4 unit-test workers, distributed tests one at a time.
XDIST ?= 4
NPROC ?= 2
STEPS ?= 50
RUN_ID ?= tiny-w$(NPROC)
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS ?= 2

.PHONY: setup test test-unit test-dist lint fmt typecheck train-tiny spike check clean

setup:
	uv sync --frozen

test: test-unit test-dist

test-unit:
	uv run pytest -q -n $(XDIST) -m "not distributed"

test-dist:
	OMP_NUM_THREADS=1 uv run pytest -q -p no:xdist -m distributed

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy phoenix/train phoenix/ckpt phoenix/data

check: lint typecheck test

train-tiny:
	rm -rf runs/$(RUN_ID)  # metrics.jsonl appends; start clean
	uv run torchrun --standalone --nproc-per-node=$(NPROC) -m phoenix.train.trainer \
		--config configs/tiny.yaml --steps $(STEPS) --out runs/$(RUN_ID)

spike:
	OMP_NUM_THREADS=1 uv run python scripts/spike_fsdp2_cpu.py

clean:
	rm -rf runs .pytest_cache .mypy_cache .ruff_cache
