# Laptop-safe defaults: at most 4 unit-test workers, distributed tests one at a time.
XDIST ?= 4
NPROC ?= 2
STEPS ?= 50
RUN_ID ?= tiny-w$(NPROC)
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS ?= 2

.PHONY: setup test test-unit test-dist lint fmt typecheck train-tiny spike check clean data data-tiny data-smoke bench-e6 resume-demo elastic-demo bench-ckpt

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

DATA_TOKENS ?= 500M

# Synthetic corpus for the tiny config (seconds, offline).
data-tiny: data/synthetic-tiny/manifest.json
data/synthetic-tiny/manifest.json:
	uv run python -m phoenix.data.prep synthetic --out data/synthetic-tiny --tokens 4M \
		--vocab 8192 --shard-tokens 512K

# Real corpus: FineWeb-Edu (sample-10BT) with GPT-2 BPE. Long download; GPU configs use it.
data:
	uv sync --group prep
	uv run --group prep python -m phoenix.data.prep fineweb-edu --out data/fineweb-edu-gpt2 \
		--tokens $(DATA_TOKENS)

# Small real-corpus slice to check the pipeline end to end.
data-smoke:
	uv run --group prep python -m phoenix.data.prep fineweb-edu --out data/fineweb-edu-smoke \
		--tokens 20M --shard-tokens 4M

bench-e6: data-tiny
	uv run python bench/e6_loader.py --data data/synthetic-tiny

train-tiny: data-tiny
	rm -rf runs/$(RUN_ID)  # metrics.jsonl appends; start clean
	uv run torchrun --standalone --nproc-per-node=$(NPROC) -m phoenix.train.trainer \
		--config configs/tiny.yaml --steps $(STEPS) --out runs/$(RUN_ID)

resume-demo: data-tiny
	scripts/resume_demo.sh

elastic-demo: data-tiny
	scripts/resume_demo.sh 30 25 10 4 2

spike:
	OMP_NUM_THREADS=1 uv run python scripts/spike_fsdp2_cpu.py

clean:
	rm -rf runs .pytest_cache .mypy_cache .ruff_cache

bench-ckpt: data-tiny
	OMP_NUM_THREADS=1 uv run torchrun --standalone --nproc-per-node=2 bench/ckpt_async.py \
		--config configs/tiny.yaml --root runs/bench-ckpt --out results/cpu-laptop/ckpt_async.json
