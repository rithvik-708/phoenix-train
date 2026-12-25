# Laptop-safe defaults: at most 4 unit-test workers, distributed tests one at a time.
XDIST ?= 4
NPROC ?= 2
STEPS ?= 50
RUN_ID ?= tiny-w$(NPROC)
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS ?= 2

.PHONY: setup test test-unit test-dist lint fmt typecheck train-tiny spike check clean data data-tiny data-smoke bench-e6 resume-demo elastic-demo bench-ckpt chaos-smoke chaos bench-dry bench-all plots gpu-setup gpu-smoke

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
	uv run mypy phoenix/train phoenix/ckpt phoenix/data phoenix/ft phoenix/chaos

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
	scripts/resume_demo.sh 30 25 10 3 2  # 3 -> 2, not 4: laptop RAM (POSTMORTEM: OOM)

spike:
	OMP_NUM_THREADS=1 uv run python scripts/spike_fsdp2_cpu.py

clean:
	rm -rf runs .pytest_cache .mypy_cache .ruff_cache

bench-ckpt: data-tiny
	OMP_NUM_THREADS=1 uv run torchrun --standalone --nproc-per-node=2 bench/ckpt_async.py \
		--config configs/tiny.yaml --root runs/bench-ckpt --out results/cpu-laptop/ckpt_async.json

# Fault tolerance (week 6). Each fault kind once, 25 s apart, W=2 (min 1): a few minutes.
chaos-smoke: data-tiny
	OMP_NUM_THREADS=1 uv run python -m phoenix.chaos.run --config configs/tiny.yaml \
		--nproc 2 --min-nproc 1 --steps 150 --ckpt-every 5 --hang-timeout-s 6 \
		--fixed-gap-s 25 --start-s 15 --faults all --out runs/chaos-smoke

# 30 minutes of Poisson faults (MTBF 150 s) on W=3 (min 2), then train to the end. W=3, not 4,
# to stay near 2 GB of RAM on a 16 GB laptop (POSTMORTEM: OOM).
CHAOS_STEPS ?= 1600
chaos: data-tiny
	OMP_NUM_THREADS=1 uv run python -m phoenix.chaos.run --config configs/tiny.yaml \
		--nproc 3 --min-nproc 2 --steps $(CHAOS_STEPS) --ckpt-every 20 --hang-timeout-s 10 \
		--duration-s 1800 --mtbf-s 150 --seed 0 --out runs/chaos \
		--report results/cpu-laptop/chaos_30min.json

# Week 7: GPU experiments E1-E5 (docs/RUNBOOK-gpu.md). bench-dry is the laptop-safe CPU
# rehearsal of the whole run list at tiny scale; the rest run on the rented GPU box only.
bench-dry: data-tiny
	scripts/bench_dry.sh

gpu-setup:
	scripts/gpu_setup.sh

gpu-smoke:
	UV_NO_SYNC=1 scripts/gpu_smoke.sh

bench-all:
	UV_NO_SYNC=1 scripts/bench_all.sh

plots:
	uv run --group bench python bench/plot.py $(RESULTS)
