# Single-command entry points - STRUCTURE.md section 6.
# reproduce.md refers to these targets by name; do not rename them.

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

PY      := uv run --project pipeline
PYTHON  := $(PY) python -I -m
CONFIG  ?=
SET     ?=
SEEDS   ?= 0 1 2

.PHONY: help setup corpus kb smoke run sweep metrics figures \
        service-rust service-python lab-up lab-down test lint clean

help:  ## List the available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	 | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup:  ## Create the pipeline virtualenv from uv.lock (exact, no resolution)
	cd pipeline && uv sync --frozen

corpus:  ## raw -> normalize -> align -> sample -> hash
	$(PYTHON) soctriage.corpus.normalize --raw corpus/raw --out corpus/corpus_v1.jsonl
	$(PYTHON) soctriage.corpus.align     --corpus corpus/corpus_v1.jsonl \
	                                     --annotation corpus/annotation/adjudicated.csv
	$(PYTHON) soctriage.corpus.sample    --corpus corpus/corpus_v1.jsonl --out corpus/splits
	cd corpus && sha256sum corpus_v1.jsonl splits/*.jsonl > SHA256SUMS

kb:  ## STIX -> attack_kb/techniques.jsonl + embeddings.npy
	$(PYTHON) soctriage.attack_kb.build_kb --out attack_kb

smoke:  ## 20 alerts, 2 models - verify the pipeline runs end to end
	$(PYTHON) soctriage.harness --config configs/_base.yaml --smoke --n 20

run:  ## Run a single configuration, resume-capable. Usage: make run CONFIG=<name>
	@test -n "$(CONFIG)" || { echo "error: CONFIG is required, e.g. make run CONFIG=llama8b_q4_singlepass_k3"; exit 2; }
	@for s in $(SEEDS); do \
	   echo "== $(CONFIG) seed $$s"; \
	   $(PYTHON) soctriage.harness --config-name "$(CONFIG)" --seed "$$s" --resume; \
	 done

sweep:  ## Run a configuration set sequentially. Usage: make sweep SET=sweep_models
	@test -n "$(SET)" || { echo "error: SET is required, e.g. make sweep SET=sweep_models"; exit 2; }
	$(PYTHON) soctriage.harness --sweep "configs/$(SET).yaml" --seeds "$(SEEDS)" --resume

metrics:  ## results -> metric tables
	$(PYTHON) soctriage.metrics --results results --out analysis/out

figures:  ## All figures and tables into analysis/out
	$(PY) python -I analysis/pareto.py
	$(PY) python -I analysis/privacy_tax.py
	$(PY) python -I analysis/coverage_risk.py
	$(PY) python -I analysis/leakage.py
	$(PY) python -I analysis/generalization.py
	$(PY) python -I analysis/tables.py

service-rust:  ## Build the Rust deployment service (release)
	cd service/rust && cargo build --release --locked

service-python:  ## Install the Python comparison service from its lock file
	cd service/python && uv pip install --require-hashes -r requirements.lock

lab-up:  ## docker compose up
	cd lab && docker compose up -d

lab-down:  ## docker compose down -v
	cd lab && docker compose down -v

test:  ## Run the pipeline test suite
	cd pipeline && uv run pytest -q

lint:  ## Lint and type-check the pipeline
	cd pipeline && uv run ruff check . && uv run ruff format --check . && uv run mypy src

clean:  ## Remove caches only - never results, corpus or attack_kb
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache
