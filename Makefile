# Aurora Forecast task runner. Requires GNU make (Windows: `choco install make`).
# Works from Git Bash / WSL / Linux / macOS.

ifeq ($(OS),Windows_NT)
  PY := .venv/Scripts/python.exe
else
  PY := .venv/bin/python
endif

NOTEBOOKS := $(sort $(wildcard notebooks/[0-9][0-9]_*.py))

.PHONY: help lock setup check-sources data notebooks train api web test lint clean

help:
	@echo "setup check-sources data notebooks train api web test lint clean"

setup:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -r requirements.txt -e .
	cd web && npm install
	$(PY) -m ipykernel install --sys-prefix --name aurora --display-name "Python (aurora)"
	$(PY) -m pre_commit install

lock:  ## re-resolve requirements.txt from pyproject.toml
	uv pip compile pyproject.toml --all-extras --universal --python-version 3.11 -o requirements.txt

check-sources:
	$(PY) scripts/check_sources.py --out reports/source_check.md

data:
	$(PY) -m aurora.io download --all

notebooks:
	@for nb in $(NOTEBOOKS); do \
	  echo "== $$nb"; \
	  $(PY) -m jupytext --to ipynb $$nb || exit 1; \
	  $(PY) -m papermill -k aurora $${nb%.py}.ipynb $${nb%.py}.ipynb --cwd notebooks || exit 1; \
	done

train:
	$(PY) -m aurora.models train --all

api:
	$(PY) -m uvicorn api.main:app --reload --port 8000

web:
	cd web && npm run dev

test:
	$(PY) -m pytest
	$(PY) -m ruff check src api rag tests scripts

lint:
	$(PY) -m ruff check src api rag tests scripts notebooks
	$(PY) -m ruff format --check src api rag tests scripts
	cd web && npm run typecheck

clean:
	rm -rf .pytest_cache .ruff_cache web/dist
