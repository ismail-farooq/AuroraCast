# shortcuts for setup, data, training, running the app etc
# needs GNU make (on windows: choco install make), works in git bash / wsl / linux / mac

ifeq ($(OS),Windows_NT)
  PY := .venv/Scripts/python.exe
else
  PY := .venv/bin/python
endif

# only the run .ipynb files are in git, the jupytext .py versions are kept locally
NOTEBOOK_IPYNB = $(filter-out %.kpdst.ipynb,$(wildcard notebooks/[0-9][0-9]_*.ipynb))

.PHONY: help lock setup check-sources data notebook-sources notebooks train api poller poller-once deploy-manifest web test lint clean

help:
	@echo "setup check-sources data notebooks train api poller poller-once deploy-manifest web test lint clean"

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

notebook-sources:  ## recreate a missing notebooks/NN_name.py from its .ipynb
	@for ipynb in $(NOTEBOOK_IPYNB); do \
	  test -f $${ipynb%.ipynb}.py || $(PY) -m jupytext --to py:percent --opt cell_metadata_filter=-papermill,-execution $$ipynb || exit 1; \
	done

notebooks: notebook-sources
	@# the shell glob (sorted) sees .py files that notebook-sources has just created
	@for nb in notebooks/[0-9][0-9]_*.py; do \
	  echo "== $$nb"; \
	  $(PY) -m jupytext --to ipynb $$nb || exit 1; \
	  $(PY) -m papermill -k aurora $${nb%.py}.ipynb $${nb%.py}.ipynb --cwd notebooks || exit 1; \
	done

train:
	$(PY) -m aurora.models train --all

api:  ## FastAPI; reads data/live/snapshot.json written by the poller
	$(PY) -m uvicorn api.main:app --reload --port 8000

poller:  ## the single live-feed poller (one process only)
	$(PY) -m api.poller

poller-once:
	$(PY) -m api.poller --once

deploy-manifest:  ## record which model files are served (models/deploy_manifest.json)
	$(PY) scripts/make_deploy_manifest.py

web:
	cd web && npm run dev

web-chat:  ## pack the chatbot index + function files for the vercel site (after rag.index)
	$(PY) -m rag.export_web

test:
	$(PY) -m pytest
	$(PY) -m ruff check src api rag tests scripts

lint:
	$(PY) -m ruff check src api rag tests scripts notebooks
	$(PY) -m ruff format --check src api rag tests scripts
	cd web && npm run typecheck

clean:
	rm -rf .pytest_cache .ruff_cache web/dist
