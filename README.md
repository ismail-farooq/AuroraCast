# Aurora Forecast

Predicts where the aurora is, how bright it is and (as a physics-derived estimate) what colour
it is, from live solar-wind data. It draws the result on a 3D globe and answers questions
through a chatbot with forecast tools.

- **Models:** LightGBM trained on DMSP satellite measurements of precipitating electrons
  (2010-2024), plus Kp and Dst forecasts with 90% conformal intervals.
- **Live data:** SWPC (RTSW solar wind, Kp, Dst, F10.7), GFZ (F10.7) and NASA DONKI (CMEs).
- **Results and limitations:** [MODEL_CARD.md](MODEL_CARD.md).
- **Project status:** [PLAN.md](PLAN.md). Architecture rules and decisions: [CLAUDE.md](CLAUDE.md).

## Results in one table (held-out test data)

| | This project | Baseline |
|---|---|---|
| Electron energy flux RMSE, May-Dec 2024 (log10 mW m^-2) | 0.606 | 0.804 climatology; 1.023 OVATION Prime 2010* |
| Aurora equatorward boundary error (MAE), May-Dec 2024 | 1.7 deg quiet, 3.4 deg G5 | 2.2 / 4.5 deg climatology |
| Next-hour Kp RMSE (cycle 25) | 0.61 | 0.86 persistence |
| 90% interval coverage, flux (May-Dec 2024) | 0.90 overall, 0.81 in G5 storms | |

\* Python port (OvationPyme), 10% low on one IDL reference cell; baseline only.

**Known weaknesses:**
- Extreme storms are underpredicted, and the predicted aurora edge then sits too far poleward
  (+2.9 deg median in G5).
- Kp/Dst forecasts for days 2-3 have no storm skill.
- Absolute flux depends on which DMSP satellite is the reference (a factor of 2-3; see the model
  card).
- **Aurora colour has no ground truth.** It is a physics-derived estimate.

## How it runs

```
SWPC / GFZ / DONKI ──► poller (one process, every 60 s) ──► data/live/snapshot.json ──► FastAPI ──► web globe
                         src/aurora/serve.py                    (atomic write)          (read-only)   + chat
```

- **`api/poller.py`** is the only process that fetches feeds. Each cycle it:
  - shifts the L1 solar wind to Earth's bow shock;
  - builds the same features as in training (`src/aurora/features.py`);
  - runs the deployed models listed in `models/deploy_manifest.json`;
  - writes one snapshot.
  Feeds that fail keep their last good values, and the failure is reported.
- **`api/main.py`** (FastAPI) only reads that snapshot, so any number of workers is safe.
  Endpoints:
  - `/api/health`
  - `/api/conditions`
  - `/api/forecast/kp`
  - `/api/forecast/dst`
  - `/api/oval?frame=now|lead`
  - `/api/sources`
  - `/api/model`
  - `POST /api/chat`

  Every response carries the data age.
- **`web/`** (Vite + React + react-three-fiber) shows the globe, aurora edge, Kp chart,
  observer check and chat.
  - It reads static forecast files when `VITE_DATA_URL` is set, else the API when
    `VITE_API_URL` is set.
  - Otherwise it shows a labelled synthetic mock.
- **`rag/`** is the chatbot:
  - sentence-transformers (all-MiniLM-L6-v2) embeddings in ChromaDB;
  - a corpus of SWPC scales, glossary, alerts and discussion, DONKI CME notes, and this
    project's reports;
  - two tools: `get_current_forecast` and `find_analog_storms`. The second finds nearest
    neighbours among 1,854 past storms on onset conditions.
  - Retrieval uses two collections. The project's own reports are searched only for
    questions about model accuracy, limitations, data or method. General questions get SWPC
    sources first.
  - The LLM is `openai/gpt-oss-120b` on Groq. The project planned Llama 3.3, but Groq no longer
    serves it, so the model was changed on 2026-11-27. The fallback is `qwen/qwen3.8-27b`;
    override with `AURORA_CHAT_MODEL`.
  - Evaluation: `python -m rag.eval.run_eval`, 50 questions; results are in
    `reports/rag_eval_*.md`.

## Quick start

Requires Python 3.11 with [uv](https://docs.astral.sh/uv/), Node 20+, and the trained models in
`models/` (not in git; rebuilt by `make data` and the notebooks).

```
make setup                 # .venv, Python deps, npm install, pre-commit
cp .env.example .env       # add NASA_API_KEY (DONKI) and, for chat, GROQ_API_KEY
make poller                # terminal 1: live feeds -> data/live/snapshot.json
make api                   # terminal 2: http://localhost:8000/docs
make web                   # terminal 3: http://localhost:5173 (VITE_API_URL=http://localhost:8000)
```

- **No `make` on Windows?** Run the commands from the Makefile directly, e.g.
  `.venv/Scripts/python.exe -m api.poller`.
- **Without network access:** `python -m api.poller --fixtures tests/fixtures/live --once`
  writes a snapshot from recorded feeds.
- **Chat setup:**
  1. `python -m rag.ingest` collects the corpus.
  2. `python -m rag.index` builds the vector index.
  3. `python scripts/build_analog_library.py` builds the analog storm library.
- **One-process mode:** `AURORA_EMBED_POLLER=1 uvicorn api.main:app --workers 1` runs the
  poller inside the API process.
- **Cloud / Docker:** `docker compose up -d --build`, then open `http://<host>:8000`. One image
  holds everything the live app needs; `docker-compose.yml` runs it as two services:
  - `poller` fetches the feeds every minute and writes the snapshot to a shared volume;
  - `api` serves the API under `/api` and the built globe page at `/`.

  The image contains the 37 deployed model files (tracked in git and checked against the
  sha256 hashes in `models/deploy_manifest.json` during the build), the analog library, the
  chatbot's ChromaDB index and embedding model (built from `data/raw/rag/corpus.jsonl` at build
  time), and CPU-only PyTorch. Keys come from `.env`: `NASA_API_KEY` goes to the poller,
  `GROQ_API_KEY` to the API; neither is baked into the image. The build needs internet access
  (PyPI, PyTorch, npm, Hugging Face). The image has not been built on the development machine
  (Docker was not running); the same layout was tested locally by serving a `VITE_API_URL=/`
  build of the page from FastAPI.
- **Free hosting without a server (no chat):** Vercel for the page + GitHub Actions for the
  forecast. `.github/workflows/forecast.yml` runs one poller cycle every 15 min
  (`python -m api.poller --once`), writes the API's responses as static JSON files
  (`python -m api.export`, same code as the API) and force-pushes them as one commit to the
  `live-data` branch. The page reads them when built with
  `VITE_DATA_URL=https://raw.githubusercontent.com/ismail-farooq/AuroraCast/live-data`;
  the chat panel is hidden in this mode. Updates come every 15-30 min instead of every
  minute (GitHub may start scheduled runs late). `NASA_API_KEY` can be added as a repository
  secret for DONKI. GitHub disables the schedule after 60 days without repository activity.

## Reproducing the models

`make data` downloads the raw data with a manifest. `make notebooks` runs notebooks 01-07:
download and audit, cleaning, features and splits, supervised models, unsupervised analysis,
colour physics, and evaluation. The deployed files and their hashes are listed in
`models/deploy_manifest.json` (`scripts/make_deploy_manifest.py`). The split B interval models
come from `scripts/export_flux_cqr.py`.

## Data sources and credits

| Source | Used for | Access |
|---|---|---|
| NASA/GSFC SPDF OMNI (1-min and hourly) | training solar wind, Kp/Dst labels | public |
| DMSP SSJ via Madrigal (CEDAR) | electron flux and energy labels, 2010-2024 | public, registered identity |
| GFZ Potsdam Kp, ap, F10.7 | Kp (training), F10.7 (training and live) | CC BY 4.0 (its SN column: CC BY-NC 4.0) |
| NOAA SWPC RTSW, Kp, Kyoto Dst copy, F10.7, alerts, scales, glossary | live inputs, chatbot corpus | public |
| WDC for Geomagnetism, Kyoto | Dst | public; cite WDC Kyoto |
| NASA CCMC DONKI | CME features, chatbot corpus | NASA API |
| SILSO, Royal Observatory of Belgium | sunspot number (analysis) | CC BY-NC 4.0 |
| OvationPyme (OVATION Prime 2010 port) | secondary baseline only | LGPL-3.0, run in a separate environment |

Not for operational use. NOAA SWPC is the official US source for space weather alerts.
