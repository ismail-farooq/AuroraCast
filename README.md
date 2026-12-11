# AuroraCast

**01:198:439 - Introduction to Data Science**
Ismail Farooq

**Live site:** https://auroracast-live.vercel.app

## Project video

https://github.com/user-attachments/assets/fb662d04-f172-48d9-9344-32e6eff4e218

Higher quality (1080p): [docs/AuroraCast_video.mp4](docs/AuroraCast_video.mp4)

## Contents

- [What it does](#what-it-does)
- [The data](#the-data)
- [How aurora forecasts are made in the real world](#how-aurora-forecasts-are-made-in-the-real-world)
- ⭐ **[The notebooks](#the-notebooks) – the main part of the project**
  - 📄 **[Project report (PDF)](reports/AuroraCast_report.pdf)**
  - 🎬 **[Project video (8 min)](#project-video)**
- [Data science components](#data-science-components)
- [Chatbot (RAG)](#chatbot-rag)
- [Experiment tracking with MLflow](#experiment-tracking-with-mlflow)
- [How to download and run it](#how-to-download-and-run-it)
- [Training results](#training-results)

## What it does

AuroraCast predicts where the northern and southern lights (aurora) can be seen right now and
over the next few days, and shows them on an interactive 3D globe.

![The AuroraCast website: the globe with the predicted aurora, and the panels around it](docs/overview.png)

*The live site. The glowing ring is the predicted aurora. The solid white line is its
equatorward edge, and the dashed lines show the uncertainty range. The thin gray line marks
where it gets dark enough (sun 12° below the horizon), and the yellow dot is the place picked
by the user.*

- **Where and how bright.** It uses live measurements of the solar wind, the stream of charged
  particles from the Sun that causes the aurora, to predict how strong the aurora is around the
  globe and how far toward the equator it reaches. The "Where to look" panel lists the best
  dark places to see it right now, with their brightness and color.

  <img src="docs/where-to-look.png" alt="Where to look panel listing the best places to see the aurora now" width="380">

- **Can I see it from here?** Click any place on the globe to find out whether the aurora is
  likely visible there, which direction to look and how high, and whether it is bright enough
  for the eye or only for a camera. The bar compares the predicted brightness with what the
  naked eye needs (about 1,000 rayleigh).

  <img src="docs/observer.png" alt="Observer card: camera only, aim ESE 9 degrees up, green 557.7 nm" width="420">

- **What color.** It estimates whether the aurora would look green (oxygen at 557.7 nm) or red
  (oxygen at 630 nm), based on the physics of how the upper atmosphere glows. This is an
  estimate: there is no record of real aurora colors to check it against.
- **How active the next days will be.** It forecasts geomagnetic activity (the Kp index) for the
  next hour and the next three days, with a band showing the 90% uncertainty range. The aurora
  map can also be switched to about an hour ahead, as far as the solar wind already measured
  upstream of Earth allows.

  <img src="docs/kp-forecast.png" alt="Aurora map time switch and Kp forecast chart with 90% bands" width="380">

- **Current conditions.** It shows the solar wind that is reaching Earth now (magnetic field,
  speed, density) and the latest Kp and Dst values.

  <img src="docs/solar-wind.png" alt="Solar wind now panel" width="380">

The forecast updates automatically about every 15 minutes from public space weather data
(NOAA, NASA and GFZ Potsdam). The prediction models were trained on more than a decade of
satellite measurements. Screenshots were taken from the live site on 6 December 2026, a quiet
night (Kp about 1.5).

## The data

The aurora happens when the solar wind shakes Earth's magnetic field and electrons rain down
into the upper atmosphere, where they make the air glow. To predict it, the project needs
measurements of each step of that chain: the Sun, the solar wind, Earth's magnetic field, and
the electrons themselves.

### Physical quantities

| Quantity | Unit | What it tells us |
|---|---|---|
| Interplanetary magnetic field (Bz, By, total strength) | nT (nanotesla) | The main driver. When Bz points south, solar wind energy gets into Earth's magnetic field. |
| Solar wind speed | km/s | Faster wind delivers more energy. |
| Solar wind density and temperature | particles/cm³, K | How much material hits Earth's magnetic field, and how hard it pushes. |
| Kp index | 0 to 9 | How disturbed Earth's magnetic field is worldwide, every 3 hours. Higher Kp means the aurora reaches lower latitudes. |
| Dst index | nT | How strong a geomagnetic storm is. More negative means a stronger storm. |
| F10.7 solar radio flux and sunspot number | sfu, count | How active the Sun is over the 11-year solar cycle. |
| Coronal mass ejections (CMEs) | speed, direction, time | Large eruptions from the Sun that can cause strong storms 1 to 3 days later. |
| Electron energy flux | mW/m² | How much energy the falling electrons carry: this sets how **bright** the aurora is. |
| Electron mean energy | keV | How deep the electrons reach into the atmosphere: this sets the aurora's **color** and height. |

The last two are what the models learn to predict. Brightness and color follow from them.

### Where the data comes from

| Source | Organization | What it provides | How it is retrieved, and where it is saved |
|---|---|---|---|
| OMNI | NASA Goddard Space Flight Center (SPDF) | Solar wind and magnetic field near Earth since 1963, plus Kp and Dst. Used to train the models. | Text files downloaded over HTTPS from SPDF (`omni2_all_years.dat` hourly, `omni_min<year>.asc` 1-minute) by `src/aurora/io.py`, converted to `data/raw/omni/omni2_hourly.parquet` and `data/raw/omni/omni_1min_<year>.parquet`. |
| DMSP SSJ | US Department of Defense DMSP satellites, via Madrigal (CEDAR) and NASA SPDF | Measurements of the falling electrons, from satellites flying over the poles, 2010 to 2024. These are the targets the brightness and color models learn from. | Madrigal's web services (registered name and email from `.env`), one HDF5 file per satellite per day, reduced by `src/aurora/io.py` to `data/raw/dmsp/madrigal/<year>/dms_<date>_<sat>e.parquet`. NASA SPDF CDF files go to `data/raw/dmsp/spdf/<year>/`. |
| DONKI | NASA Community Coordinated Modeling Center (CCMC) | A catalog of coronal mass ejections and geomagnetic storms. | NASA API (`api.nasa.gov/DONKI`, key from `.env`) in 60-day pieces, saved as `data/raw/cme/donki_cme.json` and `donki_gst.json`. Live: re-read every 30 min by the poller. |
| SOHO/LASCO CME catalog | NASA / ESA SOHO mission (CDAW) | A longer history of coronal mass ejections. | One text file from NASA CDAW, saved as `data/raw/cme/lasco_univ_all.txt`. |
| GOES X-ray flux | NOAA GOES satellites | Solar flare activity. | Yearly flare reports from NOAA NCEI, saved as `data/raw/goes/goes-xrs-report_<year>.txt` and combined into `goes_flares_legacy.parquet`. |
| Real-time solar wind (RTSW) | NOAA Space Weather Prediction Center (SWPC) | Live solar wind from spacecraft about 1.5 million km toward the Sun, used for the live forecast. | JSON feeds from `services.swpc.noaa.gov` (`rtsw_mag_1m`, `rtsw_wind_1m`, `rtsw_ephemerides_1h`), read by `api/poller.py` with `src/aurora/serve.py`. The forecast goes into `data/live/snapshot.json`, and the deployed site's copy is published to the `live-data` branch by GitHub Actions. Copies are kept in `data/raw/live/rtsw/`. |
| Live Kp, Dst, F10.7 | NOAA SWPC, WDC for Geomagnetism Kyoto | The current state of Earth's magnetic field and the Sun. | SWPC JSON feeds (`noaa-planetary-k-index.json`, `kyoto-dst.json`, `f107_cm_flux.json`), read by the same poller into `data/live/snapshot.json`. |
| Kp and F10.7 archive | GFZ Potsdam (Germany) | The official Kp index and solar radio flux. | One text file from `kp.gfz.de`, saved as `data/raw/indices/gfz_kp_since_1932.txt`. The poller re-reads it every 6 hours for the live F10.7. |
| Sunspot number | SILSO, Royal Observatory of Belgium | The sunspot record. | Daily and monthly CSV files from SILSO, saved as `data/raw/solar/SN_d_tot_V2.0.csv` and `SN_m_tot_V2.0.csv`. |

The historical data is downloaded with `python -m aurora.io download --all` (or `make data`), and
every download is recorded with its URL and checksum in `data/raw/manifest.json`. The raw files
are too large for GitHub; `data/samples/` holds one small example of each.

All sources are public. The live data comes from NOAA SWPC, the official US source for space
weather forecasts and alerts. AuroraCast is a student project, not an operational forecast.

## How aurora forecasts are made in the real world

Space weather centers like NOAA's Space Weather Prediction Center (SWPC) use the same chain of
measurements:

- **Days ahead.** Forecasters watch the Sun for eruptions (coronal mass ejections) in
  coronagraph images. A computer model of the solar wind (WSA-Enlil) estimates when the
  eruption's cloud will reach Earth, usually 1 to 3 days later. From this they issue the 3-day Kp
  forecast and storm watches.
- **The last hour.** When the solar wind passes the spacecraft at L1, about 1.5 million km away,
  there are roughly 30 to 90 minutes of warning. SWPC feeds these measurements into OVATION
  Prime, a model built from decades of DMSP satellite measurements of the falling electrons. It
  turns the solar wind into a map of where the aurora is and how strong, which is SWPC's
  "30-minute aurora forecast".
- **Checking what really happened.** Magnetometers on the ground measure how much Earth's
  magnetic field is disturbed (this is where Kp and Dst come from), and all-sky cameras and
  satellites record the aurora itself.

AuroraCast follows the same steps with the same kinds of data. The difference is the model: in
place of OVATION's fixed formulas, it uses machine learning trained on DMSP satellite data, and
it gives an uncertainty range with each prediction. OVATION Prime is used only as a point of
comparison.

## The notebooks

The notebooks in `notebooks/` tell the project's story in order, from raw data to the final
evaluation. Each one is saved with its outputs (tables and figures), so it can be read on
GitHub without running anything.

| Notebook | What it does |
|---|---|
| [**01 – Acquire and audit**](notebooks/01_acquire_and_audit.ipynb) | Checks the downloaded data: what time span each source covers, where the gaps are, how the Kp values from two sources agree, how many storms each solar cycle had, and how many DMSP satellite passes there are for each storm level (including the missing satellites during the May 2024 storm). |
| [**02 – Clean and align**](notebooks/02_clean_and_align.ipynb) | Cleans the data and lines it up in time. Missing-value codes become blanks, only short gaps in the solar wind are filled (and flagged), and the values the models predict are never filled. Each 10-second DMSP measurement gets its magnetic coordinates and is paired with the solar wind that was hitting Earth at that moment. It also checks that the live system's solar-wind travel-time rule matches NASA's, and builds a catalog of storms. |
| [**03 – Explore, features and splits**](notebooks/03_eda_features.ipynb) | Explores the data with charts and builds the model inputs (features), such as solar-wind averages over the last 30 minutes to 24 hours. It also fixes, once, how the data is split into training and test periods by time and solar cycle, never by random rows, so the test years are truly unseen. |
| [**04 – Supervised models**](notebooks/04_supervised_models.ipynb) | Trains the prediction models: aurora brightness and electron energy by location, and Kp and Dst for the next hour and the next 1–3 days. It compares gradient-boosted trees (LightGBM) with neural networks (an MLP and an LSTM) and with simple baselines, and adds 90% uncertainty ranges that are checked separately for quiet times and storms. |
| [**04 – Supervised models (Kp/Dst rerun)**](notebooks/04_supervised_models.kpdst.ipynb) | The Kp and Dst part of notebook 04, run again after one input (a 72-hour solar-wind average) was dropped, because the live data only covers the last 24 hours. These are the Kp/Dst models the site uses. |
| [**05 – Unsupervised**](notebooks/05_unsupervised.ipynb) | Looks for patterns without labels. It breaks the aurora oval's changing shape into a few main patterns (PCA), checks them against the aurora edges measured by satellites, and groups solar-wind conditions into typical types (clustering). |
| [**06 – Color physics**](notebooks/06_color_physics.ipynb) (generated by Claude) | Builds the aurora color model: how electrons of a given energy make the air glow green, red or blue, and at what height. It checks the results against published values and creates the color table the globe uses. Since no dataset of real aurora colors exists, this is a physics-based estimate. |
| [**07 – Evaluation**](notebooks/07_evaluation.ipynb) | Tests the final models on the unseen years, including the May 2024 storm. It measures how far off the predicted aurora edge is for each storm level, compares the models with the baselines and with OVATION Prime, checks whether the uncertainty ranges hold up in big storms, explains which inputs matter most (SHAP), and looks at the worst misses. |

## Data science components

| Component | What is done | Files |
|---|---|---|
| **Data collection** | Downloads from 9 public sources, each recorded with its URL and checksum | `src/aurora/io.py`, `data/raw/manifest.json`, notebook 01 |
| **Data cleaning** | Missing-value codes become blanks, only short solar-wind gaps are filled (and flagged), predicted values are never filled, broken satellite days are removed | `src/aurora/cleaning.py`, notebook 02 |
| **Data integration** | Satellite measurements are lined up in time with the solar wind that reached Earth at that moment, and converted to magnetic coordinates (AACGM) | `src/aurora/coords.py`, `src/aurora/cleaning.py`, notebook 02 |
| **Sampling and weighting** | Storm days were downloaded first and only a sample of quiet days, so every row carries a weight that corrects for this in training and in every metric | `src/aurora/io.py` (`download_plan`, `dmsp_day_weights`), notebook 02 |
| **Exploratory data analysis (EDA)** | Coverage and gaps, distributions of the solar wind and aurora strength, storms per solar cycle, how the aurora changes with storm level | notebooks 01 and 03, `reports/data_quality_02.md`, `reports/eda_03.md` |
| **Feature engineering** | Solar-wind averages, minimums, maximums and totals over 30 minutes to 24 hours, solar-wind coupling, time since the last CME, Sun's activity, position and season: 45 inputs for the aurora model, 36 for Kp/Dst | `src/aurora/features.py`, notebook 03 |
| **Train/test splits** | Split by time and solar cycle, never by random rows: train on solar cycle 24, test on cycle 25, plus a split that holds out the May 2024 storm. Cross-validation is grouped by satellite pass, so one pass is never in both training and validation | notebook 03, `data/processed/splits.json` |
| **Supervised learning (regression)** | Predicting electron energy flux and mean energy by location, and Kp and Dst for the next hour and next 1–3 days | `src/aurora/models.py`, notebook 04 |
| **Models compared** | **LightGBM** (gradient-boosted trees, the deployed model), an **MLP** neural network and an **LSTM** (a neural network for time series, for Kp/Dst), both in PyTorch | `src/aurora/models.py` (`lgb_fit`, `train_mlp`, `train_lstm`), notebook 04 |
| **Baselines** | Average aurora for each Kp level (climatology), "same as now" (persistence), and OVATION Prime, the standard operational model | `src/aurora/models.py` (`Climatology`), notebooks 04 and 07 |
| **Uncertainty (prediction intervals)** | 90% ranges from quantile regression, calibrated with conformal prediction (CQR), and checked separately for each storm level | `src/aurora/models.py` (`CQR`, `conformal_quantile`), notebook 04 |
| **Dimensionality reduction (PCA)** | PCA (EOF) of thousands of aurora oval maps, to find the few main ways the oval changes shape | `src/aurora/analogs.py` (`EOF`), notebook 05 |
| **Clustering** | k-means (number of groups chosen by silhouette score) and HDBSCAN on a UMAP embedding, to group solar-wind conditions into typical types | `src/aurora/analogs.py` (`kmeans_select`), notebook 05 |
| **Nearest-neighbor search** | Finds past storms that started under conditions most like today's | `src/aurora/analogs.py` (`AnalogLibrary`), `models/analog_library.parquet` |
| **Evaluation** | Weighted error (RMSE, MAE), event skill scores (TSS, HSS), precision-recall, interval coverage, and the error of the aurora's edge latitude by storm level | `src/aurora/models.py`, `src/aurora/oval.py`, notebook 07, `reports/evaluation_07.md` |
| **Explainability** | SHAP values show which inputs drive the predictions, plus a look at the worst misses | notebook 07 |
| **Experiment tracking** | Every training run is logged with its settings and scores | MLflow (`mlflow/mlflow.db`) |
| **Deployment** | The trained models run on live data every 15 minutes and the results are shown on the website | `api/poller.py`, `src/aurora/serve.py`, `api/export.py`, `.github/workflows/forecast.yml`, `web/` |

## Chatbot (RAG)

AuroraCast also has a chatbot, **"Ask about space weather"**, that answers questions in plain
language. It uses retrieval-augmented generation (RAG):

- **Retrieval:** questions are matched against a library of documents (NOAA SWPC space-weather
  scales, glossary, alerts and forecast discussions, NASA DONKI CME notes, and this project's
  own reports), using sentence-transformers embeddings stored in ChromaDB.
- **Tools:** the chatbot can call the live forecast (`get_current_forecast`) and search past
  storms that started under similar conditions (`find_analog_storms`).
- **Language model:** `openai/gpt-oss-120b`, served by Groq.

**On the live site** there is no server with the vector database, so the search runs in your
browser with [transformers.js](https://huggingface.co/docs/transformers.js): the question is
embedded with an ONNX copy of the same model (all-MiniLM-L6-v2, about 23 MB, downloaded the
first time you click the chat box) and compared with the 9,358 indexed chunks, using the same
routing rules as `rag/route.py`. Only the IDs of the chosen chunks go to a small FastAPI function
on Vercel (`web/api/chat.py`), which adds their text, runs the same chat loop (`rag/chat.py`) on
Groq and returns the answer. The forecast tools read a small `chat_snapshot.json` that GitHub
Actions publishes with the other forecast files. On the 38 retrieval questions of the eval, the
browser search finds the right document as often as the local ChromaDB search (89.5% in the top
3, 100% in the top 6). The function has a simple per-visitor message limit.

To run the full version locally, follow [How to download and run it](#how-to-download-and-run-it)
below, including the optional chatbot steps. After rebuilding the index, `make web-chat`
(`python -m rag.export_web`) regenerates the browser index and the function's files before a
Vercel deploy.

![The chatbot answering "Can I see the aurora in Tromsø tonight?" using the live forecast](docs/chatbot.jpg)

*The chatbot running locally. It called the live forecast tool and answered from the model's
current Kp forecast and aurora edge.*

## Experiment tracking with MLflow

Every training run was logged with [MLflow](https://mlflow.org/): its settings (parameters),
its scores on the test data (metrics) and how long it took. The log is one SQLite file,
[`mlflow/mlflow.db`](mlflow/mlflow.db), with 33 runs. Most of them are in the experiment
`aurora-gate2` (the other experiments hold short test runs).

**All runs.** Each row is one training run: the 8 Kp/Dst models (seconds to about a minute
each) and the aurora models (1 to 3 hours each). The Kp/Dst models were trained more than once,
for example after the 72-hour input was removed.

![MLflow runs table for the aurora-gate2 experiment](docs/mlflow-runs.png)

**One run in detail.** The deployed aurora model (`flux_B_flux`): it ran for 2.7 hours on
3,753,203 training rows and used 1,999 boosting rounds. The metrics are filtered here to the
error on all satellites, for the three methods trained in the same run: the climatology
baseline (0.760), LightGBM (0.575) and the MLP neural network (0.612). The run logged 98
metrics in total.

![MLflow run page for flux_B_flux with metrics and parameters](docs/mlflow-run.png)

**Comparing runs.** The chart view puts the same metric side by side for every aurora run
(split A and split B, including reruns). LightGBM has the lowest error in every run.

![MLflow chart comparing climatology, LightGBM and MLP error across the aurora runs](docs/mlflow-compare.png)

These scores come from the training notebook's own test check. The final numbers in
[Training results](#training-results) come from notebook 07, which scores a different sample of
the same test period (every 10-second measurement at 50° and above, where OVATION is also
defined, instead of one per minute), so they differ slightly (0.606 instead of 0.575 for
split B).

To open it yourself (after the setup steps below):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db
```

Then open http://localhost:5000 and choose **Model training** at the top left.

## How to download and run it

The trained models are included in the repository, so nothing has to be trained to run the site
locally. You need [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/) (it installs
Python 3.11 for you) and [Node.js](https://nodejs.org/) 20 or newer. The commands below are for
Bash (on Windows, use Git Bash).

**1. Download the project**

```bash
git clone https://github.com/ismail-farooq/AuroraCast.git
```

```bash
cd AuroraCast
```

**2. Create the Python environment**

```bash
uv venv --python 3.11 .venv
```

**3. Activate the environment and install the Python packages**

On Windows (Git Bash):

```bash
source .venv/Scripts/activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Then:

```bash
uv pip install -r requirements.txt -e .
```

**4. Install the website's packages**

```bash
cd web && npm install && cd ..
```

**5. Add your settings**

Copy the example settings file. `NASA_API_KEY=DEMO_KEY` works but is rate limited; a free key
comes from https://api.nasa.gov. `GROQ_API_KEY` is only needed for the chatbot (free key from
https://console.groq.com).

```bash
cp .env.example .env
```

Tell the website where the local API runs:

```bash
echo "VITE_API_URL=http://localhost:8000" > web/.env.local
```

**6. (Optional, for the chatbot) Build the chatbot's search index**

```bash
python -m rag.index
```

**7. Start the three parts, each in its own terminal** (activate the environment in each one,
as in step 3)

Terminal 1, the poller: fetches the live space weather data every minute and runs the models.

```bash
python -m api.poller
```

Terminal 2, the API:

```bash
python -m uvicorn api.main:app --port 8000
```

Terminal 3, the website:

```bash
cd web && npm run dev
```

**8. Open the site** at http://localhost:5173. The API's documentation is at
http://localhost:8000/docs.

**Reproducing the models from scratch (optional, slow).** This downloads the raw data (many GB
of DMSP files; the Madrigal download needs `MADRIGAL_USER_*` in `.env`) and reruns notebooks
01–07:

```bash
python -m aurora.io download --all
```

```bash
make notebooks
```

## Training results

**How long it was trained**

- **Aurora model (electron flux and energy, LightGBM):** the deployed model was trained on
  3.75 million satellite measurements (2010 to March 2023). The run took about **2 hours 40
  minutes** on a laptop, including the neural network it was compared with and the uncertainty
  models. All training runs of this model together (both test splits, reruns included) took about 9 hours.
- **Kp and Dst models (8 models, LightGBM):** trained on 1976–2019 hourly data, about
  **3 minutes** in total.

**We stopped training because of time.** Training was capped at 2,000 boosting rounds, and the
aurora model used all of them (1,999): its validation error was still going down when it hit
the cap, so more rounds would probably have helped a little. A final retrain on all years with a
higher cap was planned but skipped for time, so the site serves the model trained up to
March 2023. To fit the laptop's memory and time, the data was also thinned to one measurement
per minute (from one every 10 seconds).

**Results on test data the models never saw** (lower error is better)

| What is predicted | AuroraCast | Simple baseline | OVATION Prime |
|---|---|---|---|
| Aurora strength (electron energy flux), May–Dec 2024, error in log10 units | **0.606** | 0.804 (average for each Kp level) | 1.023 |
| Aurora strength, 2019–2024 (model trained only on solar cycle 24) | **0.586** | 0.734 | 1.075 |
| Aurora edge position, 2019–2024, average error | **1.8° quiet, 4.7° in G5 storms** | 2.4° / 6.4° | 4.3° / 5.4° |
| Kp in the next hour, Dec 2019 onward, error (RMSE) | **0.61** | 0.86 ("same as now") | – |
| 90% uncertainty range, how often the true value falls inside, May–Dec 2024 | **90%** overall, 81% in G5 storms | – | – |

The models have lower error than the baselines on every row of the table, but the biggest storms remain the hardest: the
error grows with storm strength, and the uncertainty range holds the true value less often in
G5 storms than the 90% it aims for. Full numbers are in
[`reports/evaluation_07.md`](reports/evaluation_07.md).
