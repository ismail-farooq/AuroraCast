# Data samples

**Due to storage limitations, only one example per data category is included in this
repository.** The full data set is far larger: the DMSP downloads alone were about 430 GB
(about 14 GB kept on disk after reduction), plus several GB of OMNI, indices and processed
tables. The full data live locally in `data/raw/` and `data/processed/` (both gitignored) and
are re-created with `make data` (download scripts and `data/raw/manifest.json`) and
notebooks 01–03.

Each file here sits at the same relative path as the original under `data/`, so
`samples/raw/omni/omni_1min_2024.parquet` is an excerpt of `data/raw/omni/omni_1min_2024.parquet`.
Where possible the excerpt covers the **10–11 May 2024 geomagnetic storm** (G5), the strongest
storm in the test period. Excerpts keep the original format and columns; only rows are cut.
Nothing was edited, filled or invented.

Total: 31 files, about 4 MB.

## Raw downloads (`raw/`)

| Sample | Category | What is included |
|---|---|---|
| `raw/omni/omni_1min_2024.parquet` | OMNI 1-min solar wind (2009–2026, one file per year) | 2024-05-10 to 2024-05-12, 2,880 rows |
| `raw/omni/omni2_hourly.parquet` | OMNI hourly, parquet | 2024-05-10 to 2024-05-12, 48 rows |
| `raw/omni/omni2_all_years.dat` | OMNI hourly, original text file | 2024 days 131–132, 48 of 561,024 lines |
| `raw/dmsp/madrigal/2024/dms_20240510_18e.parquet` | DMSP SSJ via Madrigal, one file per satellite-day | F18, 2024-05-10 18:00–19:00 UTC, 2,059 rows |
| `raw/dmsp/madrigal/progress.md` | DMSP download progress by storm stratum | whole file |
| `raw/dmsp/madrigal_g2_aacgm45/2024/dms_20240510_18e.parquet` | DMSP G2+ re-download (\|AACGM\| ≥ 45 cut) | F18, 2024-05-10 18:00–19:00 UTC, 2,002 rows |
| `raw/dmsp/spdf/2012/spdf_f16_20120315.parquet` | DMSP SSJ via SPDF (cross-check) | F16, 2012-03-15 00:00–01:00 UTC, 3,600 rows |
| `raw/goes/goes-xrs-report_2008.txt` | GOES X-ray flare reports (one file per year) | whole file (2008) |
| `raw/indices/gfz_kp_since_1932.txt` | GFZ Kp, ap, F10.7, SN | header + May 2024, 71 of 34,701 lines |
| `raw/solar/SN_m_tot_V2.0.csv` | SILSO sunspot number | monthly file, whole |
| `raw/cme/donki/donki_cme_20240417_20240615.json` | NASA DONKI CMEs (2-month files) | whole file |
| `raw/cme/donki/donki_gst_20240417_20240615.json` | NASA DONKI geomagnetic storms | whole file |
| `raw/cme/lasco_univ_all.txt` | SOHO/LASCO CME catalog | header + May 2024, 196 of 43,563 lines |
| `raw/rag/corpus.jsonl` | Chatbot corpus (SWPC pages, DONKI notes, project docs) | first 20 of 9,086 documents |
| `raw/live/rtsw/rtsw_mag_20261127T1715Z.json.gz` | Live SWPC RTSW snapshots (every 6 h) | one snapshot, whole |
| `raw/live/ovation/ovation_20261127T1707Z.json.gz` | Live SWPC OVATION grid (baseline only) | one snapshot, whole |

## Processed tables (`processed/`)

| Sample | Category | What is included |
|---|---|---|
| `processed/dmsp_ssj_10s.parquet` | Cleaned DMSP, 10-s bins (24.6M rows, 1.3 GB) | F18, 2024-05-10 18:00–19:00 UTC, 202 rows |
| `processed/dmsp_10s/dms_20100101_16e.json` | Per-file cleaning audit (one per satellite-day) | one file |
| `processed/dmsp_10s_g2/dms_20100405_16e.json` | Same, for the G2+ re-download | one file |
| `processed/features_flux/year=2024.parquet` | Flux-model feature table (1 bin per minute) | 2024-05-10 18:00–19:00 UTC, 34 rows |
| `processed/features_kpdst.parquet` | Kp/Dst feature table (hourly) | 2024-05-10 to 2024-05-12, 48 rows |
| `processed/omni_1min_clean.parquet` | Cleaned OMNI 1-min with `was_filled` flags | 2024-05-10 to 2024-05-12, 2,880 rows |
| `processed/omni_hourly_clean.parquet` | Cleaned OMNI hourly | 2024-05-10 to 2024-05-12, 48 rows |
| `processed/dmsp_boundaries.parquet` | Observed equatorward oval boundaries per pass | 2024-05-10 to 2024-05-12, 114 rows |
| `processed/oval_maps_3h.npz` | 3-hourly MLat × MLT oval maps (notebook 05) | 2024-05-10 to 2024-05-12, 12 of 41,816 maps |
| `processed/ovation_op2010_tracks.parquet` | OVATION Prime 2010 baseline along DMSP tracks | 2024-05-10 18:00–19:00 UTC, 202 rows |
| `processed/ovation_op2010_hourly_dF.parquet` | OVATION coupling, hourly | whole file |
| `processed/storm_catalog.parquet` | Storm catalog (analog library source) | whole file |
| `processed/dmsp_retention_map.parquet` | Retention map r (old Madrigal cut) | whole file |
| `processed/dmsp_domain_thresholds.csv` | Per-sector domain thresholds (diagnostic) | whole file |

`data/processed/splits.json` (the train/test split definitions) is tracked in full, outside
this folder.

## Live output (`live/`)

| Sample | What is included |
|---|---|
| `live/snapshot.json` | One snapshot written by the poller (`api/poller.py`) and served by the API: conditions, Kp/Dst forecasts, oval grid, feed status |

## Credits and licenses

Same sources as the main README: NASA/GSFC SPDF OMNI (public); DMSP SSJ via the CEDAR
Madrigal database (public); NOAA NCEI GOES X-ray reports (public); GFZ Potsdam Kp, ap and
F10.7 (CC BY 4.0; its SN column CC BY-NC 4.0); SILSO, Royal Observatory of Belgium (CC BY-NC
4.0); NASA CCMC DONKI (public); the SOHO/LASCO CME catalog, generated and maintained at the
CDAW Data Center by NASA and The Catholic University of America in cooperation with the Naval
Research Laboratory (SOHO is a project of international cooperation between ESA and NASA);
NOAA SWPC real-time products (public).
