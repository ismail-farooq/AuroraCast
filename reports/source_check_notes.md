## Findings and decisions (hand-written, 2026-11-24)

These notes are appended to the generated table above. Edit `reports/source_check_notes.md`, not
the generated file.

### APIs that changed vs. the original spec
- **SWPC `products/solar-wind/{mag,plasma}-*.json` are gone (HTTP 404).** The live solar wind
  now comes from `json/rtsw/rtsw_mag_1m.json` and `rtsw_wind_1m.json` (list of objects, ~24 h of
  1-min rows, newest first). Each row has `source` and `active`. On 2026-11-24 the feed mixed three
  spacecraft: **SOLAR1** (active), **IMAP**, and **ACE**; **DSCOVR does not appear**. The loader
  must keep only `active == true` rows and record the source in every response.
- **Kp JSON** (`products/noaa-planetary-k-index.json`) is now a list of objects
  (`time_tag`, `Kp`, `a_running`, `station_count`), not the older list-of-lists with a header row.
- **OVATION** (`json/ovation_aurora_latest.json`) still uses `coordinates: [[lon, lat, aurora], ...]`
  (65,160 cells, 1 deg lon x 1 deg lat). Baseline only.

### DMSP SSJ: workable, but split across two archives
- **SPDF CDF v1.1.2** (`dmsp-fNN_ssj_precipitating-electrons-ions_YYYYMMDD_v1.1.2.cdf`) contains the
  exact targets with uncertainties: `ELE_TOTAL_ENERGY_FLUX(_STD)`, `ELE_AVG_ENERGY(_STD)`, plus
  `SC_AACGM_LAT`, `SC_AACGM_LTIME`, 19-channel differential flux, and ions. Verified by opening a
  sample file (F17, 2014-03-06). **Coverage ends in 2014** (F16 2003-2014, F17/F18 2009-2014).
  About **13 MB per satellite-day**, so 3 satellites x 5 years is roughly 70 GB if kept whole; the
  download step must reduce each file to the needed columns and drop the raw file.
- **NCEI** has raw SSJ/5 binary (`j5fSSYYDDD.gz`) for F16/F17/F18 through **2026**. These are
  uncalibrated counts. Using them means writing a binary parser plus counts-to-flux calibration.
  Docs exist in the NCEI `doc/` folder. This is risky and I would avoid it as the main path.
- **Madrigal (CEDAR)** has processed `F16/F17/F18 flux/energy values` HDF5 files
  (`dms_YYYYMMDD_NNe.001.hdf5`). Checked for 2016-05-31, 2018-03-01, and 2024-05-31. This is the
  practical source for 2015-2024. Its download API asks for a name, email, and affiliation as
  query parameters. We need to decide what to send (a generic project identity, or yours with your
  OK).
- **Proposed DMSP plan (needs your OK at notebook 01):** F16, F17, F18 for **2010-2024**. Use SPDF
  CDF for 2010-2014 and Madrigal for 2015-2024. Cross-calibrate the two on overlapping days if
  Madrigal also covers 2010-2014. Otherwise document the processing change as a known
  discontinuity at 2015.
- **Split implication:** these DMSP satellites exist only from 2003, so the electron-flux model
  can't train on solar cycles 21-23. For that target the split becomes: train on cycle 24
  (2010 to Dec 2019), test on cycle 25 (Dec 2019 onward), with orbit-grouped CV inside training.
  The Kp/Dst models use OMNI and can keep the full cycles 21-24 train / cycle 25 test split.

### Other
- **DONKI**: `api.nasa.gov` works with `DEMO_KEY`, which is rate-limited (about 30/h, 50/day).
  Add a free `NASA_API_KEY` to `.env`. The keyless mirror `kauai.ccmc.gsfc.nasa.gov` timed out
  from this network.
- **Penticton F10.7** is reachable but slow (about 20 s). OMNI and GFZ both carry F10.7 as fallbacks.
- **Aurorasaurus**: the website is up, but I found no public API host. This item is optional and
  parked until later.
- **NCAR GLOW** (notebook 06) has not been checked yet. I'll test it when we get there.
