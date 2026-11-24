# Data source reachability check

Generated 2026-11-24 23:05 UTC by `scripts/check_sources.py` (45/49 OK). Regenerate with `make check-sources`. NASA key used: DEMO_KEY.

| | Group | Source | Status | ms | Role | Format check |
|---|---|---|---|---|---|---|
| OK | OMNI | [OMNI2 hourly, all years (fixed-width)](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_all_years.dat) | 200 | 385 | Hourly SW, IMF, Kp, Dst, AE, F10.7, SSN back to 1963 | first line: `1963   1  0 1771 99 99 999 999 999.9 999.9 999.9 999.9 999.9 999.9 999.9 999.9 999.9 999.9 999.9 999.9 999.9 9` |
| OK | OMNI | [OMNI2 hourly format doc](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text) | 200 | 303 | Column definitions and fill values | first line: `O M N I 2  DATA SET` |
| OK | OMNI | [HRO 1-min yearly ASCII (2024)](https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/omni_min2024.asc) | 200 | 413 | 1-min SW/IMF (BSN-shifted) | first line: `2024   1  0  0 51 99   2 999 100   6207      9  0.01 999999    5.34    4.12   -3.34   -0.66   -3.08   -1.45   ` |
| OK | OMNI | [HRO 1-min monthly dir](https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/monthly_1min/) | 200 | 671 | Monthly 1-min files | 550 entries: omni_min198101.asc, omni_min198102.asc, omni_min198103.asc, ..., omni_min202608.asc, omni_min202609.asc, omni_min202610.asc |
| OK | OMNI | [HRO format doc](https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/hroformat.txt) | 200 | 321 | 1-min column definitions | first line: `ftp://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/HRO_format.txt` |
| OK | Indices | [GFZ Kp/ap/Ap/SN/F10.7 since 1932](https://kp.gfz-potsdam.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt) | 200 | 1001 | Definitive Kp (+SN, F10.7) cross-check | first line: `# PURPOSE: This file distributes the geomagnetic planetary three-hour index Kp and associated geomagnetic indi` |
| OK | Indices | [WDC Kyoto Dst final index](https://wdc.kugi.kyoto-u.ac.jp/dst_final/index.html) | 200 | 661 | Definitive Dst cross-check | 4000 bytes read |
| OK | DMSP SSJ | [SPDF CDF v1.1.x - F16 years](https://spdf.gsfc.nasa.gov/pub/data/dmsp/dmspf16/ssj/precipitating-electrons-ions/) | 200 | 268 | Processed SSJ (ELE_TOTAL_ENERGY_FLUX, ELE_AVG_ENERGY, AACGM coords); years listed | 12 entries: 2003/, 2004/, 2005/, ..., 2012/, 2013/, 2014/ |
| OK | DMSP SSJ | [SPDF CDF v1.1.x - F17 years](https://spdf.gsfc.nasa.gov/pub/data/dmsp/dmspf17/ssj/precipitating-electrons-ions/) | 200 | 270 | as above | 6 entries: 2009/, 2010/, 2011/, 2012/, 2013/, 2014/ |
| OK | DMSP SSJ | [SPDF CDF v1.1.x - F18 years](https://spdf.gsfc.nasa.gov/pub/data/dmsp/dmspf18/ssj/precipitating-electrons-ions/) | 200 | 218 | as above | 6 entries: 2009/, 2010/, 2011/, 2012/, 2013/, 2014/ |
| OK | DMSP SSJ | [SPDF CDF F17 2014 daily files](https://spdf.gsfc.nasa.gov/pub/data/dmsp/dmspf17/ssj/precipitating-electrons-ions/2014/) | 200 | 510 | daily CDF files (~13 MB each) | 329 entries: dmsp-f17_ssj_precipitating-electrons-ions_20140101_v1.1.2.cdf, dmsp-f17_ssj_precipitating-electrons-ions_20140102_v1.1.2.cdf, dmsp-f17_ssj_precipitating-electrons-ions_20140103_v1.1.2.cdf, ..., dmsp-f17_ssj_precipitating-electrons-ions_20141229_v1.1.2.cdf, dmsp-f17_ssj_precipitating-electrons-ions_20141230_v1.1.2.cdf, dmsp-f17_ssj_precipitating-electrons-ions_20141231_v1.1.2.cdf |
| OK | DMSP SSJ | [NCEI raw J5 - F17 years](https://www.ncei.noaa.gov/data/dmsp-space-weather-sensors/access/f17/ssj/) | 200 | 481 | Raw SSJ/5 binary (j5fSSYYDDD.gz), uncalibrated counts | 21 entries: 2006/, 2007/, 2008/, ..., 2024/, 2025/, 2026/ |
| OK | DMSP SSJ | [NCEI raw J5 - F18 years](https://www.ncei.noaa.gov/data/dmsp-space-weather-sensors/access/f18/ssj/) | 200 | 432 | as above | 18 entries: 2009/, 2010/, 2011/, ..., 2024/, 2025/, 2026/ |
| OK | DMSP SSJ | [NCEI raw J5 - F17 2015-03 files](https://www.ncei.noaa.gov/data/dmsp-space-weather-sensors/access/f17/ssj/2015/03/) | 200 | 379 | daily raw files | 31 entries: j5f1715060.gz, j5f1715061.gz, j5f1715062.gz, ..., j5f1715088.gz, j5f1715089.gz, j5f1715090.gz |
| OK | DMSP SSJ | [NCEI DMSP documentation](https://www.ncei.noaa.gov/data/dmsp-space-weather-sensors/doc/) | 200 | 413 | Format/calibration docs | 1 entries: .pdf, .pdf |
| OK | DMSP SSJ | [Madrigal instrument list (DMSP)](http://cedar.openmadrigal.org/getInstrumentsService.py) | 200 | 410 | Madrigal web services reachable | first line: `Jicamarca IS Radar,10,jro,-11.950000,283.130000,0.525000,Incoherent Scatter Radars,Danny Scipion,dscipion@igp.` |
| OK | DMSP SSJ | [Madrigal DMSP files 2024-05-31](http://cedar.openmadrigal.org/getExperimentFilesService.py?id=100299826) | 200 | 2627 | Processed SSJ flux/energy HDF5 (dms_YYYYMMDD_NNe.001.hdf5) for 2015+ | first line: `/opt/openmadrigal/madroot/experiments3/2024/dms/31may24/dms_20240531_16s1.001.hdf5,10116,F16 1 sec values (ion` |
| OK | GOES | [GOES-16 XRS L2 1-min avg (science)](https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data/xrsf-l2-avg1m_science/) | 200 | 327 | Archive X-ray flux (GOES-R era, 2017+) | 9 entries: 2017/, 2018/, 2019/, ..., 2023/, 2024/, 2025/ |
| OK | GOES | [GOES-16 XRS flare summary (science)](https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data/xrsf-l2-flsum_science/) | 200 | 284 | Flare catalog (GOES-R era) | 1 entries: .nc, .nc |
| OK | GOES | [GOES 8-15 XRS science (legacy)](https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/) | 200 | 439 | Pre-2017 X-ray flux | 8 entries: goes08/, goes09/, goes10/, ..., goes13/, goes14/, goes15/ |
| OK | GOES | [NGDC legacy GOES XRS flare reports](https://www.ngdc.noaa.gov/stp/space-weather/solar-data/solar-features/solar-flares/x-rays/goes/xrs/) | 200 | 404 | Legacy flare event lists | 1 entries: .txt, .txt |
| OK | CME | [NASA DONKI CME via api.nasa.gov](https://api.nasa.gov/DONKI/CME?startDate=2024-05-01&endDate=2024-05-12&api_key=KEY) | 200 | 1548 | CME events + CMEAnalyses speeds (needs NASA_API_KEY for volume) | list[52] of objects; keys=['activityID', 'catalog', 'startTime', 'instruments', 'sourceLocation', 'activeRegionNum', 'note', 'morphologyKeywords', 'sourceSignatureKeywords', 'generalNoteKeywords', 'cmeAnalyses', 'linkedEvents'] |
| OK | CME | [NASA DONKI GST via api.nasa.gov](https://api.nasa.gov/DONKI/GST?startDate=2024-05-01&endDate=2024-05-31&api_key=KEY) | 200 | 719 | Geomagnetic storm events | list[5] of objects; keys=['gstID', 'startTime', 'allKpIndex', 'link', 'linkedEvents', 'sentNotifications', 'submissionTime', 'versionId'] |
| **FAIL** | CME | [DONKI direct (kauai.ccmc)](https://kauai.ccmc.gsfc.nasa.gov/DONKI/WS/get/CME?startDate=2024-05-01&endDate=2024-05-12) | URLError | 42151 | Keyless DONKI mirror (fallback) | <urlopen error [WinError 10060] A connection attempt failed because the connected party did not properly respond after a period of time, or established connecti |
| OK | CME | [SOHO/LASCO CME catalog (CDAW, text)](https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL_ver2/text_ver/univ_all.txt) | 200 | 279 | Historic CME speeds/widths 1996+ | first line: `========= SOHO/LASCO CME CATALOG==========      LAST UPDATED: 2026/11/19 23:55` |
| OK | Solar | [SILSO daily total sunspot number](https://www.sidc.be/SILSO/DATA/SN_d_tot_V2.0.csv) | 200 | 450 | Daily SSN (V2.0) | first line: `1818;01;01;1818.001;  -1; -1.0;   0;1` |
| OK | Solar | [SILSO monthly total sunspot number](https://www.sidc.be/SILSO/DATA/SN_m_tot_V2.0.csv) | 200 | 564 | Monthly SSN; solar cycle boundaries | first line: `1749;01;1749.042;  96.7; -1.0;   -1;1` |
| OK | Solar | [Penticton F10.7 daily flux table](https://www.spaceweather.gc.ca/solar_flux_data/daily_flux_values/fluxtable.txt) | 200 | 21873 | F10.7 since 2004 (older via OMNI/GFZ) | first line: `fluxdate    fluxtime    fluxjulian    fluxcarrington  fluxobsflux  fluxadjflux  fluxursi` |
| OK | SWPC RT | [RTSW magnetometer 1-min](https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json) | 200 | 952 | Live IMF (Bz/By/Bx GSM); filter active==true | rows=4177; sources={'SOLAR1': 1422, 'ACE': 1320, 'IMAP': 1435}; active=['SOLAR1']; span=2026-11-23T23:04:00 .. 2026-11-24T23:01:00; keys=['time_tag', 'active', 'source', 'range', 'scale', 'sensitivity', 'manual_mode', 'sample_size', 'bt', 'bx_gse']... |
| OK | SWPC RT | [RTSW plasma 1-min](https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json) | 200 | 590 | Live speed/density/temperature; filter active==true | rows=4153; sources={'SOLAR1': 1421, 'ACE': 1301, 'IMAP': 1431}; active=['SOLAR1']; span=2026-11-23T23:04:00 .. 2026-11-24T23:01:00; keys=['time_tag', 'active', 'source', 'proton_speed', 'proton_temperature', 'proton_density', 'proton_vx_gse', 'proton_vy_gse', 'proton_vz_gse', 'proton_vx_gsm']... |
| OK | SWPC RT | [RTSW ephemerides 1-h](https://services.swpc.noaa.gov/json/rtsw/rtsw_ephemerides_1h.json) | 200 | 421 | L1 spacecraft position for propagation delay | list[2144] of objects; keys=['time_tag', 'active', 'source', 'cadence', 'x_gci', 'y_gci', 'z_gci', 'vx_gci', 'vy_gci', 'vz_gci', 'x_gse', 'y_gse'] |
| **FAIL** | SWPC RT | [(legacy) products/solar-wind/mag-1-day.json](https://services.swpc.noaa.gov/products/solar-wind/mag-1-day.json) | HTTP 404 | 169 | Old DSCOVR mag product - expected retired |  |
| **FAIL** | SWPC RT | [(legacy) products/solar-wind/plasma-1-day.json](https://services.swpc.noaa.gov/products/solar-wind/plasma-1-day.json) | HTTP 404 | 205 | Old DSCOVR plasma product - expected retired |  |
| OK | SWPC RT | [Planetary Kp (3-h, 7 days)](https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json) | 200 | 176 | Live Kp | list[63] of objects; keys=['time_tag', 'Kp', 'a_running', 'station_count'] |
| OK | SWPC RT | [Planetary Kp 1-min estimate](https://services.swpc.noaa.gov/json/planetary_k_index_1m.json) | 200 | 178 | Nowcast Kp | list[358] of objects; keys=['time_tag', 'kp_index', 'estimated_kp', 'kp'] |
| OK | SWPC RT | [Kp forecast](https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json) | 200 | 163 | SWPC 3-day Kp forecast (comparison) | list[81] of objects; keys=['time_tag', 'kp', 'observed', 'noaa_scale'] |
| OK | SWPC RT | [Kyoto Dst (quicklook)](https://services.swpc.noaa.gov/products/kyoto-dst.json) | 200 | 216 | Live Dst | list[167] of objects; keys=['time_tag', 'dst'] |
| OK | SWPC RT | [OVATION latest aurora grid](https://services.swpc.noaa.gov/json/ovation_aurora_latest.json) | 200 | 470 | BASELINE ONLY - never a label | Observation Time=2026-11-24T22:58:00Z; Forecast Time=2026-11-25T00:19:00Z; Data Format=[Longitude, Latitude, Aurora]; cells=65160 |
| OK | SWPC RT | [GOES primary X-rays 7-day](https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json) | 200 | 729 | Live X-ray flux | list[20148] of objects; keys=['time_tag', 'satellite', 'flux', 'observed_flux', 'electron_correction', 'electron_contaminaton', 'energy'] |
| OK | SWPC RT | [GOES primary X-ray flares 7-day](https://services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json) | 200 | 187 | Live flare list | list[49] of objects; keys=['time_tag', 'begin_time', 'begin_class', 'max_time', 'max_class', 'max_xrlong', 'max_ratio', 'max_ratio_time', 'current_int_xrlong', 'end_time', 'end_class', 'satellite'] |
| OK | SWPC RT | [F10.7 cm flux](https://services.swpc.noaa.gov/json/f107_cm_flux.json) | 200 | 175 | Live F10.7 | list[124] of objects; keys=['time_tag', 'frequency', 'flux', 'reporting_schedule', 'avg_begin_date', 'ninety_day_mean', 'rec_count'] |
| OK | SWPC RT | [Observed solar cycle indices](https://services.swpc.noaa.gov/json/solar-cycle/observed-solar-cycle-indices.json) | 200 | 323 | Monthly SSN/F10.7 context | list[3334] of objects; keys=['time-tag', 'ssn', 'smoothed_ssn', 'observed_swpc_ssn', 'smoothed_swpc_ssn', 'f10.7', 'smoothed_f10.7'] |
| OK | SWPC RT | [Alerts](https://services.swpc.noaa.gov/products/alerts.json) | 200 | 199 | Live alerts; RAG corpus | list[61] of objects; keys=['product_id', 'issue_datetime', 'message'] |
| OK | SWPC RT | [Forecast discussion](https://services.swpc.noaa.gov/text/discussion.txt) | 200 | 172 | RAG corpus | first line: `Solar Activity` |
| OK | SWPC RT | [3-day forecast](https://services.swpc.noaa.gov/text/3-day-forecast.txt) | 200 | 175 | RAG corpus / comparison | first line: `A. NOAA Geomagnetic Activity Observation and Forecast` |
| OK | RAG docs | [SWPC NOAA scales explanation](https://www.swpc.noaa.gov/noaa-scales-explanation) | 200 | 680 | RAG corpus | 4000 bytes read |
| OK | RAG docs | [SWPC glossary](https://www.swpc.noaa.gov/content/space-weather-glossary) | 200 | 513 | RAG corpus | 4000 bytes read |
| OK | Optional | [Aurorasaurus website](https://www.aurorasaurus.org/) | 200 | 471 | Sighting reports (optional validation) | 4000 bytes read |
| **FAIL** | Optional | [Aurorasaurus API host](https://api.aurorasaurus.org/) | URLError | 42 | Guessed API host - unverified | <urlopen error [Errno 11001] getaddrinfo failed> |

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
