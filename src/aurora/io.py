"""Raw data acquisition and parsing.

Parsers return values exactly as published (fill values intact); `aurora.cleaning` turns fills
into NaN using the `FILLS` dictionaries defined next to each parser here. Every download is
recorded in `data/raw/manifest.json` (source, URL, path, bytes, sha256, rows, date range,
retrieval time).

CLI:  python -m aurora.io download --all | --source omni_hourly omni_1min ...
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "manifest.json"
UA = "aurora-forecast/0.1 (research; python-requests)"

# --------------------------------------------------------------------------------------
# URLs (verified 2026-11-24, see reports/source_check.md)
# --------------------------------------------------------------------------------------
SPDF = "https://spdf.gsfc.nasa.gov/pub/data"
URL_OMNI2_ALL = f"{SPDF}/omni/low_res_omni/omni2_all_years.dat"
URL_OMNI_HRO_YEAR = SPDF + "/omni/high_res_omni/omni_min{year}.asc"
URL_OMNI_HRO_MONTH = SPDF + "/omni/high_res_omni/monthly_1min/omni_min{year}{month:02d}.asc"
URL_GFZ_KP = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
URL_SILSO_DAILY = "https://www.sidc.be/SILSO/DATA/SN_d_tot_V2.0.csv"
URL_SILSO_MONTHLY = "https://www.sidc.be/SILSO/DATA/SN_m_tot_V2.0.csv"
URL_LASCO = "https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL_ver2/text_ver/univ_all.txt"
URL_DONKI = "https://api.nasa.gov/DONKI/{kind}"
URL_GOES_LEGACY_FLARES = (
    "https://www.ngdc.noaa.gov/stp/space-weather/solar-data/solar-features/solar-flares/"
    "x-rays/goes/xrs/goes-xrs-report_{year}.txt"
)
URL_GOESR = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes"
URL_SPDF_SSJ = SPDF + "/dmsp/dmspf{sat}/ssj/precipitating-electrons-ions/{year}/"
URL_MADRIGAL = "https://cedar.openmadrigal.org"
SWPC = "https://services.swpc.noaa.gov"
URL_OVATION_LATEST = f"{SWPC}/json/ovation_aurora_latest.json"  # BASELINE ONLY, never a label
URL_RTSW = {
    "mag": f"{SWPC}/json/rtsw/rtsw_mag_1m.json",
    "wind": f"{SWPC}/json/rtsw/rtsw_wind_1m.json",
    "ephem": f"{SWPC}/json/rtsw/rtsw_ephemerides_1h.json",
}

# --------------------------------------------------------------------------------------
# HTTP + manifest
# --------------------------------------------------------------------------------------
_session: requests.Session | None = None


def session() -> requests.Session:
    """Shared HTTP session with a project user agent."""
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers["User-Agent"] = UA
    return _session


def download(
    url: str,
    dest: Path,
    *,
    params: dict | None = None,
    overwrite: bool = False,
    retries: int = 4,
    timeout: int = 300,
) -> Path:
    """Stream `url` to `dest` atomically (tmp file + rename) with retry/backoff.

    Skips the request if `dest` exists and `overwrite` is False.
    """
    dest = Path(dest)
    if dest.exists() and not overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with session().get(url, params=params, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        heartbeat()
            tmp.replace(dest)
            return dest
        except (requests.RequestException, OSError):
            if attempt == retries - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(2**attempt * 3)
    raise RuntimeError("unreachable")


def sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ManifestEntry:
    """One raw artefact in data/raw/manifest.json."""

    source: str
    name: str
    url: str
    path: str  # relative to repo root
    bytes: int
    sha256: str
    rows: int | None
    start: str | None
    end: str | None
    retrieved_utc: str
    notes: str = ""


def load_manifest(path: Path = MANIFEST) -> dict[str, dict]:
    """Manifest keyed by `name`."""
    if not path.exists():
        return {}
    return {e["name"]: e for e in json.loads(path.read_text(encoding="utf-8"))}


def record(
    source: str,
    name: str,
    url: str,
    path: Path,
    *,
    rows: int | None = None,
    start: object = None,
    end: object = None,
    notes: str = "",
    manifest_path: Path = MANIFEST,
) -> ManifestEntry:
    """Add or replace a manifest entry for `path`."""
    path = Path(path)
    entry = ManifestEntry(
        source=source,
        name=name,
        url=url,
        path=path.resolve().relative_to(ROOT).as_posix() if path.is_absolute() else path.as_posix(),
        bytes=path.stat().st_size,
        sha256=sha256(path),
        rows=rows,
        start=None if start is None else str(start),
        end=None if end is None else str(end),
        retrieved_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        notes=notes,
    )
    m = load_manifest(manifest_path)
    m[name] = asdict(entry)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(sorted(m.values(), key=lambda e: e["name"]), indent=1) + "\n",
        encoding="utf-8",
    )
    return entry


def _span(df: pd.DataFrame, col: str = "time") -> tuple[object, object]:
    return (df[col].min(), df[col].max()) if len(df) else (None, None)


# --------------------------------------------------------------------------------------
# Fixed-width helpers
# --------------------------------------------------------------------------------------
def fortran_fill(fmt: str) -> float | None:
    """Fill value for an OMNI Fortran format: all nines in width-1 characters.

    I4 -> 999, F6.1 -> 999.9, F9.0 -> 9999999., F8.2 -> 9999.99.
    """
    m = re.fullmatch(r"([IF])(\d+)(?:\.(\d+))?", fmt)
    if not m:
        raise ValueError(fmt)
    kind, w, d = m.group(1), int(m.group(2)), int(m.group(3) or 0)
    chars = w - 1
    if kind == "I":
        return float(10**chars - 1)
    int_digits = chars - 1 - d  # minus the decimal point
    return float(10**int_digits - 1) + (1 - 10.0**-d if d else 0.0)


def _doy_to_time(year: pd.Series, doy: pd.Series, hour: pd.Series, minute=0) -> pd.Series:
    base = pd.to_datetime(year.astype(int).astype(str) + "-01-01", utc=True)
    return (
        base
        + pd.to_timedelta(doy.astype(int) - 1, unit="D")
        + pd.to_timedelta(hour.astype(int), unit="h")
        + pd.to_timedelta(minute if np.isscalar(minute) else minute.astype(int), unit="m")
    )


# --------------------------------------------------------------------------------------
# OMNI hourly (OMNI2), 1963-present
# --------------------------------------------------------------------------------------
OMNI2_COLS: list[tuple[str, str]] = [
    ("year", "I4"), ("doy", "I4"), ("hour", "I3"), ("bartels", "I5"),
    ("imf_sc_id", "I3"), ("sw_sc_id", "I3"), ("n_imf_pts", "I4"), ("n_sw_pts", "I4"),
    ("b_mag_avg_nt", "F6.1"), ("b_vec_mag_nt", "F6.1"), ("b_lat_gse_deg", "F6.1"),
    ("b_lon_gse_deg", "F6.1"), ("bx_gse_nt", "F6.1"), ("by_gse_nt", "F6.1"),
    ("bz_gse_nt", "F6.1"), ("by_gsm_nt", "F6.1"), ("bz_gsm_nt", "F6.1"),
    ("sigma_b_mag_nt", "F6.1"), ("sigma_b_vec_nt", "F6.1"), ("sigma_bx_nt", "F6.1"),
    ("sigma_by_nt", "F6.1"), ("sigma_bz_nt", "F6.1"), ("t_k", "F9.0"), ("n_cc", "F6.1"),
    ("v_kms", "F6.0"), ("v_lon_deg", "F6.1"), ("v_lat_deg", "F6.1"), ("na_np", "F6.3"),
    ("pdyn_npa", "F6.2"), ("sigma_t_k", "F9.0"), ("sigma_n_cc", "F6.1"),
    ("sigma_v_kms", "F6.0"), ("sigma_v_lon_deg", "F6.1"), ("sigma_v_lat_deg", "F6.1"),
    ("sigma_na_np", "F6.3"), ("e_field_mvm", "F7.2"), ("beta", "F7.2"),
    ("mach_alfven", "F6.1"), ("kp10", "I3"), ("ssn", "I4"), ("dst_nt", "I6"),
    ("ae_nt", "I5"), ("pflux_1mev", "F10.2"), ("pflux_2mev", "F9.2"),
    ("pflux_4mev", "F9.2"), ("pflux_10mev", "F9.2"), ("pflux_30mev", "F9.2"),
    ("pflux_60mev", "F9.2"), ("mag_flag", "I3"), ("ap_nt", "I4"), ("f107_sfu", "F6.1"),
    ("pcn", "F6.1"), ("al_nt", "I6"), ("au_nt", "I6"), ("mach_ms", "F5.1"),
]  # fmt: skip
OMNI2_FILLS: dict[str, float] = {
    n: fortran_fill(f) for n, f in OMNI2_COLS if n not in ("year", "doy", "hour", "mag_flag")
}


def kp10_to_kp(kp10: pd.Series | np.ndarray) -> np.ndarray:
    """OMNI Kp*10 code (33 = 3+, 37 = 4-, 40 = 4) to decimal Kp (3.333, 3.667, 4.0)."""
    k = np.asarray(kp10, dtype=float)
    tens, ones = np.floor(k / 10), np.mod(k, 10)
    frac = np.select([ones == 0, ones == 3, ones == 7], [0.0, 1 / 3, 2 / 3], np.nan)
    return tens + frac


def parse_omni2_hourly(path: Path) -> pd.DataFrame:
    """Parse omni2_all_years.dat (whitespace separated, 55 words) to a DataFrame with `time`."""
    names = [n for n, _ in OMNI2_COLS]
    df = pd.read_csv(path, sep=r"\s+", header=None, names=names, engine="c")
    df.insert(0, "time", _doy_to_time(df["year"], df["doy"], df["hour"]))
    return df


# --------------------------------------------------------------------------------------
# OMNI high-resolution 1-min (HRO), BSN time-shifted
# --------------------------------------------------------------------------------------
OMNI_HRO_COLS: list[tuple[str, str]] = [
    ("year", "I4"), ("doy", "I4"), ("hour", "I3"), ("minute", "I3"),
    ("imf_sc_id", "I3"), ("sw_sc_id", "I3"), ("n_imf_pts", "I4"), ("n_sw_pts", "I4"),
    ("pct_interp", "I4"), ("timeshift_s", "I7"), ("rms_timeshift_s", "I7"),
    ("rms_pfn", "F6.2"), ("dbot1_s", "I7"), ("b_mag_nt", "F8.2"), ("bx_gse_nt", "F8.2"),
    ("by_gse_nt", "F8.2"), ("bz_gse_nt", "F8.2"), ("by_gsm_nt", "F8.2"),
    ("bz_gsm_nt", "F8.2"), ("rms_sd_b_nt", "F8.2"), ("rms_sd_bvec_nt", "F8.2"),
    ("v_kms", "F8.1"), ("vx_gse_kms", "F8.1"), ("vy_gse_kms", "F8.1"),
    ("vz_gse_kms", "F8.1"), ("n_cc", "F7.2"), ("t_k", "F9.0"), ("pdyn_npa", "F6.2"),
    ("e_field_mvm", "F7.2"), ("beta", "F7.2"), ("mach_alfven", "F6.1"),
    ("x_sc_gse_re", "F8.2"), ("y_sc_gse_re", "F8.2"), ("z_sc_gse_re", "F8.2"),
    ("x_bsn_gse_re", "F8.2"), ("y_bsn_gse_re", "F8.2"), ("z_bsn_gse_re", "F8.2"),
    ("ae_nt", "I6"), ("al_nt", "I6"), ("au_nt", "I6"), ("symd_nt", "I6"),
    ("symh_nt", "I6"), ("asyd_nt", "I6"), ("asyh_nt", "I6"), ("pcn", "F7.2"),
    ("mach_ms", "F5.1"),
]  # fmt: skip
OMNI_HRO_FILLS: dict[str, float] = {
    n: fortran_fill(f) for n, f in OMNI_HRO_COLS if n not in ("year", "doy", "hour", "minute")
}


def parse_omni_hro(path: Path) -> pd.DataFrame:
    """Parse an OMNI 1-min ASCII file (yearly or monthly) to float32 columns + `time`."""
    names = [n for n, _ in OMNI_HRO_COLS]
    df = pd.read_csv(path, sep=r"\s+", header=None, names=names, engine="c")
    t = _doy_to_time(df["year"], df["doy"], df["hour"], df["minute"])
    df = df.drop(columns=["year", "doy", "hour", "minute"]).astype("float32")
    # float32 cannot hold 9999999. exactly for T; keep T and timeshift as float64.
    for c in ("t_k", "timeshift_s", "rms_timeshift_s", "dbot1_s"):
        df[c] = df[c].astype("float64")
    df.insert(0, "time", t)
    return df


# --------------------------------------------------------------------------------------
# GFZ Kp (definitive, 3-hourly) + daily SN and F10.7
# --------------------------------------------------------------------------------------
GFZ_DAILY_COLS = (
    ["year", "month", "day", "days", "days_m", "bsr", "dB"]
    + [f"kp{i}" for i in range(1, 9)]
    + [f"ap{i}" for i in range(1, 9)]
    + ["Ap", "SN", "F107obs", "F107adj", "D"]
)


def parse_gfz_kp(path: Path) -> pd.DataFrame:
    """GFZ daily file -> long 3-hourly table: time (interval start), kp, ap, sn, f107obs, f107adj.

    Missing Kp is -1.000 in the source; kept as published.
    """
    df = pd.read_csv(path, sep=r"\s+", comment="#", header=None, names=GFZ_DAILY_COLS)
    day = pd.to_datetime(df[["year", "month", "day"]], utc=True)
    rows = []
    for i in range(8):
        rows.append(
            pd.DataFrame(
                {
                    "time": day + pd.Timedelta(hours=3 * i),
                    "kp": df[f"kp{i + 1}"].to_numpy(),
                    "ap": df[f"ap{i + 1}"].to_numpy(),
                    "sn": df["SN"].to_numpy(),
                    "f107obs": df["F107obs"].to_numpy(),
                    "f107adj": df["F107adj"].to_numpy(),
                    "definitive": df["D"].to_numpy(),
                }
            )
        )
    return pd.concat(rows).sort_values("time", ignore_index=True)


# --------------------------------------------------------------------------------------
# SILSO sunspot number
# --------------------------------------------------------------------------------------
def parse_silso_daily(path: Path) -> pd.DataFrame:
    """SILSO SN_d_tot_V2.0.csv -> time, ssn, ssn_std, n_obs, definitive (-1 = missing)."""
    df = pd.read_csv(
        path, sep=";", header=None,
        names=["year", "month", "day", "frac", "ssn", "ssn_std", "n_obs", "definitive"],
    )  # fmt: skip
    df.insert(0, "time", pd.to_datetime(df[["year", "month", "day"]], utc=True))
    return df.drop(columns=["year", "month", "day", "frac"])


def parse_silso_monthly(path: Path) -> pd.DataFrame:
    """SILSO SN_m_tot_V2.0.csv -> time (month start), ssn, ssn_std, n_obs, definitive."""
    df = pd.read_csv(
        path, sep=";", header=None,
        names=["year", "month", "frac", "ssn", "ssn_std", "n_obs", "definitive"],
    )  # fmt: skip
    df.insert(0, "time", pd.to_datetime(df[["year", "month"]].assign(day=1), utc=True))
    return df.drop(columns=["year", "month", "frac"])


# Solar cycle minima (SILSO, 13-month smoothed SN; https://www.sidc.be/SILSO/cyclesminmax).
CYCLE_STARTS: dict[int, str] = {
    20: "1964-10-01", 21: "1976-03-01", 22: "1986-09-01", 23: "1996-08-01",
    24: "2008-12-01", 25: "2019-12-01",
}  # fmt: skip


def solar_cycle(times: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Solar cycle number for each timestamp (cycle 20 onwards; earlier -> 19)."""
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    edges = pd.DatetimeIndex([pd.Timestamp(v, tz="UTC") for v in CYCLE_STARTS.values()])
    idx = np.searchsorted(edges.asi8, t.asi8, side="right")
    return np.asarray(list(CYCLE_STARTS))[0] - 1 + idx


# --------------------------------------------------------------------------------------
# SOHO/LASCO CME catalog (CDAW)
# --------------------------------------------------------------------------------------
_LASCO_RE = re.compile(
    r"^(\d{4}/\d{2}/\d{2})\s+(\d{2}:\d{2}:\d{2})\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)"
    r"\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*(.*)$"
)


def _num(s: str) -> float:
    s = s.rstrip("*")
    return float(s) if re.fullmatch(r"-?[\d.]+(e[+-]?\d+)?", s, re.I) else np.nan


def parse_lasco(path: Path) -> pd.DataFrame:
    """CDAW univ_all.txt -> one row per CME (first C2 appearance).

    `halo` is True when the central PA is 'Halo' (width 360). Asterisks (poorly determined
    values) are stripped; `remarks` keeps the free text.
    """
    rows = []
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        m = _LASCO_RE.match(line)
        if not m:
            continue
        g = m.groups()
        rows.append(
            {
                "time": pd.Timestamp(f"{g[0].replace('/', '-')} {g[1]}", tz="UTC"),
                "cpa_deg": _num(g[2]),
                "halo": g[2].lower() == "halo",
                "width_deg": _num(g[3]),
                "v_linear_kms": _num(g[4]),
                "v2_init_kms": _num(g[5]),
                "v2_final_kms": _num(g[6]),
                "v2_20rs_kms": _num(g[7]),
                "accel_ms2": _num(g[8]),
                "mass_g": _num(g[9]),
                "ke_erg": _num(g[10]),
                "mpa_deg": _num(g[11]),
                "remarks": g[12].strip(),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# NASA DONKI
# --------------------------------------------------------------------------------------
def donki_chunks(start: date, end: date, days: int = 60) -> Iterable[tuple[date, date]]:
    """Split [start, end] into windows of at most `days` days (DONKI limit is 60)."""
    s = start
    while s <= end:
        e = min(s + timedelta(days=days - 1), end)
        yield s, e
        s = e + timedelta(days=1)


def parse_donki_cme(records: list[dict]) -> pd.DataFrame:
    """Flatten DONKI CME records using the most accurate CME analysis per event.

    Includes the earliest WSA-Enlil Earth arrival estimate if one was run.
    """
    rows = []
    for r in records:
        analyses = r.get("cmeAnalyses") or []
        best = next(
            (a for a in analyses if a.get("isMostAccurate")), analyses[0] if analyses else {}
        )
        arrivals = [
            e.get("estimatedShockArrivalTime")
            for a in analyses
            for e in (a.get("enlilList") or [])
            if e.get("estimatedShockArrivalTime") and e.get("isEarthGB", True)
        ]
        rows.append(
            {
                "activity_id": r.get("activityID"),
                "time": pd.Timestamp(r["startTime"]).tz_convert("UTC")
                if pd.Timestamp(r["startTime"]).tzinfo
                else pd.Timestamp(r["startTime"], tz="UTC"),
                "speed_kms": best.get("speed"),
                "half_angle_deg": best.get("halfAngle"),
                "latitude_deg": best.get("latitude"),
                "longitude_deg": best.get("longitude"),
                "type": best.get("type"),
                "enlil_arrival": pd.Timestamp(min(arrivals)).tz_convert("UTC")
                if arrivals
                else pd.NaT,
                "n_analyses": len(analyses),
                "note": (r.get("note") or "")[:500],
            }
        )
    return pd.DataFrame(rows)


def fetch_donki(kind: str, start: date, end: date, api_key: str, outdir: Path) -> list[Path]:
    """Download DONKI `kind` (CME, GST, FLR, IPS) in 60-day chunks as JSON files."""
    paths = []
    for s, e in donki_chunks(start, end):
        dest = outdir / f"donki_{kind.lower()}_{s:%Y%m%d}_{e:%Y%m%d}.json"
        if not dest.exists():
            r = session().get(
                URL_DONKI.format(kind=kind),
                params={"startDate": s.isoformat(), "endDate": e.isoformat(), "api_key": api_key},
                timeout=120,
            )
            if r.status_code == 429:
                raise RuntimeError("DONKI rate limit hit; set NASA_API_KEY in .env")
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(r.text or "[]", encoding="utf-8")
        paths.append(dest)
    return paths


# --------------------------------------------------------------------------------------
# GOES flare catalogs
# --------------------------------------------------------------------------------------
def parse_goes_legacy_flares(path: Path) -> pd.DataFrame:
    """NGDC goes-xrs-report_YYYY.txt (SWPC event format) -> start, peak, end, class, region.

    Columns (fixed): 1-2 data code, 3-5 station, 6-11 yymmdd, 14-17 start, 19-22 end,
    24-27 max, 29-34 location, 60 class letter, 62-63 class x10, 81-85 region.
    """
    rows = []
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        if len(line) < 63 or not line[5:11].isdigit():
            continue
        yy, mm, dd = int(line[5:7]), int(line[7:9]), int(line[9:11])
        year = 1900 + yy if yy >= 70 else 2000 + yy
        day = pd.Timestamp(year=year, month=mm, day=dd, tz="UTC")

        def hhmm(s: str, day: pd.Timestamp = day) -> pd.Timestamp:
            s = s.strip()
            return (
                day + pd.Timedelta(hours=int(s[:2]), minutes=int(s[2:])) if s.isdigit() else pd.NaT
            )

        letter, mag = line[59:60].strip(), line[60:63].strip()
        try:
            factor = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}[letter]
            peak_flux = factor * float(mag) / 10
        except (KeyError, ValueError):
            peak_flux = np.nan
        start, end, peak = hhmm(line[13:17]), hhmm(line[18:22]), hhmm(line[23:27])
        if pd.notna(start) and pd.notna(end) and end < start:
            end += pd.Timedelta(days=1)
        if pd.notna(start) and pd.notna(peak) and peak < start:
            peak += pd.Timedelta(days=1)
        rows.append(
            {
                "start": start,
                "peak": peak,
                "end": end,
                "class": f"{letter}{float(mag) / 10:.1f}" if letter and mag.isdigit() else None,
                "peak_flux_wm2": peak_flux,
                "location": line[28:34].strip() or None,
                "region": line[80:85].strip() or None,
            }
        )
    return pd.DataFrame(rows)


def parse_goesr_flsum(path: Path) -> pd.DataFrame:
    """GOES-R XRS flare summary netCDF -> one row per flare_id (start, peak, end, class).

    Each flare has status rows EVENT_START / EVENT_PEAK / EVENT_END (and POST_EVENT).
    `time` is seconds since 2000-01-01 12:00 UTC (leap seconds ignored, per file metadata).
    """
    import h5py

    with h5py.File(path, "r") as f:
        t = pd.Timestamp("2000-01-01 12:00", tz="UTC") + pd.to_timedelta(f["time"][:], unit="s")
        df = pd.DataFrame(
            {
                "time": t,
                "flare_id": f["flare_id"][:],
                "status": [s.decode() if isinstance(s, bytes) else s for s in f["status"][:]],
                "class": [s.decode() if isinstance(s, bytes) else s for s in f["flare_class"][:]],
                "xrsb_flux": f["xrsb_flux"][:].astype("float64"),
            }
        )
    piv = df.pivot_table(index="flare_id", columns="status", values="time", aggfunc="first")
    peak = df[df.status == "EVENT_PEAK"].drop_duplicates("flare_id").set_index("flare_id")
    out = pd.DataFrame(
        {
            "start": piv.get("EVENT_START"),
            "peak": piv.get("EVENT_PEAK"),
            "end": piv.get("EVENT_END"),
            "class": peak["class"],
            "peak_flux_wm2": peak["xrsb_flux"],
        }
    )
    return out.reset_index().sort_values("start", ignore_index=True)


# --------------------------------------------------------------------------------------
# DMSP SSJ
# --------------------------------------------------------------------------------------
SSJ_KEEP = [
    "SC_GEOCENTRIC_LAT", "SC_GEOCENTRIC_LON", "SC_GEOCENTRIC_R",
    "SC_AACGM_LAT", "SC_AACGM_LTIME",
    "ELE_TOTAL_ENERGY_FLUX", "ELE_TOTAL_ENERGY_FLUX_STD",
    "ELE_AVG_ENERGY", "ELE_AVG_ENERGY_STD",
    "ION_TOTAL_ENERGY_FLUX", "ION_AVG_ENERGY",
]  # fmt: skip


def reduce_spdf_ssj_cdf(path: Path, sat: int) -> pd.DataFrame:
    """Read an SPDF SSJ CDF and keep only position + integrated electron/ion columns (1 s)."""
    import cdflib

    c = cdflib.CDF(str(path))
    t = cdflib.cdfepoch.to_datetime(c.varget("Epoch"))
    out = pd.DataFrame({"time": pd.to_datetime(t, utc=True)})
    for v in SSJ_KEEP:
        out[v.lower()] = np.asarray(c.varget(v), dtype="float32")
    out.insert(1, "sat", np.int8(sat))
    return out


def list_spdf_ssj(sat: int, year: int) -> list[str]:
    """CDF file names available at SPDF for one satellite-year."""
    r = session().get(URL_SPDF_SSJ.format(sat=sat, year=year), timeout=60)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    return sorted(
        set(re.findall(r"dmsp-f\d+_ssj_precipitating-electrons-ions_\d{8}_v[\d.]+\.cdf", r.text))
    )


URL_NCEI_SSJ = "https://www.ncei.noaa.gov/data/dmsp-space-weather-sensors/access/f{sat}/ssj/{year}/{month:02d}/"


def ncei_raw_ssj_days(sat: int, year: int, month: int) -> set[date]:
    """Days with a raw SSJ/5 file (j5fSSYYDDD.gz) at NCEI for one satellite-month.

    Used only to tell "Madrigal never processed this day" apart from "no SSJ data at all".
    """
    r = session().get(URL_NCEI_SSJ.format(sat=sat, year=year, month=month), timeout=120)
    if r.status_code == 404:
        return set()
    r.raise_for_status()
    out = set()
    for yy, doy in re.findall(rf"j5f{sat:02d}(\d{{2}})(\d{{3}})\.gz", r.text):
        out.add(date(2000 + int(yy), 1, 1) + timedelta(days=int(doy) - 1))
    return out


def fetch_spdf_ssj_day(sat: int, day: date, _listing: dict | None = None) -> Path | None:
    """Download one SPDF SSJ CDF (v1.1.x), reduce to SSJ_KEEP columns, delete the CDF.

    Returns the parquet path, or None if SPDF has no file for that sat-day. Used for the
    Madrigal cross-check (notebook 02), not as a training source.
    """
    out = RAW / "dmsp" / "spdf" / str(day.year) / f"spdf_f{sat}_{day:%Y%m%d}.parquet"
    if out.exists():
        return out
    cache = _listing if _listing is not None else {}
    key = (sat, day.year)
    if key not in cache:
        cache[key] = list_spdf_ssj(sat, day.year)
    names = [n for n in cache[key] if f"_{day:%Y%m%d}_" in n]
    if not names:
        return None
    url = URL_SPDF_SSJ.format(sat=sat, year=day.year) + names[-1]
    cdf = download(url, out.with_suffix(".cdf"))
    try:
        _to_parquet(reduce_spdf_ssj_cdf(cdf, sat), out)
    finally:
        cdf.unlink(missing_ok=True)
    return out


def madrigal_identity() -> dict[str, str]:
    """Madrigal download identity from .env (MADRIGAL_USER_*). Raises if unset."""
    _load_dotenv()
    ident = {
        "user_fullname": os.environ.get("MADRIGAL_USER_NAME", ""),
        "user_email": os.environ.get("MADRIGAL_USER_EMAIL", ""),
        "user_affiliation": os.environ.get("MADRIGAL_USER_AFFILIATION", ""),
    }
    if not all(ident.values()):
        raise RuntimeError("Set MADRIGAL_USER_NAME / _EMAIL / _AFFILIATION in .env")
    return ident


def madrigal_ssj_files(day: date) -> dict[int, str]:
    """Madrigal server paths of SSJ `flux/energy values` HDF5 files for `day`, keyed by sat.

    A day can have several experiments (experiments3/experiments4); all are searched.
    """
    q = {
        "code": 8100, "startyear": day.year, "startmonth": day.month, "startday": day.day,
        "starthour": 0, "startmin": 0, "startsec": 0, "endyear": day.year,
        "endmonth": day.month, "endday": day.day, "endhour": 23, "endmin": 59, "endsec": 59,
        "local": 0,
    }  # fmt: skip
    exps = session().get(f"{URL_MADRIGAL}/getExperimentsService.py", params=q, timeout=120).text
    stamp = f"{day:%Y%m%d}"
    found: dict[int, tuple[str, int]] = {}
    for line in exps.splitlines():
        exp_id = line.split(",", 1)[0]
        if not exp_id.isdigit():
            continue
        files = (
            session()
            .get(f"{URL_MADRIGAL}/getExperimentFilesService.py", params={"id": exp_id}, timeout=120)
            .text
        )
        for path, d, sat, ver in _MAD_SSJ_RE.findall(files):
            if d == stamp and (int(sat) not in found or int(ver) > found[int(sat)][1]):
                found[int(sat)] = (path, int(ver))
    return {sat: p for sat, (p, _) in found.items()}


HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"


def download_madrigal(server_path: str, dest: Path) -> Path:
    """Download one Madrigal file as HDF5 (fileType=-2) using the .env identity.

    Madrigal answers a missing file with HTTP 200 and an HTML message, so the HDF5 signature is
    checked; a non-HDF5 response raises FileNotFoundError and leaves no file behind.
    """
    params = {"fileName": server_path, "fileType": -2, **madrigal_identity()}
    p = download(f"{URL_MADRIGAL}/getMadfile.cgi", dest, params=params, overwrite=True)
    with open(p, "rb") as f:
        magic = f.read(8)
    if magic != HDF5_MAGIC:
        p.unlink(missing_ok=True)
        raise FileNotFoundError(server_path)
    return p


def madrigal_guess_path(day: date, sat: int, version: int = 1) -> str:
    """Usual Madrigal server path of an SSJ flux/energy file (experiments3, version .001)."""
    mon = day.strftime("%b").lower()
    return (
        f"/opt/openmadrigal/madroot/experiments3/{day.year}/dms/{day.day:02d}{mon}{day:%y}/"
        f"dms_{day:%Y%m%d}_{sat}e.{version:03d}.hdf5"
    )


MADRIGAL_SSJ_1D = [
    "gdlat", "glon", "gdalt", "mlat", "mlt",
    "el_i_ener", "el_i_flux", "el_m_ener", "ion_i_ener", "ion_m_ener",
]  # fmt: skip


def reduce_madrigal_ssj(
    path: Path, min_abs_mlat: float | None = None, min_abs_aacgm: float | None = None
) -> pd.DataFrame:
    """Madrigal SSJ HDF5 -> 1-s table of position + integrated electron/ion quantities.

    Units as published: el_i_ener / ion_i_ener eV cm^-2 s^-1 sr^-1, el_i_flux cm^-2 s^-1 sr^-1,
    el_m_ener / ion_m_ener eV, gdalt km. Madrigal `mlat`/`mlt` are kept for reference only;
    AACGM coordinates are computed in notebook 02. The 19-channel spectra and the redundant
    Table Layout (about 98% of the file) are dropped.

    Cuts: `min_abs_mlat` filters on Madrigal's own mlat (main download, 2026-11-24).
    `min_abs_aacgm` filters on AACGM-v2 latitude computed here from geodetic position (G2+
    re-download, 2026-11-25), which is complete above the cut in every longitude sector.
    """
    import h5py

    with h5py.File(path, "r") as f:
        g = f["Data/Array Layout/1D Parameters"]
        ts = f["Data/Array Layout/timestamps"][:]
        out = pd.DataFrame({"time": pd.to_datetime(ts, unit="s", utc=True)})
        out["sat"] = np.int8(g["sat_id"][0]) if len(ts) else np.int8(0)
        for k in MADRIGAL_SSJ_1D:
            out[k] = g[k][:].astype("float32")
    if min_abs_mlat is not None:
        out = out[out["mlat"].abs() >= min_abs_mlat].reset_index(drop=True)
    if min_abs_aacgm is not None:
        from aurora.coords import geo_to_aacgm

        a, _, _ = geo_to_aacgm(out["time"], out["gdlat"], out["glon"], out["gdalt"])
        out = out[np.abs(a) >= min_abs_aacgm].reset_index(drop=True)
    return out


_MAD_SSJ_RE = re.compile(r"(/[^,\s]+/dms_(\d{8})_(\d+)e\.(\d+)\.hdf5)")


def madrigal_ssj_index(year: int, workers: int = 6, cache_dir: Path | None = None) -> pd.DataFrame:
    """All Madrigal SSJ flux/energy files for one year: day, sat, version, server_path.

    One call lists the year's DMSP experiments; their file lists are fetched in parallel.
    When a sat-day has several versions or experiments, the highest version is kept. The result
    is cached as CSV, except for the current year, which is still growing.
    """
    from concurrent.futures import ThreadPoolExecutor

    cache_dir = cache_dir or RAW / "dmsp" / "madrigal"
    cache = cache_dir / f"index_{year}.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["day"])
    q = {
        "code": 8100, "startyear": year, "startmonth": 1, "startday": 1, "starthour": 0,
        "startmin": 0, "startsec": 0, "endyear": year, "endmonth": 12, "endday": 31,
        "endhour": 23, "endmin": 59, "endsec": 59, "local": 0,
    }  # fmt: skip
    exps = session().get(f"{URL_MADRIGAL}/getExperimentsService.py", params=q, timeout=300).text
    ids = [ln.split(",", 1)[0] for ln in exps.splitlines() if ln.split(",", 1)[0].isdigit()]

    def files(exp_id: str) -> str:
        for attempt in range(4):
            try:
                r = session().get(
                    f"{URL_MADRIGAL}/getExperimentFilesService.py",
                    params={"id": exp_id},
                    timeout=180,
                )
                r.raise_for_status()
                return r.text
            except requests.RequestException:
                time.sleep(3 * 2**attempt)
        raise RuntimeError(f"Madrigal file list failed for experiment {exp_id}")

    with ThreadPoolExecutor(workers) as ex:
        texts = list(ex.map(files, ids))
    rows = [
        {"day": pd.Timestamp(m[1]), "sat": int(m[2]), "version": int(m[3]), "server_path": m[0]}
        for t in texts
        for m in _MAD_SSJ_RE.findall(t)
    ]
    df = pd.DataFrame(rows, columns=["day", "sat", "version", "server_path"])
    df = df[df.day.dt.year == year]
    df = df.sort_values(["day", "sat", "version"]).drop_duplicates(["day", "sat"], keep="last")
    df = df.reset_index(drop=True)
    if year < datetime.now(UTC).year:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    return df


KP_ACTIVE = 11 / 3  # Kp 4-
# Day strata by daily max Kp, most severe first. This is also the download priority order.
STRATA = ["G5", "G4", "G3", "G2", "G1", "active", "quiet"]


def day_population(kp: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Every day in [start, end) with its daily max Kp and stratum (G5..G1, active, quiet).

    `active` means max Kp >= 4- but below G1. Days with no valid Kp are dropped.
    """
    from aurora.cleaning import g_level

    k = kp[(kp.time >= pd.Timestamp(start, tz="UTC")) & (kp.time < pd.Timestamp(end, tz="UTC"))]
    daily = k.set_index("time")["kp"].where(lambda x: x >= 0).resample("1D").max().dropna()
    df = pd.DataFrame({"day": daily.index.date, "kp_max": daily.to_numpy()})
    g = g_level(df.kp_max).astype(int)
    df["stratum"] = np.where(g > 0, "G" + pd.Series(g).astype(str), "quiet")
    df.loc[(g == 0) & (df.kp_max >= KP_ACTIVE - 1e-6), "stratum"] = "active"
    return df.reset_index(drop=True)


def download_plan(
    pop: pd.DataFrame, quiet_frac: float = 1 / 3, seed: int = 2024, keep: Iterable[date] = ()
) -> pd.DataFrame:
    """Priority-ordered day list: all storm/active days (G5 first, shuffled within each
    stratum), then a random `quiet_frac` subset of quiet days in random order.

    Because each stratum is a random permutation, stopping at any point leaves a random
    subsample of the strata reached so far. `stratum_weights` turns it into unbiased weights.
    Quiet days in `keep` (already downloaded) are always part of the quiet subset.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for s in STRATA:
        d = pop[pop.stratum == s]
        if s == "quiet":
            kept = d[d.day.isin(set(keep))]
            rest = d[~d.day.isin(set(keep))]
            n_more = max(int(round(len(d) * quiet_frac)) - len(kept), 0)
            rest = rest.iloc[rng.permutation(len(rest))[:n_more]]
            d = pd.concat([kept, rest])
        parts.append(d.iloc[rng.permutation(len(d))])
    plan = pd.concat(parts, ignore_index=True)
    plan["priority"] = np.arange(len(plan))
    return plan


def stratum_weights(pop: pd.DataFrame, sampled_days: Iterable[date]) -> pd.DataFrame:
    """Post-hoc inverse-probability weights per stratum: N_population / N_sampled.

    `sampled_days` should be the days that actually have DMSP data, so the weights stay correct
    even if the download stopped early or Madrigal lacks some days. That assumes missingness
    is random within a stratum, which notebook 01 checks. Returns stratum, n_pop, n_sampled,
    weight. A stratum with no sampled days gets weight NaN and is flagged by the caller.
    """
    s = set(sampled_days)
    n_pop = pop.groupby("stratum").size()
    n_smp = pop[pop.day.isin(s)].groupby("stratum").size()
    out = pd.DataFrame({"n_pop": n_pop, "n_sampled": n_smp}).reindex(STRATA).fillna(0).astype(int)
    out["weight"] = (out.n_pop / out.n_sampled.replace(0, np.nan)).astype(float)
    return out.rename_axis("stratum").reset_index()


def dl_dmsp_madrigal(
    days: Iterable[date],
    sats: Iterable[int] = (16, 17, 18),
    workers: int = 3,
    min_abs_mlat: float | None = 40.0,
    on_progress: Callable[[pd.DataFrame], None] | None = None,
    base_dir: Path | None = None,
    min_abs_aacgm: float | None = None,
    manifest_name: str = "dmsp_madrigal",
) -> pd.DataFrame:
    """Download Madrigal SSJ files for `days`, reduce, delete HDF5.

    Reduction cut: |Madrigal mlat| >= `min_abs_mlat` (main download) or, if `min_abs_aacgm` is
    given, |AACGM| >= `min_abs_aacgm` computed locally (G2+ re-download). Output goes to
    `base_dir` (default data/raw/dmsp/madrigal).

    Days are processed in the order given. `on_progress(coverage)` is called every 10 days.

    Resumable: sat-days already reduced are skipped. Every attempted sat-day is logged to
    data/raw/dmsp/madrigal/coverage.csv with status ok / not_in_madrigal / error. That log
    is the coverage record used in the notebook 01 audit.
    """
    from concurrent.futures import ThreadPoolExecutor

    madrigal_identity()  # fail fast
    sats = sorted(set(sats))
    base = base_dir or RAW / "dmsp" / "madrigal"
    cov_path = base / "coverage.csv"
    base.mkdir(parents=True, exist_ok=True)
    if min_abs_aacgm is not None:
        min_abs_mlat = None

    def one_day(day: date) -> list[dict]:
        out_dir = base / str(day.year)
        done = {s: out_dir / f"dms_{day:%Y%m%d}_{s}e.parquet" for s in sats}
        if all(p.exists() for p in done.values()):
            return [{"day": day, "sat": s, "status": "ok", "rows": None} for s in sats]

        def row(
            s: int, status: str, n: int | None = None, path: str | None = None, nbytes: int = 0
        ) -> dict:
            return {"day": day, "sat": s, "status": status, "rows": n, "path": path,
                    "bytes_dl": nbytes}  # fmt: skip

        def fetch(s: int, server_path: str) -> dict:
            pq = done[s]
            h5 = pq.with_suffix(".hdf5")
            try:
                download_madrigal(server_path, h5)
                nbytes = h5.stat().st_size
                d = reduce_madrigal_ssj(h5, min_abs_mlat=min_abs_mlat, min_abs_aacgm=min_abs_aacgm)
                _to_parquet(d, pq)
                return row(s, "ok", len(d), server_path, nbytes)
            except FileNotFoundError:
                return row(s, "not_found", 0, server_path)
            except Exception as e:  # noqa: BLE001
                return row(s, f"error: {type(e).__name__}", None, server_path)
            finally:
                h5.unlink(missing_ok=True)

        # Fast path: the usual server path (no slow experiment listing needed).
        rows = {
            s: row(s, "ok") if done[s].exists() else fetch(s, madrigal_guess_path(day, s))
            for s in sats
        }
        missing = [s for s in sats if rows[s]["status"] != "ok"]
        if missing:  # slow path: ask Madrigal where the files actually are
            try:
                files = madrigal_ssj_files(day)
            except Exception as e:  # noqa: BLE001
                files = None
                for s in missing:
                    rows[s] = row(s, f"error: list {type(e).__name__}")
            if files is not None:
                for s in missing:
                    if s not in files:
                        rows[s] = row(s, "not_in_madrigal", 0)
                    elif files[s] != rows[s]["path"]:
                        rows[s] = fetch(s, files[s])
        return [{k: v for k, v in r.items() if k != "path"} for r in rows.values()]

    days = list(days)  # keep the caller's priority order (see download_plan)
    results: list[dict] = []
    with ThreadPoolExecutor(workers) as ex:
        for i, rows in enumerate(ex.map(one_day, days), 1):
            heartbeat()
            results.extend(rows)
            if i % 10 == 0 or i == len(days):
                cov = pd.DataFrame(results)
                if cov_path.exists():
                    old = pd.read_csv(cov_path, parse_dates=["day"])
                    old["day"] = old["day"].dt.date
                    # Newest row wins, except a resumed "ok" row (no transfer, bytes 0) must not
                    # erase the byte count of the original download: sort by bytes (stable, so
                    # ties keep old-then-new order) and keep the last row per sat-day.
                    cov = pd.concat([old, cov], ignore_index=True)
                    cov["bytes_dl"] = cov["bytes_dl"].fillna(0)
                    cov = cov.sort_values("bytes_dl", kind="stable")
                    cov = cov.drop_duplicates(["day", "sat"], keep="last")
                cov.sort_values(["day", "sat"]).to_csv(cov_path, index=False)
                results = []
                ok = (cov.status == "ok").sum()
                print(f"   {i}/{len(days)} days; coverage log: {ok} ok sat-days", flush=True)
                if on_progress is not None:
                    on_progress(cov)
    cov = pd.read_csv(cov_path, parse_dates=["day"])
    size = sum(p.stat().st_size for p in base.glob("*/dms_*e.parquet"))
    record("Madrigal CEDAR", manifest_name, URL_MADRIGAL, cov_path, rows=int((cov.status == "ok").sum()),
           start=cov.day.min().date(), end=cov.day.max().date(),
           notes=(f"SSJ flux/energy reduced to |AACGM|>={min_abs_aacgm} (local)" if min_abs_aacgm is not None
                  else f"SSJ flux/energy reduced to |Madrigal mlat|>={min_abs_mlat}")
                 + f"; sats {sats}; {size / 1e9:.2f} GB parquet; days from download_plan.csv")  # fmt: skip
    return cov


G2_AACGM_DIR = RAW / "dmsp" / "madrigal_g2_aacgm45"


def g2plus_days(base: Path | None = None) -> list[date]:
    """G2+ days (G5 first), from the population written by the main download."""
    base = base or RAW / "dmsp" / "madrigal"
    pop = pd.read_csv(base / "population_days.csv", parse_dates=["day"])
    order = {"G5": 0, "G4": 1, "G3": 2, "G2": 3}
    g = pop[pop.stratum.isin(order)].copy()
    g["o"] = g.stratum.map(order)
    return [d.date() for d in g.sort_values(["o", "day"]).day]


DMSP_WORKERS = 3  # parallel days for the DMSP downloads; set by `download --workers`
DMSP_SKIP_STRATA: set[str] = set()  # strata left out of this run; set by `download --skip-strata`


def dl_dmsp_g2_aacgm45() -> None:
    """Re-download all G2+ days with a local |AACGM| >= 45 cut (user-approved 2026-11-25).

    Written to data/raw/dmsp/madrigal_g2_aacgm45/ next to the original reductions, which stay
    untouched. Notebook 02 prefers these files for G2+ sat-days."""
    days = g2plus_days()
    print(f"   G2+ re-download: {len(days)} days, |AACGM| >= 45 cut", flush=True)
    dl_dmsp_madrigal(days, workers=DMSP_WORKERS, base_dir=G2_AACGM_DIR, min_abs_aacgm=45.0,
                     manifest_name="dmsp_madrigal_g2_aacgm45")  # fmt: skip


def dmsp_day_weights(base: Path | None = None) -> pd.DataFrame:
    """Per-day DMSP sample weights from what is actually downloaded: day, stratum, weight.

    weight = population days in the stratum / days with data in the stratum. All DMSP
    training (`sample_weight=`) and every DMSP metric must use this column (CLAUDE.md rule).
    Strata with no downloaded day are absent, and the caller must report them.
    """
    base = base or RAW / "dmsp" / "madrigal"
    pop = pd.read_csv(base / "population_days.csv", parse_dates=["day"])
    pop["day"] = pop.day.dt.date
    have = {
        date(int(p.stem[4:8]), int(p.stem[8:10]), int(p.stem[10:12]))
        for p in base.glob("*/dms_*e.parquet")
    }
    w = stratum_weights(pop, have).set_index("stratum")["weight"]
    out = pop[pop.day.isin(have)][["day", "stratum", "kp_max"]].copy()
    out["weight"] = out.stratum.map(w)
    return out.reset_index(drop=True)


def dmsp_progress(pop: pd.DataFrame, plan: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """Per-stratum download progress: population and planned days, days attempted, days with
    data, ok sat-days, GB transferred, GB kept, and the current post-hoc weight."""
    cov = cov.copy()
    cov["day"] = pd.to_datetime(cov["day"]).dt.date
    cov = cov.merge(pop[["day", "stratum"]], on="day", how="left")
    kept = {
        (date(int(p.stem[4:8]), int(p.stem[8:10]), int(p.stem[10:12])), int(p.stem.split("_")[2][:-1])): p.stat().st_size
        for p in (RAW / "dmsp" / "madrigal").glob("*/dms_*e.parquet")
    }  # fmt: skip
    cov["bytes_kept"] = [kept.get((d, s), 0) for d, s in zip(cov.day, cov.sat, strict=True)]
    ok_days = cov.loc[cov.status == "ok", "day"].unique()
    w = stratum_weights(pop, ok_days).set_index("stratum")
    g = cov.groupby("stratum")
    out = pd.DataFrame(
        {
            "pop_days": pop.groupby("stratum").size(),
            "planned_days": plan.groupby("stratum").size(),
            "attempted_days": g.day.nunique(),
            "days_with_data": cov[cov.status == "ok"].groupby("stratum").day.nunique(),
            "ok_sat_days": g.status.apply(lambda s: int((s == "ok").sum())),
            "gb_downloaded": g.bytes_dl.sum() / 1e9 if "bytes_dl" in cov else np.nan,
            "gb_kept": g.bytes_kept.sum() / 1e9,
        }
    ).reindex(STRATA)
    out["weight_now"] = w["weight"]
    out = out.fillna({c: 0 for c in out.columns if c != "weight_now"})
    out.loc["total"] = out.drop(columns="weight_now").sum()
    return out.rename_axis("stratum")


def dl_dmsp_sample(start: str = "2010-01-01", end: str = "2025-01-01") -> None:
    """Storm-prioritised DMSP download (user-approved 2026-11-24/25).

    Order: G5, G4, G3, G2, G1, active (max Kp >= 4-) days, each stratum shuffled; then a random
    third of quiet days in random order. Stopping at any point leaves a usable sample: weights
    come from `stratum_weights` on the days actually downloaded. Progress by stratum is written
    to data/raw/dmsp/madrigal/progress.md every 10 days.
    """
    base = RAW / "dmsp" / "madrigal"
    base.mkdir(parents=True, exist_ok=True)
    kp = parse_gfz_kp(RAW / "indices" / "gfz_kp_since_1932.txt")
    pop = day_population(kp, start, end)
    # Days already on disk (the coverage log can lag a few days behind the files).
    already = {
        date(int(p.stem[4:8]), int(p.stem[8:10]), int(p.stem[10:12]))
        for p in base.glob("*/dms_*e.parquet")
    }
    plan = download_plan(pop, keep=already)
    pop.to_csv(base / "population_days.csv", index=False)
    plan.to_csv(base / "download_plan.csv", index=False)
    print(f"   plan: {len(plan)} days; " + ", ".join(f"{s} {n}" for s, n in plan.stratum.value_counts().reindex(STRATA).items()), flush=True)  # fmt: skip

    storm_days = set(plan.loc[plan.stratum != "quiet", "day"])
    quiet_days = set(plan.loc[plan.stratum == "quiet", "day"])
    state = {"storm_done_logged": False}

    def progress(cov: pd.DataFrame) -> None:
        tab = dmsp_progress(pop, plan, cov)
        att = set(pd.to_datetime(cov["day"]).dt.date)
        n_storm, n_quiet = len(att & storm_days), len(att & quiet_days)
        tot = tab.loc["total"]
        print(
            f"   VOLUME {datetime.now(UTC):%Y-%m-%d %H:%M}Z | downloaded {tot.gb_downloaded:.1f} GB | "
            f"kept {tot.gb_kept:.2f} GB | storm+active {n_storm}/{len(storm_days)} days | "
            f"quiet {n_quiet}/{len(quiet_days)} days",
            flush=True,
        )
        if n_storm >= len(storm_days) and not state["storm_done_logged"]:
            state["storm_done_logged"] = True
            print(
                f"   *** ALL STORM + ACTIVE DAYS DONE at {tot.gb_downloaded:.1f} GB downloaded. "
                "Quiet days continue; stop any time (Stop-Process) and weights adjust. ***",
                flush=True,
            )
        now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        (base / "progress.md").write_text(
            f"# DMSP download progress ({now})\n\n"
            "Order: G5 -> G4 -> G3 -> G2 -> G1 -> active (Kp >= 4-) -> random third of quiet days.\n"
            "`weight_now` = population days / days with data in that stratum (what training would "
            "use if stopped now).\n\n" + tab.round(3).to_markdown() + "\n",
            encoding="utf-8",
        )
        tab.to_csv(base / "progress.csv")

    run = plan[~plan.stratum.isin(DMSP_SKIP_STRATA)]
    if DMSP_SKIP_STRATA:
        print(f"   skipping strata {sorted(DMSP_SKIP_STRATA)} this run ({len(plan) - len(run)} planned "
              "days left out; already-downloaded days are kept, rerun without the flag to resume)",
              flush=True)  # fmt: skip
    dl_dmsp_madrigal(run.day, workers=DMSP_WORKERS, on_progress=progress)


def dl_dmsp_spdf(
    years: Iterable[int], sats: Iterable[int] = (16, 17, 18), workers: int = 4
) -> None:
    """Download SPDF SSJ CDFs, reduce each to a daily parquet of SSJ_KEEP columns, delete the CDF."""
    from concurrent.futures import ThreadPoolExecutor

    def one(sat: int, year: int, name: str) -> None:
        pq = RAW / "dmsp" / "spdf" / str(year) / name.replace(".cdf", ".parquet")
        if pq.exists():
            return
        cdf = download(URL_SPDF_SSJ.format(sat=sat, year=year) + name, pq.with_suffix(".cdf"))
        try:
            _to_parquet(reduce_spdf_ssj_cdf(cdf, sat), pq)
        finally:
            cdf.unlink(missing_ok=True)

    for y in years:
        jobs = [(s, y, n) for s in sats for n in list_spdf_ssj(s, y)]
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(lambda j: one(*j), jobs))
        out = RAW / "dmsp" / "spdf" / str(y)
        files = sorted(out.glob("*.parquet"))
        record("NASA SPDF", f"dmsp_spdf_{y}", URL_SPDF_SSJ.format(sat="NN", year=y),
               files[0] if files else out, rows=len(files),
               notes=f"{len(files)} reduced daily parquet files (CDF deleted after reduction)")  # fmt: skip
        print(f"   {y}: {len(files)} sat-days", flush=True)


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:  # pragma: no cover
        pass


# --------------------------------------------------------------------------------------
# SWPC real-time solar wind (RTSW)
# --------------------------------------------------------------------------------------
def parse_rtsw(records: list[dict], active_only: bool = True) -> pd.DataFrame:
    """RTSW mag/wind JSON -> DataFrame sorted by time, optionally only `active` rows.

    SWPC mixes spacecraft (e.g. SOLAR1, IMAP, ACE) in one feed; `active` marks the one used
    operationally. `source` is kept so every downstream value can report its spacecraft.
    """
    df = pd.DataFrame.from_records(records)
    if df.empty:
        return df
    if active_only and "active" in df:
        df = df[df["active"].astype(bool)]
    df["time"] = pd.to_datetime(df["time_tag"], utc=True)
    return df.drop(columns=["time_tag"]).sort_values("time", ignore_index=True)


def snapshot_rtsw(outdir: Path) -> list[Path]:
    """Save the current RTSW mag, wind, and ephemeris feeds as gzipped JSON (all sources)."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%MZ")
    paths = []
    for kind, url in URL_RTSW.items():
        r = session().get(url, timeout=120)
        r.raise_for_status()
        dest = outdir / f"rtsw_{kind}_{stamp}.json.gz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(dest, "wb") as f:
            f.write(r.content)
        paths.append(dest)
    return paths


def snapshot_ovation(outdir: Path) -> Path:
    """Save the current SWPC OVATION aurora grid as gzipped JSON, named by its Observation
    Time (baseline only; used to compare against DMSP boundaries once data for those days
    exist). Format verified 2026-11-24: coordinates = [[lon, lat, aurora], ...]."""
    r = session().get(URL_OVATION_LATEST, timeout=120)
    r.raise_for_status()
    obs = pd.Timestamp(r.json()["Observation Time"]).strftime("%Y%m%dT%H%MZ")
    dest = outdir / f"ovation_{obs}.json.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wb") as f:
        f.write(r.content)
    return dest


# --------------------------------------------------------------------------------------
# Download orchestration
# --------------------------------------------------------------------------------------
def _to_parquet(df: pd.DataFrame, path: Path) -> Path:
    """Write parquet atomically (tmp file + rename): a killed process never leaves a partial
    file that a resumed download would mistake for a finished one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def dl_omni_hourly() -> None:
    """OMNI2 hourly, all years -> raw .dat + parquet."""
    dat = download(URL_OMNI2_ALL, RAW / "omni" / "omni2_all_years.dat", overwrite=True)
    df = parse_omni2_hourly(dat)
    pq = _to_parquet(df, RAW / "omni" / "omni2_hourly.parquet")
    record("OMNI", "omni2_hourly", URL_OMNI2_ALL, pq, rows=len(df), start=df.time.min(),
           end=df.time.max(), notes="raw values, fills intact; source .dat kept alongside")  # fmt: skip


def dl_omni_1min(years: Iterable[int]) -> None:
    """OMNI HRO 1-min yearly files -> parquet per year (ASCII deleted after parsing)."""
    for y in years:
        pq = RAW / "omni" / f"omni_1min_{y}.parquet"
        if pq.exists():
            continue
        url = URL_OMNI_HRO_YEAR.format(year=y)
        asc = download(url, RAW / "omni" / f"omni_min{y}.asc")
        df = parse_omni_hro(asc)
        _to_parquet(df, pq)
        record("OMNI", f"omni_1min_{y}", url, pq, rows=len(df), start=df.time.min(),
               end=df.time.max(), notes=f"ASCII sha256={sha256(asc)} deleted after parse")  # fmt: skip
        asc.unlink()


def dl_gfz_kp() -> None:
    """GFZ definitive Kp + SN + F10.7."""
    txt = download(URL_GFZ_KP, RAW / "indices" / "gfz_kp_since_1932.txt", overwrite=True)
    df = parse_gfz_kp(txt)
    record("GFZ", "gfz_kp", URL_GFZ_KP, txt, rows=len(df), start=df.time.min(), end=df.time.max(),
           notes="CC BY 4.0 (SN column CC BY-NC 4.0)")  # fmt: skip


def dl_silso() -> None:
    """SILSO daily and monthly total sunspot number."""
    for name, url, parser in (
        ("silso_daily", URL_SILSO_DAILY, parse_silso_daily),
        ("silso_monthly", URL_SILSO_MONTHLY, parse_silso_monthly),
    ):
        p = download(url, RAW / "solar" / Path(url).name, overwrite=True)
        df = parser(p)
        record("SILSO", name, url, p, rows=len(df), start=df.time.min(), end=df.time.max(),
               notes="CC BY-NC 4.0, SILSO Royal Observatory of Belgium")  # fmt: skip


def dl_lasco() -> None:
    """CDAW SOHO/LASCO CME catalog."""
    p = download(URL_LASCO, RAW / "cme" / "lasco_univ_all.txt", overwrite=True)
    df = parse_lasco(p)
    record("CDAW LASCO", "lasco_cme", URL_LASCO, p, rows=len(df), start=df.time.min(),
           end=df.time.max())  # fmt: skip


def dl_donki(start: date = date(2010, 1, 1), end: date | None = None) -> None:
    """DONKI CME and GST (requires NASA_API_KEY for full range)."""
    _load_dotenv()
    key = os.environ.get("NASA_API_KEY", "DEMO_KEY")
    end = end or datetime.now(UTC).date()
    for kind in ("CME", "GST"):
        paths = fetch_donki(kind, start, end, key, RAW / "cme" / "donki")
        recs = [r for p in paths for r in json.loads(p.read_text(encoding="utf-8") or "[]")]
        merged = RAW / "cme" / f"donki_{kind.lower()}.json"
        merged.write_text(json.dumps(recs), encoding="utf-8")
        record("NASA DONKI", f"donki_{kind.lower()}", URL_DONKI.format(kind=kind), merged,
               rows=len(recs), start=start, end=end, notes=f"{len(paths)} x 60-day chunks")  # fmt: skip


def dl_goes_flares() -> None:
    """Legacy NGDC flare reports 1975-2016 + GOES-R XRS flare summary netCDF files."""
    frames = []
    for y in range(1975, 2017):
        url = URL_GOES_LEGACY_FLARES.format(year=y)
        p = download(url, RAW / "goes" / f"goes-xrs-report_{y}.txt")
        frames.append(parse_goes_legacy_flares(p))
    df = pd.concat(frames, ignore_index=True)
    pq = _to_parquet(df, RAW / "goes" / "goes_flares_legacy.parquet")
    record("NOAA NGDC", "goes_flares_legacy", URL_GOES_LEGACY_FLARES.format(year="YYYY"), pq,
           rows=len(df), start=df.start.min(), end=df.start.max())  # fmt: skip
    # GOES-R flare summaries: GOES-16 (2017-02..2025-04) and GOES-19 (2024-09..) each publish a
    # single combined file in the top folder; GOES-18 only has daily files and is not needed.
    for sat in (16, 19):
        listing = f"{URL_GOESR}/goes{sat}/l2/data/xrsf-l2-flsum_science/"
        names = re.findall(r'href="(sci_xrsf-l2-flsum_g\d+_s\d+_e\d+_v[\d-]+\.nc)"',
                           session().get(listing, timeout=60).text)  # fmt: skip
        if not names:
            raise RuntimeError(f"no combined flare summary file at {listing}")
        n = sorted(set(names))[-1]
        p = download(listing + n, RAW / "goes" / n)
        record("NOAA NCEI", f"goes{sat}_flsum", listing + n, p, notes="GOES-R XRS flare summary")


SOURCES = {
    "omni_hourly": dl_omni_hourly,
    "omni_1min": lambda: dl_omni_1min(range(2009, datetime.now(UTC).year + 1)),
    "gfz_kp": dl_gfz_kp,
    "silso": dl_silso,
    "lasco": dl_lasco,
    "donki": dl_donki,
    "goes_flares": dl_goes_flares,
    "dmsp_madrigal": lambda: dl_dmsp_sample(),
    "dmsp_g2_aacgm45": dl_dmsp_g2_aacgm45,
}


EXIT_STALLED = 75  # supervisor (scripts/run_dmsp_downloads.ps1) restarts on this code


class Watchdog:
    """Tracks progress heartbeats; `stalled(now)` is True after `limit_s` without one."""

    def __init__(self, limit_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit_s = limit_s
        self.clock = clock
        self.last = clock()

    def beat(self) -> None:
        self.last = self.clock()

    def stalled(self, now: float | None = None) -> bool:
        return ((self.clock() if now is None else now) - self.last) > self.limit_s


_WATCHDOG: Watchdog | None = None


def heartbeat() -> None:
    """Record download progress (no-op unless a watchdog is running)."""
    if _WATCHDOG is not None:
        _WATCHDOG.beat()


def _start_watchdog(limit_s: float) -> None:
    """Exit the whole process with EXIT_STALLED if no heartbeat arrives for `limit_s` seconds.

    Network reads can hang indefinitely after a sleep/resume; a clean exit lets the supervisor
    restart a resumable download instead of waiting forever."""
    import threading

    global _WATCHDOG
    _WATCHDOG = Watchdog(limit_s)

    def loop() -> None:
        while True:
            time.sleep(30)
            if _WATCHDOG is not None and _WATCHDOG.stalled():
                print(
                    f"   STALLED: no progress for {limit_s / 60:.0f} min; exiting for restart",
                    flush=True,
                )
                os._exit(EXIT_STALLED)

    threading.Thread(target=loop, daemon=True).start()


def _prevent_idle_sleep() -> None:
    """Windows only: keep the system from idle-sleeping while this process runs.

    Uses SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED). This changes no power
    settings and is released when the process exits. A closed lid or an explicit Sleep still
    sleeps the machine."""
    if os.name != "nt":
        return
    import ctypes

    es_continuous, es_system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="python -m aurora.io")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--all", action="store_true")
    d.add_argument("--source", nargs="*", choices=sorted(SOURCES), default=[])
    d.add_argument("--stall-minutes", type=float, default=20.0,
                   help="exit with code 75 if no progress for this long (0 = off)")  # fmt: skip
    d.add_argument("--workers", type=int, default=None,
                   help="parallel days for DMSP downloads (default 3)")  # fmt: skip
    d.add_argument("--keep-awake", action="store_true", help="prevent idle sleep (Windows)")
    d.add_argument("--skip-strata", nargs="*", choices=STRATA, default=[],
                   help="DMSP sample: leave these strata out of this run (resumable later)")  # fmt: skip
    sub.add_parser("snapshot-rtsw")
    sub.add_parser("snapshot-ovation")
    args = ap.parse_args(argv)
    if args.cmd == "snapshot-rtsw":
        for p in snapshot_rtsw(RAW / "live" / "rtsw"):
            print(p)
        return
    if args.cmd == "snapshot-ovation":
        print(snapshot_ovation(RAW / "live" / "ovation"))
        return
    if args.workers:
        global DMSP_WORKERS
        DMSP_WORKERS = args.workers
    DMSP_SKIP_STRATA.update(args.skip_strata)
    if args.keep_awake:
        _prevent_idle_sleep()
    if args.stall_minutes > 0:
        _start_watchdog(args.stall_minutes * 60)
    names = sorted(SOURCES) if args.all else args.source
    failures = {}
    for n in names:
        print(f"== {n}", flush=True)
        try:
            SOURCES[n]()
        except Exception as e:  # noqa: BLE001 - report every failed source, keep going
            failures[n] = f"{type(e).__name__}: {e}"
            print(f"   FAILED {failures[n]}", flush=True)
    if failures:
        raise SystemExit(f"failed sources: {failures}")


if __name__ == "__main__":
    main()


def load_feature_inputs(proc: Path | None = None, raw: Path | None = None):
    """Load the shared feature inputs (OMNI 1-min, GFZ Kp, Dst, daily F10.7, DONKI CMEs) from
    the processed tables of notebook 02 and the raw index/CME files."""
    from aurora import features as F

    proc = proc or ROOT / "data" / "processed"
    raw = raw or RAW
    omni1 = pd.read_parquet(proc / "omni_1min_clean.parquet", columns=["time", *F.SW_COLS])
    omni1 = omni1.set_index("time").sort_index()
    oh = pd.read_parquet(proc / "omni_hourly_clean.parquet", columns=["time", "dst_nt", "f107_sfu"])
    gfz = parse_gfz_kp(raw / "indices" / "gfz_kp_since_1932.txt")
    kp3 = gfz.set_index("time")["kp"].where(lambda k: k >= 0).dropna()
    dst = oh.set_index("time")["dst_nt"]
    f107 = oh.set_index("time")["f107_sfu"].dropna()
    f107 = f107.groupby(f107.index.floor("1D")).first()
    recs: list = []
    for p in sorted((raw / "cme" / "donki").glob("donki_cme_*.json")):
        recs += json.loads(p.read_text(encoding="utf-8") or "[]")
    cme = parse_donki_cme(recs).drop_duplicates("activity_id")
    return F.FeatureInputs(omni1=omni1, kp3=kp3, dst=dst, f107=f107, cme=cme)
