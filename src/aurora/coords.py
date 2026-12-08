"""coordinate stuff + the solar wind delay.

- converts satellite lat/lon/alt into AACGM-v2 magnetic coords (mlat, mlon, mlt).
  AACGM lat stays the same along a field line so the satellite position (~850 km)
  gives the same mlat as the aurora lower down (~110 km)
- mlt is just a per-minute offset + mlon/15, error is under 1 min (tests check it)
- flat_delay_s shifts the live L1 solar wind to the bow shock. OMNI (training data)
  is already shifted but the live feed isnt, so we have to do it ourselves.
  notebook 02 checks how far off this is vs OMNI's own timeshift
"""

from __future__ import annotations

import datetime as dt

import aacgmv2
import numpy as np
import pandas as pd


def geo_to_aacgm(
    time: pd.Series, gdlat: np.ndarray, glon: np.ndarray, alt_km: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """geographic lat/lon/alt -> AACGM mlat, mlon, mlt for a whole array.

    does one aacgmv2 call per day to keep it fast. anything above 2000 km gives NaN
    (outside where the coefficients work).
    """
    t = pd.to_datetime(pd.Series(time).reset_index(drop=True), utc=True)
    lat, lon, alt = (np.asarray(a, dtype=float) for a in (gdlat, glon, alt_km))
    mlat = np.full(len(t), np.nan)
    mlon = np.full(len(t), np.nan)
    days = t.dt.floor("D")
    for day, idx in days.groupby(days).groups.items():
        i = np.asarray(idx)
        d = pd.Timestamp(day).to_pydatetime().replace(tzinfo=None)
        ok = i[(alt[i] <= 2000) & np.isfinite(lat[i]) & np.isfinite(lon[i])]
        if len(ok):
            a, b, _ = aacgmv2.convert_latlon_arr(lat[ok], lon[ok], alt[ok], d, method_code="G2A")
            mlat[ok], mlon[ok] = a, b
    mlt = mlt_from_mlon(t, mlon)
    return mlat, mlon, mlt


def mlt_from_mlon(time: pd.Series, mlon: np.ndarray) -> np.ndarray:
    """gets mlt from mlon. works out the offset once per minute then mlt = offset + mlon/15"""
    t = pd.to_datetime(pd.Series(time).reset_index(drop=True), utc=True)
    minute = t.dt.floor("min")
    uniq = minute.drop_duplicates()
    off = {m: float(np.atleast_1d(aacgmv2.convert_mlt([0.0], utc_naive(m)))[0]) for m in uniq}
    o = minute.map(off).to_numpy(dtype=float)
    return np.mod(o + np.asarray(mlon, dtype=float) / 15.0, 24.0)


def utc_naive(ts: pd.Timestamp) -> dt.datetime:
    """turns a tz-aware timestamp into a plain UTC datetime (aacgmv2 doesnt like tz)"""
    return pd.Timestamp(ts).tz_convert("UTC").to_pydatetime().replace(tzinfo=None)


RE_KM = 6371.2
NOMINAL_BSN_X_RE = 13.0  # rough bow shock X in Re, OMNI's value moves around 10-16


def flat_delay_s(
    x_sc_re: np.ndarray | float,
    vx_kms: np.ndarray | float,
    x_bsn_re: np.ndarray | float = NOMINAL_BSN_X_RE,
) -> np.ndarray:
    """time in seconds for the solar wind to get from the spacecraft to the bow shock.

    dt = (X_sc - X_bsn) * Re / |Vx|. gives NaN if |Vx| < 100 km/s since thats not real data.
    """
    x = np.asarray(x_sc_re, dtype=float)
    v = np.abs(np.asarray(vx_kms, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = (x - np.asarray(x_bsn_re, dtype=float)) * RE_KM / v
    return np.where(v >= 100, dt, np.nan)
