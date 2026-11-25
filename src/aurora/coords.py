"""Coordinates and solar-wind propagation.

Magnetic coordinates use AACGM-v2 (`aacgmv2`, Shepherd 2014). AACGM latitude is constant along
a field line, so converting the satellite's own position (about 850 km) gives the magnetic
latitude of the field line it samples, which is the same label the aurora at about 110 km
carries. MLT is linear in AACGM longitude at a fixed time, so it is computed as a per-minute
offset plus mlon/15. Error is < 1 min of MLT; tests compare it with the direct calculation.

Propagation: training data (OMNI) is already time-shifted to the bow-shock nose (BSN) by SPDF
using phase-front normals. The live RTSW feed is at L1 and unshifted, so serving must apply a
shift. `flat_delay_s` is that shift, and notebook 02 measures its error against OMNI's
`timeshift_s`.
"""

from __future__ import annotations

import datetime as dt

import aacgmv2
import numpy as np
import pandas as pd


def geo_to_aacgm(
    time: pd.Series, gdlat: np.ndarray, glon: np.ndarray, alt_km: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geodetic (lat, lon, alt) -> AACGM-v2 (mlat, mlon, mlt), vectorised.

    Coefficients are evaluated once per UT day (they vary on yearly scales). Altitudes above
    2000 km are outside AACGM-v2 coefficient validity and return NaN.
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
    """AACGM MLT from AACGM longitude, using a per-minute MLT offset (MLT = off(t) + mlon/15)."""
    t = pd.to_datetime(pd.Series(time).reset_index(drop=True), utc=True)
    minute = t.dt.floor("min")
    uniq = minute.drop_duplicates()
    off = {m: float(np.atleast_1d(aacgmv2.convert_mlt([0.0], utc_naive(m)))[0]) for m in uniq}
    o = minute.map(off).to_numpy(dtype=float)
    return np.mod(o + np.asarray(mlon, dtype=float) / 15.0, 24.0)


def utc_naive(ts: pd.Timestamp) -> dt.datetime:
    """tz-aware Timestamp -> naive UTC datetime (aacgmv2 wants naive)."""
    return pd.Timestamp(ts).tz_convert("UTC").to_pydatetime().replace(tzinfo=None)


RE_KM = 6371.2
NOMINAL_BSN_X_RE = 13.0  # typical bow-shock-nose X (GSE); OMNI's per-minute value varies ~10-16


def flat_delay_s(
    x_sc_re: np.ndarray | float,
    vx_kms: np.ndarray | float,
    x_bsn_re: np.ndarray | float = NOMINAL_BSN_X_RE,
) -> np.ndarray:
    """Propagation delay (s) from spacecraft X to the BSN for a planar front normal to X.

    dt = (X_sc - X_bsn) * Re / |Vx|. Returns NaN where |Vx| < 100 km/s (unphysical / fill).
    """
    x = np.asarray(x_sc_re, dtype=float)
    v = np.abs(np.asarray(vx_kms, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = (x - np.asarray(x_bsn_re, dtype=float)) * RE_KM / v
    return np.where(v >= 100, dt, np.nan)
