"""Cleaning: fill values to NaN, storm levels, gap statistics.

Fill dictionaries live next to the parsers in `aurora.io`; this module applies them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# NOAA G-scale lower Kp bounds. G1 = Kp 5 (including 5-), ..., G5 = Kp 9 (including 9-).
G_SCALE_KP = {1: 14 / 3, 2: 17 / 3, 3: 20 / 3, 4: 23 / 3, 5: 26 / 3}
# Conventional Dst storm classes (Gonzalez et al. 1994 style), nT.
DST_CLASSES = {"moderate": -50.0, "intense": -100.0, "severe": -250.0}


def replace_fills(df: pd.DataFrame, fills: dict[str, float], rel_tol: float = 1e-6) -> pd.DataFrame:
    """Return a copy with every value >= its column's fill value (within tolerance) set to NaN.

    OMNI fills are the format's largest positive value, so `>=` is safe and robust to float32
    rounding (9999.99 stored as 9999.990234).
    """
    out = df.copy()
    for col, fill in fills.items():
        if col in out:
            x = out[col].astype("float64")
            out[col] = out[col].where(~(x >= fill * (1 - rel_tol)), np.nan)
    return out


def g_level(kp: pd.Series | np.ndarray) -> np.ndarray:
    """NOAA G-scale level (0 = below storm, 1..5) from decimal Kp; NaN stays NaN."""
    k = np.asarray(kp, dtype=float)
    lvl = np.zeros_like(k)
    for g, lo in G_SCALE_KP.items():
        lvl = np.where(k >= lo - 1e-9, g, lvl)
    return np.where(np.isnan(k), np.nan, lvl)


def gap_runs(valid: pd.Series, freq: str) -> pd.DataFrame:
    """Contiguous runs of missing values in a time-indexed boolean `valid` series.

    Returns start, end, length (number of samples), duration.
    """
    v = valid.astype(bool).to_numpy()
    if v.all() or len(v) == 0:
        return pd.DataFrame(columns=["start", "end", "n", "duration"])
    miss = ~v
    edges = np.diff(np.r_[0, miss.astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    idx = valid.index
    return pd.DataFrame(
        {
            "start": idx[starts],
            "end": idx[ends],
            "n": ends - starts + 1,
            "duration": (ends - starts + 1) * pd.Timedelta(freq),
        }
    )


def pass_ids(
    time: pd.Series, mlat: pd.Series, min_abs_mlat: float = 50.0, max_gap_s: float = 60.0
) -> np.ndarray:
    """Label high-latitude passes of one satellite: -1 outside, else an increasing pass number.

    A pass is a run of samples with |mlat| >= `min_abs_mlat` in one hemisphere, with no time gap
    larger than `max_gap_s`. Passes are the unit for orbit-grouped CV (neighbouring 1-s samples
    are nearly identical, so samples from one pass must never be split across folds).
    Input must be sorted by time and come from a single satellite.
    """
    t = pd.to_datetime(time).astype("int64").to_numpy() / 1e9
    m = np.asarray(mlat, dtype=float)
    inside = np.abs(m) >= min_abs_mlat
    hemi = np.sign(m)
    new = np.ones(len(t), dtype=bool)
    if len(t) > 1:
        new[1:] = ~inside[:-1] | (np.diff(t) > max_gap_s) | (hemi[1:] != hemi[:-1])
    starts = inside & new
    ids = np.cumsum(starts) - 1
    return np.where(inside, ids, -1)
