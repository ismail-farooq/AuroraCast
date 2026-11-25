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


# --------------------------------------------------------------------------------------
# DMSP SSJ
# --------------------------------------------------------------------------------------
EV_TO_ERG = 1.602176634e-12
# Madrigal integrated energy flux is per steradian (eV cm^-2 s^-1 sr^-1). For an isotropic
# downward flux, the energy flux into the atmosphere is pi times that (cosine-weighted
# hemisphere). 1 erg cm^-2 s^-1 = 1 mW m^-2.
SSJ_EFLUX_TO_MW_M2 = np.pi * EV_TO_ERG
SSJ_EAVG_CAP_KEV = 30.0  # top SSJ channel; mean energies at the cap are saturated
SSJ_MAX_EFLUX_MW_M2 = 1000.0  # above this a 1-s sample is treated as instrument noise
SSJ_MIN_EFLUX_FOR_EAVG = 0.01  # below this mean energy is undefined/noisy (mW m^-2)


def clean_ssj(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Madrigal SSJ 1-s rows -> physical units plus quality flags. Returns (clean, removal counts).

    Adds eflux_mw_m2 (precipitating electron energy flux, isotropic assumption) and
    nflux_cm2s (number flux, x pi) and eavg_kev. Rules (counts are reported in notebook 02):
    - drop rows with missing time, position, or electron energy flux;
    - drop negative fluxes and 1-s energy fluxes > 1000 mW m^-2 (unphysical spikes);
    - drop isolated spikes: a sample > 20x the median of its +/-5 s neighbours and > 10 mW m^-2;
    - eavg_kev is NaN where eflux < 0.01 mW m^-2 (mean energy undefined in near-zero flux);
    - eavg_saturated flags mean energy at the 30 keV channel cap (kept, flagged).
    """
    n0 = len(df)
    out = df.dropna(subset=["time", "gdlat", "glon", "gdalt", "el_i_ener", "el_i_flux"]).copy()
    counts = {"input": n0, "missing": n0 - len(out)}
    out["eflux_mw_m2"] = out["el_i_ener"].astype("float64") * SSJ_EFLUX_TO_MW_M2
    out["nflux_cm2s"] = out["el_i_flux"].astype("float64") * np.pi
    bad = (out.eflux_mw_m2 < 0) | (out.nflux_cm2s < 0) | (out.eflux_mw_m2 > SSJ_MAX_EFLUX_MW_M2)
    counts["negative_or_huge"] = int(bad.sum())
    out = out[~bad].sort_values(["sat", "time"])
    med = out.groupby("sat")["eflux_mw_m2"].transform(
        lambda s: s.rolling(11, center=True, min_periods=3).median()
    )
    spike = (out.eflux_mw_m2 > 20 * med) & (out.eflux_mw_m2 > 10)
    counts["spike"] = int(spike.sum())
    out = out[~spike]
    with np.errstate(divide="ignore", invalid="ignore"):
        eavg = out["el_i_ener"].astype("float64") / out["el_i_flux"].astype("float64") / 1e3
    out["eavg_kev"] = np.where(out.eflux_mw_m2 >= SSJ_MIN_EFLUX_FOR_EAVG, eavg, np.nan)
    out["eavg_saturated"] = out["eavg_kev"] >= SSJ_EAVG_CAP_KEV * 0.999
    counts["kept"] = len(out)
    return out.reset_index(drop=True), counts


def aggregate_ssj(df: pd.DataFrame, seconds: int = 10) -> pd.DataFrame:
    """Average cleaned 1-s SSJ rows into `seconds` bins per satellite (about 75 km along track).

    Energy and number flux are averaged linearly. Mean energy is sum(eflux)/sum(nflux), which is
    the flux-weighted definition, not a mean of ratios. Longitude and MLT are averaged on the
    circle.
    """
    d = df.copy()
    d["tbin"] = d["time"].dt.floor(f"{seconds}s")
    for col, period in (("glon", 360.0), ("mlt", 24.0)):  # circular means via sin/cos
        a = d[col].to_numpy(dtype=float) * 2 * np.pi / period
        d[f"_{col}_s"], d[f"_{col}_c"] = np.sin(a), np.cos(a)
    g = d.groupby(["sat", "tbin"], sort=True)
    out = g.agg(
        n=("eflux_mw_m2", "size"),
        gdlat=("gdlat", "mean"),
        gdalt=("gdalt", "mean"),
        mlat=("mlat", "mean"),
        eflux_mw_m2=("eflux_mw_m2", "mean"),
        nflux_cm2s=("nflux_cm2s", "mean"),
        eflux_std=("eflux_mw_m2", "std"),
        eavg_sat_frac=("eavg_saturated", "mean"),
        _glon_s=("_glon_s", "mean"),
        _glon_c=("_glon_c", "mean"),
        _mlt_s=("_mlt_s", "mean"),
        _mlt_c=("_mlt_c", "mean"),
    )
    for col, period in (("glon", 360.0), ("mlt", 24.0)):
        ang = np.arctan2(out.pop(f"_{col}_s"), out.pop(f"_{col}_c"))
        out[col] = np.mod(ang * period / (2 * np.pi), period)
    with np.errstate(divide="ignore", invalid="ignore"):
        eavg = (out["eflux_mw_m2"] / EV_TO_ERG) / out["nflux_cm2s"] / 1e3
    out["eavg_kev"] = np.where(out["eflux_mw_m2"] >= SSJ_MIN_EFLUX_FOR_EAVG, eavg, np.nan)
    return out.reset_index().rename(columns={"tbin": "time"})


# --------------------------------------------------------------------------------------
# Short-gap filling (inputs only, never targets)
# --------------------------------------------------------------------------------------
def fill_short_gaps(
    df: pd.DataFrame, cols: list[str], max_gap: int, time_col: str = "time"
) -> pd.DataFrame:
    """Linearly interpolate interior NaN runs of length <= `max_gap` samples in `cols`.

    The frame must be on a regular time grid. Longer gaps, and gaps touching either end, stay
    NaN. Adds `<col>_filled` per column and `was_filled` (any input filled in the row). Use it
    only for model inputs; targets must never pass through this function.
    """
    out = df.sort_values(time_col).reset_index(drop=True)
    any_filled = np.zeros(len(out), dtype=bool)
    for c in cols:
        s = out[c]
        miss = s.isna().to_numpy()
        if not miss.any():
            out[f"{c}_filled"] = False
            continue
        run_id = np.cumsum(np.r_[True, miss[1:] != miss[:-1]])
        run_len = np.bincount(run_id)[run_id]
        interior = (run_id != run_id[0]) & (run_id != run_id[-1])
        fillable = miss & (run_len <= max_gap) & interior
        interp = s.interpolate(method="linear", limit_area="inside")
        out[c] = s.where(~fillable, interp)
        out[f"{c}_filled"] = fillable
        any_filled |= fillable
    out["was_filled"] = any_filled
    return out


# --------------------------------------------------------------------------------------
# Storm catalog
# --------------------------------------------------------------------------------------
def storm_catalog(
    hourly: pd.DataFrame, kp_min: float = G_SCALE_KP[1], dst_max: float = -50.0, merge_h: int = 12
) -> pd.DataFrame:
    """Storm events from hourly `time`, `kp`, `dst_nt`. A storm hour has Kp >= G1 or
    Dst <= -50 nT; storm hours separated by less than `merge_h` hours are merged into one event.

    Returns start, end, duration_h, peak_kp, g_level, min_dst_nt, dst_class, and trigger
    (kp / dst / both).
    """
    h = hourly.sort_values("time").reset_index(drop=True)
    kp_hit = (h["kp"] >= kp_min - 1e-9).to_numpy()
    dst_hit = (h["dst_nt"] <= dst_max).to_numpy()
    hit = kp_hit | dst_hit
    if not hit.any():
        return pd.DataFrame()
    t = h["time"].to_numpy()
    idx = np.flatnonzero(hit)
    groups = np.r_[0, np.cumsum(np.diff(t[idx]) > np.timedelta64(merge_h, "h"))]
    rows = []
    for gid in np.unique(groups):
        ii = idx[groups == gid]
        seg = h.iloc[ii[0] : ii[-1] + 1]
        k, d = kp_hit[ii].any(), dst_hit[ii].any()
        rows.append(
            {
                "start": seg["time"].iloc[0],
                "end": seg["time"].iloc[-1] + pd.Timedelta(hours=1),
                "duration_h": len(seg),
                "peak_kp": seg["kp"].max(),
                "min_dst_nt": seg["dst_nt"].min(),
                "trigger": "both" if k and d else ("kp" if k else "dst"),
            }
        )
    cat = pd.DataFrame(rows)
    cat["g_level"] = g_level(cat["peak_kp"])
    cat["dst_class"] = pd.cut(
        cat["min_dst_nt"], [-np.inf, -250, -100, -50, np.inf],
        labels=["severe", "intense", "moderate", "weak"],
    )  # fmt: skip
    return cat


# --------------------------------------------------------------------------------------
# Analysis domain after the |Madrigal mlat| >= 40 download cut
# --------------------------------------------------------------------------------------
def cut_thresholds(
    edge: pd.DataFrame, sector_deg: int = 30, margin_deg: float = 1.0
) -> pd.DataFrame:
    """Per hemisphere and geographic-longitude sector: the |AACGM MLat| above which the download
    cut on Madrigal's own mlat cannot have removed samples.

    `edge` holds samples just inside the cut (|Madrigal mlat| in [40, 41.5]), with columns
    `aacgm` and `glon`. Threshold = max |AACGM| among them + `margin_deg`. Madrigal's mlat is a
    different magnetic coordinate, offset from AACGM by up to ~15 deg where the field is most
    tilted (North America, the Indian Ocean/Australia sector), so one global threshold would
    discard most of the auroral zone.
    """
    e = edge.assign(
        hemi=np.where(edge["aacgm"] >= 0, "N", "S"),
        sector=(np.mod(edge["glon"], 360) // sector_deg * sector_deg).astype(int),
    )
    t = e.groupby(["hemi", "sector"])["aacgm"].agg(lambda x: float(np.abs(x).max())) + margin_deg
    full = pd.MultiIndex.from_product(
        [["N", "S"], range(0, 360, sector_deg)], names=["hemi", "sector"]
    )
    # sectors never sampled at the edge get the most conservative threshold observed
    t = t.reindex(full).fillna(t.max())
    return t.rename("threshold").reset_index()


def in_domain(
    mlat: np.ndarray, glon: np.ndarray, thresholds: pd.DataFrame, sector_deg: int = 30
) -> np.ndarray:
    """True where |AACGM MLat| is at or above the sector threshold from `cut_thresholds`."""
    m = np.asarray(mlat, dtype=float)
    hemi = np.where(m >= 0, "N", "S")
    sector = (np.mod(np.asarray(glon, dtype=float), 360) // sector_deg * sector_deg).astype(int)
    lut = {
        (h, s): v for h, s, v in thresholds[["hemi", "sector", "threshold"]].itertuples(index=False)
    }
    thr = np.array([lut[(h, s)] for h, s in zip(hemi, sector, strict=True)])
    return np.abs(m) >= thr
