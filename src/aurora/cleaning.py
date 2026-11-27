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
MADRIGAL_CUT_DEG = 40.0  # main download kept |Madrigal mlat| >= 40 (2026-11-24)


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
    # fraction of 1-s samples the old |Madrigal mlat| >= 40 download cut would have kept
    has_mad = "mlat_madrigal" in d
    if has_mad:
        d["_mad40"] = (d["mlat_madrigal"].abs() >= MADRIGAL_CUT_DEG).astype(float)
    for col, period in (("glon", 360.0), ("mlt", 24.0)):  # circular means via sin/cos
        a = d[col].to_numpy(dtype=float) * 2 * np.pi / period
        d[f"_{col}_s"], d[f"_{col}_c"] = np.sin(a), np.cos(a)
    g = d.groupby(["sat", "tbin"], sort=True)
    extra = {"mad40_frac": ("_mad40", "mean")} if has_mad else {}
    out = g.agg(
        **extra,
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


# --------------------------------------------------------------------------------------
# Two cut regimes: retention map, weights, storm-only cells (user-approved 2026-11-25)
# --------------------------------------------------------------------------------------
DOMAIN_MIN_ABS_AACGM = 45.0
STORM_ONLY_R = 0.25  # cells where the old cut kept < 25% of samples: madrigal40 rows dropped
# Highest |AACGM| the old |Madrigal mlat| >= 40 cut can reach (max per-sector threshold in
# notebook 02 is 61.9 deg). Above it nothing was removed, so r = 1 by construction, however
# sparse the G2+ sample of the cell. Deviation approved by the user 2026-11-26 (CLAUDE.md).
OLD_CUT_MAX_REACH = 62.0
CELL_KEYS = ["hemi", "mlat_bin", "mlt_bin", "sat"]


def cell_index(mlat: pd.Series, mlt: pd.Series) -> pd.DataFrame:
    """Retention-map cell of each sample: hemi (N/S), 1-deg |AACGM| bin, 1-h MLT bin."""
    m = np.asarray(mlat, dtype=float)
    return pd.DataFrame(
        {
            "hemi": np.where(m >= 0, "N", "S"),
            "mlat_bin": np.floor(np.abs(m)).astype(int),
            "mlt_bin": (np.floor(np.asarray(mlt, dtype=float)) % 24).astype(int),
        }
    )


def retention_map(
    uncut: pd.DataFrame, min_n: int = 50, max_reach: float | None = OLD_CUT_MAX_REACH
) -> pd.DataFrame:
    """Fraction r of samples the |Madrigal mlat| >= 40 cut keeps, per cell and satellite.

    `uncut` holds 10-s bins from the G2+ re-download (cut only on |AACGM| >= 45) with columns
    mlat (AACGM), mlt, sat, mad40_frac (from `aggregate_ssj`). r is the mean of mad40_frac.
    Cells with fewer than `min_n` bins for a satellite use the all-satellite value of the cell
    (`pooled` = True); cells still below `min_n` get r = NaN. Cells at or above
    `max_reach` |AACGM| get r = 1 (the old cut cannot remove anything there; `above_reach`).
    Returns CELL_KEYS, n, r, pooled, above_reach.
    """
    c = cell_index(uncut["mlat"], uncut["mlt"]).assign(
        sat=uncut["sat"].to_numpy(), k=uncut["mad40_frac"].to_numpy(dtype=float)
    )
    per = c.groupby(CELL_KEYS).k.agg(n="size", r="mean").reset_index()
    pool = c.groupby(CELL_KEYS[:3]).k.agg(n_pool="size", r_pool="mean").reset_index()
    per = per.merge(pool, on=CELL_KEYS[:3], how="left")
    sparse = per.n < min_n
    per["pooled"] = sparse
    per["r"] = per.r.where(~sparse, per.r_pool.where(per.n_pool >= min_n))
    # satellite/cell combinations never seen in G2+ files but present in the pooled table
    sats = sorted(c.sat.unique())
    extra = pool.merge(pd.DataFrame({"sat": sats}), how="cross")
    extra = extra.merge(per[CELL_KEYS], on=CELL_KEYS, how="left", indicator=True)
    extra = extra[extra._merge == "left_only"].drop(columns="_merge")
    extra = extra.assign(n=0, r=extra.r_pool.where(extra.n_pool >= min_n), pooled=True)
    out = pd.concat([per, extra[per.columns]], ignore_index=True)
    out["above_reach"] = (
        out.mlat_bin >= max_reach if max_reach is not None else np.zeros(len(out), bool)
    )
    out["r"] = out.r.where(~out.above_reach, 1.0)
    cols = [*CELL_KEYS, "n", "r", "pooled", "above_reach"]
    return out[cols].sort_values(CELL_KEYS).reset_index(drop=True)


def regime_weights(
    df: pd.DataFrame,
    rmap: pd.DataFrame,
    storm_only_r: float = STORM_ONLY_R,
    max_reach: float | None = OLD_CUT_MAX_REACH,
) -> pd.DataFrame:
    """Domain, retention and final weight for DMSP 10-s rows under the two cut regimes.

    `df` needs mlat (AACGM), mlt, sat, cut_regime (`aacgm45` / `madrigal40`) and
    weight_stratum. Adds r, storm_only_cell, in_domain and weight:
    - r = 1 at |AACGM| >= max_reach (also for cells absent from `rmap`);
    - storm_only_cell: below max_reach with r < storm_only_r or undefined;
    - in_domain: |AACGM| >= 45, and for madrigal40 rows not a storm-only cell;
    - weight = weight_stratum x (1 / r for madrigal40 rows, 1 for aacgm45 rows); NaN outside
      the domain.
    """
    out = df.copy()
    cells = cell_index(out["mlat"], out["mlt"]).assign(sat=out["sat"].to_numpy())
    r = cells.merge(rmap[[*CELL_KEYS, "r"]], on=CELL_KEYS, how="left")["r"].to_numpy()
    absm = np.abs(out["mlat"].to_numpy(dtype=float))
    above = absm >= DOMAIN_MIN_ABS_AACGM
    if max_reach is not None:
        r = np.where(absm >= max_reach, 1.0, r)
    out["r"] = r
    out["storm_only_cell"] = above & ~(r >= storm_only_r)  # NaN r counts as storm-only
    m40 = (out["cut_regime"] == "madrigal40").to_numpy()
    out["in_domain"] = above & ~(m40 & out["storm_only_cell"].to_numpy())
    inv_r = np.where(m40, 1.0 / np.where(r > 0, r, np.nan), 1.0)
    out["weight"] = np.where(out["in_domain"], out["weight_stratum"].to_numpy() * inv_r, np.nan)
    return out


def location_cut_check(g2: pd.DataFrame, min_n: int = 30) -> pd.DataFrame:
    """Is removal by the old cut ignorable within a cell? Uses G2+ 10-s bins (aacgm45 regime).

    Per cell (CELL_KEYS without sat), compares log10 energy flux of bins the old cut keeps
    (mad40_frac == 1) with bins it removes (mad40_frac == 0): weighted medians (weight_stratum),
    their difference (dex), and a two-sample KS test. Cells with fewer than `min_n` bins on
    either side are skipped.
    """
    from scipy.stats import ks_2samp

    ci = cell_index(g2["mlat"], g2["mlt"])
    d = g2.assign(
        **{c: ci[c].to_numpy() for c in ci}, lf=np.log10(g2["eflux_mw_m2"].clip(lower=1e-4))
    )
    d = d[(d.mad40_frac == 1) | (d.mad40_frac == 0)]
    rows = []
    for key, g in d.groupby(CELL_KEYS[:3]):
        k, x = g[g.mad40_frac == 1], g[g.mad40_frac == 0]
        if len(k) < min_n or len(x) < min_n:
            continue
        mk = weighted_quantile(k.lf, k.weight_stratum, 0.5)
        mx = weighted_quantile(x.lf, x.weight_stratum, 0.5)
        ks = ks_2samp(k.lf, x.lf)
        rows.append((*key, len(k), len(x), mk, mx, mk - mx, ks.statistic, ks.pvalue))
    cols = [
        *CELL_KEYS[:3],
        "n_kept",
        "n_removed",
        "med_kept",
        "med_removed",
        "diff_dex",
        "ks",
        "ks_p",
    ]
    return pd.DataFrame(rows, columns=cols)


def weighted_quantile(x: pd.Series | np.ndarray, w: pd.Series | np.ndarray, q: float) -> float:
    """Quantile q of x with non-negative weights w (NaNs in x or w are ignored)."""
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return float("nan")
    x, w = x[ok], w[ok]
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, q * cw[-1], side="left").clip(0, len(x) - 1)])


def zero_flux_sat_days(
    df: pd.DataFrame, min_abs_mlat: float = DOMAIN_MIN_ABS_AACGM, min_bins: int = 100
) -> pd.DataFrame:
    """Satellite-days whose electron energy flux is exactly 0 in every 10-s bin at
    |AACGM| >= `min_abs_mlat` (instrument or processing fault, not a quiet day; user decision
    2026-11-26). Needs columns sat, time, mlat, eflux_mw_m2. Days with fewer than `min_bins`
    such bins are not judged. Returns sat, day, bins."""
    d = df[np.abs(df["mlat"].to_numpy(dtype=float)) >= min_abs_mlat]
    g = d.assign(day=d["time"].dt.floor("D")).groupby(["sat", "day"], observed=True)["eflux_mw_m2"]
    st = g.agg(bins="size", mx="max").reset_index()
    bad = st[(st.bins >= min_bins) & (st.mx == 0)]
    return bad[["sat", "day", "bins"]].reset_index(drop=True)


def drop_sat_days(df: pd.DataFrame, bad: pd.DataFrame) -> pd.DataFrame:
    """Remove every row of the listed (sat, day) pairs."""
    if bad.empty:
        return df
    key = df["time"].dt.floor("D")
    m = pd.MultiIndex.from_arrays([df["sat"].to_numpy(), key]).isin(
        pd.MultiIndex.from_arrays([bad["sat"].to_numpy(), bad["day"]])
    )
    return df[~m]
