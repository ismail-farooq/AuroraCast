"""data cleaning functions used in notebook 02.

- swaps fill values (like 9999.99) for NaN
- storm levels from kp (G1-G5) and a storm list
- cleans the DMSP satellite data and averages it into 10 s bins
- fills short gaps in the solar wind inputs (never the targets)
- works out the analysis area + sample weights after the download cut
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# lowest kp for each NOAA G level. G1 = kp 5 (5- counts), up to G5 = kp 9
G_SCALE_KP = {1: 14 / 3, 2: 17 / 3, 3: 20 / 3, 4: 23 / 3, 5: 26 / 3}
# usual dst storm classes in nT (gonzalez 1994)
DST_CLASSES = {"moderate": -50.0, "intense": -100.0, "severe": -250.0}


def replace_fills(df: pd.DataFrame, fills: dict[str, float], rel_tol: float = 1e-6) -> pd.DataFrame:
    """sets anything >= the column's fill value to NaN, returns a copy.

    used >= instead of == because OMNI fills are the biggest value anyway and float32
    rounding messes up == (9999.99 ends up as 9999.990234)
    """
    out = df.copy()
    for col, fill in fills.items():
        if col in out:
            x = out[col].astype("float64")
            out[col] = out[col].where(~(x >= fill * (1 - rel_tol)), np.nan)
    return out


def g_level(kp: pd.Series | np.ndarray) -> np.ndarray:
    """kp -> G level (0 = no storm, 1-5). NaN stays NaN"""
    k = np.asarray(kp, dtype=float)
    lvl = np.zeros_like(k)
    for g, lo in G_SCALE_KP.items():
        lvl = np.where(k >= lo - 1e-9, g, lvl)
    return np.where(np.isnan(k), np.nan, lvl)


def gap_runs(valid: pd.Series, freq: str) -> pd.DataFrame:
    """finds each gap (run of missing values) in a True/False valid series.
    returns start, end, n samples and duration for each gap"""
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
    """gives each high latitude pass of a satellite a number (-1 = not in a pass).

    a pass = samples above min_abs_mlat in the same hemisphere with no gap over max_gap_s.
    we need these for cross validation, samples next to each other are almost the same
    so a whole pass has to go in one fold. data has to be one satellite sorted by time.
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
# madrigal gives flux per steradian (eV cm^-2 s^-1 sr^-1). if its the same in every
# direction then flux going into the atmosphere is pi times that.
# also 1 erg cm^-2 s^-1 = 1 mW m^-2
SSJ_EFLUX_TO_MW_M2 = np.pi * EV_TO_ERG
SSJ_EAVG_CAP_KEV = 30.0  # highest SSJ channel, mean energy cant go above this
SSJ_MAX_EFLUX_MW_M2 = 1000.0  # anything above this in 1 s is just noise
SSJ_MIN_EFLUX_FOR_EAVG = 0.01  # mean energy is junk below this flux (mW m^-2)
MADRIGAL_CUT_DEG = 40.0  # the main download only kept |madrigal mlat| >= 40


def clean_ssj(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """cleans the 1 s DMSP rows from madrigal. returns (clean df, how many rows got removed).

    adds eflux_mw_m2 (energy flux), nflux_cm2s (number flux) and eavg_kev (mean energy).
    what gets removed:
    - rows missing time, position or flux
    - negative flux, or energy flux over 1000 mW m^-2
    - single spikes, over 20x the median of the 5 s either side and over 10 mW m^-2
    mean energy is set to NaN when flux < 0.01 since its meaningless there, and
    eavg_saturated marks rows stuck at the 30 keV top channel (kept, just flagged)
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
    """averages the clean 1 s rows into 10 s bins per satellite (~75 km of track).

    mean energy = total eflux / total nflux (not the average of the ratios).
    longitude and mlt are averaged as angles so 23h and 1h dont average to 12h.
    """
    d = df.copy()
    d["tbin"] = d["time"].dt.floor(f"{seconds}s")
    # how much of each bin the old mlat >= 40 cut would have kept
    has_mad = "mlat_madrigal" in d
    if has_mad:
        d["_mad40"] = (d["mlat_madrigal"].abs() >= MADRIGAL_CUT_DEG).astype(float)
    for col, period in (("glon", 360.0), ("mlt", 24.0)):  # average angles with sin/cos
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
# filling short gaps (inputs only, not targets)
# --------------------------------------------------------------------------------------
def fill_short_gaps(
    df: pd.DataFrame, cols: list[str], max_gap: int, time_col: str = "time"
) -> pd.DataFrame:
    """fills gaps of up to max_gap samples with a straight line between the two sides.

    needs evenly spaced times. longer gaps and gaps at the start/end stay NaN. adds a
    <col>_filled column for each col and was_filled for the whole row.
    only use this on model inputs, never on the targets.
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
# storm list
# --------------------------------------------------------------------------------------
def storm_catalog(
    hourly: pd.DataFrame, kp_min: float = G_SCALE_KP[1], dst_max: float = -50.0, merge_h: int = 12
) -> pd.DataFrame:
    """makes a list of storms from hourly kp and dst.

    a storm hour is kp >= G1 or dst <= -50 nT. storm hours less than merge_h apart get
    joined into one storm. gives start, end, duration, peak kp, G level, min dst,
    dst class and what triggered it (kp, dst or both).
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
# which area we can trust after the madrigal mlat >= 40 download cut
# --------------------------------------------------------------------------------------
def cut_thresholds(
    edge: pd.DataFrame, sector_deg: int = 30, margin_deg: float = 1.0
) -> pd.DataFrame:
    """for each hemisphere + 30 deg longitude sector, the AACGM latitude above which
    the download cut couldnt have removed anything.

    edge = samples right at the cut (madrigal mlat 40-41.5) with aacgm and glon columns.
    threshold = biggest |aacgm| in there + margin. has to be per sector because madrigal's
    mlat is a different coordinate and can be off by ~15 deg (worst over north america and
    australia), one number for everywhere would throw away most of the oval.
    """
    e = edge.assign(
        hemi=np.where(edge["aacgm"] >= 0, "N", "S"),
        sector=(np.mod(edge["glon"], 360) // sector_deg * sector_deg).astype(int),
    )
    t = e.groupby(["hemi", "sector"])["aacgm"].agg(lambda x: float(np.abs(x).max())) + margin_deg
    full = pd.MultiIndex.from_product(
        [["N", "S"], range(0, 360, sector_deg)], names=["hemi", "sector"]
    )
    # sectors with no samples just get the worst threshold
    t = t.reindex(full).fillna(t.max())
    return t.rename("threshold").reset_index()


def in_domain(
    mlat: np.ndarray, glon: np.ndarray, thresholds: pd.DataFrame, sector_deg: int = 30
) -> np.ndarray:
    """True where |mlat| is at or above that sector's threshold (from cut_thresholds)"""
    m = np.asarray(mlat, dtype=float)
    hemi = np.where(m >= 0, "N", "S")
    sector = (np.mod(np.asarray(glon, dtype=float), 360) // sector_deg * sector_deg).astype(int)
    lut = {
        (h, s): v for h, s, v in thresholds[["hemi", "sector", "threshold"]].itertuples(index=False)
    }
    thr = np.array([lut[(h, s)] for h, s in zip(hemi, sector, strict=True)])
    return np.abs(m) >= thr


# --------------------------------------------------------------------------------------
# the two download cuts: retention map, weights and storm only cells
# --------------------------------------------------------------------------------------
DOMAIN_MIN_ABS_AACGM = 45.0
STORM_ONLY_R = 0.25  # cells where the old cut kept < 25%, madrigal40 rows get dropped there
# the old cut cant reach above this |aacgm| (highest sector threshold in nb 02 was 61.9).
# so above it nothing got removed and r = 1, even if we barely have data there
OLD_CUT_MAX_REACH = 62.0
CELL_KEYS = ["hemi", "mlat_bin", "mlt_bin", "sat"]


def cell_index(mlat: pd.Series, mlt: pd.Series) -> pd.DataFrame:
    """which cell each sample is in: hemisphere, 1 deg mlat bin, 1 h mlt bin"""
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
    """r = fraction of samples the old madrigal mlat >= 40 cut keeps, per cell + satellite.

    worked out from the G2+ re-download which wasnt cut that way (needs mlat, mlt, sat,
    mad40_frac). if a satellite has under min_n bins in a cell we use all satellites
    together (pooled), if thats still too few r = NaN. above max_reach r is just 1.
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
    # add satellite + cell combos that only show up in the pooled table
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
    """adds r, storm_only_cell, in_domain and the final weight to the DMSP 10 s rows.

    - r = 1 above max_reach
    - storm_only_cell = below max_reach and r < 0.25 (or no r at all)
    - in_domain = |mlat| >= 45, and for madrigal40 rows not in a storm only cell
    - weight = stratum weight x 1/r for madrigal40 rows (x 1 for aacgm45), NaN outside
    """
    out = df.copy()
    cells = cell_index(out["mlat"], out["mlt"]).assign(sat=out["sat"].to_numpy())
    r = cells.merge(rmap[[*CELL_KEYS, "r"]], on=CELL_KEYS, how="left")["r"].to_numpy()
    absm = np.abs(out["mlat"].to_numpy(dtype=float))
    above = absm >= DOMAIN_MIN_ABS_AACGM
    if max_reach is not None:
        r = np.where(absm >= max_reach, 1.0, r)
    out["r"] = r
    out["storm_only_cell"] = above & ~(r >= storm_only_r)  # NaN r counts as storm only too
    m40 = (out["cut_regime"] == "madrigal40").to_numpy()
    out["in_domain"] = above & ~(m40 & out["storm_only_cell"].to_numpy())
    inv_r = np.where(m40, 1.0 / np.where(r > 0, r, np.nan), 1.0)
    out["weight"] = np.where(out["in_domain"], out["weight_stratum"].to_numpy() * inv_r, np.nan)
    return out


def location_cut_check(g2: pd.DataFrame, min_n: int = 30) -> pd.DataFrame:
    """checks if the old cut removed samples with different flux than the ones it kept.

    per cell, compares log flux of kept vs removed G2+ bins (weighted medians, the
    difference, and a KS test). if they match then removing by location is fine.
    cells with under min_n bins on either side get skipped.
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
    """weighted quantile q of x, ignores NaNs"""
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
    """finds satellite days where the flux is exactly 0 the whole day above min_abs_mlat.
    thats a broken instrument not a quiet day so they get dropped. needs at least
    min_bins bins to count. returns sat, day, bins"""
    d = df[np.abs(df["mlat"].to_numpy(dtype=float)) >= min_abs_mlat]
    g = d.assign(day=d["time"].dt.floor("D")).groupby(["sat", "day"], observed=True)["eflux_mw_m2"]
    st = g.agg(bins="size", mx="max").reset_index()
    bad = st[(st.bins >= min_bins) & (st.mx == 0)]
    return bad[["sat", "day", "bins"]].reset_index(drop=True)


def drop_sat_days(df: pd.DataFrame, bad: pd.DataFrame) -> pd.DataFrame:
    """removes all rows for the given (sat, day) pairs"""

    if bad.empty:
        return df
    key = df["time"].dt.floor("D")
    m = pd.MultiIndex.from_arrays([df["sat"].to_numpy(), key]).isin(
        pd.MultiIndex.from_arrays([bad["sat"].to_numpy(), bad["day"]])
    )
    return df[~m]
