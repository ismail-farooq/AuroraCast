"""Model features, shared by notebook 03/04 (training) and api/poller.py (serving).

Live parity (CLAUDE.md, 2026-11-24): only inputs the live system has at serving time:
solar wind at the bow-shock nose (OMNI in training, propagated L1 RTSW when serving), Kp of
completed 3-h intervals, hourly Dst of completed hours, daily F10.7, and DONKI CMEs.

Solar-wind features use windows of 30 min or longer (2026-11-25): the serving-side L1 lag has
an 11.6 min mean error vs OMNI, so single-minute values would not transfer.

Every feature at time t uses data at or before t only:
- solar wind: windows (t - W, t] of the 1-min (flux model) or hourly (Kp/Dst) series;
- Kp: the last 3-h interval that ended at or before t;
- Dst: the last hour that ended at or before t;
- F10.7: the previous UT day's value;
- CMEs: DONKI CMEs that started at least `CME_LATENCY_H` before t (time for the analysis
  to be published).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PROTON_MASS_KG = 1.67262192e-27
CME_LATENCY_H = 6.0  # DONKI analyses usually appear within hours; assume 6 h
CME_ENLIL_LATENCY_H = 12.0  # WSA-Enlil arrival estimates take longer
SW_WINDOWS_MIN = (30, 60, 180, 360)

SW_COLS = ["by_gsm_nt", "bz_gsm_nt", "b_mag_nt", "v_kms", "n_cc", "t_k"]


# --------------------------------------------------------------------------------------
# Physics helpers
# --------------------------------------------------------------------------------------
def pdyn_npa(n_cc: np.ndarray | pd.Series, v_kms: np.ndarray | pd.Series) -> np.ndarray:
    """Solar-wind dynamic pressure (nPa) from proton density and speed: m_p n V^2.

    Protons only. OMNI's own pressure includes alphas (He/H ratio), which the live feed does not
    provide, so it is recomputed here in training and serving alike.
    """
    n = np.asarray(n_cc, dtype=float) * 1e6
    v = np.asarray(v_kms, dtype=float) * 1e3
    return PROTON_MASS_KG * n * v**2 * 1e9


def newell_coupling(
    v_kms: np.ndarray | pd.Series, by_nt: np.ndarray | pd.Series, bz_nt: np.ndarray | pd.Series
) -> np.ndarray:
    """Newell et al. (2007) coupling dPhi/dt = V^(4/3) Bt^(2/3) sin^(8/3)(theta/2).

    V in km/s, Bt = sqrt(By^2 + Bz^2) in nT (GSM), theta = atan2(By, Bz) the IMF clock angle.
    Returned in units of 1e3 (km/s)^(4/3) nT^(2/3), so typical values are 0-20 (storms up to
    ~50).
    """
    v = np.asarray(v_kms, dtype=float)
    by = np.asarray(by_nt, dtype=float)
    bz = np.asarray(bz_nt, dtype=float)
    bt = np.hypot(by, bz)
    theta = np.arctan2(by, bz)
    return v ** (4 / 3) * bt ** (2 / 3) * np.abs(np.sin(theta / 2)) ** (8 / 3) / 1e3


# --------------------------------------------------------------------------------------
# Solar-wind window features (1-min input, flux model and serving)
# --------------------------------------------------------------------------------------
def _derived_1min(sw: pd.DataFrame) -> pd.DataFrame:
    d = sw[SW_COLS].astype(float).copy()
    d["pdyn"] = pdyn_npa(d.n_cc, d.v_kms)
    d["newell"] = newell_coupling(d.v_kms, d.by_gsm_nt, d.bz_gsm_nt)
    d["bt"] = np.hypot(d.by_gsm_nt, d.bz_gsm_nt)
    d["bs"] = (-d.bz_gsm_nt).clip(lower=0)  # southward component, nT
    d["south"] = (d.bz_gsm_nt < 0).astype(float).where(d.bz_gsm_nt.notna())
    return d


# name -> (column, window minutes, aggregation)
SW_FEATURE_SPEC: dict[str, tuple[str, int, str]] = {
    "bz_mean_30": ("bz_gsm_nt", 30, "mean"),
    "bz_mean_60": ("bz_gsm_nt", 60, "mean"),
    "bz_mean_180": ("bz_gsm_nt", 180, "mean"),
    "bz_min_60": ("bz_gsm_nt", 60, "min"),
    "bz_min_180": ("bz_gsm_nt", 180, "min"),
    "by_mean_60": ("by_gsm_nt", 60, "mean"),
    "bt_mean_60": ("bt", 60, "mean"),
    "b_mean_60": ("b_mag_nt", 60, "mean"),
    "v_mean_30": ("v_kms", 30, "mean"),
    "v_mean_180": ("v_kms", 180, "mean"),
    "v_max_180": ("v_kms", 180, "max"),
    "n_mean_30": ("n_cc", 30, "mean"),
    "n_mean_180": ("n_cc", 180, "mean"),
    "t_mean_60": ("t_k", 60, "mean"),
    "pdyn_mean_30": ("pdyn", 30, "mean"),
    "pdyn_mean_180": ("pdyn", 180, "mean"),
    "pdyn_max_180": ("pdyn", 180, "max"),
    "newell_mean_30": ("newell", 30, "mean"),
    "newell_mean_60": ("newell", 60, "mean"),
    "newell_mean_180": ("newell", 180, "mean"),
    "newell_mean_360": ("newell", 360, "mean"),
    "newell_max_180": ("newell", 180, "max"),
    "bs_int_180": ("bs", 180, "sum"),  # nT * min; divided by 60 below -> nT h
    "south_frac_60": ("south", 60, "mean"),
}
SW_FEATURES = list(SW_FEATURE_SPEC)


def solar_wind_features(
    sw: pd.DataFrame, at: pd.DatetimeIndex | pd.Series, min_valid: float = 0.5
) -> pd.DataFrame:
    """Window features of the 1-min solar wind at the bow-shock nose, evaluated at times `at`.

    `sw` is indexed by tz-aware UTC minute (regular 1-min grid, NaN for missing) with SW_COLS.
    Each window is (t - W, t] at minute resolution (`at` is floored to the minute). A window
    needs at least `min_valid` of its minutes present, else NaN. Columns: SW_FEATURES plus
    sw_valid_frac_60 (data completeness of the last hour).
    """
    at = pd.DatetimeIndex(pd.to_datetime(at)).floor("min")
    sw = sw.sort_index()
    full = pd.date_range(sw.index.min(), sw.index.max(), freq="1min")
    d = _derived_1min(sw.reindex(full)).astype("float32")
    out = pd.DataFrame(index=at)
    for name, (col, w, agg) in SW_FEATURE_SPEC.items():
        s = d[col]
        r = s.rolling(w, min_periods=max(1, int(np.ceil(min_valid * w))))
        # "sum" is an integral in nT h, scaled up for missing minutes
        v = r.mean() * w / 60.0 if agg == "sum" else getattr(r, agg)()
        out[name] = v.reindex(at).to_numpy(dtype="float32")
    valid = d["bz_gsm_nt"].notna().astype(float).rolling(60, min_periods=1).mean()
    out["sw_valid_frac_60"] = valid.reindex(at).to_numpy(dtype="float32")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Indices: Kp, Dst, F10.7
# --------------------------------------------------------------------------------------
def kp_features(kp3: pd.Series, at: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """Kp history from 3-h values indexed by interval start (UTC). Only completed intervals.

    kp_last: last interval that ended at or before t; kp_max_24h / kp_mean_24h: the last 8
    completed intervals.
    """
    at = pd.DatetimeIndex(pd.to_datetime(at))
    k = kp3.sort_index()
    k = k[~k.index.duplicated()].asfreq("3h")
    last_start = at.floor("3h") - pd.Timedelta(hours=3)
    return pd.DataFrame(
        {
            "kp_last": k.reindex(last_start).to_numpy(dtype="float32"),
            "kp_max_24h": k.rolling(8, min_periods=4).max().reindex(last_start).to_numpy("float32"),
            "kp_mean_24h": k.rolling(8, min_periods=4)
            .mean()
            .reindex(last_start)
            .to_numpy("float32"),
        }
    )


def dst_features(dst: pd.Series, at: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """Dst history from hourly values indexed by hour start. Only completed hours.

    dst_last: last hour ended at or before t; dst_min_24h; dst_change_3h = dst_last minus the
    value 3 h earlier (recovery vs main phase).
    """
    at = pd.DatetimeIndex(pd.to_datetime(at))
    d = dst.sort_index()
    d = d[~d.index.duplicated()].asfreq("1h")
    last = at.floor("1h") - pd.Timedelta(hours=1)
    return pd.DataFrame(
        {
            "dst_last": d.reindex(last).to_numpy(dtype="float32"),
            "dst_min_24h": d.rolling(24, min_periods=12).min().reindex(last).to_numpy("float32"),
            "dst_change_3h": (d - d.shift(3)).reindex(last).to_numpy(dtype="float32"),
        }
    )


def f107_features(f107_daily: pd.Series, at: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """F10.7 (sfu) of the previous UT day and its trailing 81-day mean (indexed by UTC day)."""
    at = pd.DatetimeIndex(pd.to_datetime(at))
    f = f107_daily.sort_index()
    f = f[~f.index.duplicated()].asfreq("1D")
    prev = at.floor("1D") - pd.Timedelta(days=1)
    return pd.DataFrame(
        {
            "f107_prev": f.reindex(prev).to_numpy(dtype="float32"),
            "f107_81d": f.rolling(81, min_periods=40).mean().reindex(prev).to_numpy("float32"),
        }
    )


# --------------------------------------------------------------------------------------
# CMEs (DONKI)
# --------------------------------------------------------------------------------------
def _hours(x: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Tz-aware UTC timestamps -> float hours since the epoch (NaT -> NaN)."""
    t = pd.DatetimeIndex(pd.to_datetime(x, utc=True))
    h = t.tz_localize(None).to_numpy(dtype="datetime64[ns]").astype("int64") / 3.6e12
    return np.where(t.isna(), np.nan, h)


def earth_directed(cme: pd.DataFrame) -> pd.Series:
    """DONKI CMEs that may hit Earth: |longitude| <= 45 deg, or half-angle >= 45 deg (wide/halo).

    Missing geometry counts as not Earth-directed.
    """
    lon = cme["longitude_deg"].astype(float)
    ha = cme["half_angle_deg"].astype(float)
    return (lon.abs() <= 45) | (ha >= 45)


def cme_features(cme: pd.DataFrame, at: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """CME features at times `at` from DONKI (time, speed_kms, longitude_deg, half_angle_deg,
    enlil_arrival).

    - cme_max_speed_96h: fastest Earth-directed CME launched in [t-96 h, t-latency];
      0 when there is none (DONKI coverage starts 2010; earlier times are NaN, set by caller);
    - cme_hours_since: hours since the launch of the most recent such CME (capped at 240);
    - cme_enlil_dt_h: hours from t to the nearest WSA-Enlil predicted arrival among CMEs
      launched before t - 12 h, if it falls in [t-24 h, t+96 h]; else NaN.
    """
    at = pd.DatetimeIndex(pd.to_datetime(at))
    c = cme[earth_directed(cme)].sort_values("time")
    t_c = _hours(c["time"])
    v_c = c["speed_kms"].astype(float).fillna(0).to_numpy()
    arr_h = _hours(c["enlil_arrival"])
    t = _hours(at)
    lo = np.searchsorted(t_c, t - 96.0, side="left")
    hi = np.searchsorted(t_c, t - CME_LATENCY_H, side="right")
    vmax = np.zeros(len(t))
    since = np.full(len(t), 240.0)
    enlil = np.full(len(t), np.nan)
    hi_e = np.searchsorted(t_c, t - CME_ENLIL_LATENCY_H, side="right")
    lo_e = np.searchsorted(t_c, t - 240.0, side="left")
    for i in range(len(t)):
        if hi[i] > lo[i]:
            vmax[i] = v_c[lo[i] : hi[i]].max()
        if hi[i] > 0:
            since[i] = min(240.0, t[i] - t_c[hi[i] - 1])
        if hi_e[i] > lo_e[i]:
            dt = arr_h[lo_e[i] : hi_e[i]] - t[i]
            dt = dt[np.isfinite(dt) & (dt >= -24) & (dt <= 96)]
            if dt.size:
                enlil[i] = dt[np.argmin(np.abs(dt))]
    return pd.DataFrame(
        {
            "cme_max_speed_96h": vmax.astype("float32"),
            "cme_hours_since": since.astype("float32"),
            "cme_enlil_dt_h": enlil.astype("float32"),
        }
    )


# --------------------------------------------------------------------------------------
# Time and position
# --------------------------------------------------------------------------------------
def time_features(at: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """Season and UT as sin/cos (they control dipole tilt and hemispheric illumination)."""
    at = pd.DatetimeIndex(pd.to_datetime(at))
    doy = 2 * np.pi * (at.dayofyear.to_numpy() - 1) / 365.25
    ut = 2 * np.pi * (at.hour.to_numpy() + at.minute.to_numpy() / 60) / 24
    return pd.DataFrame(
        {
            "doy_sin": np.sin(doy).astype("float32"),
            "doy_cos": np.cos(doy).astype("float32"),
            "ut_sin": np.sin(ut).astype("float32"),
            "ut_cos": np.cos(ut).astype("float32"),
        }
    )


def position_features(mlat: pd.Series, mlt: pd.Series) -> pd.DataFrame:
    """|AACGM MLat|, MLT as sin/cos, and hemisphere (1 = north)."""
    m = np.asarray(mlat, dtype=float)
    a = 2 * np.pi * np.asarray(mlt, dtype=float) / 24
    return pd.DataFrame(
        {
            "abs_mlat": np.abs(m).astype("float32"),
            "mlt_sin": np.sin(a).astype("float32"),
            "mlt_cos": np.cos(a).astype("float32"),
            "north": (m >= 0).astype("int8"),
        }
    )


KP_FEATURES = ["kp_last", "kp_max_24h", "kp_mean_24h"]
DST_FEATURES = ["dst_last", "dst_min_24h", "dst_change_3h"]
F107_FEATURES = ["f107_prev", "f107_81d"]
CME_FEATURES = ["cme_max_speed_96h", "cme_hours_since", "cme_enlil_dt_h"]
TIME_FEATURES = ["doy_sin", "doy_cos", "ut_sin", "ut_cos"]
POSITION_FEATURES = ["abs_mlat", "mlt_sin", "mlt_cos", "north"]
SAT_FEATURE = "sat"  # categorical (F16/F17/F18), user decision 2026-11-25
FLUX_FEATURES = [
    *POSITION_FEATURES,
    SAT_FEATURE,
    *SW_FEATURES,
    "sw_valid_frac_60",
    *KP_FEATURES,
    *DST_FEATURES,
    *F107_FEATURES,
    *CME_FEATURES,
    *TIME_FEATURES,
]


CME_START = pd.Timestamp("2010-01-01", tz="UTC")  # DONKI coverage starts here


@dataclass
class FeatureInputs:
    """Inputs shared by training and serving feature builders.

    omni1: 1-min solar wind indexed by time (SW_COLS); kp3: 3-h Kp at interval start; dst:
    hourly Dst at hour start; f107: daily F10.7 at day start; cme: parsed DONKI CMEs.
    """

    omni1: pd.DataFrame
    kp3: pd.Series
    dst: pd.Series
    f107: pd.Series
    cme: pd.DataFrame
    cme_start: pd.Timestamp = CME_START


def index_features(inp: FeatureInputs, at: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """Kp, Dst, F10.7, CME and time features at times `at` (CMEs evaluated at the hour start;
    NaN before DONKI coverage)."""
    at = pd.DatetimeIndex(at)
    hr = at.floor("1h")
    uh = hr.unique()
    cme = cme_features(inp.cme, uh).set_index(uh).reindex(hr).reset_index(drop=True)
    cme.loc[np.asarray(at < inp.cme_start), CME_FEATURES] = np.nan
    return pd.concat(
        [kp_features(inp.kp3, at), dst_features(inp.dst, at), f107_features(inp.f107, at), cme,
         time_features(at)],
        axis=1,
    )  # fmt: skip


def time_level_flux_features(inp: FeatureInputs, at: pd.DatetimeIndex) -> pd.DataFrame:
    """The flux features that depend on time only (solar wind + indices), one row per time."""
    at = pd.DatetimeIndex(at)
    sw = solar_wind_features(inp.omni1, at)
    return pd.concat([sw.reset_index(drop=True), index_features(inp, at)], axis=1)


def grid_flux_features(
    tl: pd.DataFrame, mlat: np.ndarray, mlt: np.ndarray, sat: int = 17
) -> pd.DataFrame:
    """Cross time-level features `tl` (one row per time) with grid points (signed AACGM
    `mlat`, `mlt`, same length): rows ordered time-major. Returns FLUX_FEATURES with `sat`
    categorical over (16, 17, 18)."""
    nt, ng = len(tl), len(mlat)
    pos = position_features(pd.Series(np.asarray(mlat, float)), pd.Series(np.asarray(mlt, float)))
    out = pd.concat(
        [pos.iloc[np.tile(np.arange(ng), nt)].reset_index(drop=True),
         tl.iloc[np.repeat(np.arange(nt), ng)].reset_index(drop=True)],
        axis=1,
    )  # fmt: skip
    out[SAT_FEATURE] = pd.Categorical(np.full(len(out), sat), categories=[16, 17, 18])
    return out[FLUX_FEATURES]


def track_flux_features(
    inp: FeatureInputs,
    time: pd.Series,
    mlat: pd.Series,
    mlt: pd.Series,
    sat: pd.Series | int,
) -> pd.DataFrame:
    """FLUX_FEATURES for arbitrary sample times and positions (e.g. 10-s DMSP bins).

    Time-level features are computed once per unique minute (the time floored to the minute)
    and joined back. Solar-wind windows (t - W, t] contain the same 1-min samples for t and its
    minute floor, and Kp/Dst/F10.7 intervals end on the hour, so only the UT/day-of-year terms
    differ, by under 60 s."""
    t = pd.Series(pd.DatetimeIndex(time)).dt.floor("min")
    um = pd.DatetimeIndex(t.unique())
    tl = time_level_flux_features(inp, um).set_index(um)
    out = tl.reindex(t).reset_index(drop=True)
    pos = position_features(pd.Series(np.asarray(mlat, float)), pd.Series(np.asarray(mlt, float)))
    out = pd.concat([pos, out], axis=1)
    s = np.full(len(out), sat) if np.isscalar(sat) else np.asarray(sat).astype(int)
    out[SAT_FEATURE] = pd.Categorical(s, categories=[16, 17, 18])
    return out[FLUX_FEATURES]


# --------------------------------------------------------------------------------------
# Hourly features and targets for Kp / Dst forecasting
# --------------------------------------------------------------------------------------
HOURLY_SPEC: dict[str, tuple[str, int, str]] = {
    "bz_mean_1h": ("bz_gsm_nt", 1, "mean"),
    "bz_mean_3h": ("bz_gsm_nt", 3, "mean"),
    "bz_mean_6h": ("bz_gsm_nt", 6, "mean"),
    "bz_mean_24h": ("bz_gsm_nt", 24, "mean"),
    "bz_min_6h": ("bz_gsm_nt", 6, "min"),
    "by_mean_3h": ("by_gsm_nt", 3, "mean"),
    "b_mean_3h": ("b_mag_avg_nt", 3, "mean"),
    "b_max_24h": ("b_mag_avg_nt", 24, "max"),
    "v_mean_1h": ("v_kms", 1, "mean"),
    "v_mean_6h": ("v_kms", 6, "mean"),
    "v_max_24h": ("v_kms", 24, "max"),
    # v_mean_72h dropped 2026-11-27 (user decision): live RTSW serves only ~24 h of 1-min data,
    # so a 72-h window (>= 36 h needed) cannot be computed at serving time. No window here may
    # exceed 24 h (MAX_LIVE_SW_HOURS).
    "n_mean_1h": ("n_cc", 1, "mean"),
    "n_mean_6h": ("n_cc", 6, "mean"),
    "t_mean_3h": ("t_k", 3, "mean"),
    "pdyn_mean_1h": ("pdyn", 1, "mean"),
    "pdyn_max_24h": ("pdyn", 24, "max"),
    "newell_mean_1h": ("newell", 1, "mean"),
    "newell_mean_3h": ("newell", 3, "mean"),
    "newell_mean_6h": ("newell", 6, "mean"),
    "newell_mean_24h": ("newell", 24, "mean"),
    "newell_max_24h": ("newell", 24, "max"),
}
HOURLY_SW_FEATURES = list(HOURLY_SPEC)
MAX_LIVE_SW_HOURS = 24  # longest hourly window the live RTSW feed (~24 h) supports
KPDST_FEATURES = [
    *HOURLY_SW_FEATURES,
    *KP_FEATURES,
    *DST_FEATURES,
    *F107_FEATURES,
    *CME_FEATURES,
    *TIME_FEATURES,
]


def hourly_sw_features(oh: pd.DataFrame) -> pd.DataFrame:
    """Window features of hourly OMNI (index or column `time` = hour start) for issue times
    t = hour start + 1 h, i.e. using hours that ended at or before t. Returns `time` (issue
    time) plus HOURLY_SW_FEATURES. Windows need at least half their hours present.
    """
    h = oh.set_index("time").sort_index() if "time" in oh else oh.sort_index()
    h = h[~h.index.duplicated()].asfreq("1h")
    d = h[["by_gsm_nt", "bz_gsm_nt", "b_mag_avg_nt", "v_kms", "n_cc", "t_k"]].astype(float)
    d["pdyn"] = pdyn_npa(d.n_cc, d.v_kms)
    d["newell"] = newell_coupling(d.v_kms, d.by_gsm_nt, d.bz_gsm_nt)
    out = pd.DataFrame(index=d.index + pd.Timedelta(hours=1))
    for name, (col, w, agg) in HOURLY_SPEC.items():
        r = d[col].rolling(w, min_periods=max(1, w // 2))
        out[name] = getattr(r, agg)().to_numpy(dtype="float32")
    return out.rename_axis("time").reset_index()


KPDST_TARGETS = {
    "kp_1h": "Kp of the hour [t, t+1 h) (the 3-h value it falls in); known about 1 h after t",
    "dst_1h": "Dst of the hour [t, t+1 h); known 1 h after t",
    "kp_max_d1": "max Kp over hours [t, t+24 h)",
    "kp_max_d2": "max Kp over hours [t+24 h, t+48 h)",
    "kp_max_d3": "max Kp over hours [t+48 h, t+72 h)",
    "dst_min_d1": "min Dst over hours [t, t+24 h)",
    "dst_min_d2": "min Dst over hours [t+24 h, t+48 h)",
    "dst_min_d3": "min Dst over hours [t+48 h, t+72 h)",
}


def kpdst_targets(oh: pd.DataFrame) -> pd.DataFrame:
    """Targets for issue times t on the hourly grid (`time` = hour start of OMNI rows).

    Issue time t is an hour boundary; features use hours that ended at or before t. The 1-h
    targets are the hour [t, t+1 h), whose value is known 1 h after issue (persistence =
    the last completed hour / 3-h interval). Day windows need all 24 hours present, else NaN.
    Never gap-filled.
    """
    h = oh.set_index("time").sort_index()
    h = h[~h.index.duplicated()].asfreq("1h")
    kp, dst = h["kp"].astype(float), h["dst_nt"].astype(float)
    out = pd.DataFrame(index=h.index)
    out["kp_1h"] = kp
    out["dst_1h"] = dst
    for k in (1, 2, 3):
        fwd_kp = kp[::-1].rolling(24, min_periods=24).max()[::-1]  # max over [t, t+24)
        fwd_dst = dst[::-1].rolling(24, min_periods=24).min()[::-1]
        out[f"kp_max_d{k}"] = fwd_kp.shift(-24 * (k - 1))
        out[f"dst_min_d{k}"] = fwd_dst.shift(-24 * (k - 1))
    return out.astype("float32").rename_axis("time").reset_index()
