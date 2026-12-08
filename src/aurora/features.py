"""builds the model inputs (features). same code for training (nb 03/04) and the live
poller so they always match.

only uses stuff we also get live: solar wind, kp, dst, f10.7 and DONKI CMEs.
solar wind windows are 30 min or longer because the live delay estimate is off by ~12 min
on average, so 1 min values wouldnt be reliable.

no peeking into the future, a feature at time t only uses data up to t:
- solar wind: the window (t - W, t]
- kp: last 3 h block that finished by t
- dst: last hour that finished by t
- f10.7: yesterdays value
- CMEs: only ones that started at least 6 h before t (DONKI takes a while to post them)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PROTON_MASS_KG = 1.67262192e-27
CME_LATENCY_H = 6.0  # guessing DONKI posts CMEs within ~6 h
CME_ENLIL_LATENCY_H = 12.0  # enlil arrival times take longer
SW_WINDOWS_MIN = (30, 60, 180, 360)

SW_COLS = ["by_gsm_nt", "bz_gsm_nt", "b_mag_nt", "v_kms", "n_cc", "t_k"]


# --------------------------------------------------------------------------------------
# physics bits
# --------------------------------------------------------------------------------------
def pdyn_npa(n_cc: np.ndarray | pd.Series, v_kms: np.ndarray | pd.Series) -> np.ndarray:
    """solar wind pressure in nPa = m_p * n * v^2.

    protons only. OMNIs own pressure column includes helium but the live feed doesnt
    have that so we just calculate it ourselves for both.
    """
    n = np.asarray(n_cc, dtype=float) * 1e6
    v = np.asarray(v_kms, dtype=float) * 1e3
    return PROTON_MASS_KG * n * v**2 * 1e9


def newell_coupling(
    v_kms: np.ndarray | pd.Series, by_nt: np.ndarray | pd.Series, bz_nt: np.ndarray | pd.Series
) -> np.ndarray:
    """newell 2007 coupling, roughly how much energy the solar wind pushes into the
    magnetosphere. V^(4/3) * Bt^(2/3) * sin^(8/3)(theta/2), theta = clock angle.

    divided by 1000 so normal values are 0-20 and storms go up to ~50.
    """
    v = np.asarray(v_kms, dtype=float)
    by = np.asarray(by_nt, dtype=float)
    bz = np.asarray(bz_nt, dtype=float)
    bt = np.hypot(by, bz)
    theta = np.arctan2(by, bz)
    return v ** (4 / 3) * bt ** (2 / 3) * np.abs(np.sin(theta / 2)) ** (8 / 3) / 1e3


# --------------------------------------------------------------------------------------
# solar wind window features (1 min data, flux model)
# --------------------------------------------------------------------------------------
def _derived_1min(sw: pd.DataFrame) -> pd.DataFrame:
    """adds pressure, newell, bt, southward bz etc to the 1 min solar wind"""
    d = sw[SW_COLS].astype(float).copy()
    d["pdyn"] = pdyn_npa(d.n_cc, d.v_kms)
    d["newell"] = newell_coupling(d.v_kms, d.by_gsm_nt, d.bz_gsm_nt)
    d["bt"] = np.hypot(d.by_gsm_nt, d.bz_gsm_nt)
    d["bs"] = (-d.bz_gsm_nt).clip(lower=0)  # southward part of bz in nT
    d["south"] = (d.bz_gsm_nt < 0).astype(float).where(d.bz_gsm_nt.notna())
    return d


# feature name -> (column, window in minutes, how to combine)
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
    "bs_int_180": ("bs", 180, "sum"),  # nT min, gets /60 below so its nT h
    "south_frac_60": ("south", 60, "mean"),
}
SW_FEATURES = list(SW_FEATURE_SPEC)


def solar_wind_features(
    sw: pd.DataFrame, at: pd.DatetimeIndex | pd.Series, min_valid: float = 0.5
) -> pd.DataFrame:
    """rolling window solar wind features (means, mins, maxes) at each time in `at`.

    sw = 1 min solar wind indexed by UTC minute. a window needs at least half its minutes
    or its NaN. also adds sw_valid_frac_60 = how much of the last hour had data.
    """
    at = pd.DatetimeIndex(pd.to_datetime(at)).floor("min")
    sw = sw.sort_index()
    full = pd.date_range(sw.index.min(), sw.index.max(), freq="1min")
    d = _derived_1min(sw.reindex(full)).astype("float32")
    out = pd.DataFrame(index=at)
    for name, (col, w, agg) in SW_FEATURE_SPEC.items():
        s = d[col]
        r = s.rolling(w, min_periods=max(1, int(np.ceil(min_valid * w))))
        # sum = integral in nT h, scaled up if minutes are missing
        v = r.mean() * w / 60.0 if agg == "sum" else getattr(r, agg)()
        out[name] = v.reindex(at).to_numpy(dtype="float32")
    valid = d["bz_gsm_nt"].notna().astype(float).rolling(60, min_periods=1).mean()
    out["sw_valid_frac_60"] = valid.reindex(at).to_numpy(dtype="float32")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# kp, dst, f10.7
# --------------------------------------------------------------------------------------
def kp_features(kp3: pd.Series, at: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """kp features from the 3 h kp values: last kp, and max/mean over the last 24 h.
    only uses 3 h blocks that already finished"""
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
    """dst features: last hour, min over 24 h, and change over 3 h (tells you if the
    storm is getting worse or recovering). finished hours only"""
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
    """yesterdays f10.7 and the 81 day average"""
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
# CMEs from DONKI
# --------------------------------------------------------------------------------------
def _hours(x: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """timestamps -> hours since 1970 as floats (NaT -> NaN)"""
    t = pd.DatetimeIndex(pd.to_datetime(x, utc=True))
    h = t.tz_localize(None).to_numpy(dtype="datetime64[ns]").astype("int64") / 3.6e12
    return np.where(t.isna(), np.nan, h)


def earth_directed(cme: pd.DataFrame) -> pd.Series:
    """True for CMEs that might hit earth: within 45 deg of the sun-earth line or really
    wide (half angle >= 45). missing values count as no"""
    lon = cme["longitude_deg"].astype(float)
    ha = cme["half_angle_deg"].astype(float)
    return (lon.abs() <= 45) | (ha >= 45)


def cme_features(cme: pd.DataFrame, at: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """CME features at each time:
    - cme_max_speed_96h: fastest earth facing CME in the last 4 days (0 if none)
    - cme_hours_since: hours since the last one, max 240
    - cme_enlil_dt_h: hours until the closest predicted enlil arrival (between -24 and
      +96 h), NaN if there isnt one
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
# time and position
# --------------------------------------------------------------------------------------
def time_features(at: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """day of year and time of day as sin/cos (season + earth's tilt matter for the aurora)"""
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
    """|mlat|, mlt as sin/cos and north (1) or south (0)"""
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
SAT_FEATURE = "sat"  # which satellite, F16/F17/F18 as a category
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


CME_START = pd.Timestamp("2010-01-01", tz="UTC")  # DONKI data starts here


@dataclass
class FeatureInputs:
    """all the raw inputs the feature functions need, in one place.

    omni1 = 1 min solar wind, kp3 = 3 h kp, dst = hourly dst, f107 = daily f10.7,
    cme = DONKI CME table
    """

    omni1: pd.DataFrame
    kp3: pd.Series
    dst: pd.Series
    f107: pd.Series
    cme: pd.DataFrame
    cme_start: pd.Timestamp = CME_START


def index_features(inp: FeatureInputs, at: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """kp, dst, f10.7, CME and time features together. CME stuff is NaN before 2010"""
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
    """all features that only depend on time (not position), one row per time"""
    at = pd.DatetimeIndex(at)
    sw = solar_wind_features(inp.omni1, at)
    return pd.concat([sw.reset_index(drop=True), index_features(inp, at)], axis=1)


def grid_flux_features(
    tl: pd.DataFrame, mlat: np.ndarray, mlt: np.ndarray, sat: int = 17
) -> pd.DataFrame:
    """combines the time features with every grid point so the model can predict a full
    map for each time. rows go time by time"""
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
    """flux features for any list of times + positions (eg the DMSP 10 s bins).

    to save time the time features are worked out once per minute and joined back on.
    only the time of day bit is off and by less than 60 s so it doesnt matter"""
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
# hourly features + targets for the kp / dst forecasts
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
    # took out v_mean_72h, live feed only has ~24 h of data so it cant be done live.
    # nothing here can be longer than 24 h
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
MAX_LIVE_SW_HOURS = 24  # live feed only goes back ~24 h
KPDST_FEATURES = [
    *HOURLY_SW_FEATURES,
    *KP_FEATURES,
    *DST_FEATURES,
    *F107_FEATURES,
    *CME_FEATURES,
    *TIME_FEATURES,
]


def hourly_sw_features(oh: pd.DataFrame) -> pd.DataFrame:
    """hourly solar wind window features for the kp/dst models.

    time in the output = when the forecast is made, so it only uses hours that already
    ended. a window needs at least half its hours.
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
    """what the kp/dst models try to predict for each forecast time t.

    1 h targets = the next hour. day targets = max kp / min dst over day 1, 2 and 3.
    a day needs all 24 hours or its NaN. targets are never gap filled.
    """
    h = oh.set_index("time").sort_index()
    h = h[~h.index.duplicated()].asfreq("1h")
    kp, dst = h["kp"].astype(float), h["dst_nt"].astype(float)
    out = pd.DataFrame(index=h.index)
    out["kp_1h"] = kp
    out["dst_1h"] = dst
    for k in (1, 2, 3):
        fwd_kp = kp[::-1].rolling(24, min_periods=24).max()[::-1]  # max over the next 24 h

        fwd_dst = dst[::-1].rolling(24, min_periods=24).min()[::-1]
        out[f"kp_max_d{k}"] = fwd_kp.shift(-24 * (k - 1))
        out[f"dst_min_d{k}"] = fwd_dst.shift(-24 * (k - 1))
    return out.astype("float32").rename_axis("time").reset_index()
