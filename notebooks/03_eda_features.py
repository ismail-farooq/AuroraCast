# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python (aurora)
#     language: python
#     name: aurora
# ---

# %% [markdown]
# # 03 - EDA, features, splits
#
# Inputs: `data/processed` tables from notebook 02, GFZ Kp, DONKI CMEs.
# Outputs:
#
# | file | content |
# |---|---|
# | `data/processed/features_flux/year=YYYY.parquet` | one row per in-domain DMSP 10-s bin: `aurora.features.FLUX_FEATURES`, targets, weight, pass key |
# | `data/processed/features_kpdst.parquet` | hourly issue times 1976-2026: `KPDST_FEATURES` + targets |
# | `data/processed/splits.json` | every split used from here on (created once, here) |
# | `reports/eda_03.md`, `reports/figures/03_*.png` | EDA |
#
# All features come from `aurora.features`, which the live poller also uses. Solar-wind
# features use windows of 30 min or longer. Every DMSP statistic is weighted with the row
# `weight` (stratum x 1/r, notebook 02).

# %%
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aurora import cleaning, io
from aurora import features as F

ROOT = io.ROOT
RAW = io.RAW
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
REPORT: list[str] = []


def note(md: str) -> None:
    """Append a line to reports/eda_03.md and echo it."""
    REPORT.append(md)
    print(md)


def wq(x, w, q):
    return cleaning.weighted_quantile(x, w, q)


# %% [markdown]
# ## 1. Shared inputs: solar wind, Kp, Dst, F10.7, CMEs

# %%
omni1 = pd.read_parquet(PROC / "omni_1min_clean.parquet", columns=["time", *F.SW_COLS])
omni1 = omni1.set_index("time").sort_index()
oh = pd.read_parquet(PROC / "omni_hourly_clean.parquet")
gfz = io.parse_gfz_kp(RAW / "indices" / "gfz_kp_since_1932.txt")
KP3 = gfz.set_index("time")["kp"].where(lambda k: k >= 0).dropna()
DST = oh.set_index("time")["dst_nt"]
f107 = oh.set_index("time")["f107_sfu"].dropna()
F107 = f107.groupby(f107.index.floor("1D")).first()
recs = []
for p in sorted((RAW / "cme" / "donki").glob("donki_cme_*.json")):
    recs += json.loads(p.read_text(encoding="utf-8") or "[]")
CME = io.parse_donki_cme(recs).drop_duplicates("activity_id")
CME_START = pd.Timestamp("2010-01-01", tz="UTC")
note(f"- Inputs: OMNI 1-min {omni1.index.min():%Y-%m-%d} to {omni1.index.max():%Y-%m-%d}; GFZ Kp to "
     f"{KP3.index.max():%Y-%m-%d %H:%M}; Dst to {DST.dropna().index.max():%Y-%m-%d %H:%M}; F10.7 to "
     f"{F107.index.max():%Y-%m-%d}; DONKI CMEs {len(CME):,} ({F.earth_directed(CME).sum():,} Earth-directed by "
     f"the |lon| <= 45 or half-angle >= 45 rule), {CME.time.min():%Y-%m-%d} to {CME.time.max():%Y-%m-%d}.")  # fmt: skip


def index_features(at: pd.DatetimeIndex) -> pd.DataFrame:
    """Kp, Dst, F10.7, CME and time features at times `at` (CMEs evaluated at the hour start)."""
    at = pd.DatetimeIndex(at)
    hr = at.floor("1h")
    uh = hr.unique()
    cme = F.cme_features(CME, uh).set_index(uh).reindex(hr).reset_index(drop=True)
    cme.loc[np.asarray(at < CME_START), F.CME_FEATURES] = np.nan  # no DONKI before 2010
    return pd.concat(
        [F.kp_features(KP3, at), F.dst_features(DST, at), F.f107_features(F107, at), cme,
         F.time_features(at)],
        axis=1,
    )  # fmt: skip


# %% [markdown]
# ## 2. DMSP flux table: EDA
# In-domain bins only (|AACGM| >= 45, storm-only cells excluded for `madrigal40` rows).
# Targets: log10 electron energy flux (floor 1e-3 mW m^-2) and log10 mean energy (only where
# flux >= 0.01 mW m^-2, notebook 02). "Aurora-level" precipitation: flux >= 1 mW m^-2 (about
# the threshold for aurora visible to the eye).

# %%
cols = ["sat", "time", "mlat", "mlt", "eflux_mw_m2", "eavg_kev", "eavg_sat_frac", "pass_key", "stratum",
        "weight", "weight_stratum", "cut_regime", "in_domain", "storm_only_cell", "r", "glon"]  # fmt: skip
dm = pd.read_parquet(PROC / "dmsp_ssj_10s.parquet", columns=cols)
dm = dm[dm.in_domain & dm.weight.notna() & (dm.pass_key >= 0)].reset_index(drop=True)
dm["log_eflux"] = np.log10(dm.eflux_mw_m2.clip(lower=1e-3)).astype("float32")
dm["log_eavg"] = np.log10(dm.eavg_kev).astype("float32")
dm["aurora"] = dm.eflux_mw_m2 >= 1.0
note(f"\n- In-domain DMSP bins: {len(dm):,} from {dm.pass_key.nunique():,} passes, {dm.time.dt.date.nunique():,} days. "
     f"Weighted share with flux >= 1 mW m^-2: {np.average(dm.aurora, weights=dm.weight):.2%} "
     f"(raw {dm.aurora.mean():.2%}). Mean energy defined in {dm.log_eavg.notna().mean():.1%} of bins.")  # fmt: skip
st = dm.groupby("stratum").apply(
    lambda g: pd.Series({"bins": len(g), "passes": g.pass_key.nunique(), "sum_weight": g.weight.sum(),
                         "aurora_frac_w": np.average(g.aurora, weights=g.weight),
                         "median_log_eflux_w": wq(g.log_eflux, g.weight, 0.5),
                         "p90_log_eflux_w": wq(g.log_eflux, g.weight, 0.9)}), include_groups=False
).reindex(io.STRATA)  # fmt: skip
note("\n**Bins, weights and flux by stratum (weighted):**\n")
note(st.round(3).to_markdown())
st

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
for s in ["quiet", "active", "G1", "G2", "G3", "G4", "G5"]:
    g = dm[dm.stratum == s]
    ax[0].hist(
        g.log_eflux,
        bins=80,
        range=(-3, 2.5),
        weights=g.weight / g.weight.sum(),
        histtype="step",
        label=s,
    )
ax[0].set_yscale("log")
ax[0].set_xlabel("log10 energy flux (mW m$^{-2}$)")
ax[0].legend(fontsize=8)
ax[0].set_title("Flux by stratum (weighted, normalised)")
e = dm[dm.log_eavg.notna()]
ax[1].hist(e.log_eavg, bins=80, weights=e.weight)
ax[1].set_xlabel("log10 mean energy (keV)")
ax[1].set_title("Mean energy (weighted)")
grid = dm.assign(mb=dm.mlat.abs().round(0), tb=dm.mlt.round(0) % 24)
pv = (
    grid.groupby(["mb", "tb"])
    .apply(lambda g: np.average(g.aurora, weights=g.weight), include_groups=False)
    .unstack()
)
im = ax[2].pcolormesh(pv.columns, pv.index, pv.values, shading="auto", cmap="magma")
ax[2].set_xlabel("MLT (h)")
ax[2].set_ylabel("|AACGM MLat|")
ax[2].set_title("P(flux >= 1 mW m$^{-2}$), weighted")
fig.colorbar(im, ax=ax[2])
fig.tight_layout()
fig.savefig(FIG / "03_flux_eda.png", dpi=120)

# %% [markdown]
# ## 3. Flux features, by year
# Built once per year (with a 1-day lead-in so 6-h windows are complete at 1 January) to keep
# memory low. Each row keeps the targets, `weight`, `pass_key` (CV groups), `sat`, `stratum`,
# `cut_regime` and `storm_only_cell`.

# %%
FDIR = PROC / "features_flux"
FDIR.mkdir(exist_ok=True)
for _p in FDIR.glob("year=*.parquet"):
    _p.unlink()
keep = ["time", "sat", "pass_key", "stratum", "cut_regime", "storm_only_cell", "weight", "weight_stratum",
        "log_eflux", "log_eavg", "eavg_sat_frac", "aurora", "glon", "mlat", "mlt"]  # fmt: skip
# Thinning: one 10-s bin per minute (the bin starting at :00). Neighbouring 10-s bins along a
# pass are strongly correlated (the satellite moves ~0.6 deg in 10 s), so this keeps every pass
# and every cell while cutting rows 6x (24.6M -> ~4M bins) to fit 16 GB RAM and a training
# budget of hours. Systematic sampling within passes leaves weighted metrics unbiased.
THIN_S = 60
dmt = dm[dm.time.dt.second == 0]
note(f"- Thinning for the feature table: one bin per {THIN_S} s ({len(dmt):,} of {len(dm):,} in-domain bins, "
     f"{dmt.pass_key.nunique():,} of {dm.pass_key.nunique():,} passes).")  # fmt: skip
nrows = 0
for y, g in dmt.groupby(dmt.time.dt.year):
    g = g.reset_index(drop=True)
    sw = omni1.loc[
        pd.Timestamp(f"{y - 1}-12-31", tz="UTC") : pd.Timestamp(f"{y + 1}-01-01", tz="UTC")
    ]
    feats = pd.concat(
        [
            F.position_features(g.mlat, g.mlt),
            F.solar_wind_features(sw, g.time),
            index_features(g.time),
        ],
        axis=1,
    )
    out = pd.concat([g[keep], feats], axis=1)
    out["sat"] = out.sat.astype(int)
    for c in out.select_dtypes("float64").columns:
        out[c] = out[c].astype("float32")
    out.to_parquet(FDIR / f"year={y}.parquet", index=False)
    nrows += len(out)
    del sw, feats, out
note(
    f"\n- Flux feature table: {nrows:,} rows x {len(F.FLUX_FEATURES)} features in `{FDIR.relative_to(ROOT)}`."
)

# %%
ff = pd.concat([pd.read_parquet(p) for p in sorted(FDIR.glob("year=*.parquet"))], ignore_index=True)
miss = ff[F.FLUX_FEATURES].isna().mean().sort_values(ascending=False)
note("\n**Missing fraction per flux feature (top 12, raw):**\n")
note(miss.head(12).round(4).to_frame("missing").to_markdown())
note(
    f"- Rows with complete 60-min solar wind (sw_valid_frac_60 >= 0.5): {(ff.sw_valid_frac_60 >= 0.5).mean():.1%}."
)
# weighted correlations with log flux in the auroral zone (60-75 deg), rank-based
az = ff[(ff.abs_mlat >= 60) & (ff.abs_mlat <= 75)].sample(min(500_000, len(ff)), random_state=0)
num = [c for c in F.FLUX_FEATURES if c not in ("sat",)]
rk = az[num + ["log_eflux"]].rank()


def wcorr(a, b, w):
    ok = a.notna() & b.notna()
    a, b, w = a[ok], b[ok], w[ok]
    ma, mb = np.average(a, weights=w), np.average(b, weights=w)
    return np.average((a - ma) * (b - mb), weights=w) / np.sqrt(
        np.average((a - ma) ** 2, weights=w) * np.average((b - mb) ** 2, weights=w)
    )


corr = pd.Series({c: wcorr(rk[c], rk.log_eflux, az.weight) for c in num}).sort_values(
    key=np.abs, ascending=False
)
note(
    "\n**Weighted Spearman correlation with log10 flux, 60-75 deg |MLat| (500k-bin sample), top 15:**\n"
)
note(corr.head(15).round(3).to_frame("rho").to_markdown())
corr.head(15)

# %% [markdown]
# ## 4. Kp / Dst table (hourly issue times)

# %%
oh2 = oh.rename(columns={})
X = F.hourly_sw_features(oh2)
at = pd.DatetimeIndex(X.time)
X = pd.concat([X, index_features(at)], axis=1)
Y = F.kpdst_targets(oh2)
KD = X.merge(Y, on="time", how="inner")
KD["cycle"] = io.solar_cycle(KD.time)
KD = KD[KD.time >= pd.Timestamp("1976-03-01", tz="UTC")].reset_index(drop=True)
KD.to_parquet(PROC / "features_kpdst.parquet", index=False)
note(f"\n- Kp/Dst table: {len(KD):,} hourly issue times {KD.time.min():%Y-%m-%d} to {KD.time.max():%Y-%m-%d}; "
     f"targets: {', '.join(F.KPDST_TARGETS)}.")  # fmt: skip
imb = KD.groupby("cycle").apply(
    lambda g: pd.Series({"hours": len(g), "kp_1h>=5-": (g.kp_1h >= cleaning.G_SCALE_KP[1]).mean(),
                         "kp_max_d1>=5-": (g.kp_max_d1 >= cleaning.G_SCALE_KP[1]).mean(),
                         "dst_1h<=-50": (g.dst_1h <= -50).mean(), "dst_1h<=-100": (g.dst_1h <= -100).mean(),
                         "solar_wind_missing": g.bz_mean_1h.isna().mean()}), include_groups=False
)  # fmt: skip
note("\n**Class imbalance by solar cycle (fraction of hourly issue times):**\n")
note(imb.round(4).to_markdown())
imb

# %% [markdown]
# ## 5. Splits (created once; everything later loads `splits.json`)
#
# - **Flux (A) strict:** train cycle 24 (data start 2010-01 to 2019-11), test cycle 25
#   (2019-12 to 2024-12).
# - **Flux (B) time-ordered:** train 2010-01 to 2024-03, 30-day gap (April 2024), test
#   2024-05-01 to 2024-12-31 (contains the May 2024 and October 2024 storms).
# - Inside each training period: the last 12 months are the **calibration** block for split
#   conformal intervals (time-ordered, after the fit block), and model selection uses 5-fold
#   CV grouped by **pass** (`pass_key`) on the fit block.
# - **Kp / Dst:** train 1976-03 to 2019-11 (cycles 21-24), test 2019-12 onward; issue times
#   within 72 h of the test start are purged from training (3-day targets would overlap the
#   test period). Calibration: 2017-12 to 2019-11. CV on the fit block grouped by year.

# %%
splits = {
    "created": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    "note": "Created once in notebook 03. Intervals are [start, end) in UTC.",
    "flux_A": {
        "train": ["2010-01-01", "2019-12-01"], "fit": ["2010-01-01", "2018-12-01"],
        "cal": ["2018-12-01", "2019-12-01"], "test": ["2019-12-01", "2025-01-01"],
        "cv": {"kind": "GroupKFold", "groups": "pass_key", "n_splits": 5},
    },
    "flux_B": {
        "train": ["2010-01-01", "2024-04-01"], "fit": ["2010-01-01", "2023-04-01"],
        "cal": ["2023-04-01", "2024-04-01"], "gap": ["2024-04-01", "2024-05-01"],
        "test": ["2024-05-01", "2025-01-01"],
        "cv": {"kind": "GroupKFold", "groups": "pass_key", "n_splits": 5},
    },
    "kpdst": {
        "train": ["1976-03-01", "2019-12-01"], "fit": ["1976-03-01", "2017-12-01"],
        "cal": ["2017-12-01", "2019-12-01"], "test": ["2019-12-01", "2100-01-01"], "purge_h": 72,
        "cv": {"kind": "GroupKFold", "groups": "year", "n_splits": 5},
    },
}  # fmt: skip
(PROC / "splits.json").write_text(json.dumps(splits, indent=1), encoding="utf-8")


def in_iv(t, iv):
    return (t >= pd.Timestamp(iv[0], tz="UTC")) & (t < pd.Timestamp(iv[1], tz="UTC"))


rows = []
for name in ("flux_A", "flux_B"):
    for part in ("fit", "cal", "test"):
        m = in_iv(ff.time, splits[name][part])
        g = ff[m]
        rows.append((name, part, len(g), g.pass_key.nunique(), g.weight.sum(),
                     np.average(g.aurora, weights=g.weight) if len(g) else np.nan,
                     ", ".join(f"F{s} {n:,}" for s, n in g.sat.value_counts().sort_index().items())))  # fmt: skip
sp = pd.DataFrame(
    rows, columns=["split", "part", "bins", "passes", "sum_weight", "aurora_frac_w", "by_satellite"]
)
note("\n**Flux split sizes:**\n")
note(sp.round(4).to_markdown(index=False))
kd_rows = []
for part in ("fit", "cal", "test"):
    g = KD[in_iv(KD.time, splits["kpdst"][part])]
    kd_rows.append(
        (part, len(g), g.time.min(), g.time.max(), (g.kp_max_d1 >= cleaning.G_SCALE_KP[1]).mean())
    )
note("\n**Kp/Dst split sizes:**\n")
note(
    pd.DataFrame(
        kd_rows, columns=["part", "hours", "first", "last", "frac_kp_max_d1>=5-"]
    ).to_markdown(index=False)
)
sp

# %%
(ROOT / "reports" / "eda_03.md").write_text(
    "# EDA and features - notebook 03\n\nGenerated by `notebooks/03_eda_features`. DMSP statistics are weighted "
    "(stratum x 1/r).\n\n" + "\n".join(REPORT) + "\n",
    encoding="utf-8",
)
