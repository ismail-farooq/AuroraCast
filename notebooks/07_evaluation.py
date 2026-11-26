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
# # 07 - Evaluation and explainability
#
# Test period 2019-12 to 2024-12 (split A: train cycle 24, test cycle 25), and 2024-05 to
# 2024-12 for split B. All DMSP metrics are weighted (stratum x 1/r).
#
# Baselines. **Primary:** Kp-binned climatology (flux; refit on split A training rows) and
# persistence (Kp/Dst, notebook 04). **Secondary, clearly labelled:** "OVATION Prime 2010
# (Python port, 10% low on one IDL reference cell)", computed in an isolated environment from
# our OMNI (`scripts/ovation_op2010_baseline.py`). OVATION is a baseline only, never a label.
#
# 1. Predictions along every 10-s test track bin (not the 1-min thinned rows used in training).
# 2. Flux metrics vs the baselines, by storm level.
# 3. **Equatorward-boundary latitude error by storm level** against observed DMSP passes: the
#    same boundary function (`oval.pass_boundaries`) on observed and predicted flux along the
#    same tracks, at thresholds 0.1, 0.25 and 0.5 mW m^-2.
# 4. Solar-cycle test and feature drift (PSI, KS) between the cycle-24 training and cycle-25
#    test features.
# 5. Interval coverage in large storms (from notebook 04).
# 6. SHAP for the split A LightGBM; 7. worst misses; 8. live OVATION snapshots.

# %%
from __future__ import annotations

import json
import time

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aurora import cleaning, io
from aurora import features as F
from aurora import models as M
from aurora import oval as O

ROOT = io.ROOT
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
MOD = ROOT / "models" / "eval"
SPL = json.loads((PROC / "splits.json").read_text())
OP_LABEL = "OVATION Prime 2010 (Python port, 10% low on one IDL reference cell)"
THRESHOLDS = [0.1, 0.25, 0.5]
REPORT: list[str] = []
NUM: dict = {}
T0 = time.time()


def note(md: str) -> None:
    """Append a line to reports/evaluation_07.md and echo it."""
    REPORT.append(md)
    print(md)


def elapsed() -> str:
    return f"{(time.time() - T0) / 60:.1f} min"


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


# %% tags=["parameters"]
SMOKE = False  # code check on ~3% of test passes; writes outputs to models/eval/smoke

# %% [markdown]
# ## 1. Predictions along the 10-s test tracks

# %%
INP = io.load_feature_inputs(PROC)
A_TEST, B_TEST = SPL["flux_A"]["test"], SPL["flux_B"]["test"]
cols = ["sat", "time", "mlat", "mlt", "eflux_mw_m2", "pass_key", "stratum", "weight", "weight_stratum", "in_domain"]
dm = pd.read_parquet(PROC / "dmsp_ssj_10s.parquet", columns=cols)
dm = dm[dm.in_domain & dm.weight.notna() & (dm.pass_key >= 0) & (dm.time >= ts(A_TEST[0])) & (dm.time < ts(A_TEST[1]))]
if SMOKE:
    keep = pd.Series(dm.pass_key.unique()).sample(frac=0.03, random_state=0)
    dm = dm[dm.pass_key.isin(keep)]
    FIG = MOD / "smoke"
    FIG.mkdir(parents=True, exist_ok=True)
dm = dm.drop(columns="in_domain").reset_index(drop=True)
dm["sat"] = dm.sat.astype(int)
dm["log_obs"] = np.log10(dm.eflux_mw_m2.clip(lower=1e-3)).astype("float32")

# primary flux baseline: Kp-binned climatology refit on split A training rows (fit + cal)
need = ["time", "abs_mlat", "mlt_sin", "mlt_cos", "kp_last", "log_eflux", "weight"]
fa = pd.concat([pd.read_parquet(p, columns=need) for p in sorted((PROC / "features_flux").glob("year=*.parquet"))])
SA = SPL["flux_A"]
tr = fa[(fa.time >= ts(SA["fit"][0])) & (fa.time < ts(SA["cal"][1]))]
CLIM = M.Climatology().fit(tr, tr.weight)
del fa, tr

lgbA = lgb.Booster(model_file=str(MOD / "flux_A_flux_lgb.txt"))
lgbB = lgb.Booster(model_file=str(MOD / "flux_B_flux_lgb.txt"))
pa, pb, pc = (np.full(len(dm), np.nan, dtype="float32") for _ in range(3))
for _y, idx in dm.groupby(dm.time.dt.year).groups.items():
    g = dm.loc[idx]
    X = F.track_flux_features(INP, g.time, g.mlat, g.mlt, g.sat)
    pa[idx] = lgbA.predict(X)
    pc[idx] = CLIM.predict(X)
    inb = ((g.time >= ts(B_TEST[0])) & (g.time < ts(B_TEST[1]))).to_numpy()
    if inb.any():
        pb[np.asarray(idx)[inb]] = lgbB.predict(X[inb])
    del X
dm["log_lgbA"], dm["log_lgbB"], dm["log_clim"] = pa, pb, pc
op = pd.read_parquet(PROC / "ovation_op2010_tracks.parquet", columns=["sat", "time", "op_eflux_mw_m2"])
dm = dm.merge(op, on=["sat", "time"], how="left")
dm["log_op"] = np.log10(dm.op_eflux_mw_m2.clip(lower=1e-3)).astype("float32")
for c in ("lgbA", "lgbB", "clim"):
    dm[f"f_{c}"] = (10.0 ** dm[f"log_{c}"]).astype("float32")
dm.rename(columns={"eflux_mw_m2": "f_obs", "op_eflux_mw_m2": "f_op"}, inplace=True)
note(f"- Test tracks (split A test, {A_TEST[0]} to {A_TEST[1]}): {len(dm):,} in-domain 10-s bins, "
     f"{dm.pass_key.nunique():,} passes; split B test bins {int(dm.log_lgbB.notna().sum()):,}. "
     f"{OP_LABEL} defined for {dm.log_op.notna().mean():.1%} of bins (NaN below 50 deg). {elapsed()}.")  # fmt: skip

# %% [markdown]
# ### 1b. OVATION Prime 2010 coupling input vs ours
# Same functional form (Newell et al. 2007, V^4/3 Bt^2/3 sin^8/3(theta/2), theta = atan2(By, Bz)).
# OVATION: no 1e-3 scaling (1000x our units), one value per hour from the 4 clock hours before
# t, hourly means weighted 0.65^k (1, 0.65, 0.42, 0.27; k = 0 most recent), nansum / sum of
# weights (a missing hour counts as zero); it is the model's only solar-wind input (plus
# day of year). Ours: per-minute coupling averaged over trailing 30, 60, 180 and 360 min
# windows with equal weights (NaN if < 50% valid), plus a 180-min maximum, alongside Bz, By,
# V, n, Pdyn, Kp, Dst, F10.7 and CME terms.

# %%
dF = pd.read_parquet(PROC / "ovation_op2010_hourly_dF.parquet")
ours = F.solar_wind_features(INP.omni1, pd.DatetimeIndex(dF.hour))
cmp_rows = []
for c in ("newell_mean_60", "newell_mean_180", "newell_mean_360"):
    ok = dF.op_dF.notna().to_numpy() & ours[c].notna().to_numpy() & (ours[c].to_numpy() > 0)
    ratio = dF.op_dF.to_numpy()[ok] / (1e3 * ours[c].to_numpy()[ok])
    cmp_rows.append({"our_feature": c, "hours": int(ok.sum()),
                     "spearman": float(pd.Series(dF.op_dF.to_numpy()[ok]).corr(pd.Series(ours[c].to_numpy()[ok]), method="spearman")),
                     "median_ratio_op_to_ours_x1e3": float(np.median(ratio)), "p10_ratio": float(np.quantile(ratio, 0.1)),
                     "p90_ratio": float(np.quantile(ratio, 0.9))})  # fmt: skip
valid_min = INP.omni1[["by_gsm_nt", "bz_gsm_nt", "v_kms"]].notna().all(axis=1)
hour_ok = valid_min.groupby(valid_min.index.floor("1h")).any()
miss = np.array([sum(not hour_ok.get(h - pd.Timedelta(hours=k + 1), False) for k in range(4)) for h in dF.hour])
note("\n**OVATION Prime 2010 coupling (from our OMNI, its exact rule) vs our coupling features at the same hours:**\n")
note(pd.DataFrame(cmp_rows).round(3).to_markdown(index=False))
note(f"- Hours where 1 or more of OVATION's 4 input hours has no solar wind (counted as zero, biasing it low): "
     f"{np.mean(miss >= 1):.1%}; all 4 missing: {np.mean(miss == 4):.2%}.")  # fmt: skip
NUM["op_coupling_vs_ours"] = cmp_rows


# %% [markdown]
# ## 2. Flux metrics vs baselines (10-s test bins, weighted)

# %%
SRC = {"lightgbm (split A)": "log_lgbA", "climatology (primary baseline)": "log_clim", OP_LABEL: "log_op"}


def flux_rows(d: pd.DataFrame, sources: dict, by: str | None = None) -> pd.DataFrame:
    rows = []
    groups = [("all", d)] if by is None else list(d.groupby(by, observed=True))
    for gname, g in groups:
        for name, c in sources.items():
            ok = g[c].notna()
            r = M.regression_metrics(g.log_obs[ok], g[c][ok], g.weight[ok])
            e = M.event_metrics(g.f_obs[ok] >= 1.0, g[c][ok], 0.0, g.weight[ok])
            rows.append({"group": gname, "source": name, "n": r["n"], "rmse": r["rmse"], "bias": r["bias"],
                         "tss": e["tss"], "hss": e["hss"], "pr_auc": e["pr_auc"]})  # fmt: skip
    return pd.DataFrame(rows)


common = dm[dm.log_op.notna()]
t_all = flux_rows(common, SRC)
t_str = flux_rows(common, SRC, "stratum")
t_str["group"] = pd.Categorical(t_str.group, io.STRATA, ordered=True)
note("\n**log10 energy flux on split A test bins where all sources are defined (>= 50 deg), weighted; "
     "event = flux >= 1 mW m^-2:**\n")  # fmt: skip
note(t_all.round(3).to_markdown(index=False))
note("\n**RMSE (dex) by storm level:**\n")
note(t_str.pivot(index="group", columns="source", values="rmse").round(3).to_markdown())
bt = dm[dm.log_lgbB.notna() & dm.log_op.notna()]
t_b = flux_rows(bt, {"lightgbm (split B)": "log_lgbB", **SRC})
note(f"\n**Split B test (May-Dec 2024, {len(bt):,} bins), same metrics:**\n")
note(t_b.round(3).to_markdown(index=False))
NUM["flux_metrics"] = {"split_A": t_all.to_dict("records"), "split_A_by_stratum": t_str.astype({"group": str}).to_dict("records"),
                       "split_B": t_b.to_dict("records")}  # fmt: skip

# %% [markdown]
# ## 3. Equatorward-boundary latitude error by storm level
# Observed and predicted boundaries come from the same function on the same 10-s tracks.
# Error = predicted - observed (deg); positive = predicted boundary too far poleward.
# Legs where the observed boundary is censored are excluded. "miss" = observed boundary but no
# predicted one; "false" = predicted boundary but none observed.

# %%
BSRC = {"obs": "f_obs", "lightgbm (split A)": "f_lgbA", "climatology": "f_clim", OP_LABEL: "f_op"}
bnd = O.pass_boundaries(dm, list(BSRC.values()), THRESHOLDS)
inv = {v: k for k, v in BSRC.items()}
bnd["source"] = bnd.source.map(inv)
pw = dm.groupby("pass_key")[["stratum", "weight_stratum"]].first()
key = ["pass_key", "leg", "threshold"]
ob = bnd[bnd.source == "obs"][[*key, "boundary_mlat", "censored", "hemi", "mlt", "time"]].rename(
    columns={"boundary_mlat": "obs_b", "censored": "obs_cens"})
rows, joined = [], []
for s in [k for k in BSRC if k != "obs"]:
    pr = bnd[bnd.source == s][[*key, "boundary_mlat"]].rename(columns={"boundary_mlat": "pred_b"})
    j = ob.merge(pr, on=key).join(pw, on="pass_key").assign(source=s)
    j = j[~j.obs_cens]
    joined.append(j)
J = pd.concat(joined, ignore_index=True)
J["err"] = J.pred_b - J.obs_b


def bstats(g: pd.DataFrame) -> pd.Series:
    both = g.obs_b.notna() & g.pred_b.notna()
    e, w = g.err[both], g.weight_stratum[both]
    wq = cleaning.weighted_quantile
    return pd.Series({"legs_both": int(both.sum()), "median_err": wq(e, w, 0.5), "mae": float(np.average(e.abs(), weights=w)) if both.any() else np.nan,
                      "p90_abs_err": wq(e.abs(), w, 0.9),
                      "miss_rate": float(np.average(g.pred_b.isna()[g.obs_b.notna()], weights=g.weight_stratum[g.obs_b.notna()])) if g.obs_b.notna().any() else np.nan,
                      "false_rate": float(np.average(g.pred_b.notna()[g.obs_b.isna()], weights=g.weight_stratum[g.obs_b.isna()])) if g.obs_b.isna().any() else np.nan})  # fmt: skip


BT = J.groupby(["threshold", "source", "stratum"], observed=True).apply(bstats, include_groups=False).reset_index()
BT["stratum"] = pd.Categorical(BT.stratum, io.STRATA, ordered=True)
BT = BT.sort_values(["threshold", "source", "stratum"])
for th in THRESHOLDS:
    t = BT[BT.threshold == th]
    note(f"\n**Boundary error at {th} mW m^-2 (split A test; deg, weighted): MAE and median error by storm level**\n")
    note(t.pivot(index="stratum", columns="source", values="mae").round(2).to_markdown())
    note("\n*median error (pred - obs):*\n")
    note(t.pivot(index="stratum", columns="source", values="median_err").round(2).to_markdown())
note("\n**Full boundary table at 0.25 mW m^-2 (legs with both boundaries, MAE, p90 |error|, miss and false rates):**\n")
note(BT[BT.threshold == 0.25].drop(columns="threshold").round(3).to_markdown(index=False))
overall = J.groupby(["threshold", "source"]).apply(bstats, include_groups=False).reset_index()
note("\n**All storm levels together (weighted):**\n")
note(overall.round(3).to_markdown(index=False))
NUM["boundary"] = {"by_stratum": BT.astype({"stratum": str}).to_dict("records"), "overall": overall.to_dict("records")}

# split B legs (May-Dec 2024): split-B model vs the same baselines, threshold 0.25
bB = dm[dm.log_lgbB.notna()]
bndB = O.pass_boundaries(bB, ["f_obs", "f_lgbB", "f_clim", "f_op"], [0.25])
obB = bndB[bndB.source == "f_obs"][[*key, "boundary_mlat", "censored"]].rename(columns={"boundary_mlat": "obs_b", "censored": "obs_cens"})
JB = []
for s, name in (("f_lgbB", "lightgbm (split B)"), ("f_clim", "climatology"), ("f_op", OP_LABEL)):
    pr = bndB[bndB.source == s][[*key, "boundary_mlat"]].rename(columns={"boundary_mlat": "pred_b"})
    JB.append(obB.merge(pr, on=key).join(pw, on="pass_key").assign(source=name))
JB = pd.concat(JB)
JB = JB[~JB.obs_cens].assign(err=lambda d: d.pred_b - d.obs_b)
BTB = JB.groupby(["source", "stratum"]).apply(bstats, include_groups=False).reset_index()
BTB["stratum"] = pd.Categorical(BTB.stratum, io.STRATA, ordered=True)
note("\n**Split B test (May-Dec 2024), 0.25 mW m^-2: boundary MAE by storm level (deg):**\n")
note(BTB.sort_values("stratum").pivot(index="stratum", columns="source", values="mae").round(2).to_markdown())
NUM["boundary_split_B"] = BTB.astype({"stratum": str}).to_dict("records")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
for a, th in zip(ax, THRESHOLDS, strict=True):
    t = BT[BT.threshold == th]
    for s, g in t.groupby("source"):
        a.plot(g.stratum.astype(str), g.median_err, marker="o", label=s[:38])
    a.axhline(0, color="k", lw=0.6)
    a.set_title(f"median boundary error, {th} mW m$^{{-2}}$")
    a.set_xlabel("storm level (daily max Kp)")
ax[0].set_ylabel("predicted - observed (deg)")
ax[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "07_boundary_error.png", dpi=120)
print(elapsed())

# %% [markdown]
# ## 4. Solar-cycle test and feature drift (cycle 24 training vs cycle 25 test)
# Population stability index (10 quantile bins of the training distribution) and the KS
# statistic per feature, weighted rows from the 1-min training table.

# %%
NUMF = [c for c in F.FLUX_FEATURES if c not in ("sat", "north")]
ff = pd.concat([pd.read_parquet(p, columns=["time", "weight", *NUMF]) for p in sorted((PROC / "features_flux").glob("year=*.parquet"))])
trf = ff[(ff.time >= ts(SA["fit"][0])) & (ff.time < ts(SA["cal"][1]))]
tef = ff[(ff.time >= ts(A_TEST[0])) & (ff.time < ts(A_TEST[1]))]


def psi(a, wa, b, wb, bins=10):
    ok_a, ok_b = np.isfinite(a), np.isfinite(b)
    edges = np.unique(np.quantile(a[ok_a], np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return np.nan
    ha = np.histogram(a[ok_a], edges, weights=wa[ok_a])[0]
    hb = np.histogram(np.clip(b[ok_b], edges[0], edges[-1]), edges, weights=wb[ok_b])[0]
    pa_, pb_ = ha / ha.sum() + 1e-6, hb / hb.sum() + 1e-6
    return float(np.sum((pb_ - pa_) * np.log(pb_ / pa_)))


from scipy.stats import ks_2samp  # noqa: E402

rng = np.random.default_rng(0)
drift = []
for c in NUMF:
    a, b = trf[c].to_numpy(float), tef[c].to_numpy(float)
    sa = rng.choice(np.flatnonzero(np.isfinite(a)), min(200_000, np.isfinite(a).sum()), replace=False)
    sb = rng.choice(np.flatnonzero(np.isfinite(b)), min(200_000, np.isfinite(b).sum()), replace=False)
    drift.append({"feature": c, "psi": psi(a, trf.weight.to_numpy(), b, tef.weight.to_numpy()),
                  "ks": ks_2samp(a[sa], b[sb]).statistic, "train_median": np.nanmedian(a), "test_median": np.nanmedian(b)})  # fmt: skip
DR = pd.DataFrame(drift).sort_values("psi", ascending=False)
note("\n**Feature drift, cycle 24 training vs cycle 25 test (PSI > 0.25 = large shift, 0.1-0.25 = moderate):**\n")
note(DR.head(15).round(3).to_markdown(index=False))
note(f"- Features with PSI > 0.25: {', '.join(DR[DR.psi > 0.25].feature) or 'none'}; 0.1-0.25: "
     f"{', '.join(DR[(DR.psi > 0.1) & (DR.psi <= 0.25)].feature) or 'none'}.")  # fmt: skip
NUM["drift"] = DR.to_dict("records")
yr = dm.assign(year=dm.time.dt.year)
yt = flux_rows(yr, {"lightgbm (split A)": "log_lgbA", "climatology": "log_clim"}, "year")
note("\n**Split A test RMSE by year (cycle 25 rising phase to maximum), weighted:**\n")
note(yt.pivot(index="group", columns="source", values="rmse").round(3).to_markdown())
NUM["rmse_by_year"] = yt.to_dict("records")
del ff, trf, tef

# %% [markdown]
# ## 5. Interval coverage in large storms (from notebook 04)

# %%
G2N = json.loads((ROOT / "reports" / "gate2_numbers.json").read_text())
cov_rows = []
for split in ("flux_A", "flux_B"):
    for r in G2N["flux"][split]["coverage"]:
        if r["group"] in ("all", "stratum G3", "stratum G4", "stratum G5", "kp_last G3+", "flux >= 1 mW m^-2"):
            cov_rows.append({"split": split, **{k: r[k] for k in ("group", "n", "coverage_pooled", "coverage_kp_binned")}})
for r in G2N["kpdst"]["coverage"]:
    if r["group"] in ("all", "events"):
        cov_rows.append({"split": f"kpdst {r['target']}", **{k: r[k] for k in ("group", "n", "coverage_pooled", "coverage_kp_binned")}})
CV = pd.DataFrame(cov_rows)
note("\n**90% interval coverage in large storms (target 0.90; notebook 04):**\n")
note(CV.round(3).to_markdown(index=False))
NUM["coverage_storms"] = CV.to_dict("records")

# %% [markdown]
# ## 6. SHAP (split A LightGBM, 5,000 test rows from the 1-min table)

# %%
import shap  # noqa: E402

need = [*F.FLUX_FEATURES, "time"]
tt = pd.concat([pd.read_parquet(p, columns=need) for p in sorted((PROC / "features_flux").glob("year=*.parquet"))])
tt = tt[(tt.time >= ts(A_TEST[0])) & (tt.time < ts(A_TEST[1]))].sample(5_000, random_state=0)
tt["sat"] = pd.Categorical(tt.sat.astype(int), categories=[16, 17, 18])
sv = shap.TreeExplainer(lgbA).shap_values(tt[F.FLUX_FEATURES])
imp = pd.Series(np.abs(sv).mean(axis=0), index=F.FLUX_FEATURES).sort_values(ascending=False)
POS = {"abs_mlat", "mlt_sin", "mlt_cos", "north", "sat", "doy_sin", "doy_cos", "ut_sin", "ut_cos"}
drv = imp[[c for c in imp.index if c not in POS]]
note("\n**Mean |SHAP| (dex), top 15 overall:**\n")
note(imp.head(15).round(4).to_frame("mean_abs_shap").to_markdown())
note("\n**Drivers only (position, satellite and time terms removed), top 10:**\n")
note(drv.head(10).round(4).to_frame("mean_abs_shap").to_markdown())
bzv = {c for c in drv.index if c.startswith(("bz_", "v_", "newell_", "bs_", "south_"))}
note(f"- Expectation 'Bz and V should dominate': the top 5 drivers are {', '.join(drv.index[:5])}. "
     f"Bz/V-based terms (Bz, V, Newell coupling, southward integral) carry {drv[list(bzv)].sum() / drv.sum():.0%} "
     f"of driver SHAP; Kp/Dst terms {drv[[c for c in drv.index if c.startswith(('kp_', 'dst_'))]].sum() / drv.sum():.0%}.")  # fmt: skip
NUM["shap"] = {"overall": imp.round(5).to_dict(), "drivers": drv.round(5).to_dict()}
plt.figure()
shap.summary_plot(sv, tt[F.FLUX_FEATURES], max_display=15, show=False)
plt.tight_layout()
plt.savefig(FIG / "07_shap_summary.png", dpi=120)
plt.close("all")

# %% [markdown]
# ## 7. Worst misses (split A LightGBM, per pass)

# %%
dm["abs_err"] = (dm.log_lgbA - dm.log_obs).abs()
pp = dm.groupby("pass_key").agg(time=("time", "first"), sat=("sat", "first"), stratum=("stratum", "first"),
                                mlt=("mlt", "median"), hemi=("mlat", lambda s: "N" if s.iloc[0] >= 0 else "S"),
                                mae=("abs_err", "mean"), max_obs=("f_obs", "max"), max_pred=("f_lgbA", "max"),
                                bins=("abs_err", "size"))  # fmt: skip
pp = pp[pp.bins >= 60]
worst = pp.sort_values("mae", ascending=False).head(15)
note("\n**15 passes with the largest mean |error| (dex), split A test:**\n")
note(worst.round(3).to_markdown())
note(f"- Worst 1% of passes by storm level: {(pp[pp.mae >= pp.mae.quantile(0.99)].stratum.value_counts(normalize=True).round(2).to_dict())}; "
     f"all passes: {pp.stratum.value_counts(normalize=True).round(2).to_dict()}.")  # fmt: skip
under = (dm.log_lgbA - dm.log_obs)[dm.f_obs >= 1.0]
note(f"- Bins with observed flux >= 1 mW m^-2: weighted median error {cleaning.weighted_quantile(under, dm.weight[dm.f_obs >= 1.0], 0.5):+.2f} dex "
     "(negative = underprediction).")  # fmt: skip
NUM["worst_passes"] = worst.reset_index().astype({"time": str}).to_dict("records")

# %% [markdown]
# ## 8. Live OVATION grid snapshots

# %%
snaps = sorted((io.RAW / "live" / "ovation").glob("ovation_*.json.gz"))
note(f"\n- Live SWPC OVATION snapshots on disk: {len(snaps)} (first {snaps[0].stem if snaps else 'none'}). They can be "
     "compared with DMSP boundaries only once Madrigal has DMSP files for those days; not used in this evaluation.")  # fmt: skip

# %%
OUT = MOD / "smoke" if SMOKE else ROOT / "reports"
(OUT / "evaluation_07.md").write_text(
    "# Notebook 07 - evaluation and explainability\n\nGenerated by `notebooks/07_evaluation`. All DMSP metrics are "
    f"weighted. Primary baselines: persistence (Kp/Dst) and Kp-binned climatology (flux). Secondary baseline: {OP_LABEL}, "
    "baseline only, never a label.\n\n" + "\n".join(REPORT) + "\n",
    encoding="utf-8",
)  # fmt: skip
(OUT / "model_card_numbers.json").write_text(json.dumps(NUM, indent=1, default=str), encoding="utf-8")
print("done", elapsed())
