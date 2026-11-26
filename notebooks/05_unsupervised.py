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
# # 05 - Unsupervised: oval modes and solar-wind regimes
#
# 1. **Oval maps.** Northern-hemisphere maps of log10 electron energy flux on a 2-deg MLat x
#    1-h MLT grid (46-86 deg), every 3 h for 2010-2024, predicted by the split-B evaluation
#    LightGBM model (`models/eval/flux_B_flux_lgb.txt`, trained 2010-01 to 2024-04; F17 term).
#    These are **model maps**, not observations: the modes describe how the model's oval
#    responds to its drivers. They are checked against observed DMSP boundaries (section 3).
#    The deployed model (final retrain) replaces this one; the notebook is rerun then.
# 2. **EOF/PCA** of the maps (area-weighted): variance explained, mode maps, and correlations of
#    the mode amplitudes with drivers.
# 3. **Observed equatorward boundaries** from DMSP passes (`aurora.oval.pass_boundaries`, flux
#    >= 0.25 mW m^-2 for >= 3 consecutive 10-s bins), weighted by stratum; their relation to the
#    modes. The boundary table is saved for notebook 07.
# 4. **Solar-wind regimes**: k-means (k by silhouette) on hourly solar-wind drivers, HDBSCAN on
#    a UMAP embedding, and how regimes relate to Kp/Dst, the oval modes and observed boundaries.
#
# The analog storm library is a stretch item (not built here).

# %%
from __future__ import annotations

import json
import time

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aurora import analogs as A
from aurora import cleaning, io
from aurora import features as F
from aurora import oval as O

ROOT = io.ROOT
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
REPORT: list[str] = []
SUMMARY: dict = {}
T0 = time.time()


def note(md: str) -> None:
    """Append a line to reports/unsupervised_05.md and echo it."""
    REPORT.append(md)
    print(md)


def polar(ax, values, mlat_edges, mlt_edges, title, cmap="viridis", vmin=None, vmax=None):
    """MLat-MLT map on polar axes: noon at the top, dusk to the left, colatitude as radius."""
    th = np.deg2rad(mlt_edges * 15)
    r = 90 - mlat_edges
    m = ax.pcolormesh(th, r, values.reshape(len(mlat_edges) - 1, len(mlt_edges) - 1), cmap=cmap,
                      vmin=vmin, vmax=vmax, shading="flat")  # fmt: skip
    ax.set_ylim(0, 90 - mlat_edges[0])
    ax.set_yticks([10, 20, 30, 40])
    ax.set_yticklabels(["80", "70", "60", "50"], fontsize=7)
    ax.set_theta_offset(-np.pi / 2)  # MLT 00 at the bottom, 12 at the top, 18 on the left
    ax.set_xticks(np.deg2rad(np.array([0, 6, 12, 18]) * 15))
    ax.set_xticklabels(["00", "06", "12", "18"], fontsize=8)
    ax.set_title(title, fontsize=9)
    return m


# %% [markdown]
# ## 1. Model oval maps every 3 h, 2010-2024

# %%
INP = io.load_feature_inputs(PROC)
MLAT_E = np.arange(46.0, 88.0, 2.0)
MLT_E = np.arange(0.0, 25.0, 1.0)
GLAT, GMLT = O.grid_cells(MLAT_E, MLT_E, north=True)
times = pd.date_range("2010-01-01", "2024-12-31 21:00", freq="3h", tz="UTC")
tl = F.time_level_flux_features(INP, times)
valid = (tl.sw_valid_frac_60 >= 0.5).to_numpy() & tl.kp_last.notna().to_numpy()
times_v = times[valid]
cache = PROC / "oval_maps_3h.npz"
model = lgb.Booster(model_file=str(ROOT / "models" / "eval" / "flux_B_flux_lgb.txt"))
if cache.exists() and np.load(cache)["times"].shape[0] == len(times_v):
    MAPS = np.load(cache)["maps"]
else:
    MAPS = O.predict_grid(model, INP, times_v, GLAT, GMLT, sat=17, chunk=500, tl=tl[valid])
    np.savez_compressed(cache, maps=MAPS, times=times_v.asi8, mlat=GLAT, mlt=GMLT)
DRV = tl[valid].reset_index(drop=True).assign(time=times_v)
note(f"- Maps: {len(times_v):,} of {len(times):,} 3-h times with >= 50% valid 60-min solar wind and Kp "
     f"({len(GLAT)} grid points, {MLAT_E[0]:.0f}-{MLAT_E[-1]:.0f} deg N, 1-h MLT). Model: split-B evaluation "
     f"LightGBM (F17 term). Run time so far {(time.time() - T0) / 60:.1f} min.")  # fmt: skip

# %% [markdown]
# ## 2. EOF / PCA of the maps

# %%
NM = 6
eof = A.EOF.fit(MAPS, GLAT, n_modes=NM)
PCS = pd.DataFrame(eof.pcs, columns=[f"pc{i + 1}" for i in range(NM)])
note("\n**Variance explained (area-weighted):** "
     + ", ".join(f"PC{i + 1} {v:.1%}" for i, v in enumerate(eof.var_frac))
     + f" (first {NM}: {eof.var_frac.sum():.1%}).")  # fmt: skip
SUMMARY["var_frac"] = eof.var_frac.round(4).tolist()
drivers = ["newell_mean_180", "newell_mean_360", "bz_mean_180", "by_mean_60", "v_mean_180",
           "n_mean_180", "pdyn_mean_180", "kp_last", "dst_last", "f107_81d", "doy_cos", "ut_sin", "ut_cos"]  # fmt: skip
corr = pd.DataFrame({pc: [A.weighted_spearman(PCS[pc], DRV[d]) for d in drivers] for pc in PCS},
                    index=drivers)  # fmt: skip
note("\n**Spearman correlation of mode amplitudes with drivers (3-h times, unweighted: model maps):**\n")
note(corr.round(2).to_markdown())
SUMMARY["pc_driver_corr"] = corr.round(3).to_dict()

fig, ax = plt.subplots(1, 5, figsize=(19, 4.2), subplot_kw={"projection": "polar"})
m = polar(ax[0], eof.mean, MLAT_E, MLT_E, "Mean log10 flux", "magma")
fig.colorbar(m, ax=ax[0], shrink=0.7)
for i in range(4):
    lim = np.abs(eof.modes[i]).max()
    m = polar(ax[i + 1], eof.modes[i], MLAT_E, MLT_E, f"EOF{i + 1} ({eof.var_frac[i]:.0%}), dex per 1 sd",
              "RdBu_r", -lim, lim)  # fmt: skip
    fig.colorbar(m, ax=ax[i + 1], shrink=0.7)
fig.tight_layout()
fig.savefig(FIG / "05_eof_modes.png", dpi=120)

# %% [markdown]
# ## 3. Observed equatorward boundaries (DMSP) and the modes

# %%
cols = ["sat", "time", "mlat", "mlt", "eflux_mw_m2", "pass_key", "in_domain", "weight_stratum", "stratum"]
bfile = PROC / "dmsp_boundaries.parquet"
dm = None
if not bfile.exists():
    dm = pd.read_parquet(PROC / "dmsp_ssj_10s.parquet", columns=cols)
    dm = dm[dm.in_domain & (dm.pass_key >= 0)]
if bfile.exists():  # delete the file to recompute
    BND = pd.read_parquet(bfile)
else:
    BND = O.pass_boundaries(dm)
    pw = dm.groupby("pass_key")[["weight_stratum", "stratum"]].first()
    BND = BND.join(pw, on="pass_key")
    BND.to_parquet(bfile, index=False)
del dm
ok = BND.boundary_mlat.notna() & ~BND.censored
note(f"\n- Boundary legs: {len(BND):,} (N {int((BND.hemi == 'N').sum()):,}, S {int((BND.hemi == 'S').sum()):,}); "
     f"with a boundary {int(BND.boundary_mlat.notna().sum()):,}; censored at the leg's low end "
     f"{int(BND.censored.sum()):,}; no flux >= {O.BOUNDARY_THRESHOLD} mW m^-2 run "
     f"{int(BND.boundary_mlat.isna().sum()):,}. Saved `{bfile.relative_to(ROOT)}` for notebook 07.")  # fmt: skip
bs = BND[ok]
tab = bs.groupby("stratum").apply(
    lambda g: pd.Series({"legs": len(g), "median": cleaning.weighted_quantile(g.boundary_mlat, g.weight_stratum, 0.5),
                         "p10": cleaning.weighted_quantile(g.boundary_mlat, g.weight_stratum, 0.1),
                         "p90": cleaning.weighted_quantile(g.boundary_mlat, g.weight_stratum, 0.9)}),
    include_groups=False,
).reindex(io.STRATA)  # fmt: skip
note("\n**Observed equatorward boundary |MLat| by stratum (uncensored legs, weighted, both hemispheres):**\n")
note(tab.round(2).to_markdown())
SUMMARY["boundary_by_stratum"] = tab.round(3).to_dict()

# match northern legs to the nearest 3-h map time (within 90 min)
bn = bs[bs.hemi == "N"].copy()
mt = pd.Series(np.arange(len(times_v)), index=times_v)
near = mt.reindex(bn.time.dt.round("3h")).to_numpy()
bn = bn.assign(k=near)
bn = bn[np.isfinite(bn.k) & ((bn.time - bn.time.dt.round("3h")).abs() <= pd.Timedelta("90min"))]
bn["k"] = bn.k.astype(int)
for pc in PCS:
    bn[pc] = PCS[pc].to_numpy()[bn.k]
bc = pd.Series({pc: A.weighted_spearman(bn[pc], bn.boundary_mlat, bn.weight_stratum) for pc in PCS})
note(f"\n**Observed northern boundary latitude vs mode amplitudes** ({len(bn):,} legs within 90 min of a map; "
     "weighted Spearman):\n")  # fmt: skip
note(bc.round(3).to_frame("rho_boundary").to_markdown())
SUMMARY["boundary_pc_corr"] = bc.round(3).to_dict()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hexbin(bn.pc1, bn.boundary_mlat, gridsize=40, bins="log", cmap="viridis")
ax[0].set_xlabel("PC1 (sd)")
ax[0].set_ylabel("observed boundary |MLat| (N)")
ax[1].hexbin(DRV.newell_mean_180, PCS.pc1, gridsize=40, bins="log", cmap="viridis")
ax[1].set_xlabel("Newell coupling, 3-h mean")
ax[1].set_ylabel("PC1 (sd)")
fig.tight_layout()
fig.savefig(FIG / "05_pc1_boundary.png", dpi=120)

# %% [markdown]
# ## 4. Solar-wind regimes
# Hourly drivers 2010-2024 from the Kp/Dst feature table (solar wind only; Kp and Dst are used
# to describe the regimes, not to form them). Skewed drivers are log-transformed.

# %%
KD = pd.read_parquet(PROC / "features_kpdst.parquet")
KD = KD[(KD.time >= "2010-01-01") & (KD.time < "2025-01-01")]
RC = ["bz_mean_3h", "by_mean_3h", "b_mean_3h", "v_mean_6h", "n_mean_6h", "t_mean_3h", "pdyn_mean_1h",
      "newell_mean_3h"]  # fmt: skip
R = KD[["time", *RC, "kp_last", "dst_last", "kp_max_d1"]].dropna(subset=RC).reset_index(drop=True)
Z = R[RC].copy()
for c in ("n_mean_6h", "t_mean_3h", "pdyn_mean_1h", "newell_mean_3h"):
    Z[c] = np.log10(Z[c].clip(lower=1e-3))
X, mu, sd = A.standardize(Z)
k_best, ktab = A.kmeans_select(X, range(2, 9))
note(f"\n- Regime inputs: {len(R):,} hours with all {len(RC)} drivers ({', '.join(RC)}).")
note("\n**k-means: silhouette by k (20k-hour sample):**\n")
note(ktab.round(3).to_markdown(index=False))
from sklearn.cluster import HDBSCAN, KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

km = KMeans(k_best, n_init=10, random_state=0).fit(X)
R["regime_km"] = A.relabel_by(km.labels_, R.newell_mean_3h.to_numpy())
import umap  # noqa: E402

rng = np.random.default_rng(0)
smp = np.sort(rng.choice(len(X), min(30_000, len(X)), replace=False))
emb5 = umap.UMAP(n_components=5, n_neighbors=30, min_dist=0.0, random_state=0).fit_transform(X[smp])
emb2 = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(X[smp])
hd = HDBSCAN(min_cluster_size=300, min_samples=30).fit(emb5)
hlab = A.relabel_by(hd.labels_, R.newell_mean_3h.to_numpy()[smp])
ari = adjusted_rand_score(R.regime_km.to_numpy()[smp][hlab >= 0], hlab[hlab >= 0])
note(f"\n- k-means: k = {k_best} (highest silhouette). HDBSCAN on a 5-d UMAP of a 30k-hour sample: "
     f"{len(set(hlab) - {-1})} clusters, noise {np.mean(hlab < 0):.1%}; adjusted Rand index vs k-means on "
     f"non-noise hours {ari:.2f}. Regimes are numbered by increasing mean Newell coupling.")  # fmt: skip
SUMMARY |= {"k_best": k_best, "hdbscan_clusters": len(set(hlab) - {-1}), "hdbscan_noise": float(np.mean(hlab < 0)),
            "ari_km_hdbscan": float(ari)}  # fmt: skip

# regime profiles: drivers, Kp/Dst, storms, oval modes, observed boundaries
R3 = R.merge(PCS.assign(time=times_v), on="time", how="left")
bn_h = bn.assign(time=bn.time.dt.floor("1h"))  # regime from hours ending at or before the leg
bnr = bn_h.merge(R[["time", "regime_km"]], on="time", how="inner")
prof = R3.groupby("regime_km").agg(
    hours=("time", "size"), **{f"{c}": (c, "median") for c in RC}, kp_last=("kp_last", "median"),
    dst_last=("dst_last", "median"), frac_kp_max_d1_ge_5m=("kp_max_d1", lambda s: (s >= cleaning.G_SCALE_KP[1]).mean()),
    pc1=("pc1", "mean"), pc2=("pc2", "mean"), pc3=("pc3", "mean"),
)  # fmt: skip
prof["share"] = prof.hours / prof.hours.sum()
prof["boundary_median_N"] = bnr.groupby("regime_km").apply(
    lambda g: cleaning.weighted_quantile(g.boundary_mlat, g.weight_stratum, 0.5), include_groups=False
)
prof["boundary_legs_N"] = bnr.groupby("regime_km").size()
note("\n**k-means regimes (medians of drivers; Kp/Dst, storm fraction, mean oval mode amplitudes, weighted "
     "median observed northern boundary):**\n")  # fmt: skip
note(prof.round(3).to_markdown())
SUMMARY["regimes"] = prof.round(4).reset_index().to_dict("records")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
s1 = ax[0].scatter(emb2[:, 0], emb2[:, 1], c=R.regime_km.to_numpy()[smp], s=1, cmap="tab10")
ax[0].set_title(f"UMAP of solar-wind drivers, k-means regimes (k={k_best})")
ax[0].legend(*s1.legend_elements(), fontsize=7, markerscale=2)
ax[1].scatter(emb2[:, 0], emb2[:, 1], c=np.log10(R.newell_mean_3h.to_numpy()[smp].clip(1e-3)), s=1, cmap="magma")
ax[1].set_title("log10 Newell coupling (3-h mean)")
ax[2].scatter(emb2[:, 0], emb2[:, 1], c=np.where(hlab < 0, -1, hlab), s=1, cmap="tab20")
ax[2].set_title("HDBSCAN clusters (grey/-1 = noise)")
for a in ax:
    a.set_xticks([])
    a.set_yticks([])
fig.tight_layout()
fig.savefig(FIG / "05_regimes_umap.png", dpi=120)

# %% [markdown]
# ## Write the report

# %%
(ROOT / "reports" / "unsupervised_05.md").write_text(
    "# Notebook 05 - oval modes and solar-wind regimes\n\nGenerated by `notebooks/05_unsupervised`. "
    "Oval maps are model maps (split-B evaluation LightGBM), not observations; DMSP statistics are "
    "weighted by stratum. Figures: `reports/figures/05_*.png`.\n\n" + "\n".join(REPORT) + "\n",
    encoding="utf-8",
)
(ROOT / "reports" / "unsupervised_05.json").write_text(json.dumps(SUMMARY, indent=1, default=str), encoding="utf-8")
print(f"done in {(time.time() - T0) / 60:.1f} min")
