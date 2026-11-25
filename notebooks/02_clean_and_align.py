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
# # 02 - Clean and align
#
# Inputs: raw tables from notebook 01 (`data/raw`). Outputs (`data/processed`):
#
# | file | content |
# |---|---|
# | `dmsp_ssj_10s.parquet` | cleaned DMSP SSJ electron precipitation, 10-s bins, AACGM MLat/MLT, pass keys, stratum weights, paired solar wind |
# | `omni_1min_clean.parquet` | OMNI 1-min inputs (live-parity columns only), fills to NaN, short gaps filled + flags |
# | `omni_hourly_clean.parquet` | OMNI hourly 1963+, decimal Kp, Dst (targets never filled), inputs short-gap filled |
# | `storm_catalog.parquet` | storm events from Kp / Dst thresholds |
#
# Rules (CLAUDE.md): fills become NaN at load; only solar-wind **inputs** are gap-filled (with
# `was_filled`); targets are never filled; DMSP rows carry `weight`; only variables available
# from the live feed are kept as model inputs. This notebook reads only files on disk, so it
# runs while the DMSP download is still going and covers the days downloaded so far.

# %%
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aurora import cleaning, coords, io

ROOT = io.ROOT
RAW = io.RAW
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "reports" / "figures"
REPORT: list[str] = []
SUMMARY: dict = {}


def note(md: str) -> None:
    """Append a line to reports/data_quality_02.md and echo it."""
    REPORT.append(md)
    print(md)


# %% [markdown]
# ## 1. DMSP SSJ: clean, AACGM, 10-s bins
#
# Each reduced Madrigal sat-day goes through `cleaning.clean_ssj` (units and removal rules),
# then `coords.geo_to_aacgm` (AACGM-v2 at the satellite position; AACGM latitude is constant
# along a field line, so it labels the field line the aurora sits on), then
# `cleaning.aggregate_ssj` (10-s bins, about 75 km along track). Results are cached per
# sat-day in `data/processed/dmsp_10s/`, so reruns only process new downloads.

# %%
mad = RAW / "dmsp" / "madrigal"
cache = PROC / "dmsp_10s"
cache.mkdir(exist_ok=True)
files = sorted(mad.glob("*/dms_*e.parquet"))
counts_all, mlat_pairs = [], []
for f in files:
    out = cache / f.name
    cnt_path = cache / (f.stem + ".json")
    if out.exists() and out.stat().st_mtime >= f.stat().st_mtime and cnt_path.exists():
        counts_all.append(json.loads(cnt_path.read_text()))
        continue
    raw = pd.read_parquet(f)
    c, cnt = cleaning.clean_ssj(raw)
    c = c.rename(columns={"mlat": "mlat_madrigal", "mlt": "mlt_madrigal"})
    c["mlat"], c["mlon"], c["mlt"] = coords.geo_to_aacgm(c.time, c.gdlat, c.glon, c.gdalt)
    # boundary check for the |Madrigal mlat| >= 40 download cut (see below)
    edge = c[c.mlat_madrigal.abs().between(40, 41)]
    cnt["edge_max_abs_aacgm"] = float(edge.mlat.abs().max()) if len(edge) else None
    cnt["aacgm_minus_mad_p95"] = float(np.nanpercentile((c.mlat - c.mlat_madrigal).abs(), 95))
    cnt["file"] = f.name
    agg = cleaning.aggregate_ssj(c, seconds=10)
    agg.to_parquet(out, index=False)
    cnt_path.write_text(json.dumps(cnt))
    counts_all.append(cnt)
cnts = pd.DataFrame(counts_all)
tot = cnts[["input", "missing", "negative_or_huge", "spike", "kept"]].sum()
note(f"- DMSP sat-days processed: {len(cnts):,}. 1-s samples in: {tot.input:,}; removed: missing "
     f"{tot.missing:,}, negative/>1000 mW m^-2 {tot.negative_or_huge:,}, isolated spikes {tot.spike:,}; "
     f"kept {tot.kept:,} ({tot.kept / tot.input:.3%}).")  # fmt: skip
SUMMARY["dmsp_removed"] = tot.to_dict()
cnts.describe().T[["mean", "min", "max"]]

# %% [markdown]
# ### Analysis domain and the download latitude cut
# Downloads kept |Madrigal mlat| >= 40. Madrigal's `mlat` is a different magnetic coordinate
# from AACGM, offset by up to ~15 deg where the field is most tilted. So the cut removed samples
# up to different AACGM latitudes in different places. `cleaning.cut_thresholds` finds, per
# hemisphere and 30-deg geographic-longitude sector, the |AACGM| above which nothing can have
# been cut (max |AACGM| among samples at |Madrigal mlat| 40-41.5, + 1 deg). A bin is in the
# analysis domain if it is above its sector's threshold. Geographic longitude is not a model
# input, so a high-threshold sector only means fewer samples at 47-58 deg MLat there; other
# longitudes still cover those MLat/MLT cells.

# %%
edge_rows = []
for f in files:
    d = pd.read_parquet(f, columns=["time", "gdlat", "glon", "gdalt", "mlat"])
    d = d[d.mlat.abs().between(40, 41.5)]
    if len(d):
        d["aacgm"], _, _ = coords.geo_to_aacgm(d.time, d.gdlat, d.glon, d.gdalt)
        edge_rows.append(d[["glon", "aacgm"]])
THRESH = cleaning.cut_thresholds(pd.concat(edge_rows, ignore_index=True))
THRESH.to_csv(PROC / "dmsp_domain_thresholds.csv", index=False)
MLAT_MIN = float(THRESH.threshold.min())
tw = THRESH.pivot(index="sector", columns="hemi", values="threshold").round(1)
note(f"- AACGM vs Madrigal mlat: |difference| p95 per sat-day median {cnts.aacgm_minus_mad_p95.median():.2f} deg "
     f"(max {cnts.aacgm_minus_mad_p95.max():.2f}). The domain threshold therefore varies by sector: "
     f"{THRESH.threshold.min():.1f} to {THRESH.threshold.max():.1f} deg |AACGM MLat| "
     f"(median {THRESH.threshold.median():.1f}).")  # fmt: skip
note("\n**Domain threshold |AACGM MLat| by geographic longitude sector (deg):**\n")
note(tw.to_markdown())
SUMMARY["domain_threshold_range"] = [float(THRESH.threshold.min()), float(THRESH.threshold.max())]
tw

# %%
dmsp = pd.concat([pd.read_parquet(cache / f.name) for f in files], ignore_index=True)
dmsp = dmsp.sort_values(["sat", "time"]).reset_index(drop=True)
dmsp["in_domain"] = cleaning.in_domain(dmsp.mlat, dmsp.glon, THRESH)
dmsp["hemi"] = np.where(dmsp.mlat >= 0, "N", "S")
# Pass keys across midnight: computed per satellite on the concatenated, sorted bins, using the
# lowest sector threshold so a pass is one continuous high-latitude crossing.
dmsp["pass_id"] = -1
for s, g in dmsp.groupby("sat"):
    dmsp.loc[g.index, "pass_id"] = cleaning.pass_ids(g.time, g.mlat, min_abs_mlat=MLAT_MIN, max_gap_s=60)
dmsp["pass_key"] = np.where(dmsp.pass_id >= 0, dmsp.sat.astype(int) * 10_000_000 + dmsp.pass_id, -1)
w = io.dmsp_day_weights()
w["day"] = pd.to_datetime(w["day"]).dt.date
WEIGHTS = w
dmsp["day"] = dmsp.time.dt.date
dmsp = dmsp.merge(w[["day", "stratum", "weight"]], on="day", how="left")
note(f"- DMSP 10-s bins: {len(dmsp):,} ({dmsp.in_domain.mean():.1%} in domain), {dmsp.pass_key.nunique() - 1:,} passes, "
     f"{dmsp.day.nunique():,} days, satellites {sorted(dmsp.sat.unique().tolist())}. "
     f"Bins without a weight: {dmsp.weight.isna().sum()}.")  # fmt: skip
note(f"- Mean energy at the 30 keV cap (any 1-s sample in bin): {(dmsp.eavg_sat_frac > 0).mean():.2%} of bins; "
     f"mean energy undefined (flux < 0.01 mW m^-2): {dmsp.eavg_kev.isna().mean():.1%} of bins.")  # fmt: skip

# %%
# %% [markdown]
# ### G3+ storm coverage at 45-60 deg AACGM by longitude sector (gate 1 request)
# Storm-time aurora reaches down to these latitudes. A pass counts in a sector if it has at
# least one 10-s bin with 45 <= |AACGM MLat| < 60 there. Its storm level is the G level of the
# 3-h GFZ Kp interval containing that bin. `in_domain` shows how much of each sector's band
# lies above its download-cut threshold (bins below it may be missing).

# %%
gfz_kp = io.parse_gfz_kp(RAW / "indices" / "gfz_kp_since_1932.txt")
kp3 = gfz_kp.set_index("time")["kp"].where(lambda k: k >= 0)
band = dmsp[(dmsp.mlat.abs() >= 45) & (dmsp.mlat.abs() < 60) & (dmsp.pass_key >= 0)].copy()
band["g"] = cleaning.g_level(kp3.reindex(band.time.dt.floor("3h")).to_numpy())
band = band[band.g >= 3]
band["sector"] = (np.mod(band.glon, 360) // 30 * 30).astype(int)
g3 = band.groupby(["hemi", "sector"]).agg(
    passes=("pass_key", "nunique"), bins=("time", "size"), in_domain=("in_domain", "mean"),
    g4plus_passes=("pass_key", lambda s: s[band.loc[s.index, "g"] >= 4].nunique()),
).reset_index()  # fmt: skip
g3_tab = g3.pivot(index="sector", columns="hemi", values=["passes", "g4plus_passes", "in_domain"]).round(2)
g3_tab.columns = [f"{a}_{b}" for a, b in g3_tab.columns]
note(f"\n- G3+ passes with bins at 45-60 deg |AACGM|: {band.pass_key.nunique():,} passes, {len(band):,} bins "
     f"({band.in_domain.mean():.0%} of them inside the sector domain).")  # fmt: skip
note("\n**G3+ storm passes at 45-60 deg |AACGM MLat|, by 30-deg geographic longitude sector:**\n")
note(g3_tab.fillna(0).to_markdown())
SUMMARY["g3_band_passes"] = int(band.pass_key.nunique())
g3_tab

# %%
dom = dmsp[dmsp.in_domain]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(np.log10(dom.eflux_mw_m2.clip(1e-4)), bins=100, weights=dom.weight)
ax[0].set_xlabel("log10 energy flux (mW m$^{-2}$)")
ax[0].set_title("Electron energy flux (weighted)")
ax[1].hist(np.log10(dom.eavg_kev.dropna()), bins=100, weights=dom.loc[dom.eavg_kev.notna(), "weight"])
ax[1].set_xlabel("log10 mean energy (keV)")
ax[1].set_title("Mean energy (weighted)")
hb = ax[2].hexbin(dom.mlt, dom.mlat.abs(), C=np.log10(dom.eflux_mw_m2.clip(1e-3)), reduce_C_function=np.mean,
                  gridsize=(48, 25), cmap="magma")  # fmt: skip
ax[2].set_xlabel("MLT (h)")
ax[2].set_ylabel("|AACGM MLat| (deg)")
ax[2].set_title("Mean log10 flux (all days on disk)")
fig.colorbar(hb, ax=ax[2])
fig.tight_layout()
fig.savefig(FIG / "02_dmsp_distributions.png", dpi=120)

# %% [markdown]
# ### Cross-check: Madrigal vs SPDF (v1.1.2) on overlap days
# SPDF CDFs for 15 random 2010-2014 sat-days already downloaded from Madrigal
# (`io.fetch_spdf_ssj_day`). Both are 1-s integrated electron energy flux in
# eV cm^-2 s^-1 sr^-1, matched on timestamp. SPDF also provides AACGM latitude, which checks
# our `geo_to_aacgm`.

# %%
spdf_files = sorted((RAW / "dmsp" / "spdf").glob("*/spdf_f*_*.parquet"))
xc = []
for p in spdf_files:
    sat, d = int(p.stem.split("_")[1][1:]), p.stem.split("_")[2]
    m = pd.read_parquet(mad / d[:4] / f"dms_{d}_{sat}e.parquet")
    s = pd.read_parquet(p)
    j = m.merge(s, on="time", suffixes=("_m", "_s"))
    j["sat"] = sat
    j["aacgm_ours"], _, _ = coords.geo_to_aacgm(j.time, j.gdlat, j.glon, j.gdalt)
    xc.append(j)
if xc:
    xc = pd.concat(xc, ignore_index=True)
    both = xc[(xc.el_i_ener > 1e8) & (xc.ele_total_energy_flux > 1e8) & (xc.sc_aacgm_lat.abs() >= MLAT_MIN)]
    lr = np.log10(both.el_i_ener / both.ele_total_energy_flux)
    note(f"\n- **Madrigal vs SPDF** ({len(spdf_files)} sat-days, {len(both):,} matched 1-s samples with flux > 1e8 "
         f"eV cm^-2 s^-1 sr^-1, in domain): log10(Madrigal/SPDF) median {lr.median():+.3f}, MAD "
         f"{(lr - lr.median()).abs().median():.3f}, 5-95% [{lr.quantile(0.05):+.2f}, {lr.quantile(0.95):+.2f}]; "
         f"Spearman r = {both.el_i_ener.corr(both.ele_total_energy_flux, method='spearman'):.3f}.")  # fmt: skip
    per_sat = both.assign(lr=lr).groupby("sat").lr.median().round(3).to_dict()
    note(f"- Median log10 ratio by satellite: {per_sat}")
    ea = both[(both.el_m_ener > 0) & (both.ele_avg_energy > 0)]
    lre = np.log10(ea.el_m_ener / ea.ele_avg_energy)
    note(f"- Mean energy log10(Madrigal/SPDF): median {lre.median():+.3f}, MAD {(lre - lre.median()).abs().median():.3f}.")
    dl = (xc.aacgm_ours - xc.sc_aacgm_lat).abs()
    note(f"- Our AACGM latitude vs SPDF's: median |diff| {dl.median():.3f} deg, p99 {dl.quantile(0.99):.3f} deg.")
    SUMMARY["madrigal_vs_spdf_log10_median"] = float(lr.median())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hexbin(np.log10(both.ele_total_energy_flux), np.log10(both.el_i_ener), gridsize=60, bins="log", cmap="viridis")
    lim = [8, 12.5]
    ax[0].plot(lim, lim, "r--", lw=1)
    ax[0].set_xlabel("SPDF log10 eflux")
    ax[0].set_ylabel("Madrigal log10 eflux")
    ax[0].set_title("1-s electron energy flux, overlap days")
    ax[1].hist(lr, bins=120, range=(-1, 1))
    ax[1].set_xlabel("log10(Madrigal / SPDF)")
    fig.tight_layout()
    fig.savefig(FIG / "02_madrigal_vs_spdf.png", dpi=120)

# %% [markdown]
# ## 2. OMNI 1-min: live-parity inputs, fills, short gaps
#
# Kept inputs (all available from the live RTSW feed): Bx, By, Bz (GSM), |B|, speed, density,
# temperature. Dynamic pressure is **recomputed** from n and V in notebook 03 rather than
# taking OMNI's (which uses the alpha ratio, not available live). AE/AL/AU, SYM-H, PC and proton
# fluxes are dropped as inputs. Spacecraft X, BSN X, Vx and `timeshift_s` are kept only for the
# lag validation. Interior gaps of up to **10 min** are linearly filled, with flags.

# %%
SW_1MIN = ["bx_gse_nt", "by_gsm_nt", "bz_gsm_nt", "b_mag_nt", "v_kms", "n_cc", "t_k"]
AUX_1MIN = ["vx_gse_kms", "x_sc_gse_re", "x_bsn_gse_re", "timeshift_s", "imf_sc_id", "sw_sc_id"]
parts = []
for f in sorted((RAW / "omni").glob("omni_1min_*.parquet")):
    d = pd.read_parquet(f, columns=["time", *SW_1MIN, *AUX_1MIN])
    parts.append(cleaning.replace_fills(d, {k: v for k, v in io.OMNI_HRO_FILLS.items() if k in d}))
omni1 = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
before = omni1[SW_1MIN].notna().mean()
omni1 = cleaning.fill_short_gaps(omni1, SW_1MIN, max_gap=10)
after = omni1[SW_1MIN].notna().mean()
for c in SW_1MIN:
    omni1[c] = omni1[c].astype("float32")
omni1.to_parquet(PROC / "omni_1min_clean.parquet", index=False)
cov1 = pd.DataFrame({"present_before": before, "present_after_fill": after, "filled_frac": after - before}).round(4)
note(f"\n- OMNI 1-min {omni1.time.min():%Y-%m-%d} to {omni1.time.max():%Y-%m-%d}: {len(omni1):,} rows; "
     f"{omni1.was_filled.mean():.2%} of rows have at least one filled input (gaps <= 10 min).")  # fmt: skip
note(cov1.to_markdown())
cov1

# %% [markdown]
# ## 3. L1 -> bow-shock lag: does the serving-side flat delay match OMNI?
#
# Training uses OMNI, shifted to the bow-shock nose (BSN) by SPDF with phase-front-normal
# propagation. Serving has only L1 RTSW and will use `coords.flat_delay_s`
# (dt = (X_sc - X_bsn) / |Vx|). This compares the two, minute by minute, wherever the IMF
# spacecraft was near L1 (X > 180 Re).

# %%
v = omni1[(omni1.x_sc_gse_re > 180) & omni1.timeshift_s.notna() & omni1.vx_gse_kms.notna()]
flat_actual_bsn = coords.flat_delay_s(v.x_sc_gse_re, v.vx_gse_kms, v.x_bsn_gse_re)
flat_nominal = coords.flat_delay_s(v.x_sc_gse_re, v.vx_gse_kms)  # what serving can do
err_a = (flat_actual_bsn - v.timeshift_s) / 60
err_n = (flat_nominal - v.timeshift_s) / 60
lag = pd.DataFrame({"year": v.time.dt.year, "err_min": err_n, "err_bsn_min": err_a, "abs": err_n.abs()})
by_year = lag.groupby("year").agg(
    median_err_min=("err_min", "median"), mae_min=("abs", "mean"),
    p90_abs_min=("abs", lambda x: x.quantile(0.9)), within_5min=("abs", lambda x: (x <= 5).mean()),
).round(2)  # fmt: skip
note(f"\n- **Flat-delay vs OMNI time shift** ({len(v):,} minutes with the IMF spacecraft near L1): "
     f"median error {err_n.median():+.1f} min, MAE {err_n.abs().mean():.1f} min, "
     f"{(err_n.abs() <= 5).mean():.0%} within 5 min, {(err_n.abs() <= 10).mean():.0%} within 10 min "
     f"(nominal BSN 13 Re; with OMNI's own BSN position: median {err_a.median():+.1f} min).")  # fmt: skip
note(by_year.to_markdown())
SUMMARY["lag_median_err_min"] = float(err_n.median())
SUMMARY["lag_within_10min"] = float((err_n.abs() <= 10).mean())
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(err_n.clip(-40, 40), bins=160)
ax.set_xlabel("flat delay - OMNI timeshift (min)")
ax.set_title("Serving-side propagation error vs OMNI")
fig.tight_layout()
fig.savefig(FIG / "02_l1_lag_error.png", dpi=120)

# %% [markdown]
# ### Live RTSW vs OMNI offset (new spacecraft)
# The live feed's active spacecraft is now SOLAR1 (with IMAP and ACE also present). Snapshots
# have been recorded every 6 h since 2026-11-24 (`data/raw/live/rtsw/`). OMNI 1-min currently
# ends 2026-10-29, so the comparison has to wait until OMNI covers the snapshot days.

# %%
snaps = sorted((RAW / "live" / "rtsw").glob("rtsw_mag_*.json.gz"))
omni_end = omni1.loc[omni1.bz_gsm_nt.notna(), "time"].max()
note(f"\n- RTSW snapshots on disk: {len(snaps)} (first {snaps[0].name[9:24] if snaps else '-'}). "
     f"OMNI 1-min valid through {omni_end:%Y-%m-%d}. **Live-vs-OMNI offset check is pending** "
     "until OMNI covers late November 2026.")  # fmt: skip

# %% [markdown]
# ## 4. Pair each DMSP bin with the solar wind at the bow-shock nose
# OMNI is already at the BSN, so each 10-s DMSP bin gets the OMNI minute containing it.
# Time-history features (Bz windows, coupling, rolling maxima) come in notebook 03. Here the
# notebook only checks how many bins have complete current inputs.

# %%
sw = omni1.set_index("time")[[*SW_1MIN, "was_filled"]]
dmsp["minute"] = dmsp.time.dt.floor("min")
dmsp = dmsp.join(sw.add_prefix("sw_"), on="minute")
complete = dmsp[[f"sw_{c}" for c in SW_1MIN]].notna().all(axis=1)
dmsp["sw_complete"] = complete
dom = dmsp[dmsp.in_domain]
wc = np.average(dom.sw_complete, weights=dom.weight.fillna(0)) if dom.weight.notna().any() else np.nan
note(f"\n- In-domain DMSP bins with all current solar-wind inputs: {dom.sw_complete.mean():.1%} raw, "
     f"{wc:.1%} weighted; {dom.sw_was_filled.mean():.2%} use a short-gap-filled minute.")  # fmt: skip
dmsp.drop(columns=["minute"]).to_parquet(PROC / "dmsp_ssj_10s.parquet", index=False)
SUMMARY["dmsp_rows"] = int(len(dmsp))

# %% [markdown]
# ## 5. OMNI hourly (Kp/Dst modelling table)
# Inputs short-gap filled up to **3 h**. Kp and Dst are targets and are never filled.

# %%
SW_H = ["bx_gse_nt", "by_gsm_nt", "bz_gsm_nt", "b_mag_avg_nt", "v_kms", "n_cc", "t_k"]
oh = cleaning.replace_fills(pd.read_parquet(RAW / "omni" / "omni2_hourly.parquet"), io.OMNI2_FILLS)
oh["kp"] = io.kp10_to_kp(oh["kp10"])
oh = oh[["time", *SW_H, "kp", "dst_nt", "f107_sfu", "ssn"]]
last_valid = oh.loc[oh[["kp", "dst_nt"]].notna().any(axis=1), "time"].max()
oh = oh[oh.time <= last_valid]
oh = cleaning.fill_short_gaps(oh, SW_H, max_gap=3)
oh["cycle"] = io.solar_cycle(oh.time)
oh.to_parquet(PROC / "omni_hourly_clean.parquet", index=False)
note(f"\n- OMNI hourly clean: {len(oh):,} rows {oh.time.min():%Y-%m-%d} to {oh.time.max():%Y-%m-%d %H:%M}; "
     f"{oh.was_filled.mean():.2%} rows with a filled input; Kp missing {oh.kp.isna().mean():.3%}, "
     f"Dst missing {oh.dst_nt.isna().mean():.3%} (not filled).")  # fmt: skip

# %% [markdown]
# ## 6. Storm event catalog
# Storm hour = Kp >= 5- (G1) or Dst <= -50 nT; events merge when separated by < 12 h.

# %%
cat = cleaning.storm_catalog(oh.dropna(subset=["kp", "dst_nt"], how="all"))
cat["cycle"] = io.solar_cycle(cat.start)
cat.to_parquet(PROC / "storm_catalog.parquet", index=False)
by_cyc = pd.crosstab(cat.cycle, cat.g_level.astype("Int64")).rename_axis(index="cycle", columns="peak G")
note(f"\n- Storm catalog: {len(cat):,} events {cat.start.min():%Y} to {cat.start.max():%Y}; "
     f"median duration {cat.duration_h.median():.0f} h; triggers {cat.trigger.value_counts().to_dict()}.")  # fmt: skip
note("\n**Storm events by solar cycle and peak G level:**\n")
note(by_cyc.to_markdown())
note("\n**Largest events by min Dst:**\n")
note(cat.nsmallest(10, "min_dst_nt")[["start", "duration_h", "peak_kp", "min_dst_nt", "g_level", "dst_class"]]
     .to_markdown(index=False))  # fmt: skip
cat.tail()

# %% [markdown]
# ## 7. Shapes summary for gate 1

# %%
shapes = pd.DataFrame(
    [
        (p.name, len(pd.read_parquet(p, columns=[pd.read_parquet(p).columns[0]])), len(pd.read_parquet(p).columns),
         round(p.stat().st_size / 1e6, 1))
        for p in sorted(PROC.glob("*.parquet"))
    ],
    columns=["table", "rows", "columns", "MB"],
)  # fmt: skip
note("\n**Processed tables:**\n")
note(shapes.to_markdown(index=False))
(ROOT / "reports" / "data_quality_02.md").write_text(
    "# Data quality report - notebook 02\n\nGenerated by `notebooks/02_clean_and_align`. DMSP numbers cover "
    "the days downloaded when the notebook ran (download in progress).\n\n" + "\n".join(REPORT) + "\n",
    encoding="utf-8",
)
(ROOT / "reports" / "gate1_numbers.json").write_text(json.dumps(SUMMARY, indent=1, default=str), encoding="utf-8")
shapes
