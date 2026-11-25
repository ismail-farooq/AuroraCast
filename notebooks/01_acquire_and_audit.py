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
# # 01 — Acquire and audit
#
# Downloads are done by `make data` (`python -m aurora.io download --all`). This notebook does
# not download anything. It reads `data/raw/manifest.json` and audits what is on disk:
# coverage, gaps, satellites by year, and DMSP passes per storm level. It writes
# `reports/data_quality_01.md`.
#
# All fill values are converted to NaN with `aurora.cleaning.replace_fills` before any statistic.

# %%
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aurora import cleaning, io

ROOT = io.ROOT
RAW = io.RAW
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
REPORT: list[str] = []  # markdown lines for reports/data_quality_01.md
pd.set_option("display.width", 160)


def note(md: str) -> None:
    """Append a line to the data quality report and echo it."""
    REPORT.append(md)
    print(md)


# %% [markdown]
# ## Manifest

# %%
manifest = pd.DataFrame(io.load_manifest().values())
manifest["MB"] = (manifest["bytes"] / 1e6).round(1)
manifest[["source", "name", "rows", "start", "end", "MB", "retrieved_utc"]].sort_values("name")

# %% [markdown]
# ## OMNI hourly (1963–present)

# %%
omni_raw = pd.read_parquet(RAW / "omni" / "omni2_hourly.parquet")
omni = cleaning.replace_fills(omni_raw, io.OMNI2_FILLS)
omni["kp"] = io.kp10_to_kp(omni["kp10"])
omni["cycle"] = io.solar_cycle(omni["time"])
last = {c: omni.loc[omni[c].notna(), "time"].max() for c in ["bz_gsm_nt", "v_kms", "kp10", "dst_nt"]}
note(
    f"- OMNI hourly: {len(omni):,} rows, {omni.time.min():%Y-%m-%d} to {omni.time.max():%Y-%m-%d %H:%M} "
    "(file is padded with fill rows to year end). Last valid: "
    + ", ".join(f"{k} {v:%Y-%m-%d %H:%M}" for k, v in last.items())
)

core = ["bz_gsm_nt", "by_gsm_nt", "b_mag_avg_nt", "v_kms", "n_cc", "t_k", "pdyn_npa",
        "kp", "dst_nt", "ae_nt", "f107_sfu", "ssn"]  # fmt: skip
cov = omni.assign(year=omni.time.dt.year).groupby("year")[core].agg(lambda s: s.notna().mean())
fig, ax = plt.subplots(figsize=(14, 4.5))
im = ax.imshow(cov.T.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
ax.set_yticks(range(len(core)), core)
ax.set_xticks(range(0, len(cov), 5), cov.index[::5])
fig.colorbar(im, ax=ax, label="fraction of hours present")
ax.set_title("OMNI hourly coverage by year")
fig.tight_layout()
fig.savefig(FIG / "01_omni_hourly_coverage.png", dpi=120)

# %%
by_cycle = omni[omni.cycle >= 21].groupby("cycle")[core].agg(lambda s: s.notna().mean()).round(3)
note("\n**OMNI hourly coverage by solar cycle (fraction of hours with a value):**\n")
note(by_cycle.T.to_markdown())
by_cycle.T

# %% [markdown]
# Longest gaps in the solar-wind drivers inside the Kp/Dst modelling window (cycle 21 onward).

# %%
win = omni[omni.cycle >= 21].set_index("time")
sw_ok = win[["bz_gsm_nt", "v_kms", "n_cc"]].notna().all(axis=1)
gaps = cleaning.gap_runs(sw_ok, "1h").sort_values("n", ascending=False)
note(
    f"\n- Hours since 1976-03 with Bz, V, and n all present: {sw_ok.mean():.1%}. "
    f"Gaps: {len(gaps):,} runs. Longest: {gaps.iloc[0]['duration']} starting "
    f"{gaps.iloc[0]['start']:%Y-%m-%d}."
)
note(f"- Gaps >= 24 h: {(gaps.n >= 24).sum()}, gaps >= 7 days: {(gaps.n >= 168).sum()}")
gaps.head(10)

# %% [markdown]
# ## Kp cross-check: OMNI vs GFZ definitive

# %%
gfz = io.parse_gfz_kp(RAW / "indices" / "gfz_kp_since_1932.txt")
gfz["kp"] = gfz["kp"].where(gfz["kp"] >= 0)
okp = omni.set_index("time")["kp"].resample("3h").first()
both = pd.concat([okp.rename("omni"), gfz.set_index("time")["kp"].rename("gfz")], axis=1).dropna()
both = both[both.index >= "1976-03-01"]
diff = (both.omni - both.gfz).abs()
note(
    f"\n- Kp OMNI vs GFZ, {len(both):,} 3-h intervals since 1976: identical (|diff| < 0.01) "
    f"{(diff < 0.01).mean():.2%}; max |diff| {diff.max():.2f}"
)
diff.describe()

# %% [markdown]
# ## Storm occurrence by solar cycle

# %%
kp3 = both["gfz"]
lv = pd.Series(cleaning.g_level(kp3.values), index=kp3.index)
occ = (
    pd.crosstab(io.solar_cycle(lv.index), lv.astype(int))
    .rename_axis(index="cycle", columns="G level")
)
note("\n**3-hour Kp intervals per NOAA G level, by cycle (GFZ Kp):**\n")
note(occ.to_markdown())
dst = omni.set_index("time")["dst_nt"]
dst_cls = pd.cut(dst, [-np.inf, -250, -100, -50, np.inf], labels=["severe", "intense", "moderate", "quiet"])
dtab = pd.crosstab(io.solar_cycle(dst.index), dst_cls).rename_axis(index="cycle")
dtab = dtab[dtab.index >= 21]
note("\n**Hours per Dst class, by cycle:**\n")
note(dtab.to_markdown())
note(
    f"\n- Imbalance: G1+ is {(lv >= 1).mean():.2%} of 3-h intervals; G4+ is {(lv >= 4).mean():.3%}. "
    "Storm classes are rare, so PR curves, TSS, and HSS are needed (planned for nb04)."
)
occ

# %% [markdown]
# ## OMNI 1-min (HRO, BSN-shifted)

# %%
hro_files = sorted((RAW / "omni").glob("omni_1min_*.parquet"))
rows = []
for f in hro_files:
    d = cleaning.replace_fills(
        pd.read_parquet(f, columns=["time", "bz_gsm_nt", "v_kms", "n_cc", "timeshift_s", "x_sc_gse_re"]),
        io.OMNI_HRO_FILLS,
    )
    rows.append({
        "year": d.time.dt.year.iloc[0], "rows": len(d),
        **{c: d[c].notna().mean() for c in ["bz_gsm_nt", "v_kms", "n_cc", "timeshift_s"]},
        "last_valid_bz": d.loc[d.bz_gsm_nt.notna(), "time"].max(),
    })  # fmt: skip
hro_cov = pd.DataFrame(rows).set_index("year")
if len(hro_cov):
    note("\n**OMNI 1-min coverage by year (fraction of minutes):**\n")
    note(hro_cov.round(3).to_markdown())
hro_cov

# %% [markdown]
# ## Sunspot number and F10.7

# %%
ssn = io.parse_silso_monthly(RAW / "solar" / "SN_m_tot_V2.0.csv")
ssn = ssn[ssn.ssn >= 0]
f107 = omni.set_index("time")["f107_sfu"].resample("1MS").mean()
fig, ax = plt.subplots(figsize=(14, 3.5))
ax.plot(ssn.time, ssn.ssn, lw=0.8, label="SSN (SILSO, monthly)")
ax.plot(f107.index, f107.values, lw=0.8, label="F10.7 (OMNI, monthly mean)")
for c, s in io.CYCLE_STARTS.items():
    ax.axvline(pd.Timestamp(s), color="k", lw=0.5, ls=":")
    ax.text(pd.Timestamp(s), ax.get_ylim()[1] * 0.92, f" C{c}", fontsize=8)
ax.set_xlim(pd.Timestamp("1960-01-01"), ssn.time.max())
ax.legend(loc="upper left")
ax.set_title("Solar cycles (dotted: cycle starts used for splits)")
fig.tight_layout()
fig.savefig(FIG / "01_solar_cycles.png", dpi=120)
note(f"\n- SILSO monthly SSN through {ssn.time.max():%Y-%m}; peak of cycle 25 so far: "
     f"{ssn[ssn.time >= '2019-12-01'].ssn.max():.1f} ({ssn.loc[ssn[ssn.time >= '2019-12-01'].ssn.idxmax(), 'time']:%Y-%m})")  # fmt: skip

# %% [markdown]
# ## CMEs: SOHO/LASCO catalog (and DONKI if downloaded)

# %%
lasco = io.parse_lasco(RAW / "cme" / "lasco_univ_all.txt")
ly = lasco.assign(year=lasco.time.dt.year).groupby("year").agg(
    n=("time", "size"), halo=("halo", "sum"), fast_1000=("v_linear_kms", lambda v: (v >= 1000).sum())
)
note(f"\n- LASCO CMEs: {len(lasco):,} events {lasco.time.min():%Y-%m-%d} to {lasco.time.max():%Y-%m-%d}; "
     f"halo {int(lasco.halo.sum()):,}; missing linear speed {lasco.v_linear_kms.isna().mean():.1%}")  # fmt: skip
missing_years = sorted(set(range(1996, lasco.time.dt.year.max() + 1)) - set(ly.index))
if missing_years:
    note(f"- LASCO years with no events: {missing_years}")
donki_path = RAW / "cme" / "donki_cme.json"
if donki_path.exists():
    donki = io.parse_donki_cme(json.loads(donki_path.read_text(encoding="utf-8")))
    note(f"- DONKI CMEs: {len(donki):,}; with speed {donki.speed_kms.notna().mean():.1%}; "
         f"with Enlil Earth arrival {donki.enlil_arrival.notna().sum():,}")  # fmt: skip
else:
    note("- DONKI: **not downloaded yet** (needs NASA_API_KEY; DEMO_KEY allows 10 requests/h).")
ly.tail(12)

# %% [markdown]
# ## Flares (GOES)

# %%
# Stitch: NGDC legacy reports (1975-2016), GOES-16 summary until GOES-19 starts, then GOES-19.
legacy = pd.read_parquet(RAW / "goes" / "goes_flares_legacy.parquet").assign(src="legacy")
g16 = io.parse_goesr_flsum(next((RAW / "goes").glob("sci_xrsf-l2-flsum_g16_*.nc"))).assign(src="g16")
g19 = io.parse_goesr_flsum(next((RAW / "goes").glob("sci_xrsf-l2-flsum_g19_*.nc"))).assign(src="g19")
g16 = g16[(g16.start > legacy.start.max()) & (g16.start < g19.start.min())]
fl = pd.concat([legacy, g16, g19], ignore_index=True).dropna(subset=["class"])
fl["letter"] = fl["class"].str[0]
fy = pd.crosstab(fl.start.dt.year, fl.letter)
note(f"\n- GOES flares (legacy 1975-2016, GOES-16 2017-2024, GOES-19 2024-): {len(fl):,} events "
     f"{fl.start.min():%Y-%m} to {fl.start.max():%Y-%m}; X-class {int((fl.letter == 'X').sum())}, "
     f"M-class {int((fl.letter == 'M').sum())}. Sources overlap-free by construction.")  # fmt: skip
gap_yrs = [y for y in range(1976, fl.start.dt.year.max() + 1) if y not in fy.index]
if gap_yrs:
    note(f"- Years with no flare records: {gap_yrs}")
fy.tail(12)

# %% [markdown]
# ## DMSP SSJ (Madrigal, storm-prioritised sample)
#
# Strata by daily max Kp: G5, G4, G3, G2, G1, active (Kp >= 4-), quiet. Download order is every
# storm/active day, most severe stratum first and shuffled within each stratum, then a random
# third of quiet days in random order (`aurora.io.download_plan`). Each sat-day is reduced to
# |Madrigal mlat| >= 40 deg. Weights are post hoc: population days / days with data, per stratum
# (`aurora.io.dmsp_day_weights`). **All DMSP counts below that describe the climatology are
# weighted.** Raw counts are labelled as such.

# %%
mad = RAW / "dmsp" / "madrigal"
pop = pd.read_csv(mad / "population_days.csv", parse_dates=["day"])
plan = pd.read_csv(mad / "download_plan.csv", parse_dates=["day"])
cov_d = pd.read_csv(mad / "coverage.csv", parse_dates=["day"])
note(f"\n- DMSP population 2010-2024: {len(pop):,} days; planned sample {len(plan):,} days "
     "(all storm/active days + random third of quiet days).")  # fmt: skip
prog = io.dmsp_progress(pop.assign(day=pop.day.dt.date), plan.assign(day=plan.day.dt.date), cov_d)
note("\n**Download progress by stratum (also in data/raw/dmsp/madrigal/progress.md):**\n")
note(prog.round(3).to_markdown())
note("- `gb_downloaded` misses about 90 sat-days fetched before byte logging was added (2026-11-25).")
prog

# %%
att = cov_d.merge(pop[["day", "stratum"]], on="day")
tab = att.assign(year=att.day.dt.year).pivot_table(
    index="year", columns="sat", values="status", aggfunc=lambda s: (s == "ok").mean()
)
note("\n**Fraction of attempted days with a Madrigal file, by satellite and year (raw, unweighted):**\n")
note(tab.round(2).to_markdown())
st = att.status.where(~att.status.str.startswith("error"), "error").value_counts()
note(f"- Sat-day status counts: {st.to_dict()}")
tab

# %% [markdown]
# ### Passes per storm level (weighted)
# A pass is a contiguous high-latitude segment (|mlat| >= 50, one hemisphere, no gaps > 60 s;
# `aurora.cleaning.pass_ids`) lasting at least 2 min. Its storm level is the NOAA G level of the
# 3-hour GFZ Kp interval containing the pass midpoint. This is a per-pass level, so a G4 day
# also contributes passes at lower levels.

# %%
wts = io.dmsp_day_weights()
wmap = dict(zip(pd.to_datetime(wts.day), wts.weight, strict=True))
files = sorted(mad.glob("*/dms_*e.parquet"))
pass_rows = []
for f in files:
    d = pd.read_parquet(f, columns=["time", "sat", "mlat", "el_i_ener"]).sort_values("time")
    d["pid"] = cleaning.pass_ids(d.time, d.mlat)
    p = d[d.pid >= 0].groupby("pid").agg(t0=("time", "min"), t1=("time", "max"), mlat=("mlat", "mean"),
                                         eflux_nan=("el_i_ener", lambda x: x.isna().mean()))  # fmt: skip
    p["sat"] = int(d.sat.iloc[0])
    pass_rows.append(p)
passes = pd.concat(pass_rows, ignore_index=True)
passes["dur_min"] = (passes.t1 - passes.t0).dt.total_seconds() / 60
passes = passes[passes.dur_min >= 2].copy()
passes["tmid"] = passes.t0 + (passes.t1 - passes.t0) / 2
kp_idx = gfz.set_index("time")["kp"].sort_index()
passes["kp"] = kp_idx.reindex(passes.tmid.dt.floor("3h")).to_numpy()
passes["g"] = cleaning.g_level(passes.kp)
passes["weight"] = passes.tmid.dt.floor("D").dt.tz_localize(None).map(wmap)
passes["G level"] = passes.g.astype("Int64")
gp_raw = pd.crosstab(passes["G level"], passes.sat, margins=True)
gp_w = passes.pivot_table(index="G level", columns="sat", values="weight", aggfunc="sum",
                          margins=True).round(0)  # fmt: skip
note(f"\n- DMSP passes (>= 2 min) on disk: {len(passes):,}; median {passes.dur_min.median():.1f} min; "
     f"electron energy flux missing in {passes.eflux_nan.mean():.1%} of in-pass samples.")  # fmt: skip
note("\n**Passes per G level and satellite: raw counts**\n")
note(gp_raw.to_markdown())
note("\n**Passes per G level: weighted (estimated passes in the full 2010-2024 population)**\n")
note(gp_w.to_markdown())
gp_w

# %% [markdown]
# ### Coverage during G4-G5 intervals, and the May 2024 gap
# For each 3-hour interval with Kp >= 7- (G4+) in 2010-2024, the table lists which satellites
# have at least one high-latitude pass whose midpoint falls inside it. When Madrigal has no file,
# NCEI's raw SSJ archive is checked to tell "not processed by Madrigal" apart from "no SSJ data".

# %%
g45 = gfz[(gfz.time >= "2010-01-01") & (gfz.time < "2025-01-01") & (cleaning.g_level(gfz.kp) >= 4)].copy()
g45["g"] = cleaning.g_level(g45.kp).astype(int)
have = passes.assign(slot=passes.tmid.dt.floor("3h")).groupby("slot").sat.agg(lambda s: set(s))
cov_ok = cov_d[cov_d.status == "ok"].groupby(cov_d.day.dt.date).sat.agg(set)
attempted = set(cov_d.day.dt.date) | {
    pd.Timestamp(f.stem[4:12]).date() for f in files
}
ncei_cache: dict[tuple[int, int, int], set] = {}


def ncei_has(sat: int, d) -> bool:
    k = (sat, d.year, d.month)
    if k not in ncei_cache:
        ncei_cache[k] = io.ncei_raw_ssj_days(sat, d.year, d.month)
    return d in ncei_cache[k]


rows = []
for r in g45.itertuples():
    d = r.time.date()
    sats_pass = have.get(r.time, set())
    row = {"interval_start": r.time.strftime("%Y-%m-%d %H:%M"), "G": r.g, "kp": round(r.kp, 2),
           "downloaded": d in attempted}  # fmt: skip
    for s in (16, 17, 18):
        if s in sats_pass:
            row[f"F{s}"] = "pass"
        elif d in cov_ok.index and s in cov_ok[d]:
            row[f"F{s}"] = "file, no pass"
        elif d not in attempted:
            row[f"F{s}"] = "not yet"
        else:
            row[f"F{s}"] = "raw only (NCEI)" if ncei_has(s, d) else "no data"
    rows.append(row)
g45tab = pd.DataFrame(rows)
n_int = len(g45tab)
n_dl = int(g45tab.downloaded.sum())
miss = {s: int((g45tab[f"F{s}"].isin(["raw only (NCEI)", "no data"])).sum()) for s in (16, 17, 18)}
none = int(((g45tab[["F16", "F17", "F18"]] != "pass").all(axis=1) & g45tab.downloaded).sum())
note(f"\n- G4-G5 intervals 2010-2024: {n_int} (3-hour Kp >= 7-) on {g45.time.dt.date.nunique()} days; "
     f"downloaded so far: {n_dl}.")  # fmt: skip
note(f"- Intervals with no Madrigal file, by satellite: F16 {miss[16]}, F17 {miss[17]}, F18 {miss[18]}. "
     f"Downloaded intervals with no pass from any satellite: {none}.")  # fmt: skip
note("\n**Satellite coverage during every G4-G5 interval:**\n")
note(g45tab.to_markdown(index=False))
may = g45tab[g45tab.interval_start.str.startswith("2024-05")]
note(f"\n- **May 2024 (Gannon storm):** {len(may)} G4-G5 intervals; "
     + "; ".join(f"F{s}: {may[f'F{s}'].value_counts().to_dict()}" for s in (16, 17, 18)))
note("- **Decision (2026-11-25): the May 2024 storm days use F18 only.** Madrigal has no F16/F17 "
     "files for them. NCEI has the raw SSJ/5 counts, but calibrating raw counts to flux is a "
     "stretch item with its own validation plan (PLAN.md), not part of the core project. "
     "Split (B)'s May 2024 hold-out therefore tests on F18 passes only.")
g45tab

# %% [markdown]
# ## Write the report

# %%
out = ROOT / "reports" / "data_quality_01.md"
out.write_text(
    "# Data quality report — notebook 01\n\nGenerated by `notebooks/01_acquire_and_audit`.\n\n"
    + "\n".join(REPORT)
    + "\n",
    encoding="utf-8",
)
print("wrote", out)
