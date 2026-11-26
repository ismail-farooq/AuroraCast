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
# # 04 - Supervised models (gate 2)
#
# (a) Electron energy flux and mean energy vs position, satellite and solar-wind history
#     (DMSP, weighted), under split (A) strict cycle 24 -> 25 and split (B) time-ordered with
#     the May 2024 block held out.
# (b) Kp and Dst at ~1 h and 1-3 days (cycles 21-24 -> 25).
# (c) 90% intervals: LightGBM quantile regression + split conformal calibration (CQR).
#
# Models: LightGBM vs a small MLP (flux, Kp/Dst) vs an LSTM (Kp/Dst sequences).
# Baselines: Kp-binned climatology for flux (Hardy-style statistical oval), persistence and
# 27-day recurrence for Kp/Dst. OVATION is compared in notebook 07 (baseline only).
#
# Rules: splits from `data/processed/splits.json`; every DMSP fit uses `sample_weight=weight`
# and every DMSP metric is weighted; flux metrics are reported overall and per satellite;
# the quiet-band check (CLAUDE.md) must pass or gate 2 is blocked.

# %%
from __future__ import annotations

import json
import time

import mlflow
import numpy as np
import pandas as pd

from aurora import cleaning, io
from aurora import features as F
from aurora import models as M

ROOT = io.ROOT
PROC = ROOT / "data" / "processed"
MOD = ROOT / "models" / "eval"
MOD.mkdir(parents=True, exist_ok=True)
REPORT: list[str] = []
NUM: dict = {}
SPL = json.loads((PROC / "splits.json").read_text())
mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
mlflow.set_experiment("aurora-gate2")
T0 = time.time()


def note(md: str) -> None:
    """Append a line to reports/gate2_04.md and echo it."""
    REPORT.append(md)
    print(md)


def iv(t: pd.Series, part: list[str]) -> np.ndarray:
    return ((t >= pd.Timestamp(part[0], tz="UTC")) & (t < pd.Timestamp(part[1], tz="UTC"))).to_numpy()


def elapsed() -> str:
    return f"{(time.time() - T0) / 60:.1f} min"


# %% [markdown]
# ## (a) Flux and mean-energy models

# %%
need = [*F.FLUX_FEATURES, "time", "pass_key", "weight", "stratum", "log_eflux", "log_eavg", "aurora",
        "storm_only_cell", "cut_regime"]  # fmt: skip
ff = pd.concat(
    [pd.read_parquet(p, columns=need) for p in sorted((PROC / "features_flux").glob("year=*.parquet"))],
    ignore_index=True,
)
ff["sat"] = ff.sat.astype("category")
ff["stratum"] = ff.stratum.astype("category")
ff["cut_regime"] = ff.cut_regime.astype("category")
XCOLS = F.FLUX_FEATURES
note(f"- Flux table: {len(ff):,} bins, {ff.pass_key.nunique():,} passes, {len(XCOLS)} features.")


def mlp_matrix(df: pd.DataFrame) -> np.ndarray:
    """Numeric matrix for the MLP: features with the satellite one-hot encoded."""
    num = df[[c for c in XCOLS if c != "sat"]].to_numpy(dtype="float32")
    oh = np.stack([(df.sat == s).to_numpy() for s in (16, 17, 18)], axis=1).astype("float32")
    return np.concatenate([num, oh], axis=1)


def flux_tables(te: pd.DataFrame, preds: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weighted regression + event metrics, overall and per satellite; and by stratum."""
    rows, srows = [], []
    for name, p in preds.items():
        for sat in ("all", 16, 17, 18):
            m = np.ones(len(te), bool) if sat == "all" else (te.sat == sat).to_numpy()
            r = M.regression_metrics(te.log_eflux[m], p[m], te.weight[m])
            e = M.event_metrics(te.aurora[m], p[m], 0.0, te.weight[m])
            rows.append({"model": name, "sat": sat, **r, **{k: e[k] for k in ("tss", "hss", "pr_auc", "pod", "far")}})
        for s in io.STRATA:
            m = (te.stratum == s).to_numpy()
            if m.any():
                r = M.regression_metrics(te.log_eflux[m], p[m], te.weight[m])
                srows.append({"model": name, "stratum": s, "rmse": r["rmse"], "bias": r["bias"], "n": r["n"]})
    return pd.DataFrame(rows), pd.DataFrame(srows)


def storm_only_probe(te_quiet: pd.DataFrame, model, rmap: pd.DataFrame, n_rows: int = 300) -> pd.Series:
    """Predicted log flux for quiet-time rows moved into each storm-only cell (per satellite)."""
    so = rmap[~(rmap.r >= cleaning.STORM_ONLY_R) & (rmap.mlat_bin >= 45)]
    base = te_quiet.sample(min(n_rows, len(te_quiet)), random_state=0)
    parts = []
    for c in so.itertuples(index=False):
        b = base.copy()
        mlt = c.mlt_bin + 0.5
        b["abs_mlat"] = np.float32(c.mlat_bin + 0.5)
        b["mlt_sin"], b["mlt_cos"] = np.sin(2 * np.pi * mlt / 24), np.cos(2 * np.pi * mlt / 24)
        b["north"] = np.int8(c.hemi == "N")
        b["sat"] = pd.Categorical([c.sat] * len(b), categories=base.sat.cat.categories)
        b["_cell"] = f"{c.hemi}|{c.mlat_bin}|{c.mlt_bin}"
        parts.append(b)
    if not parts:
        return pd.Series(dtype=float)
    probe = pd.concat(parts, ignore_index=True)
    return pd.Series(model.predict(probe[XCOLS]), index=probe["_cell"])


RMAP = pd.read_parquet(PROC / "dmsp_retention_map.parquet")
FLUX = {}
for split in ("flux_A", "flux_B"):
    S = SPL[split]
    m_fit, m_cal, m_te = iv(ff.time, S["fit"]), iv(ff.time, S["cal"]), iv(ff.time, S["test"])
    m_tr = m_fit | m_cal
    print(split, "fit", m_fit.sum(), "cal", m_cal.sum(), "test", m_te.sum(), elapsed())
    with mlflow.start_run(run_name=f"{split}_flux"):
        # 1. fit block: pass-grouped CV (rounds) for flux and mean energy; CQR quantile models
        fit = ff[m_fit]
        cv = M.lgb_grouped_cv(fit[XCOLS], fit.log_eflux.to_numpy(), fit.pass_key.to_numpy(), fit.weight,
                              n_splits=S["cv"]["n_splits"])  # fmt: skip
        print(" cv rounds", cv["rounds"], cv["cv_metrics"], elapsed())
        fe = fit[fit.log_eavg.notna()]
        cve = M.lgb_grouped_cv(fe[XCOLS], fe.log_eavg.to_numpy(), fe.pass_key.to_numpy(), fe.weight,
                               n_splits=S["cv"]["n_splits"])  # fmt: skip
        del fe
        print(" energy cv", cve["rounds"], elapsed())
        cqr = M.CQR(alpha=0.1).fit(fit[XCOLS], fit.log_eflux.to_numpy(), fit.weight, cv["best_rounds"])
        del fit
        # 2. calibration block (after the fit block in time)
        cal = ff[m_cal]
        cqr.calibrate(cal[XCOLS], cal.log_eflux.to_numpy(), cal.weight)
        del cal
        print(" cqr done", elapsed())
        # 3. final models on the whole training period (fit + cal)
        tr = ff[m_tr]
        n_train = len(tr)
        clim = M.Climatology().fit(tr, tr.weight)
        lgb_flux = M.lgb_fit(tr[XCOLS], tr.log_eflux.to_numpy(), tr.weight, cv["best_rounds"])
        lgb_flux.save_model(str(MOD / f"{split}_flux_lgb.txt"))
        tre = tr[tr.log_eavg.notna()]
        lgb_e = M.lgb_fit(tre[XCOLS], tre.log_eavg.to_numpy(), tre.weight, cve["best_rounds"])
        lgb_e.save_model(str(MOD / f"{split}_eavg_lgb.txt"))
        del tre
        # MLP on a uniform 1.5M-row sample of the training rows (weights kept)
        sub = tr.sample(min(1_500_000, len(tr)), random_state=0)
        del tr
        mlp, _ = M.train_mlp(mlp_matrix(sub), sub.log_eflux.to_numpy(), sub.weight.to_numpy(), epochs=6)
        del sub
        print(" final models done", elapsed())
        te = ff[m_te].reset_index(drop=True)

        preds = {"climatology": clim.predict(te), "lightgbm": lgb_flux.predict(te[XCOLS]),
                 "mlp": mlp(mlp_matrix(te))}  # fmt: skip
        tab, stab = flux_tables(te, preds)
        lo, hi = cqr.predict(te[XCOLS])
        cov = []
        for sat in ("all", 16, 17, 18):
            m = np.ones(len(te), bool) if sat == "all" else (te.sat == sat).to_numpy()
            cov.append({"group": f"sat {sat}", **M.interval_coverage(te.log_eflux[m], lo[m], hi[m], te.weight[m])})
        for s in io.STRATA:
            m = (te.stratum == s).to_numpy()
            if m.any():
                cov.append({"group": s, **M.interval_coverage(te.log_eflux[m], lo[m], hi[m], te.weight[m])})
        m = te.aurora.to_numpy()
        cov.append({"group": "flux >= 1 mW m^-2", **M.interval_coverage(te.log_eflux[m], lo[m], hi[m], te.weight[m])})
        cov = pd.DataFrame(cov)
        te_e = te[te.log_eavg.notna()]
        pe = lgb_e.predict(te_e[XCOLS])
        etab = pd.DataFrame(
            [{"sat": sat, **M.regression_metrics(te_e.log_eavg[mm], pe[mm], te_e.weight[mm])}
             for sat, mm in [("all", np.ones(len(te_e), bool))]
             + [(s, (te_e.sat == s).to_numpy()) for s in (16, 17, 18)]]
        )  # fmt: skip
        # quiet-band check on the test period
        q = M.quiet_mask(te)
        band = q & te.abs_mlat.between(*M.QUIET_BAND).to_numpy() & ~te.storm_only_cell.to_numpy()
        qb = M.quiet_band_check(
            te.log_eflux[band], preds["lightgbm"][band], te.weight[band],
            storm_only_probe(te[q], lgb_flux, RMAP),
        )  # fmt: skip
        imp = pd.Series(lgb_flux.feature_importance("gain"), index=XCOLS).sort_values(ascending=False)
        FLUX[split] = {"tab": tab, "stab": stab, "cov": cov, "etab": etab, "qb": qb, "cv": cv["cv_metrics"],
                       "cve": cve["cv_metrics"], "rounds": cv["best_rounds"], "q": cqr.q, "imp": imp,
                       "n_train": n_train, "n_test": len(te)}  # fmt: skip
        mlflow.log_params({"split": split, "rounds": cv["best_rounds"], "rounds_eavg": cve["best_rounds"],
                           "n_train": n_train, "n_test": len(te), **{f"lgb_{k}": v for k, v in M.LGB_PARAMS.items()}})  # fmt: skip
        for r in tab.itertuples():
            mlflow.log_metrics({f"{r.model}_sat{r.sat}_{k}": getattr(r, k) for k in ("rmse", "mae", "tss", "hss", "pr_auc")
                                if np.isfinite(getattr(r, k))})  # fmt: skip
        mlflow.log_metrics({f"cqr_coverage_{g.group}".replace(" ", "_").replace(">=", "ge").replace("^", ""): g.coverage
                            for g in cov.itertuples() if np.isfinite(g.coverage)})  # fmt: skip
        mlflow.log_metrics({"quiet_band_pass": float(qb["pass"]), "cv_rmse": cv["cv_metrics"]["rmse"]})
    del te
    print(split, "done", elapsed())

# %%
for split, R in FLUX.items():
    label = {"flux_A": "(A) strict: train cycle 24, test cycle 25 (2019-12 to 2024-12)",
             "flux_B": "(B) time-ordered: train 2010-01 to 2024-03, test 2024-05 to 2024-12"}[split]  # fmt: skip
    note(f"\n### Flux model, split {label}\n")
    note(f"- Train bins {R['n_train']:,}, test bins {R['n_test']:,}. LightGBM rounds {R['rounds']} "
         f"(5-fold pass-grouped CV on the fit block: weighted RMSE {R['cv']['rmse']:.3f} dex, R^2 {R['cv']['r2']:.3f}).")  # fmt: skip
    note("\n**log10 energy flux, test set, weighted (event = flux >= 1 mW m^-2, predicted if log10 >= 0):**\n")
    note(R["tab"].round(3).to_markdown(index=False))
    note("\n**RMSE and bias by stratum (weighted, dex):**\n")
    note(R["stab"].pivot(index="stratum", columns="model", values=["rmse", "bias"]).reindex(io.STRATA)
         .dropna(how="all").round(3).to_markdown())  # fmt: skip
    note(f"\n**Mean energy (log10 keV), LightGBM, test, weighted** (CV RMSE {R['cve']['rmse']:.3f}):\n")
    note(R["etab"].round(3).to_markdown(index=False))
    note(f"\n**90% conformal interval (CQR, q = {R['q']:.3f} dex), test coverage, weighted:**\n")
    note(R["cov"].round(3).to_markdown(index=False))
    qb = R["qb"]
    note(f"\n**Quiet-band check ({'PASS' if qb['pass'] else 'FAIL'})**: {qb['n_bins']:,} quiet test bins at 45-57 deg. "
         f"(1) median pred/obs {qb['pred_median']:.3f}/{qb['obs_median']:.3f} = {qb['ratio_median']:.2f}, "
         f"p90 {qb['pred_p90']:.3f}/{qb['obs_p90']:.3f} = {qb['ratio_p90']:.2f} -> {'pass' if qb['pass_1'] else 'FAIL'}; "
         f"(2) fraction >= 1 mW m^-2 predicted {qb['pred_frac_ge1']:.2%} vs observed {qb['obs_frac_ge1']:.2%} "
         f"-> {'pass' if qb['pass_2'] else 'FAIL'}; (3) storm-only cells tested {qb['storm_only_cells_tested']}, "
         f"max median prediction {qb['storm_only_max_median']:.3f} mW m^-2, failing {qb['storm_only_cells_failing']} "
         f"-> {'pass' if qb['pass_3'] else 'FAIL'}.")  # fmt: skip
    note("\n**Top 12 features (LightGBM gain share):**\n")
    note((R["imp"] / R["imp"].sum()).head(12).round(3).to_frame("gain_share").to_markdown())
    NUM[split] = {"metrics": R["tab"].to_dict("records"), "coverage": R["cov"].to_dict("records"),
                  "eavg": R["etab"].to_dict("records"), "quiet_band": qb}  # fmt: skip
del ff

# %% [markdown]
# ## (b) Kp and Dst forecasts
# Issue times are hourly. 1-h targets: the hour [t, t+1 h). Day targets: max Kp / min Dst over
# [t + 24(k-1) h, t + 24k h). Persistence: last completed Kp interval / Dst hour (1 h), last
# 24 h max Kp / min Dst (days). 27-day recurrence: the same window one solar rotation earlier.

# %%
KD = pd.read_parquet(PROC / "features_kpdst.parquet")
S = SPL["kpdst"]
test_start = pd.Timestamp(S["test"][0], tz="UTC")
purge = KD.time >= test_start - pd.Timedelta(hours=S["purge_h"])
m_fit = iv(KD.time, S["fit"])
m_cal = iv(KD.time, S["cal"]) & ~purge.to_numpy()
m_te = iv(KD.time, S["test"])
KX = F.KPDST_FEATURES
G1 = cleaning.G_SCALE_KP[1]
TARGETS = list(F.KPDST_TARGETS)
h = KD.set_index("time")
PERSIST = {"kp_1h": KD.kp_last, "dst_1h": KD.dst_last, **{f"kp_max_d{k}": KD.kp_max_24h for k in (1, 2, 3)},
           **{f"dst_min_d{k}": KD.dst_min_24h for k in (1, 2, 3)}}  # fmt: skip
# the same target window 27 days (648 h) earlier; it ended before the issue time for k <= 3
RECUR = {t: h[t].reindex(KD.time - pd.Timedelta(hours=648)).to_numpy() for t in TARGETS if "_d" in t}
note(f"\n### Kp / Dst: fit {m_fit.sum():,} h, calibration {m_cal.sum():,} h, test {m_te.sum():,} h "
     f"({KD.time[m_te].min():%Y-%m-%d} to {KD.time[m_te].max():%Y-%m-%d})\n")  # fmt: skip

# LSTM: 24-h sequences of a compact hourly feature set, one multi-output network
SEQ_COLS = ["bz_mean_1h", "by_mean_3h", "b_mean_3h", "v_mean_1h", "n_mean_1h", "newell_mean_1h", "pdyn_mean_1h",
            "kp_last", "dst_last", "f107_prev", "doy_sin", "doy_cos", "ut_sin", "ut_cos"]  # fmt: skip
frame = KD[SEQ_COLS].to_numpy(dtype="float32")
Yall = KD[TARGETS].to_numpy(dtype="float32")
fit_idx = np.flatnonzero(m_fit)
seq_fit = M.sequences(frame, fit_idx, 24)
lstm = M.train_lstm(seq_fit, Yall[fit_idx], epochs=4)
del seq_fit
te_idx = np.flatnonzero(m_te)
lstm_te = lstm(M.sequences(frame, te_idx, 24))
print("lstm done", elapsed())

KROWS, KCOV = [], []
groups = KD.time.dt.year.to_numpy()
for j, tgt in enumerate(TARGETS):
    ok_fit = m_fit & KD[tgt].notna().to_numpy()
    ok_cal = m_cal & KD[tgt].notna().to_numpy()
    ok_tr = ok_fit | ok_cal
    ok_te = m_te & KD[tgt].notna().to_numpy()
    fitd, trd, cald, ted = KD[ok_fit], KD[ok_tr], KD[ok_cal], KD[ok_te]
    with mlflow.start_run(run_name=f"kpdst_{tgt}"):
        cv = M.lgb_grouped_cv(fitd[KX], fitd[tgt].to_numpy(), groups[ok_fit], n_splits=S["cv"]["n_splits"],
                              params={"num_leaves": 63, "min_data_in_leaf": 100})  # fmt: skip
        mdl = M.lgb_fit(trd[KX], trd[tgt].to_numpy(), None, cv["best_rounds"], {"num_leaves": 63, "min_data_in_leaf": 100})
        mdl.save_model(str(MOD / f"kpdst_{tgt}_lgb.txt"))
        mlp, _ = M.train_mlp(trd[KX].to_numpy(dtype="float32"), trd[tgt].to_numpy(), epochs=6)
        cqr = M.CQR(alpha=0.1).fit(fitd[KX], fitd[tgt].to_numpy(), None, cv["best_rounds"])
        cqr.calibrate(cald[KX], cald[tgt].to_numpy())
        y = ted[tgt].to_numpy()
        preds = {"persistence": PERSIST[tgt][ok_te].to_numpy(), "lightgbm": mdl.predict(ted[KX]),
                 "mlp": mlp(ted[KX].to_numpy(dtype="float32")), "lstm": lstm_te[ok_te[m_te], j]}  # fmt: skip
        if tgt in RECUR:
            preds["recurrence_27d"] = RECUR[tgt][ok_te]
        is_kp = tgt.startswith("kp")
        ev = y >= G1 - 1e-6 if is_kp else y <= -50
        for name, p in preds.items():
            r = M.regression_metrics(y, p)
            e = M.event_metrics(ev, p if is_kp else -p, G1 - 1e-6 if is_kp else 50)
            KROWS.append({"target": tgt, "model": name, "rmse": r["rmse"], "mae": r["mae"], "bias": r["bias"],
                          "event": "Kp>=5-" if is_kp else "Dst<=-50", "event_rate": e["event_rate"],
                          "tss": e["tss"], "hss": e["hss"], "pr_auc": e["pr_auc"]})  # fmt: skip
            mlflow.log_metrics({f"{name}_{k}": v for k, v in KROWS[-1].items()
                                if isinstance(v, float) and np.isfinite(v)})  # fmt: skip
        lo, hi = cqr.predict(ted[KX])
        allc = M.interval_coverage(y, lo, hi)
        stc = M.interval_coverage(y[ev], lo[ev], hi[ev])
        KCOV.append({"target": tgt, "q": cqr.q, "coverage_all": allc["coverage"], "width": allc["width"],
                     "coverage_events": stc["coverage"], "n_events": stc["n"]})  # fmt: skip
        mlflow.log_params({"target": tgt, "rounds": cv["best_rounds"]})
        mlflow.log_metrics({"cqr_coverage": allc["coverage"], "cqr_coverage_events": stc["coverage"]})
    print(tgt, "done", elapsed())

KT = pd.DataFrame(KROWS)
KC = pd.DataFrame(KCOV)
for tgt in TARGETS:
    note(f"\n**{tgt}** ({F.KPDST_TARGETS[tgt]}), test cycle 25:\n")
    note(KT[KT.target == tgt].drop(columns="target").round(3).to_markdown(index=False))
note("\n**90% conformal intervals (CQR), test coverage; events = Kp >= 5- or Dst <= -50 nT:**\n")
note(KC.round(3).to_markdown(index=False))
NUM["kpdst"] = {"metrics": KT.to_dict("records"), "coverage": KC.to_dict("records")}

# %% [markdown]
# ## Write the gate 2 report

# %%
best = {}
for split, R in FLUX.items():
    t = R["tab"][R["tab"].sat == "all"].set_index("model")
    best[split] = t.rmse.idxmin()
summary = [
    "## Summary",
    "",
    f"- Flux, lowest weighted test RMSE: split A -> {best.get('flux_A')}, split B -> {best.get('flux_B')}.",
    f"- Quiet-band check: split A {'PASS' if FLUX['flux_A']['qb']['pass'] else 'FAIL'}, "
    f"split B {'PASS' if FLUX['flux_B']['qb']['pass'] else 'FAIL'}.",
    "- Aurora colour is not a model output here; it is a physics-derived estimate from predicted flux and "
    "mean energy (notebook 06), with no ground truth.",
    f"- Run time {elapsed()}. Models in `models/eval/`; runs in MLflow experiment `aurora-gate2`.",
    "",
]
(ROOT / "reports" / "gate2_04.md").write_text(
    "# Gate 2 - supervised models (notebook 04)\n\nGenerated by `notebooks/04_supervised_models`. All DMSP fits "
    "and metrics are weighted (stratum x 1/r). Flux in log10 mW m^-2, mean energy in log10 keV.\n\n"
    + "\n".join(summary) + "\n".join(REPORT) + "\n",
    encoding="utf-8",
)
(ROOT / "reports" / "gate2_numbers.json").write_text(json.dumps(NUM, indent=1, default=str), encoding="utf-8")
print("\n".join(summary))
