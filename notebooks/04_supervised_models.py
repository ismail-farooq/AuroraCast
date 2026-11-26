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
# (c) 90% intervals: LightGBM quantile regression + split conformal calibration (CQR), pooled
#     and stratified by activity level (Kp-binned / Mondrian conformal, `models.kp_level`).
#
# Models: LightGBM vs a small MLP (flux, Kp/Dst) vs an LSTM (Kp/Dst sequences).
# Baselines: Kp-binned climatology for flux (Hardy-style statistical oval), persistence and
# 27-day recurrence for Kp/Dst. OVATION is compared in notebook 07 (baseline only).
#
# Rules: splits from `data/processed/splits.json`; every DMSP fit uses `sample_weight=weight`
# and every DMSP metric is weighted; flux metrics are reported overall and per satellite;
# the quiet-band check (CLAUDE.md) must pass or gate 2 is blocked.
#
# Sections (a) and (b) can run separately (papermill parameters `RUN_FLUX`, `RUN_KPDST`); each
# saves its results to `models/eval/gate2_{flux,kpdst}.pkl` and the report cell merges them.

# %%
from __future__ import annotations

import json
import pickle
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
SPL = json.loads((PROC / "splits.json").read_text())
mlflow.set_tracking_uri(
    "sqlite:///" + (ROOT / "mlruns" / "mlflow.db").as_posix()
)  # file store is deprecated
mlflow.set_experiment("aurora-gate2")
T0 = time.time()
NLEV = len(M.KP_LEVEL_NAMES)

# %% tags=["parameters"]
RUN_FLUX = True
RUN_KPDST = True
SMOKE = False  # code check on ~2% of passes; writes nothing to reports/ or models/eval/

# %%
REPORT: list[str] = []
if SMOKE:
    MOD = MOD / "smoke"
    MOD.mkdir(exist_ok=True)
    mlflow.set_experiment("aurora-smoke")


def note(md: str) -> None:
    """Append a line to the current section's report and echo it."""
    REPORT.append(md)
    print(md)


def iv(t: pd.Series, part: list[str]) -> np.ndarray:
    return (
        (t >= pd.Timestamp(part[0], tz="UTC")) & (t < pd.Timestamp(part[1], tz="UTC"))
    ).to_numpy()


def elapsed() -> str:
    return f"{(time.time() - T0) / 60:.1f} min"


def coverage_rows(y, lo_p, hi_p, lo_k, hi_k, w, groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """Coverage and width of the pooled and the Kp-binned intervals for each named row mask."""
    rows = []
    for name, m in groups.items():
        if not m.any():
            continue
        wm = None if w is None else np.asarray(w)[m]
        a = M.interval_coverage(np.asarray(y)[m], lo_p[m], hi_p[m], wm)
        b = M.interval_coverage(np.asarray(y)[m], lo_k[m], hi_k[m], wm)
        rows.append({"group": name, "n": a["n"], "coverage_pooled": a["coverage"], "width_pooled": a["width"],
                     "coverage_kp_binned": b["coverage"], "width_kp_binned": b["width"]})  # fmt: skip
    return pd.DataFrame(rows)


def level_info(cqr: M.CQR) -> pd.DataFrame:
    gi = cqr.group_info.copy()
    gi["level"] = [M.KP_LEVEL_NAMES[k] for k in gi.level]
    gi["levels_used"] = [", ".join(M.KP_LEVEL_NAMES[k] for k in u) for u in gi.levels_used]
    return gi


# %% [markdown]
# ## (a) Flux and mean-energy models

# %%
XCOLS = F.FLUX_FEATURES
ORIG = json.loads((ROOT / "reports" / "gate2_original_split_A.json").read_text())
FLAGGED = ORIG["failing_cells"]  # the 5 cells that failed criterion 3 before the deviation


def mlp_matrix(df: pd.DataFrame) -> np.ndarray:
    """Numeric matrix for the MLP: features with the satellite one-hot encoded."""
    num = df[[c for c in XCOLS if c != "sat"]].to_numpy(dtype="float32")
    oh = np.stack([(df.sat == s).to_numpy() for s in (16, 17, 18)], axis=1).astype("float32")
    return np.concatenate([num, oh], axis=1)


def flux_tables(
    te: pd.DataFrame, preds: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weighted regression + event metrics, overall and per satellite; and by stratum."""
    rows, srows = [], []
    for name, p in preds.items():
        for sat in ("all", 16, 17, 18):
            m = np.ones(len(te), bool) if sat == "all" else (te.sat == sat).to_numpy()
            r = M.regression_metrics(te.log_eflux[m], p[m], te.weight[m])
            e = M.event_metrics(te.aurora[m], p[m], 0.0, te.weight[m])
            rows.append({"model": name, "sat": sat, **r, **{k: e[k] for k in ("tss", "hss", "pr_auc", "pod", "far")}})  # fmt: skip
        for s in io.STRATA:
            m = (te.stratum == s).to_numpy()
            if m.any():
                r = M.regression_metrics(te.log_eflux[m], p[m], te.weight[m])
                srows.append({"model": name, "stratum": s, "rmse": r["rmse"], "bias": r["bias"], "n": r["n"]})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(srows)


def probe_cells(te_quiet: pd.DataFrame, model, cells: pd.DataFrame, n_rows: int = 300) -> pd.Series:
    """Predicted log flux for quiet-time rows moved into each cell (hemi, mlat_bin, mlt_bin, sat)."""
    base = te_quiet.sample(min(n_rows, len(te_quiet)), random_state=0)
    parts = []
    for c in cells.itertuples(index=False):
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


def cell_key(df: pd.DataFrame) -> pd.Series:
    ci = cleaning.cell_index(df.mlat, df.mlt)
    return ci.hemi + "|" + ci.mlat_bin.astype(str) + "|" + ci.mlt_bin.astype(str)


def flagged_cells_table(ff, te, pred_te, q_te, probe_so, model, rmap) -> pd.DataFrame:
    """Formerly flagged cells: observed vs predicted quiet-time flux where data allows."""
    q_all = M.quiet_mask(ff)
    key_all, key_te = cell_key(ff), cell_key(te)
    allcells = rmap.drop_duplicates(["hemi", "mlat_bin", "mlt_bin"]).assign(sat=16)
    rows = []
    for c in FLAGGED:
        h, mb, tb = c.split("|")
        cells = allcells[
            (allcells.hemi == h) & (allcells.mlat_bin == int(mb)) & (allcells.mlt_bin == int(tb))
        ]
        cells = pd.concat([cells.assign(sat=s) for s in (16, 17, 18)])
        pr = probe_so.get(c) if c in probe_so.index else probe_cells(te[q_te], model, cells)
        mt = ((key_te == c) & q_te).to_numpy()
        ma = ((key_all == c) & q_all).to_numpy()
        g, ga = te[mt], ff[ma]
        row = {"cell": c, "probe_median_pred": float(np.median(10 ** np.asarray(pr))),
               "test_quiet_bins": int(mt.sum()), "all_years_quiet_bins": int(ma.sum()),
               "all_years_obs_median": M.weighted_quantile(10**ga.log_eflux, ga.weight, 0.5) if ma.any() else np.nan,
               "all_years_obs_p90": M.weighted_quantile(10**ga.log_eflux, ga.weight, 0.9) if ma.any() else np.nan}  # fmt: skip
        if mt.any():
            row["test_obs_median"] = M.weighted_quantile(10**g.log_eflux, g.weight, 0.5)
            row["test_pred_median"] = M.weighted_quantile(10 ** pred_te[mt], g.weight, 0.5)
        rows.append(row)
    return pd.DataFrame(rows)


def run_flux_split(split: str, ff: pd.DataFrame, rmap: pd.DataFrame) -> dict:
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
        cqr = M.CQR(alpha=0.1).fit(
            fit[XCOLS], fit.log_eflux.to_numpy(), fit.weight, cv["best_rounds"]
        )
        del fit
        # 2. calibration block (after the fit block in time): pooled and Kp-binned q
        cal = ff[m_cal]
        cqr.calibrate(cal[XCOLS], cal.log_eflux.to_numpy(), cal.weight,
                      groups=M.kp_level(cal.kp_last), n_groups=NLEV)  # fmt: skip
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
        mlp, _ = M.train_mlp(
            mlp_matrix(sub), sub.log_eflux.to_numpy(), sub.weight.to_numpy(), epochs=6
        )
        del sub
        print(" final models done", elapsed())
        te = ff[m_te].reset_index(drop=True)

        preds = {"climatology": clim.predict(te), "lightgbm": lgb_flux.predict(te[XCOLS]),
                 "mlp": mlp(mlp_matrix(te))}  # fmt: skip
        tab, stab = flux_tables(te, preds)
        lev = M.kp_level(te.kp_last)
        lo_p, hi_p = cqr.predict(te[XCOLS])
        lo_k, hi_k = cqr.predict(te[XCOLS], groups=lev)
        grp = {"all": np.ones(len(te), bool)}
        grp |= {f"sat {s}": (te.sat == s).to_numpy() for s in (16, 17, 18)}
        grp |= {f"stratum {s}": (te.stratum == s).to_numpy() for s in io.STRATA}
        grp |= {f"kp_last {M.KP_LEVEL_NAMES[k]}": lev == k for k in range(NLEV)}
        grp |= {"flux >= 1 mW m^-2": te.aurora.to_numpy()}
        cov = coverage_rows(te.log_eflux, lo_p, hi_p, lo_k, hi_k, te.weight, grp)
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
        so = rmap[~(rmap.r >= cleaning.STORM_ONLY_R) & (rmap.mlat_bin >= 45)]
        probe_so = probe_cells(te[q], lgb_flux, so)
        qb = M.quiet_band_check(
            te.log_eflux[band], preds["lightgbm"][band], te.weight[band], probe_so
        )
        flagged = flagged_cells_table(ff, te, preds["lightgbm"], q, probe_so, lgb_flux, rmap)
        imp = pd.Series(lgb_flux.feature_importance("gain"), index=XCOLS).sort_values(
            ascending=False
        )
        R = {"tab": tab, "stab": stab, "cov": cov, "levels": level_info(cqr), "etab": etab, "qb": qb,
             "flagged": flagged, "cv": cv["cv_metrics"], "cv_rounds": cv["rounds"], "cve": cve["cv_metrics"],
             "rounds": cv["best_rounds"], "q": cqr.q, "imp": imp, "n_train": n_train, "n_test": len(te)}  # fmt: skip
        mlflow.log_params({"split": split, "rounds": cv["best_rounds"], "rounds_eavg": cve["best_rounds"],
                           "n_train": n_train, "n_test": len(te), **{f"lgb_{k}": v for k, v in M.LGB_PARAMS.items()}})  # fmt: skip
        for r in tab.itertuples():
            mlflow.log_metrics({f"{r.model}_sat{r.sat}_{k}": getattr(r, k) for k in ("rmse", "mae", "tss", "hss", "pr_auc")
                                if np.isfinite(getattr(r, k))})  # fmt: skip
        for g in cov.itertuples():
            key = (
                g.group.replace(" ", "_")
                .replace(">=", "ge")
                .replace("^", "")
                .replace("+", "p")
                .replace("-", "m")
            )
            mlflow.log_metrics(
                {f"cov_pooled_{key}": g.coverage_pooled, f"cov_kp_{key}": g.coverage_kp_binned}
            )
        mlflow.log_metrics(
            {"quiet_band_pass": float(qb["pass"]), "cv_rmse": cv["cv_metrics"]["rmse"]}
        )
    print(split, "done", elapsed())
    return R


def flux_report(split: str, R: dict) -> None:
    S = SPL[split]
    label = {"flux_A": "(A) strict: train cycle 24, test cycle 25",
             "flux_B": "(B) time-ordered, May 2024 storm held out"}[split]  # fmt: skip
    note(f"\n### Flux model, split {label}\n")
    note(f"- Fit {S['fit'][0]} to {S['fit'][1]}, calibration {S['cal'][0]} to {S['cal'][1]}, test "
         f"{S['test'][0]} to {S['test'][1]}. Train bins {R['n_train']:,}, test bins {R['n_test']:,}.")  # fmt: skip
    note(f"- LightGBM rounds {R['rounds']} (5-fold pass-grouped CV on the fit block, per-fold best "
         f"{R['cv_rounds']}, cap 2000: weighted RMSE {R['cv']['rmse']:.3f} dex, R^2 {R['cv']['r2']:.3f}).")  # fmt: skip
    note(
        "\n**log10 energy flux, test set, weighted (event = flux >= 1 mW m^-2, predicted if log10 >= 0):**\n"
    )
    note(R["tab"].round(3).to_markdown(index=False))
    note("\n**RMSE and bias by stratum (weighted, dex):**\n")
    note(R["stab"].pivot(index="stratum", columns="model", values=["rmse", "bias"]).reindex(io.STRATA)
         .dropna(how="all").round(3).to_markdown())  # fmt: skip
    note(
        f"\n**Mean energy (log10 keV), LightGBM, test, weighted** (CV RMSE {R['cve']['rmse']:.3f}):\n"
    )
    note(R["etab"].round(3).to_markdown(index=False))
    note(f"\n**90% conformal intervals: pooled q = {R['q']:.3f} dex; Kp-binned q by last completed Kp "
         "level (calibration block; sparse levels pooled with neighbours):**\n")  # fmt: skip
    note(R["levels"].round(3).to_markdown(index=False))
    note("\n**Test coverage (target 0.90), weighted, pooled vs Kp-binned:**\n")
    note(R["cov"].round(3).to_markdown(index=False))
    qb = R["qb"]
    note(f"\n**Quiet-band check ({'PASS' if qb['pass'] else 'FAIL'})**, retention map with r = 1 at "
         f"|AACGM| >= {cleaning.OLD_CUT_MAX_REACH:.0f} (deviation 2026-11-26): {qb['n_bins']:,} quiet test bins at 45-57 deg.")  # fmt: skip
    note(f"- (1) with the 0.05 floor: median pred/obs {qb['pred_median']:.3f}/{qb['obs_median']:.3f} = "
         f"{qb['ratio_median']:.2f}, p90 {qb['pred_p90']:.3f}/{qb['obs_p90']:.3f} = {qb['ratio_p90']:.2f} -> "
         f"{'pass' if qb['pass_1'] else 'FAIL'}.")  # fmt: skip
    note(f"- (1) without the floor (reported only): median pred/obs {qb['pred_median_raw']:.4f}/{qb['obs_median_raw']:.4f} = "
         f"{qb['ratio_median_raw']:.2f}, p90 {qb['pred_p90_raw']:.4f}/{qb['obs_p90_raw']:.4f} = {qb['ratio_p90_raw']:.2f} "
         f"-> within a factor of 2: {'yes' if qb['within_2x_unfloored'] else 'NO'}.")  # fmt: skip
    note(f"- (2) fraction >= 1 mW m^-2 predicted {qb['pred_frac_ge1']:.2%} vs observed {qb['obs_frac_ge1']:.2%} -> "
         f"{'pass' if qb['pass_2'] else 'FAIL'}.")  # fmt: skip
    note(f"- (3) storm-only cells tested {qb['storm_only_cells_tested']}, max median prediction "
         f"{qb['storm_only_max_median']:.3f} mW m^-2, failing {qb['storm_only_cells_failing']} -> "
         f"{'pass' if qb['pass_3'] else 'FAIL'}.")  # fmt: skip
    note("\n**The 5 cells that failed criterion 3 before the deviation: predicted vs observed quiet-time flux "
         "(mW m^-2, weighted).** `probe_median_pred`: quiet test rows moved into the cell (criterion-3 method). "
         "`test_*`: actual quiet bins in the cell in the test period (out of sample). `all_years_*`: observed quiet "
         "bins in the cell, all years (observations only).\n")  # fmt: skip
    note(R["flagged"].round(4).to_markdown(index=False))
    note("\n**Top 12 features (LightGBM gain share):**\n")
    note((R["imp"] / R["imp"].sum()).head(12).round(3).to_frame("gain_share").to_markdown())


if RUN_FLUX:
    need = [*F.FLUX_FEATURES, "time", "pass_key", "weight", "stratum", "log_eflux", "log_eavg", "aurora",
            "storm_only_cell", "cut_regime", "mlat", "mlt"]  # fmt: skip
    ff = pd.concat(
        [
            pd.read_parquet(p, columns=need)
            for p in sorted((PROC / "features_flux").glob("year=*.parquet"))
        ],
        ignore_index=True,
    )
    ff["sat"] = ff.sat.astype("category")
    ff["stratum"] = ff.stratum.astype("category")
    ff["cut_regime"] = ff.cut_regime.astype("category")
    if SMOKE:
        keep_p = pd.Series(ff.pass_key.unique()).sample(frac=0.02, random_state=0)
        ff = ff[ff.pass_key.isin(keep_p)].reset_index(drop=True)
    RMAP = pd.read_parquet(PROC / "dmsp_retention_map.parquet")
    note(
        f"- Flux table: {len(ff):,} bins, {ff.pass_key.nunique():,} passes, {len(XCOLS)} features."
    )
    FLUX = {split: run_flux_split(split, ff, RMAP) for split in ("flux_A", "flux_B")}
    for split, R in FLUX.items():
        flux_report(split, R)
    num = {split: {"metrics": R["tab"].to_dict("records"), "coverage": R["cov"].to_dict("records"),
                   "kp_levels": R["levels"].to_dict("records"), "eavg": R["etab"].to_dict("records"),
                   "quiet_band": R["qb"], "flagged_cells": R["flagged"].to_dict("records")}
           for split, R in FLUX.items()}  # fmt: skip
    summ = {split: {"best": R["tab"][R["tab"].sat == "all"].set_index("model").rmse.idxmin(),
                    "qb_pass": R["qb"]["pass"]} for split, R in FLUX.items()}  # fmt: skip
    with open(MOD / "gate2_flux.pkl", "wb") as fh:
        pickle.dump({"report": REPORT.copy(), "num": num, "summary": summ}, fh)
    del ff

# %% [markdown]
# ## (b) Kp and Dst forecasts
# Issue times are hourly. 1-h targets: the hour [t, t+1 h). Day targets: max Kp / min Dst over
# [t + 24(k-1) h, t + 24k h). Persistence: last completed Kp interval / Dst hour (1 h), last
# 24 h max Kp / min Dst (days). 27-day recurrence: the same window one solar rotation earlier.

# %%
if RUN_KPDST:
    REPORT.clear()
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
    RECUR = {
        t: h[t].reindex(KD.time - pd.Timedelta(hours=648)).to_numpy() for t in TARGETS if "_d" in t
    }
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

    KROWS, KCOV, KLEV = [], [], []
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
            mdl = M.lgb_fit(trd[KX], trd[tgt].to_numpy(), None, cv["best_rounds"],
                            {"num_leaves": 63, "min_data_in_leaf": 100})  # fmt: skip
            mdl.save_model(str(MOD / f"kpdst_{tgt}_lgb.txt"))
            mlp, _ = M.train_mlp(trd[KX].to_numpy(dtype="float32"), trd[tgt].to_numpy(), epochs=6)
            cqr = M.CQR(alpha=0.1).fit(fitd[KX], fitd[tgt].to_numpy(), None, cv["best_rounds"])
            cqr.calibrate(cald[KX], cald[tgt].to_numpy(), groups=M.kp_level(cald.kp_last), n_groups=NLEV,
                          min_n=200)  # fmt: skip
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
            lev = M.kp_level(ted.kp_last)
            lo_p, hi_p = cqr.predict(ted[KX])
            lo_k, hi_k = cqr.predict(ted[KX], groups=lev)
            grp = {"all": np.ones(len(y), bool), "events": ev}
            grp |= {f"kp_last {M.KP_LEVEL_NAMES[k]}": lev == k for k in range(NLEV)}
            c = coverage_rows(y, lo_p, hi_p, lo_k, hi_k, None, grp).assign(target=tgt)
            KCOV.append(c)
            KLEV.append(level_info(cqr).assign(target=tgt))
            mlflow.log_params({"target": tgt, "rounds": cv["best_rounds"]})
            mlflow.log_metrics(
                {
                    "cqr_coverage": c.coverage_pooled.iloc[0],
                    "cqr_kp_coverage": c.coverage_kp_binned.iloc[0],
                }
            )
        print(tgt, "done", elapsed())

    KT = pd.DataFrame(KROWS)
    KC = pd.concat(KCOV, ignore_index=True)
    KL = pd.concat(KLEV, ignore_index=True)
    for tgt in TARGETS:
        note(f"\n**{tgt}** ({F.KPDST_TARGETS[tgt]}), test cycle 25:\n")
        note(KT[KT.target == tgt].drop(columns="target").round(3).to_markdown(index=False))
    note("\n**90% conformal intervals (CQR), Kp-binned q per target (calibration block):**\n")
    note(KL[["target", "level", "n_cal", "levels_used", "q"]].round(3).to_markdown(index=False))
    note(
        "\n**Test coverage (target 0.90), pooled vs Kp-binned; events = Kp >= 5- or Dst <= -50 nT:**\n"
    )
    note(
        KC[["target", *[c for c in KC.columns if c != "target"]]].round(3).to_markdown(index=False)
    )
    with open(MOD / "gate2_kpdst.pkl", "wb") as fh:
        pickle.dump({"report": REPORT.copy(),
                     "num": {"metrics": KT.to_dict("records"), "coverage": KC.to_dict("records"),
                             "kp_levels": KL.to_dict("records")}}, fh)  # fmt: skip

# %% [markdown]
# ## Write the gate 2 report
# Merges the saved section results (whichever have been run) and the original, pre-deviation
# split A quiet-band result (`reports/gate2_original_split_A.json`).

# %%
parts = {}
for name in ("flux", "kpdst"):
    p = MOD / f"gate2_{name}.pkl"
    if p.exists():
        with open(p, "rb") as fh:
            parts[name] = pickle.load(fh)
oq = ORIG["quiet_band"]
orig = [
    "\n### Original split A quiet-band result (before the deviation)\n",
    "Retention map as approved 2026-11-25: r undefined (fewer than 50 G2+ bins) counted as storm-only at every "
    "latitude. Model `models/eval/original_split_A/`.",
    f"- (1) median pred/obs {oq['pred_median']:.3f}/{oq['obs_median']:.3f}, p90 {oq['pred_p90']:.3f}/{oq['obs_p90']:.3f} "
    f"-> {'pass' if oq['pass_1'] else 'FAIL'}; (2) {oq['pred_frac_ge1']:.2%} vs {oq['obs_frac_ge1']:.2%} -> "
    f"{'pass' if oq['pass_2'] else 'FAIL'}; (3) {oq['storm_only_cells_tested']} storm-only cells tested, max median "
    f"{oq['storm_only_max_median']:.3f} mW m^-2, failing {oq['storm_only_cells_failing']} "
    f"({', '.join(ORIG['failing_cells'])}) -> {'pass' if oq['pass_3'] else 'FAIL'}. Overall: "
    f"{'PASS' if oq['pass'] else 'FAIL'}.",
    "- All 5 failing cells are at 67-69 deg AACGM, 00-02 MLT (quiet auroral oval), sparsely sampled by DMSP; the "
    "old cut cannot reach above 61.9 deg (notebook 02). User-approved deviation 2026-11-26: r = 1 at |AACGM| >= 62.",
]  # fmt: skip
summary = ["## Summary", ""]
if "flux" in parts:
    s = parts["flux"]["summary"]
    summary += [
        f"- Flux, lowest weighted test RMSE: split A -> {s['flux_A']['best']}, split B -> {s['flux_B']['best']}.",
        f"- Quiet-band check after the deviation: split A {'PASS' if s['flux_A']['qb_pass'] else 'FAIL'}, "
        f"split B {'PASS' if s['flux_B']['qb_pass'] else 'FAIL'}. Before the deviation: split A "
        f"{'PASS' if oq['pass'] else 'FAIL'} (criterion 3; see below).",
    ]  # fmt: skip
else:
    summary.append("- Flux section not run yet.")
if "kpdst" not in parts:
    summary.append("- Kp/Dst section not run yet.")
summary += [
    "- Aurora colour is not a model output here; it is a physics-derived estimate from predicted flux and "
    "mean energy (notebook 06), with no ground truth.",
    "- Flux feature table thinned to one 10-s bin per minute (notebook 03; proposed at gate 2).",
    "- Models in `models/eval/`; runs in MLflow experiment `aurora-gate2` (`mlruns/mlflow.db`).",
    "",
]
body = (
    (parts["flux"]["report"] if "flux" in parts else [])
    + orig
    + (parts["kpdst"]["report"] if "kpdst" in parts else [])
)
REPORT_DIR = MOD if SMOKE else ROOT / "reports"
(REPORT_DIR / "gate2_04.md").write_text(
    "# Gate 2 - supervised models (notebook 04)\n\nGenerated by `notebooks/04_supervised_models`. All DMSP fits "
    "and metrics are weighted (stratum x 1/r). Flux in log10 mW m^-2, mean energy in log10 keV.\n\n"
    + "\n".join(summary) + "\n".join(body) + "\n",
    encoding="utf-8",
)  # fmt: skip
(REPORT_DIR / "gate2_numbers.json").write_text(
    json.dumps({k: v["num"] for k, v in parts.items()} | {"original_split_A": ORIG["quiet_band"]},
               indent=1, default=str),
    encoding="utf-8",
)  # fmt: skip
print("\n".join(summary))
