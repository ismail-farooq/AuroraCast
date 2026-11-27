"""Models, baselines, metrics and conformal intervals (notebook 04, serving).

DMSP rule (CLAUDE.md 2026-11-25): every DMSP fit passes `sample_weight=weight` and every DMSP
metric is weighted. The helpers here take an optional weight array and use it everywhere
(metrics, quantiles, conformal scores). Kp/Dst rows are hourly and unweighted (w = None).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from aurora.cleaning import weighted_quantile


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def _w(w: np.ndarray | pd.Series | None, n: int) -> np.ndarray:
    return np.ones(n) if w is None else np.asarray(w, dtype=float)


def regression_metrics(y, pred, w=None) -> dict[str, float]:
    """Weighted RMSE, MAE, bias (pred - y) and R^2. NaN targets/predictions are skipped."""
    y, p = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    w = _w(w, len(y))
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(w) & (w > 0)
    y, p, w = y[ok], p[ok], w[ok]
    if not len(y):
        return {"n": 0, "rmse": np.nan, "mae": np.nan, "bias": np.nan, "r2": np.nan}
    e = p - y
    ybar = np.average(y, weights=w)
    sst = np.average((y - ybar) ** 2, weights=w)
    return {
        "n": int(len(y)),
        "rmse": float(np.sqrt(np.average(e**2, weights=w))),
        "mae": float(np.average(np.abs(e), weights=w)),
        "bias": float(np.average(e, weights=w)),
        "r2": float(1 - np.average(e**2, weights=w) / sst) if sst > 0 else np.nan,
    }


def event_metrics(event, score, threshold: float, w=None) -> dict[str, float]:
    """Weighted skill for a binary event predicted as score >= threshold.

    TSS = POD - POFD; HSS (Heidke) from the weighted contingency table; PR-AUC = weighted
    average precision of the continuous score; plus POD, FAR and event rate.
    """
    o = np.asarray(event, dtype=bool)
    s = np.asarray(score, dtype=float)
    w = _w(w, len(o))
    ok = np.isfinite(s) & np.isfinite(w) & (w > 0)
    o, s, w = o[ok], s[ok], w[ok]
    f = s >= threshold
    a = w[f & o].sum()  # hits
    b = w[f & ~o].sum()  # false alarms
    c = w[~f & o].sum()  # misses
    d = w[~f & ~o].sum()  # correct negatives
    n = a + b + c + d
    pod = a / (a + c) if a + c else np.nan
    pofd = b / (b + d) if b + d else np.nan
    far = b / (a + b) if a + b else np.nan
    exp = ((a + c) * (a + b) + (b + d) * (c + d)) / n if n else np.nan
    hss = (a + d - exp) / (n - exp) if n and n != exp else np.nan
    return {
        "event_rate": float((a + c) / n) if n else np.nan,
        "pod": float(pod),
        "far": float(far),
        "tss": float(pod - pofd),
        "hss": float(hss),
        "pr_auc": average_precision(o, s, w),
    }


def average_precision(event, score, w=None) -> float:
    """Weighted average precision (area under the precision-recall curve, step-wise)."""
    o = np.asarray(event, dtype=bool)
    s = np.asarray(score, dtype=float)
    w = _w(w, len(o))
    if not o.any():
        return float("nan")
    idx = np.argsort(-s, kind="mergesort")
    o, s, w = o[idx], s[idx], w[idx]
    tp = np.cumsum(w * o)
    fp = np.cumsum(w * ~o)
    # evaluate at the last index of each distinct score (ties form one threshold)
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp, fp = tp[last], fp[last]
    prec = tp / (tp + fp)
    rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def interval_coverage(y, lo, hi, w=None) -> dict[str, float]:
    """Weighted share of y inside [lo, hi] and mean interval width."""
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y, lo, hi))
    w = _w(w, len(y))
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi) & (w > 0)
    if not ok.any():
        return {"coverage": np.nan, "width": np.nan, "n": 0}
    inside = (y[ok] >= lo[ok]) & (y[ok] <= hi[ok])
    return {
        "coverage": float(np.average(inside, weights=w[ok])),
        "width": float(np.average(hi[ok] - lo[ok], weights=w[ok])),
        "n": int(ok.sum()),
    }


# --------------------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------------------
KP_BINS = [-0.01, 1, 2, 3, 4, 5, 6, 7, 10]


@dataclass
class Climatology:
    """Kp-binned statistical oval (Hardy et al. 1985 style): weighted mean of the target per
    |MLat| (1 deg), MLT (1 h) and Kp bin, from training rows only. Empty cells fall back to the
    (MLat, MLT) mean, then the global mean."""

    target: str = "log_eflux"
    table: pd.Series = field(default_factory=pd.Series)
    coarse: pd.Series = field(default_factory=pd.Series)
    overall: float = float("nan")

    @staticmethod
    def _keys(df: pd.DataFrame) -> pd.DataFrame:
        mlt = np.mod(np.degrees(np.arctan2(df["mlt_sin"], df["mlt_cos"])) / 15.0, 24)
        return pd.DataFrame(
            {
                "mb": np.floor(df["abs_mlat"]).astype(int).to_numpy(),
                "tb": np.floor(mlt).astype(int).to_numpy() % 24,
                "kb": pd.cut(df["kp_last"], KP_BINS, labels=False).fillna(1).astype(int).to_numpy(),
            }
        )

    def fit(self, df: pd.DataFrame, w=None) -> Climatology:
        k = self._keys(df)
        y = df[self.target].to_numpy(dtype=float)
        ww = _w(w, len(df))
        ok = np.isfinite(y)
        k, y, ww = k[ok], y[ok], ww[ok]
        k["yw"], k["w"] = y * ww, ww
        g = k.groupby(["mb", "tb", "kb"])[["yw", "w"]].sum()
        self.table = g.yw / g.w
        g2 = k.groupby(["mb", "tb"])[["yw", "w"]].sum()
        self.coarse = g2.yw / g2.w
        self.overall = float(k.yw.sum() / k.w.sum())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        k = self._keys(df)
        p = self.table.reindex(pd.MultiIndex.from_frame(k)).to_numpy()
        c = self.coarse.reindex(pd.MultiIndex.from_frame(k[["mb", "tb"]])).to_numpy()
        p = np.where(np.isfinite(p), p, c)
        return np.where(np.isfinite(p), p, self.overall)


# --------------------------------------------------------------------------------------
# LightGBM with grouped CV and conformalized quantile regression
# --------------------------------------------------------------------------------------
LGB_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.08,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 0,
}


def lgb_grouped_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    w=None,
    params: dict | None = None,
    n_splits: int = 5,
    max_rounds: int = 2000,
    categorical: list[str] | None = None,
) -> dict:
    """GroupKFold CV with early stopping. Returns best rounds per fold, the median, and the
    weighted out-of-fold metrics (rows of one group never appear in both train and validation)."""
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    params = {**LGB_PARAMS, **(params or {})}
    w = _w(w, len(y))
    oof = np.full(len(y), np.nan)
    rounds = []
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        dtr = lgb.Dataset(
            X.iloc[tr], y[tr], weight=w[tr], categorical_feature=categorical or "auto"
        )
        dva = lgb.Dataset(X.iloc[va], y[va], weight=w[va], reference=dtr)
        m = lgb.train(
            params, dtr, max_rounds, valid_sets=[dva],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )  # fmt: skip
        rounds.append(m.best_iteration)
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
    return {
        "rounds": rounds,
        "best_rounds": int(np.median(rounds)),
        "oof": oof,
        "cv_metrics": regression_metrics(y, oof, w),
    }


def lgb_fit(X, y, w=None, rounds: int = 500, params: dict | None = None, categorical=None):
    """Fit one LightGBM booster with sample weights."""
    import lightgbm as lgb

    params = {**LGB_PARAMS, **(params or {})}
    d = lgb.Dataset(X, y, weight=_w(w, len(y)), categorical_feature=categorical or "auto")
    return lgb.train(params, d, rounds)


@dataclass
class CQR:
    """Conformalized quantile regression (Romano et al. 2019), split conformal, weighted.

    Lower/upper LightGBM quantile models are fit on the fit block; the conformity score
    E = max(lo - y, y - hi) is computed on the (later, time-ordered) calibration block and its
    weighted (1 - alpha) quantile q widens both ends: [lo - q, hi + q].
    """

    alpha: float = 0.1
    lo_model: object = None
    hi_model: object = None
    q: float = float("nan")

    def fit(self, X, y, w=None, rounds: int = 500, categorical=None) -> CQR:
        self.lo_model = lgb_fit(X, y, w, rounds, {"objective": "quantile", "alpha": self.alpha / 2},
                                categorical)  # fmt: skip
        self.hi_model = lgb_fit(X, y, w, rounds, {"objective": "quantile", "alpha": 1 - self.alpha / 2},
                                categorical)  # fmt: skip
        return self

    def raw(self, X) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.lo_model.predict(X), self.hi_model.predict(X)
        return np.minimum(lo, hi), np.maximum(lo, hi)

    q_groups: dict | None = None
    group_info: pd.DataFrame | None = None

    def calibrate(self, X, y, w=None, groups=None, n_groups: int = 0, min_n: int = 500) -> CQR:
        """Pooled q, and with `groups` (integer levels 0..n_groups-1, e.g. `kp_level`) one q per
        level (Mondrian / group-conditional conformal). A level with fewer than `min_n`
        calibration rows is pooled with the adjacent lower levels (then higher ones) until it
        has `min_n`; `group_info` lists the levels used for each q."""
        lo, hi = self.raw(X)
        y = np.asarray(y, dtype=float)
        s = np.maximum(lo - y, y - hi)
        w = _w(w, len(s))
        self.q = conformal_quantile(s, w, self.alpha)
        if groups is None:
            return self
        g = np.asarray(groups)
        cnt = np.array([(g == k).sum() for k in range(n_groups)])
        self.q_groups, rows = {}, []
        for k in range(n_groups):
            use = [k]
            order = list(range(k - 1, -1, -1)) + list(range(k + 1, n_groups))
            while cnt[use].sum() < min_n and order:
                use.append(order.pop(0))
            m = np.isin(g, use)
            qk = conformal_quantile(s[m], w[m], self.alpha) if m.any() else self.q
            self.q_groups[k] = qk
            rows.append({"level": k, "n_cal": int(cnt[k]), "levels_used": sorted(use), "q": qk})
        self.group_info = pd.DataFrame(rows)
        return self

    def save(self, prefix: str | Path) -> None:
        """Write `<prefix>_lo.txt`, `<prefix>_hi.txt` (LightGBM boosters) and `<prefix>.json`
        (alpha, pooled q, per-level q and the levels used)."""
        p = Path(prefix)
        self.lo_model.save_model(str(p.with_name(p.name + "_lo.txt")))
        self.hi_model.save_model(str(p.with_name(p.name + "_hi.txt")))
        meta = {"alpha": self.alpha, "q": self.q,
                "q_groups": {str(k): v for k, v in (self.q_groups or {}).items()},
                "group_info": None if self.group_info is None
                else self.group_info.to_dict("records")}  # fmt: skip
        p.with_name(p.name + ".json").write_text(json.dumps(meta, indent=1, default=str) + "\n")

    @classmethod
    def load(cls, prefix: str | Path) -> CQR:
        """Inverse of `save`."""
        import lightgbm as lgb

        p = Path(prefix)
        meta = json.loads(p.with_name(p.name + ".json").read_text())
        c = cls(alpha=meta["alpha"], q=meta["q"])
        c.lo_model = lgb.Booster(model_file=str(p.with_name(p.name + "_lo.txt")))
        c.hi_model = lgb.Booster(model_file=str(p.with_name(p.name + "_hi.txt")))
        c.q_groups = {int(k): v for k, v in meta["q_groups"].items()} or None
        c.group_info = pd.DataFrame(meta["group_info"]) if meta["group_info"] else None
        return c

    def predict(self, X, groups=None) -> tuple[np.ndarray, np.ndarray]:
        """Interval [lo - q, hi + q]; per-level q when `groups` is given and levels are fitted."""
        lo, hi = self.raw(X)
        if groups is None or not self.q_groups:
            return lo - self.q, hi + self.q
        q = np.array([self.q_groups.get(int(k), self.q) for k in np.asarray(groups)])
        return lo - q, hi + q


# Activity levels from the last completed 3-h Kp (available at serving time). Edges in Kp
# units: 0-2+, 3- to 3+, 4- to 4+, G1 (5-..5+), G2 (6-..6+), G3+ (>= 7-).
KP_LEVEL_EDGES = (8 / 3, 11 / 3, 14 / 3, 17 / 3, 20 / 3)
KP_LEVEL_NAMES = ("Kp 0-2+", "Kp 3-3+", "Kp 4-4+", "G1", "G2", "G3+")


def kp_level(kp) -> np.ndarray:
    """Integer activity level 0..5 of Kp values (`KP_LEVEL_NAMES`); NaN Kp -> level 0."""
    k = np.nan_to_num(np.asarray(kp, dtype=float), nan=0.0)
    return np.searchsorted(np.array(KP_LEVEL_EDGES) - 1e-6, k, side="right")


def conformal_quantile(scores, w=None, alpha: float = 0.1) -> float:
    """Weighted split-conformal quantile: the (1 - alpha)(1 + 1/n) quantile of the scores."""
    s = np.asarray(scores, dtype=float)
    w = _w(w, len(s))
    ok = np.isfinite(s) & np.isfinite(w) & (w > 0)
    n = ok.sum()
    level = min(1.0, (1 - alpha) * (1 + 1 / max(n, 1)))
    return weighted_quantile(s[ok], w[ok], level)


# --------------------------------------------------------------------------------------
# Quiet-band check (CLAUDE.md 2026-11-25)
# --------------------------------------------------------------------------------------
QUIET_BAND = (45.0, 57.0)
QUIET_FLOOR = 0.05  # mW m^-2
QUIET_HIGH = 1.0  # mW m^-2


def quiet_mask(df: pd.DataFrame) -> np.ndarray:
    """Quiet solar wind: Kp <= 2, 30-min mean Bz > -2 nT, 30-min mean V < 450 km/s."""
    return (
        (df["kp_last"] <= 2.0) & (df["bz_mean_30"] > -2.0) & (df["v_mean_30"] < 450.0)
    ).to_numpy()


def quiet_band_check(
    obs_log: np.ndarray, pred_log: np.ndarray, w: np.ndarray, storm_only_pred_log: pd.Series
) -> dict:
    """Pass/fail for the quiet-band criteria.

    obs_log / pred_log / w: quiet bins at 45-57 deg in covered (non-storm-only) cells, log10
    flux. storm_only_pred_log: predicted log10 flux for quiet-time rows placed in storm-only
    cells, indexed by cell (one value per row; the median per cell is tested).
    (1) weighted median and p90 of predicted flux within a factor of 2 of observed (values
        below 0.05 mW m^-2 raised to 0.05 first);
    (2) weighted fraction predicted >= 1 mW m^-2 <= observed fraction + 1 percentage point;
    (3) no storm-only cell with median predicted flux >= 0.3 mW m^-2.
    """
    o = np.maximum(10.0 ** np.asarray(obs_log, dtype=float), QUIET_FLOOR)
    p = np.maximum(10.0 ** np.asarray(pred_log, dtype=float), QUIET_FLOOR)
    w = np.asarray(w, dtype=float)
    res = {"n_bins": int(len(o))}
    for name, q in (("median", 0.5), ("p90", 0.9)):
        qo, qp = weighted_quantile(o, w, q), weighted_quantile(p, w, q)
        res[f"obs_{name}"], res[f"pred_{name}"] = qo, qp
        res[f"ratio_{name}"] = qp / qo
    fo = float(np.average(10.0 ** np.asarray(obs_log) >= QUIET_HIGH, weights=w))
    fp = float(np.average(10.0 ** np.asarray(pred_log) >= QUIET_HIGH, weights=w))
    res["obs_frac_ge1"], res["pred_frac_ge1"] = fo, fp
    # the same statistics without the 0.05 floor (reported only; pass_1 uses the floor)
    o_raw, p_raw = (
        10.0 ** np.asarray(obs_log, dtype=float),
        10.0 ** np.asarray(pred_log, dtype=float),
    )
    for name, q in (("median", 0.5), ("p90", 0.9)):
        qo, qp = weighted_quantile(o_raw, w, q), weighted_quantile(p_raw, w, q)
        res[f"obs_{name}_raw"], res[f"pred_{name}_raw"] = qo, qp
        res[f"ratio_{name}_raw"] = qp / qo
    res["within_2x_unfloored"] = bool(
        all(0.5 <= res[f"ratio_{k}_raw"] <= 2.0 for k in ("median", "p90"))
    )
    med = (
        (10.0**storm_only_pred_log)
        .groupby(level=list(range(storm_only_pred_log.index.nlevels)))
        .median()
    )
    res["storm_only_cells_tested"] = int(len(med))
    res["storm_only_max_median"] = float(med.max()) if len(med) else float("nan")
    res["storm_only_cells_failing"] = int((med >= 0.3).sum())
    res["pass_1"] = bool(all(0.5 <= res[f"ratio_{k}"] <= 2.0 for k in ("median", "p90")))
    res["pass_2"] = bool(fp <= fo + 0.01)
    res["pass_3"] = bool(res["storm_only_cells_failing"] == 0)
    res["pass"] = res["pass_1"] and res["pass_2"] and res["pass_3"]
    return res


# --------------------------------------------------------------------------------------
# Small neural networks (torch, CPU)
# --------------------------------------------------------------------------------------
@dataclass
class Standardizer:
    """Column means/stds from training rows; NaN -> 0 after scaling, plus a missing flag."""

    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> Standardizer:
        self.mean = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        self.std = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.std
        miss = np.isnan(Z)
        return np.concatenate([np.nan_to_num(Z), miss.astype(float)], axis=1).astype("float32")


def train_mlp(
    X: np.ndarray, y: np.ndarray, w=None, hidden: tuple[int, ...] = (128, 64), epochs: int = 6,
    batch: int = 4096, lr: float = 2e-3, seed: int = 0,
):  # fmt: skip
    """Weighted-MSE multilayer perceptron. Returns (predict function, Standardizer)."""
    import torch

    torch.manual_seed(seed)
    sc = Standardizer().fit(X)
    Z = torch.from_numpy(sc.transform(X))
    t = torch.from_numpy(np.asarray(y, dtype="float32"))
    ww = _w(w, len(y))
    wt = torch.from_numpy((ww / ww.mean()).astype("float32"))
    layers, d = [], Z.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU()]
        d = h
    net = torch.nn.Sequential(*layers, torch.nn.Linear(d, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(t), generator=g).split(batch):
            opt.zero_grad()
            loss = (wt[idx] * (net(Z[idx]).squeeze(1) - t[idx]) ** 2).mean()
            loss.backward()
            opt.step()
    net.eval()

    def predict(Xn: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = [net(torch.from_numpy(sc.transform(Xn[i : i + 200_000]))).squeeze(1).numpy()
                   for i in range(0, len(Xn), 200_000)]  # fmt: skip
        return np.concatenate(out) if out else np.array([])

    return predict, sc


def sequences(frame: np.ndarray, ends: np.ndarray, length: int) -> np.ndarray:
    """Windows frame[end - length + 1 : end + 1] for each row index in `ends` (rows before the
    start are NaN). Shape (len(ends), length, n_cols)."""
    pad = np.full((length - 1, frame.shape[1]), np.nan, dtype=frame.dtype)
    f = np.concatenate([pad, frame])
    idx = ends[:, None] + np.arange(length)[None, :]
    return f[idx]


def train_lstm(
    seq: np.ndarray, Y: np.ndarray, hidden: int = 64, epochs: int = 4, batch: int = 1024,
    lr: float = 2e-3, seed: int = 0,
):  # fmt: skip
    """Multi-output LSTM regressor on (n, length, features) sequences; NaN targets are masked.

    Inputs are standardised per feature (stats from training rows; NaN -> 0 plus missing flag).
    Targets are standardised per column. Returns a predict function for new sequences.
    """
    import torch

    torch.manual_seed(seed)
    n, L, k = seq.shape
    sc = Standardizer().fit(seq.reshape(-1, k))
    ym, ys = np.nanmean(Y, axis=0), np.nanstd(Y, axis=0)
    ys = np.where(ys > 0, ys, 1.0)

    def enc(s: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(sc.transform(s.reshape(-1, k)).reshape(len(s), L, 2 * k))

    T = torch.from_numpy(((Y - ym) / ys).astype("float32"))
    mask = ~torch.isnan(T)
    T = torch.nan_to_num(T)

    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = torch.nn.LSTM(2 * k, hidden, batch_first=True)
            self.head = torch.nn.Linear(hidden, Y.shape[1])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            o, _ = self.lstm(x)
            return self.head(o[:, -1])

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(n, generator=g).split(batch):
            xb = enc(seq[idx.numpy()])
            opt.zero_grad()
            err = (net(xb) - T[idx]) ** 2
            loss = (err * mask[idx]).sum() / mask[idx].sum().clamp(min=1)
            loss.backward()
            opt.step()
    net.eval()

    def predict(s: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = [net(enc(s[i : i + 20_000])).numpy() for i in range(0, len(s), 20_000)]
        return np.concatenate(out) * ys + ym

    return predict
