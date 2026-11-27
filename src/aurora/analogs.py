"""Unsupervised tools: EOF/PCA of oval maps and solar-wind regime clustering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class EOF:
    """Area-weighted EOF decomposition of maps (n_samples x n_points).

    Maps are centred on their mean and each point is weighted by sqrt(cos(MLat)) so that
    variance is proportional to area. `modes` are returned unweighted (map units per unit PC);
    PCs are standardised to unit variance, so a mode map shows a 1-sigma anomaly.
    """

    mean: np.ndarray
    modes: np.ndarray  # (n_modes, n_points)
    pcs: np.ndarray  # (n_samples, n_modes)
    var_frac: np.ndarray  # fraction of total weighted variance per mode
    w: np.ndarray

    @classmethod
    def fit(cls, maps: np.ndarray, mlat: np.ndarray, n_modes: int = 6) -> EOF:
        x = np.asarray(maps, dtype="float64")
        mean = np.nanmean(x, axis=0)
        a = np.nan_to_num(x - mean)
        w = np.sqrt(np.cos(np.deg2rad(np.abs(np.asarray(mlat, float)))))
        u, s, vt = np.linalg.svd(a * w, full_matrices=False)
        var = s**2 / np.sum(s**2)
        k = n_modes
        sd = s[:k] / np.sqrt(max(len(x) - 1, 1))
        pcs = u[:, :k] * np.sqrt(max(len(x) - 1, 1))
        modes = vt[:k] * sd[:, None] / w
        return cls(mean=mean, modes=modes, pcs=pcs, var_frac=var[:k], w=w)

    def project(self, maps: np.ndarray) -> np.ndarray:
        """Standardised PCs of new maps."""
        a = np.nan_to_num(np.asarray(maps, float) - self.mean) * self.w
        mw = self.modes * self.w
        return a @ mw.T / np.sum(mw**2, axis=1)

    def reconstruct(self, pcs: np.ndarray) -> np.ndarray:
        return self.mean + np.asarray(pcs) @ self.modes


def standardize(df: pd.DataFrame) -> tuple[np.ndarray, pd.Series, pd.Series]:
    """Z-scores of the columns (NaN rows must be removed first); returns X, means, stds."""
    mu, sd = df.mean(), df.std().replace(0, 1)
    return ((df - mu) / sd).to_numpy(dtype="float64"), mu, sd


def kmeans_select(
    X: np.ndarray, ks: range = range(2, 9), sample: int = 20_000, seed: int = 0
) -> tuple[int, pd.DataFrame]:
    """Choose k for k-means by silhouette score on a random sample. Returns best k and the
    score table (k, silhouette, inertia)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(sample, len(X)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=seed).fit(X)
        rows.append((k, silhouette_score(X[idx], km.labels_[idx]), km.inertia_))
    tab = pd.DataFrame(rows, columns=["k", "silhouette", "inertia"])
    return int(tab.loc[tab.silhouette.idxmax(), "k"]), tab


def relabel_by(labels: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Renumber cluster labels 0..k-1 in increasing order of the mean `score` per cluster
    (noise label -1 is kept)."""
    lab = np.asarray(labels)
    ks = [k for k in np.unique(lab) if k >= 0]
    order = sorted(ks, key=lambda k: np.nanmean(np.asarray(score)[lab == k]))
    mapping = {k: i for i, k in enumerate(order)}
    return np.array([mapping.get(k, -1) for k in lab])


def weighted_spearman(a, b, w=None) -> float:
    """Spearman rank correlation with sample weights (ranks unweighted, moments weighted);
    rows with NaN in a, b or w are dropped."""
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    w = pd.Series(np.ones(len(a)) if w is None else np.asarray(w, float))
    ok = a.notna() & b.notna() & w.notna() & (w > 0)
    if ok.sum() < 3:
        return float("nan")
    ra, rb, ww = a[ok].rank().to_numpy(), b[ok].rank().to_numpy(), w[ok].to_numpy()
    ma, mb = np.average(ra, weights=ww), np.average(rb, weights=ww)
    cov = np.average((ra - ma) * (rb - mb), weights=ww)
    return float(
        cov
        / np.sqrt(np.average((ra - ma) ** 2, weights=ww) * np.average((rb - mb) ** 2, weights=ww))
    )


# --------------------------------------------------------------------------------------
# Minimal analog storm library (chatbot tool `find_analog_storms`)
# --------------------------------------------------------------------------------------
ANALOG_FEATURES = [
    "bz_mean_6h",
    "bz_min_6h",
    "newell_mean_6h",
    "newell_mean_24h",
    "v_mean_6h",
    "n_mean_6h",
    "pdyn_max_24h",
    "b_max_24h",
    "kp_max_24h",
    "dst_last",
]  # pre-onset conditions the live system has (hourly solar wind <= 24 h, Kp, Dst)
STORM_COLS = [
    "start",
    "end",
    "duration_h",
    "peak_kp",
    "min_dst_nt",
    "g_level",
    "dst_class",
    "cycle",
]


@dataclass
class AnalogLibrary:
    """Past storms described by the conditions at their onset hour.

    For each storm in the catalog, the vector is `ANALOG_FEATURES` at issue time = storm start
    (hours that ended at or before the start, so nothing from the storm itself beyond the onset
    hour). Features are standardised with the library's mean and std; similarity is Euclidean
    distance in that space. Storms with any missing feature are left out.
    """

    storms: pd.DataFrame  # STORM_COLS + ANALOG_FEATURES
    mean: pd.Series
    std: pd.Series

    @classmethod
    def build(cls, catalog: pd.DataFrame, hourly: pd.DataFrame) -> AnalogLibrary:
        """`catalog`: storm catalog (notebook 02); `hourly`: Kp/Dst feature table with `time`."""
        h = hourly.set_index("time")[ANALOG_FEATURES]
        x = h.reindex(pd.DatetimeIndex(catalog["start"])).reset_index(drop=True)
        s = pd.concat([catalog[STORM_COLS].reset_index(drop=True), x], axis=1).dropna(
            subset=ANALOG_FEATURES
        )
        s = s.reset_index(drop=True)
        return cls(storms=s, mean=s[ANALOG_FEATURES].mean(), std=s[ANALOG_FEATURES].std())

    def query(self, conditions: dict, k: int = 5) -> pd.DataFrame:
        """The `k` storms whose onset conditions are closest to `conditions` (feature -> value;
        missing features are ignored in the distance). Adds `distance` and `n_features`."""
        use = [c for c in ANALOG_FEATURES if conditions.get(c) is not None]
        if not use:
            raise ValueError("no analog features given")
        q = (pd.Series({c: float(conditions[c]) for c in use}) - self.mean[use]) / self.std[use]
        z = (self.storms[use] - self.mean[use]) / self.std[use]
        d = np.sqrt(((z - q) ** 2).sum(axis=1) / len(use))
        out = self.storms.assign(distance=d, n_features=len(use))
        return out.nsmallest(k, "distance").reset_index(drop=True)

    def save(self, path) -> None:
        """Parquet with the storms; mean/std are recomputed on load (same rows)."""
        self.storms.to_parquet(path, index=False)

    @classmethod
    def load(cls, path) -> AnalogLibrary:
        s = pd.read_parquet(path)
        return cls(storms=s, mean=s[ANALOG_FEATURES].mean(), std=s[ANALOG_FEATURES].std())
