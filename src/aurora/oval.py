"""Auroral oval tools: model maps on an MLat x MLT grid and equatorward boundaries.

Boundary definition (used for observed DMSP passes and for model predictions along the same
tracks, so the two are directly comparable): along one leg of a pass (poleward or equatorward
half of a high-latitude crossing), the equatorward boundary is the lowest |AACGM MLat| at which
electron energy flux is >= `threshold` for at least `min_run` consecutive 10-s bins. If the
lowest bin of the leg is already in such a run, the boundary may lie below the data and the
leg is flagged `censored`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aurora import features as F

BOUNDARY_THRESHOLD = 0.25  # mW m^-2
BOUNDARY_MIN_RUN = 3  # consecutive 10-s bins


def grid_cells(
    mlat_edges: np.ndarray, mlt_edges: np.ndarray, north: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Cell centres (signed MLat, MLT) of a grid, MLat-major: shape (n_mlat * n_mlt,)."""
    lat_c = (mlat_edges[:-1] + mlat_edges[1:]) / 2
    mlt_c = (mlt_edges[:-1] + mlt_edges[1:]) / 2
    la, lt = np.meshgrid(lat_c, mlt_c, indexing="ij")
    return (la.ravel() if north else -la.ravel()), lt.ravel()


def predict_grid(
    model,
    inp: F.FeatureInputs,
    times: pd.DatetimeIndex,
    mlat: np.ndarray,
    mlt: np.ndarray,
    sat: int = 17,
    chunk: int = 1000,
    tl: pd.DataFrame | None = None,
) -> np.ndarray:
    """log10 flux predicted by `model` at each time and grid point: shape (n_times, n_points).
    Time-level features are built once for all times (or passed in as `tl`, one row per time);
    the grid is expanded and predicted in chunks of times to bound memory."""
    if tl is None:
        tl = F.time_level_flux_features(inp, pd.DatetimeIndex(times))
    tl = tl.reset_index(drop=True)
    out = np.empty((len(tl), len(mlat)), dtype="float32")
    for i in range(0, len(tl), chunk):
        X = F.grid_flux_features(tl.iloc[i : i + chunk], mlat, mlt, sat)
        out[i : i + chunk] = model.predict(X).reshape(-1, len(mlat))
    return out


def leg_boundary(
    abs_mlat: np.ndarray,
    flux: np.ndarray,
    threshold: float = BOUNDARY_THRESHOLD,
    min_run: int = BOUNDARY_MIN_RUN,
) -> tuple[float, bool]:
    """Equatorward boundary (|MLat|) of one leg and whether it is censored at the leg's low
    end. Bins are sorted by latitude; NaN flux breaks a run. Returns (nan, False) if no run."""
    order = np.argsort(abs_mlat)
    lat, f = np.asarray(abs_mlat, float)[order], np.asarray(flux, float)[order]
    above = np.nan_to_num(f, nan=-np.inf) >= threshold
    run = 0
    for i, a in enumerate(above):
        run = run + 1 if a else 0
        if run >= min_run:
            start = i - min_run + 1
            return float(lat[start]), bool(start == 0)
    return float("nan"), False


def pass_boundaries(
    df: pd.DataFrame,
    flux_col: str | list[str] = "eflux_mw_m2",
    threshold: float | list[float] = BOUNDARY_THRESHOLD,
    min_run: int = BOUNDARY_MIN_RUN,
    min_bins: int = 20,
) -> pd.DataFrame:
    """Boundaries for every leg of every pass in `df` (columns pass_key, sat, time, mlat, mlt
    and the flux column(s)). A pass is split at its highest |MLat| into two legs. Legs with
    fewer than `min_bins` bins are skipped. With one flux column and one threshold, returns
    pass_key, leg, sat, time and mlt at the boundary, hemi, boundary_mlat, censored,
    leg_min_mlat. With several columns or thresholds, returns one row per (leg, source,
    threshold) with the extra columns `source` and `threshold` (time/mlt taken at each
    source's own boundary, or at the leg's lowest bin if there is none)."""
    cols = [flux_col] if isinstance(flux_col, str) else list(flux_col)
    ths = [threshold] if np.isscalar(threshold) else list(threshold)
    long = len(cols) > 1 or len(ths) > 1
    rows = []
    d = df[df.pass_key >= 0].sort_values(["pass_key", "time"])
    for key, g in d.groupby("pass_key", sort=False):
        am = g.mlat.abs().to_numpy()
        top = int(np.argmax(am))
        for leg, sl in ((0, slice(0, top + 1)), (1, slice(top, len(g)))):
            gl = g.iloc[sl]
            if len(gl) < min_bins:
                continue
            lat = gl.mlat.abs().to_numpy()
            hemi = "N" if gl.mlat.iloc[0] >= 0 else "S"
            for c in cols:
                f = gl[c].to_numpy()
                for th in ths:
                    b, cens = leg_boundary(lat, f, th, min_run)
                    j = (
                        int(np.nanargmin(np.abs(lat - b)))
                        if np.isfinite(b)
                        else int(np.argmin(lat))
                    )
                    rows.append((key, leg, gl.sat.iloc[0], gl.time.iloc[j], float(gl.mlt.iloc[j]), hemi,
                                 b, cens, float(lat.min()), c, th))  # fmt: skip
    out = pd.DataFrame(rows, columns=["pass_key", "leg", "sat", "time", "mlt", "hemi", "boundary_mlat",
                                      "censored", "leg_min_mlat", "source", "threshold"])  # fmt: skip
    return out if long else out.drop(columns=["source", "threshold"])
