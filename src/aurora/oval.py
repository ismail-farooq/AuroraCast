"""auroral oval helpers - predicting flux on a mlat x mlt grid and finding the oval's
equatorward (bottom) edge.

how the edge is found: take one half of a satellite pass over the pole, and the boundary is
the lowest |mlat| where flux stays >= threshold for at least min_run 10-s bins in a row.
if that run already starts at the lowest point of the data we flag it as censored (the real
edge could be further down). same method is used on real DMSP data and on model predictions
so they can be compared fairly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aurora import features as F

BOUNDARY_THRESHOLD = 0.25  # mW m^-2
BOUNDARY_MIN_RUN = 3  # 10-s bins in a row


def grid_cells(
    mlat_edges: np.ndarray, mlt_edges: np.ndarray, north: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """centre of each grid cell as flat arrays (mlat, mlt). mlat is negative for the south"""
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
    """runs the flux model on every grid point for every time, gives log10 flux
    with shape (n_times, n_points). does it in chunks so it doesnt run out of memory.
    you can pass the time features in as tl if you already have them"""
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
    """finds the oval edge for one half pass. returns (edge |mlat|, censored or not).
    NaN flux breaks the run. if theres no run at all you get (nan, False)"""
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
    """oval edges for every pass in df. each pass gets split at its highest |mlat| into 2
    halves, halves with under min_bins points get skipped.

    one flux column + one threshold -> one row per half pass.
    several columns/thresholds -> one row per (half pass, column, threshold), with extra
    source and threshold columns."""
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
