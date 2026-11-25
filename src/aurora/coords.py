"""Coordinates and solar-wind propagation.

Magnetic coordinates (AACGM-v2) will be added in notebook 02. This module currently holds the
L1 -> bow-shock-nose (BSN) propagation used at serving time. Training data (OMNI) is already
time-shifted to the BSN by SPDF using phase-front normals; the live RTSW feed is at L1 and
unshifted, so serving must apply a shift. `flat_delay_s` is that shift, and notebook 02
measures its error against OMNI's `timeshift_s`.
"""

from __future__ import annotations

import numpy as np

RE_KM = 6371.2
NOMINAL_BSN_X_RE = 13.0  # typical bow-shock-nose X (GSE); OMNI's per-minute value varies ~10-16


def flat_delay_s(
    x_sc_re: np.ndarray | float,
    vx_kms: np.ndarray | float,
    x_bsn_re: np.ndarray | float = NOMINAL_BSN_X_RE,
) -> np.ndarray:
    """Propagation delay (s) from spacecraft X to the BSN for a planar front normal to X.

    dt = (X_sc - X_bsn) * Re / |Vx|. Returns NaN where |Vx| < 100 km/s (unphysical / fill).
    """
    x = np.asarray(x_sc_re, dtype=float)
    v = np.abs(np.asarray(vx_kms, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = (x - np.asarray(x_bsn_re, dtype=float)) * RE_KM / v
    return np.where(v >= 100, dt, np.nan)
