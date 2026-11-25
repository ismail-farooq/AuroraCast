"""Aurora color physics: a PARAMETRIC approximation, not NCAR GLOW.

There is no ground-truth dataset for aurora color. Everything here is a physics-derived
estimate computed from precipitating electron energy flux Q and mean energy <E>. UI, README
and model card must say so.

Why parametric: NCAR GLOW needs a Fortran compiler (none on the dev machine) and Docker was not
running when notebook 06 was built (2026-11-25). GLOW via Docker is the planned upgrade, and
every parameter below marked ASSUMPTION should be re-checked against it.

Model chain
1. Atmosphere: NRLMSIS 2.x via `pymsis` at a fixed reference state (65 N, local midnight,
   equinox, F10.7 = 150, Ap = 15).
2. Energy deposition: continuous slowing down of electrons with the relativistic Bethe
   collision stopping power of air (ICRU Report 37 form; air Z/A = 0.49919, I = 85.7 eV, NIST),
   isotropic downward pitch angles, no scattering broadening (a known simplification: real
   profiles are broader and peak slightly higher). Maxwellian spectrum
   phi(E) ~ E exp(-E/E0), so <E> = 2 E0 (Kaeppler et al. 2015, eq. 5).
3. Ionization: 35 eV per ion pair (Porter et al. 1976, as used by Artamonov et al. 2016).
4. Emissions (volume emission rate profiles):
   - 427.8 nm N2+ 1NG: proportional to deposited energy (Dalgarno et al. 1965). Column
     normalised to 210 R per mW m^-2 (Rees & Luckey 1974, quoted in Kaeppler et al. 2015).
     Measured values span 220-280 and 256 +/- 125 R per mW m^-2 (same source), about +/-25%.
   - 557.7 nm O(1S), radiative lifetime 0.74 s; 630.0 nm O(1D), lifetime 110 s (Kaeppler et
     al. 2015, Table 1). Production is proportional to the local ionization rate times the
     atomic-oxygen fraction (ASSUMPTION: a proxy for direct impact plus energy transfer).
     Collisional quenching follows A / (A + sum k_i n_i), with the rate coefficients below
     (ASSUMPTION; literature-typical forms, unverified here).
   - Production efficiencies EPS_1S and EPS_1D are CALIBRATED (ASSUMPTION) so that, at
     <E> = 5 keV, I(557.7)/I(427.8) = 4.0 and I(630.0)/I(427.8) = 0.2. Those targets sit inside
     observed substorm ranges of ~1.7-6.5 and ~0.07-1 reported for Zhongshan Station
     (secondary source, unverified). Checks that were NOT used for calibration are in
     notebook 06: 557.7 nm peak 100-120 km and 630.0 nm peak 220-300 km (Omholt 1971, quoted
     in Ellingsen et al. 2021), I(630)/I(557.7) > 1 for ~0.5 keV cusp-like precipitation
     (Ellingsen et al. 2021), and I(557.7)/I(427.8) falling as energy rises.
5. Display color: two renderings, both labelled estimates.
   - camera: sum of line spectra through the CIE 1931 2-deg colour-matching functions ->
     XYZ -> linear sRGB, with brightness on a log scale.
   - eye (dark-adapted): luminance from a photopic/scotopic mix. Chroma fades below a
     cone-vision threshold (ASSUMPTION: color fully visible above 10 kR of 557.7 nm-equivalent
     photopic luminance, none below 1 kR), so faint aurora renders grey-green and red is
     nearly invisible (scotopic V'(630 nm) = 0.003).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
ME_C2_EV = 510998.95
K_BETHE_MEV_CM2_G = 0.307075 / 2  # 2 pi r_e^2 m_e c^2 N_A  [MeV cm^2 / mol]
AIR_Z_OVER_A = 0.49919  # NIST
AIR_I_EV = 85.7  # NIST mean excitation energy of dry air
EV_PER_ION_PAIR = 35.0  # Porter et al. 1976
ERG_PER_EV = 1.602176634e-12
R_4278_PER_MW_M2 = 210.0  # Rees & Luckey 1974 via Kaeppler et al. 2015
TAU_1S_S = 0.74  # O(1S) radiative lifetime (Kaeppler et al. 2015, Table 1)
TAU_1D_S = 110.0  # O(1D) radiative lifetime (same)
R_EARTH_KM = 6371.0
LINES_NM = (427.8, 557.7, 630.0)

# Calibration targets for the production efficiencies (ASSUMPTION, see module docstring)
CAL_EAVG_KEV = 5.0
CAL_G_OVER_B = 4.0
CAL_EAVG_RED_KEV = 0.5
CAL_R_OVER_G = 1.5

# Eye-rendering thresholds (ASSUMPTION): photopic 557.7 nm-equivalent luminance in rayleigh
EYE_COLOR_FULL_R = 10_000.0
EYE_COLOR_NONE_R = 1_000.0


def k_o1d_n2(t: np.ndarray) -> np.ndarray:
    """O(1D) + N2 quenching, cm^3 s^-1 (ASSUMPTION: 2.0e-11 exp(107.8/T))."""
    return 2.0e-11 * np.exp(107.8 / t)


def k_o1d_o2(t: np.ndarray) -> np.ndarray:
    """O(1D) + O2 quenching, cm^3 s^-1 (ASSUMPTION: 2.9e-11 exp(67.5/T))."""
    return 2.9e-11 * np.exp(67.5 / t)


def k_o1s_o2(t: np.ndarray) -> np.ndarray:
    """O(1S) + O2 quenching, cm^3 s^-1 (ASSUMPTION: 4.0e-12 exp(-865/T))."""
    return 4.0e-12 * np.exp(-865.0 / t)


# --------------------------------------------------------------------------------------
# Electron stopping power and range in air
# --------------------------------------------------------------------------------------
def bethe_stopping_air(e_ev: np.ndarray) -> np.ndarray:
    """Collision mass stopping power of air for electrons, eV cm^2 g^-1 (ICRU 37 Bethe form).

    The density-effect correction is neglected (it matters only well above 1 MeV). Below
    about 300 eV the Bethe log is floored at 1, where the formula is no longer accurate.
    """
    t = np.asarray(e_ev, dtype=float) / ME_C2_EV
    beta2 = 1.0 - 1.0 / (1.0 + t) ** 2
    lnarg = t**2 * (t + 2.0) / (2.0 * (AIR_I_EV / ME_C2_EV) ** 2)
    f = 1.0 - beta2 + (t**2 / 8.0 - (2.0 * t + 1.0) * np.log(2.0)) / (t + 1.0) ** 2
    bracket = np.maximum(np.log(lnarg) + f, 1.0)
    return K_BETHE_MEV_CM2_G * 1e6 * AIR_Z_OVER_A / beta2 * bracket


@lru_cache(maxsize=1)
def _range_table() -> tuple[np.ndarray, np.ndarray]:
    e = np.logspace(np.log10(10.0), np.log10(2e6), 4000)
    s = bethe_stopping_air(e)
    inv = 1.0 / s
    r = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(e))])
    r += e[0] / s[0]  # range below the first grid energy
    return e, r


def csda_range_air(e_ev: np.ndarray) -> np.ndarray:
    """CSDA range of electrons in air, g cm^-2."""
    e, r = _range_table()
    return np.interp(np.log(e_ev), np.log(e), r)


def energy_from_range(r_gcm2: np.ndarray) -> np.ndarray:
    """Inverse of `csda_range_air`; 0 where the residual range is non-positive."""
    e, r = _range_table()
    rr = np.asarray(r_gcm2, dtype=float)
    out = np.exp(np.interp(rr, r, np.log(e)))
    return np.where(rr > r[0], out, 0.0)


# --------------------------------------------------------------------------------------
# Atmosphere and deposition kernel
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Atmosphere:
    """Neutral atmosphere on an altitude grid (cm^-3, g cm^-3, K)."""

    alt_km: np.ndarray
    n_n2: np.ndarray
    n_o2: np.ndarray
    n_o: np.ndarray
    rho: np.ndarray
    temp: np.ndarray

    @property
    def column_above(self) -> np.ndarray:
        """Vertical mass column above each altitude, g cm^-2 (top of grid = 0)."""
        dz = np.diff(self.alt_km) * 1e5
        mid = 0.5 * (self.rho[1:] + self.rho[:-1]) * dz
        c = np.concatenate([np.cumsum(mid[::-1])[::-1], [0.0]])
        # mass above the top of the grid, assuming the same scale height continues
        h = (self.alt_km[-1] - self.alt_km[-2]) * 1e5 / np.log(self.rho[-2] / self.rho[-1])
        return c + self.rho[-1] * h


@lru_cache(maxsize=4)
def reference_atmosphere(
    alt_top_km: int = 600, f107: float = 150.0, ap: float = 15.0
) -> Atmosphere:
    """NRLMSIS 2.x profile at 65 N, 0 E, 2015-03-20 22:00 UT (about local midnight)."""
    import pymsis

    alt = np.arange(60.0, alt_top_km + 1.0, 1.0)
    out = pymsis.calculate(
        np.datetime64("2015-03-20T22:00"), 0.0, 65.0, alt,
        f107s=f107, f107as=f107, aps=[[ap] * 7],
    ).squeeze()  # fmt: skip
    v = pymsis.Variable
    m3_to_cm3 = 1e-6
    return Atmosphere(
        alt_km=alt,
        n_n2=out[:, v.N2] * m3_to_cm3,
        n_o2=out[:, v.O2] * m3_to_cm3,
        n_o=out[:, v.O] * m3_to_cm3,
        rho=out[:, v.MASS_DENSITY] * 1e-3,  # kg m^-3 -> g cm^-3
        temp=out[:, v.TEMPERATURE],
    )


ENERGY_GRID_EV = np.logspace(np.log10(50.0), np.log10(1.0e5), 80)


@lru_cache(maxsize=4)
def deposition_kernel(n_mu: int = 12) -> np.ndarray:
    """Energy deposited per unit altitude by one electron of each grid energy (eV cm^-1),
    for an isotropic downward flux (cosine weighting), CSDA, no scattering.
    Shape (len(ENERGY_GRID_EV), n_alt). Each row is renormalised to conserve the electron's
    energy within the grid (energy deposited below 60 km is negligible above ~0.5 keV).
    """
    atm = reference_atmosphere()
    x_v = atm.column_above
    mu, w = np.polynomial.legendre.leggauss(n_mu)
    mu, w = 0.5 * (mu + 1.0), 0.5 * w
    w = w * mu / np.sum(w * mu)  # flux (cosine) weighting of an isotropic intensity
    k = np.zeros((len(ENERGY_GRID_EV), len(atm.alt_km)))
    r0 = csda_range_air(ENERGY_GRID_EV)
    for i, e0 in enumerate(ENERGY_GRID_EV):
        for m, wm in zip(mu, w, strict=True):
            e_rem = energy_from_range(r0[i] - x_v / m)
            dedz = np.where(
                e_rem > 0, bethe_stopping_air(np.maximum(e_rem, 10.0)) * atm.rho / m, 0.0
            )
            k[i] += wm * dedz
        tot = np.trapezoid(k[i], atm.alt_km * 1e5)
        if tot > 0:
            k[i] *= e0 / tot
    return k


def maxwellian_number_flux(eavg_kev: float, q_mw_m2: float) -> np.ndarray:
    """Number flux per energy-grid bin (cm^-2 s^-1) of a Maxwellian with mean energy `eavg_kev`
    (E0 = <E>/2) carrying energy flux `q_mw_m2` (= erg cm^-2 s^-1)."""
    e0 = eavg_kev * 1e3 / 2.0
    e = ENERGY_GRID_EV
    de = np.gradient(e)
    phi = e * np.exp(-e / e0) * de  # unnormalised number per bin
    q_ev = q_mw_m2 / ERG_PER_EV
    return phi * q_ev / np.sum(phi * e)


# --------------------------------------------------------------------------------------
# Emissions
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Emission:
    """Column brightness (rayleigh) and peak altitude (km) of the three lines."""

    i4278: float
    i5577: float
    i6300: float
    h4278: float
    h5577: float
    h6300: float
    profiles: dict[str, np.ndarray]


def _raw_profiles(eavg_kev: float, q_mw_m2: float) -> dict[str, np.ndarray]:
    atm = reference_atmosphere()
    dep = maxwellian_number_flux(eavg_kev, q_mw_m2) @ deposition_kernel()  # eV cm^-3 s^-1
    q_ion = dep / EV_PER_ION_PAIR
    n_tot = atm.n_n2 + atm.n_o2 + atm.n_o
    f_n2, f_o = atm.n_n2 / n_tot, atm.n_o / n_tot
    t = atm.temp
    a1s, a1d = 1.0 / TAU_1S_S, 1.0 / TAU_1D_S
    q1s = a1s / (a1s + k_o1s_o2(t) * atm.n_o2)
    q1d = a1d / (a1d + k_o1d_n2(t) * atm.n_n2 + k_o1d_o2(t) * atm.n_o2)
    return {
        "dep": dep,
        "b": q_ion * f_n2,  # shape only; column = 210 R per mW m^-2 deposited
        # O(1S): mainly energy transfer from N2(A) to O, so production ~ q x f_N2 x f_O (ASSUMPTION)
        "g": q_ion * f_n2 * f_o * q1s,  # x EPS_1S
        # O(1D): direct impact on O (plus processes that scale with it), ~ q x f_O (ASSUMPTION)
        "r": q_ion * f_o * q1d,  # x EPS_1D
    }


def _column_r(v: np.ndarray) -> float:
    alt_cm = reference_atmosphere().alt_km * 1e5
    return float(1e-6 * np.trapezoid(v, alt_cm))


def _deposited_mw_m2(p: dict[str, np.ndarray]) -> float:
    return _column_r(p["dep"]) * 1e6 * ERG_PER_EV  # eV cm^-2 s^-1 -> mW m^-2


@lru_cache(maxsize=1)
def efficiencies() -> tuple[float, float]:
    """(EPS_1S, EPS_1D): calibrated O(1S)/O(1D) production efficiencies (ASSUMPTION).

    EPS_1S sets I(557.7)/I(427.8) = CAL_G_OVER_B at <E> = CAL_EAVG_KEV. EPS_1D sets
    I(630.0)/I(557.7) = CAL_R_OVER_G at <E> = CAL_EAVG_RED_KEV, which encodes the
    published statement that ~0.5 keV cusp precipitation has I(630)/I(557.7) > 1.
    """
    p = _raw_profiles(CAL_EAVG_KEV, 1.0)
    i_b = R_4278_PER_MW_M2 * _deposited_mw_m2(p)
    eps1s = CAL_G_OVER_B * i_b / _column_r(p["g"])
    p2 = _raw_profiles(CAL_EAVG_RED_KEV, 1.0)
    eps1d = CAL_R_OVER_G * eps1s * _column_r(p2["g"]) / _column_r(p2["r"])
    return eps1s, eps1d


def emissions(eavg_kev: float, q_mw_m2: float) -> Emission:
    """Column brightness and peak altitude of 427.8, 557.7, 630.0 nm for a Maxwellian
    precipitation with mean energy `eavg_kev` and energy flux `q_mw_m2`."""
    e1s, e1d = efficiencies()
    p = _raw_profiles(eavg_kev, q_mw_m2)
    b_col = R_4278_PER_MW_M2 * _deposited_mw_m2(p)  # 427.8 nm tied to deposited energy
    b_scale = b_col / max(_column_r(p["b"]), 1e-300)
    v = {"427.8": p["b"] * b_scale, "557.7": p["g"] * e1s, "630.0": p["r"] * e1d}
    alt = reference_atmosphere().alt_km

    def peak(x: np.ndarray) -> float:
        return float(alt[int(np.argmax(x))]) if np.any(x > 0) else float("nan")

    return Emission(
        i4278=_column_r(v["427.8"]), i5577=_column_r(v["557.7"]), i6300=_column_r(v["630.0"]),
        h4278=peak(v["427.8"]), h5577=peak(v["557.7"]), h6300=peak(v["630.0"]),
        profiles=v,
    )  # fmt: skip


# --------------------------------------------------------------------------------------
# Display color
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _line_xyz() -> np.ndarray:
    import colour

    cmf = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
    # Rayleigh counts photons; colour matching acts on radiant power. Weight each line by its
    # photon energy relative to 557.7 nm (hc/lambda), so 1 R of 557.7 keeps unit weight.
    return np.array([cmf[w] * (557.7 / w) for w in LINES_NM])  # (3 lines, XYZ)


@lru_cache(maxsize=1)
def _line_lef() -> tuple[np.ndarray, np.ndarray]:
    from colour.colorimetry import SDS_LEFS

    ph = SDS_LEFS["CIE 1924 Photopic Standard Observer"]
    sc = SDS_LEFS["CIE 1951 Scotopic Standard Observer"]
    energy = np.array([557.7 / w for w in LINES_NM])  # photon -> energy weighting, as above
    return (
        np.array([float(ph[w]) for w in LINES_NM]) * energy,
        np.array([float(sc[w]) for w in LINES_NM]) * energy,
    )


_XYZ_TO_SRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ]
)


def _srgb_gamma(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def brightness_scale(lum_r: float, lo_r: float = 100.0, hi_r: float = 100_000.0) -> float:
    """Log brightness mapping for display: 0 at `lo_r`, 1 at `hi_r` (rayleigh)."""
    if lum_r <= lo_r:
        return 0.0
    return float(min(np.log10(lum_r / lo_r) / np.log10(hi_r / lo_r), 1.0))


def camera_rgb(i_lines: np.ndarray) -> tuple[float, float, float]:
    """Camera-like sRGB (0-1): the line spectrum through CIE 1931 colour matching. The
    chromaticity is exact for the three lines; brightness is log-mapped (100 R -> 0,
    100 kR -> 1)."""
    i = np.asarray(i_lines, dtype=float)
    xyz = i @ _line_xyz()
    if xyz[1] <= 0:
        return (0.0, 0.0, 0.0)
    lin = _XYZ_TO_SRGB @ (xyz / xyz.max())
    lin = np.clip(lin, 0.0, None)
    lin = lin / max(lin.max(), 1e-12)
    rgb = _srgb_gamma(lin * brightness_scale(float(xyz[1] / _line_xyz()[1, 1])))
    return tuple(float(x) for x in rgb)


def eye_rgb(i_lines: np.ndarray) -> tuple[float, float, float]:
    """Dark-adapted-eye sRGB estimate (0-1). Luminance blends scotopic and photopic weights.
    Saturation is zero below 1 kR photopic 557.7 nm-equivalent luminance and full above 10 kR
    (ASSUMPTION)."""
    i = np.asarray(i_lines, dtype=float)
    v_ph, v_sc = _line_lef()
    l_ph = float(i @ v_ph / v_ph[1])  # 557.7 nm-equivalent rayleigh
    l_sc = float(i @ v_sc / v_sc[1])
    s = float(
        np.clip(
            np.log10(max(l_ph, 1e-9) / EYE_COLOR_NONE_R)
            / np.log10(EYE_COLOR_FULL_R / EYE_COLOR_NONE_R),
            0,
            1,
        )
    )
    lum = (1 - s) * l_sc + s * l_ph
    if lum <= 0:
        return (0.0, 0.0, 0.0)
    xyz = i @ _line_xyz()
    chroma = _XYZ_TO_SRGB @ (xyz / max(xyz.max(), 1e-12))
    chroma = np.clip(chroma, 0.0, None)
    chroma = chroma / max(chroma.max(), 1e-12)
    grey = np.array([0.80, 0.86, 0.82])  # faint aurora looks grey with a faint green tinge
    lin = (1 - s) * grey + s * chroma
    rgb = _srgb_gamma(lin * brightness_scale(lum, lo_r=300.0, hi_r=100_000.0))
    return tuple(float(x) for x in rgb)


# --------------------------------------------------------------------------------------
# Lookup table
# --------------------------------------------------------------------------------------
LUT_EAVG_KEV = np.logspace(np.log10(0.1), np.log10(30.0), 31)
LUT_Q_MW_M2 = np.logspace(-2, 2, 25)


def build_lut() -> dict[str, np.ndarray]:
    """Emission/color LUT on (eavg, Q). Brightness scales linearly with Q in this model, so
    profiles are computed once per energy and scaled."""
    ne, nq = len(LUT_EAVG_KEV), len(LUT_Q_MW_M2)
    out = {k: np.zeros((ne, nq)) for k in ("i4278", "i5577", "i6300", "h4278", "h5577", "h6300")}
    out["rgb_camera"] = np.zeros((ne, nq, 3))
    out["rgb_eye"] = np.zeros((ne, nq, 3))
    for a, ea in enumerate(LUT_EAVG_KEV):
        em = emissions(float(ea), 1.0)
        for b, q in enumerate(LUT_Q_MW_M2):
            lines = np.array([em.i4278, em.i5577, em.i6300]) * q
            out["i4278"][a, b], out["i5577"][a, b], out["i6300"][a, b] = lines
            out["h4278"][a, b], out["h5577"][a, b], out["h6300"][a, b] = (
                em.h4278,
                em.h5577,
                em.h6300,
            )
            out["rgb_camera"][a, b] = camera_rgb(lines)
            out["rgb_eye"][a, b] = eye_rgb(lines)
    out["eavg_kev"], out["q_mw_m2"] = LUT_EAVG_KEV, LUT_Q_MW_M2
    return out


def lut_lookup(
    lut: dict[str, np.ndarray], eavg_kev: np.ndarray, q_mw_m2: np.ndarray, key: str
) -> np.ndarray:
    """Bilinear lookup in log(eavg), log(Q) with clamping at the table edges."""
    le, lq = np.log(lut["eavg_kev"]), np.log(lut["q_mw_m2"])
    x = np.interp(
        np.log(np.clip(eavg_kev, lut["eavg_kev"][0], lut["eavg_kev"][-1])), le, np.arange(len(le))
    )
    y = np.interp(
        np.log(np.clip(q_mw_m2, lut["q_mw_m2"][0], lut["q_mw_m2"][-1])), lq, np.arange(len(lq))
    )
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, len(le) - 1), np.minimum(y0 + 1, len(lq) - 1)
    fx, fy = x - x0, y - y0
    t = lut[key]
    if t.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    return (t[x0, y0] * (1 - fx) * (1 - fy) + t[x1, y0] * fx * (1 - fy)
            + t[x0, y1] * (1 - fx) * fy + t[x1, y1] * fx * fy)  # fmt: skip


# --------------------------------------------------------------------------------------
# Visibility geometry and twilight
# --------------------------------------------------------------------------------------
def max_ground_range_km(h_km: float, min_elev_deg: float = 0.0) -> float:
    """Ground distance from an observer to the sub-point of an emission at height `h_km`
    seen at elevation `min_elev_deg` (spherical Earth, no refraction)."""
    re, e = R_EARTH_KM, np.radians(min_elev_deg)
    # angle at Earth's centre: theta = arccos(re cos e / (re + h)) - e
    theta = np.arccos(re * np.cos(e) / (re + h_km)) - e
    return float(re * theta)


def sun_elevation_deg(
    time_utc: np.datetime64 | str, lat: np.ndarray, lon: np.ndarray
) -> np.ndarray:
    """Solar elevation (deg, no refraction) from the NOAA low-precision algorithm
    (declination and equation of time from the fractional year; error ~0.5 deg or less)."""
    t = np.datetime64(time_utc, "s")
    day0 = t.astype("datetime64[Y]")
    doy = (t - day0).astype("timedelta64[s]").astype(float) / 86400.0  # fractional day of year
    year = int(str(day0)[:4])
    ndays = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365
    g = 2 * np.pi / ndays * doy
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                       - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))  # fmt: skip
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))  # fmt: skip
    minutes = (doy - np.floor(doy)) * 1440.0
    tst = minutes + eqtime + 4.0 * np.asarray(lon, dtype=float)
    ha = np.radians(tst / 4.0 - 180.0)
    la = np.radians(np.asarray(lat, dtype=float))
    cosz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return 90.0 - np.degrees(np.arccos(np.clip(cosz, -1, 1)))


def is_dark(
    time_utc: np.datetime64 | str, lat: np.ndarray, lon: np.ndarray, sun_max_deg: float = -12.0
) -> np.ndarray:
    """True where the sun is below `sun_max_deg` (default nautical-twilight end, -12 deg)."""
    return sun_elevation_deg(time_utc, lat, lon) < sun_max_deg
