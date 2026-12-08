"""aurora color model. takes electron energy flux Q and mean energy <E> and works out
what color the aurora would be.

IMPORTANT: theres no real dataset of aurora colors so this is only an estimate from
physics. the website, README and model card all have to say that.

wanted to use NCAR GLOW but couldnt install it (needs fortran, docker wasnt running),
so this is a simpler version. anything marked ASSUMPTION is a guess that should be
checked against GLOW later.

steps:
1. atmosphere from NRLMSIS (pymsis), one fixed setup: 65N, midnight, equinox,
   F10.7 = 150, Ap = 15
2. how deep electrons get and where they dump their energy (bethe stopping power for
   air, no scattering so real profiles would be a bit wider). maxwellian spectrum so
   <E> = 2 E0 (kaeppler 2015)
3. 35 eV per ion pair (porter 1976)
4. the 3 main lines:
   - blue 427.8 nm, follows the energy dumped, 210 R per mW m^-2 (rees & luckey 1974)
   - green 557.7 nm and red 630.0 nm from oxygen. they get quenched by collisions
     lower down (rate constants are ASSUMPTIONS). how much of each gets made is tuned
     (ASSUMPTION) so green/blue = 4 at 5 keV and red/green = 1.5 at 0.5 keV.
     notebook 06 checks it against stuff that wasnt used for tuning (peak heights,
     green/blue dropping as energy goes up)
5. turning it into RGB, 2 versions:
   - camera: lines -> CIE 1931 color matching -> sRGB, brightness on a log scale
   - eye: faint aurora looks grey-green to the eye and red is basically invisible, so
     color fades in between 1 kR and 10 kR (ASSUMPTION)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# --------------------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------------------
ME_C2_EV = 510998.95
K_BETHE_MEV_CM2_G = 0.307075 / 2  # 2 pi r_e^2 m_e c^2 N_A  [MeV cm^2 / mol]
AIR_Z_OVER_A = 0.49919  # NIST
AIR_I_EV = 85.7  # NIST mean excitation energy of dry air
EV_PER_ION_PAIR = 35.0  # porter 1976
ERG_PER_EV = 1.602176634e-12
R_4278_PER_MW_M2 = 210.0  # rees & luckey 1974 (from kaeppler 2015)
TAU_1S_S = 0.74  # how long O(1S) lasts before glowing green, kaeppler 2015
TAU_1D_S = 110.0  # same for O(1D) (red)
R_EARTH_KM = 6371.0
LINES_NM = (427.8, 557.7, 630.0)

# tuning targets for green and red (ASSUMPTION, see top of file)
CAL_EAVG_KEV = 5.0
CAL_G_OVER_B = 4.0
CAL_EAVG_RED_KEV = 0.5
CAL_R_OVER_G = 1.5

# when the eye starts seeing color, in rayleigh (ASSUMPTION)
EYE_COLOR_FULL_R = 10_000.0
EYE_COLOR_NONE_R = 1_000.0


def k_o1d_n2(t: np.ndarray) -> np.ndarray:
    """quenching rate of O(1D) by N2 (ASSUMPTION)"""
    return 2.0e-11 * np.exp(107.8 / t)


def k_o1d_o2(t: np.ndarray) -> np.ndarray:
    """quenching rate of O(1D) by O2 (ASSUMPTION)"""
    return 2.9e-11 * np.exp(67.5 / t)


def k_o1s_o2(t: np.ndarray) -> np.ndarray:
    """quenching rate of O(1S) by O2 (ASSUMPTION)"""
    return 4.0e-12 * np.exp(-865.0 / t)


# --------------------------------------------------------------------------------------
# how fast electrons lose energy in air
# --------------------------------------------------------------------------------------
def bethe_stopping_air(e_ev: np.ndarray) -> np.ndarray:
    """energy an electron loses per g/cm^2 of air (bethe formula), eV cm^2 g^-1.
    not accurate below ~300 eV so the log term is floored at 1 there"""
    t = np.asarray(e_ev, dtype=float) / ME_C2_EV
    beta2 = 1.0 - 1.0 / (1.0 + t) ** 2
    lnarg = t**2 * (t + 2.0) / (2.0 * (AIR_I_EV / ME_C2_EV) ** 2)
    f = 1.0 - beta2 + (t**2 / 8.0 - (2.0 * t + 1.0) * np.log(2.0)) / (t + 1.0) ** 2
    bracket = np.maximum(np.log(lnarg) + f, 1.0)
    return K_BETHE_MEV_CM2_G * 1e6 * AIR_Z_OVER_A / beta2 * bracket


@lru_cache(maxsize=1)
def _range_table() -> tuple[np.ndarray, np.ndarray]:
    """table of energy vs how far an electron gets (cached)"""
    e = np.logspace(np.log10(10.0), np.log10(2e6), 4000)
    s = bethe_stopping_air(e)
    inv = 1.0 / s
    r = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(e))])
    r += e[0] / s[0]  # bit of range below the first energy
    return e, r


def csda_range_air(e_ev: np.ndarray) -> np.ndarray:
    """how far an electron of energy e gets in air, g cm^-2"""
    e, r = _range_table()
    return np.interp(np.log(e_ev), np.log(e), r)


def energy_from_range(r_gcm2: np.ndarray) -> np.ndarray:
    """opposite of csda_range_air, energy left for a given range. 0 if its stopped"""
    e, r = _range_table()
    rr = np.asarray(r_gcm2, dtype=float)
    out = np.exp(np.interp(rr, r, np.log(e)))
    return np.where(rr > r[0], out, 0.0)


# --------------------------------------------------------------------------------------
# atmosphere + where the energy goes
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Atmosphere:
    """the atmosphere at each altitude: N2, O2, O densities, mass density and temperature"""

    alt_km: np.ndarray
    n_n2: np.ndarray
    n_o2: np.ndarray
    n_o: np.ndarray
    rho: np.ndarray
    temp: np.ndarray

    @property
    def column_above(self) -> np.ndarray:
        """how much air is above each altitude in g cm^-2"""
        dz = np.diff(self.alt_km) * 1e5
        mid = 0.5 * (self.rho[1:] + self.rho[:-1]) * dz
        c = np.concatenate([np.cumsum(mid[::-1])[::-1], [0.0]])
        # add the air above the top of the grid (assumes it keeps thinning the same way)
        h = (self.alt_km[-1] - self.alt_km[-2]) * 1e5 / np.log(self.rho[-2] / self.rho[-1])
        return c + self.rho[-1] * h


@lru_cache(maxsize=4)
def reference_atmosphere(
    alt_top_km: int = 600, f107: float = 150.0, ap: float = 15.0
) -> Atmosphere:
    """gets the fixed reference atmosphere from NRLMSIS (65N, 0E, march 2015 around midnight)"""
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
        rho=out[:, v.MASS_DENSITY] * 1e-3,  # kg m^-3 to g cm^-3
        temp=out[:, v.TEMPERATURE],
    )


ENERGY_GRID_EV = np.logspace(np.log10(50.0), np.log10(1.0e5), 80)


@lru_cache(maxsize=4)
def deposition_kernel(n_mu: int = 12) -> np.ndarray:
    """for each electron energy, how much energy it drops at each altitude (eV cm^-1).
    electrons come in from all downward angles. each row is scaled so the total equals
    the electron's energy. shape (n energies, n altitudes)
    """
    atm = reference_atmosphere()
    x_v = atm.column_above
    mu, w = np.polynomial.legendre.leggauss(n_mu)
    mu, w = 0.5 * (mu + 1.0), 0.5 * w
    w = w * mu / np.sum(w * mu)  # weight angles by cos since thats how flux works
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
    """number of electrons in each energy bin for a maxwellian with the given mean energy,
    scaled so the total energy flux = q_mw_m2"""
    e0 = eavg_kev * 1e3 / 2.0
    e = ENERGY_GRID_EV
    de = np.gradient(e)
    phi = e * np.exp(-e / e0) * de  # not scaled yet
    q_ev = q_mw_m2 / ERG_PER_EV
    return phi * q_ev / np.sum(phi * e)


# --------------------------------------------------------------------------------------
# emissions
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Emission:
    """brightness (rayleigh) and peak height (km) of the blue, green and red lines"""

    i4278: float
    i5577: float
    i6300: float
    h4278: float
    h5577: float
    h6300: float
    profiles: dict[str, np.ndarray]


def _raw_profiles(eavg_kev: float, q_mw_m2: float) -> dict[str, np.ndarray]:
    """emission vs altitude for each line, before scaling"""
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
        "b": q_ion * f_n2,  # just the shape, total gets set to 210 R per mW m^-2
        # green mostly comes from N2 passing energy to O (ASSUMPTION)
        "g": q_ion * f_n2 * f_o * q1s,  # x EPS_1S
        # red from electrons hitting O directly (ASSUMPTION)
        "r": q_ion * f_o * q1d,  # x EPS_1D
    }


def _column_r(v: np.ndarray) -> float:
    """adds up a profile over altitude, gives rayleigh"""
    alt_cm = reference_atmosphere().alt_km * 1e5
    return float(1e-6 * np.trapezoid(v, alt_cm))


def _deposited_mw_m2(p: dict[str, np.ndarray]) -> float:
    """total energy dumped in the atmosphere in mW m^-2"""
    return _column_r(p["dep"]) * 1e6 * ERG_PER_EV  # eV cm^-2 s^-1 to mW m^-2


@lru_cache(maxsize=1)
def efficiencies() -> tuple[float, float]:
    """the tuning numbers for green and red (ASSUMPTION).
    green set so green/blue = 4 at 5 keV, red set so red/green = 1.5 at 0.5 keV
    (low energy aurora is known to be more red than green)
    """
    p = _raw_profiles(CAL_EAVG_KEV, 1.0)
    i_b = R_4278_PER_MW_M2 * _deposited_mw_m2(p)
    eps1s = CAL_G_OVER_B * i_b / _column_r(p["g"])
    p2 = _raw_profiles(CAL_EAVG_RED_KEV, 1.0)
    eps1d = CAL_R_OVER_G * eps1s * _column_r(p2["g"]) / _column_r(p2["r"])
    return eps1s, eps1d


def emissions(eavg_kev: float, q_mw_m2: float) -> Emission:
    """brightness and peak height of the blue, green and red lines for a given mean
    energy and energy flux"""
    e1s, e1d = efficiencies()
    p = _raw_profiles(eavg_kev, q_mw_m2)
    b_col = R_4278_PER_MW_M2 * _deposited_mw_m2(p)  # blue just follows the energy dumped
    b_scale = b_col / max(_column_r(p["b"]), 1e-300)
    v = {"427.8": p["b"] * b_scale, "557.7": p["g"] * e1s, "630.0": p["r"] * e1d}
    alt = reference_atmosphere().alt_km

    def peak(x: np.ndarray) -> float:
        """height where a profile is highest"""
        return float(alt[int(np.argmax(x))]) if np.any(x > 0) else float("nan")

    return Emission(
        i4278=_column_r(v["427.8"]), i5577=_column_r(v["557.7"]), i6300=_column_r(v["630.0"]),
        h4278=peak(v["427.8"]), h5577=peak(v["557.7"]), h6300=peak(v["630.0"]),
        profiles=v,
    )  # fmt: skip


# --------------------------------------------------------------------------------------
# turning it into a color
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _line_xyz() -> np.ndarray:
    """XYZ color of 1 R of each line"""
    import colour

    cmf = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
    # rayleigh counts photons but color matching wants power, so weight by photon energy
    # (relative to green so green stays at 1)
    return np.array([cmf[w] * (557.7 / w) for w in LINES_NM])  # (3 lines, XYZ)


@lru_cache(maxsize=1)
def _line_lef() -> tuple[np.ndarray, np.ndarray]:
    """how bright each line looks to the eye in daylight vs night vision"""
    from colour.colorimetry import SDS_LEFS

    ph = SDS_LEFS["CIE 1924 Photopic Standard Observer"]
    sc = SDS_LEFS["CIE 1951 Scotopic Standard Observer"]
    energy = np.array([557.7 / w for w in LINES_NM])  # same photon energy weighting as above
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
    """linear rgb to normal sRGB (gamma)"""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def brightness_scale(lum_r: float, lo_r: float = 100.0, hi_r: float = 100_000.0) -> float:
    """brightness for display on a log scale, 0 at lo_r and 1 at hi_r"""
    if lum_r <= lo_r:
        return 0.0
    return float(min(np.log10(lum_r / lo_r) / np.log10(hi_r / lo_r), 1.0))


def camera_rgb(i_lines: np.ndarray) -> tuple[float, float, float]:
    """rgb (0-1) like a camera would see it. brightness goes from 0 at 100 R to 1 at 100 kR"""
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
    """rgb (0-1) like your eye would see it at night. under 1 kR its basically grey,
    over 10 kR you get full color (ASSUMPTION)"""
    i = np.asarray(i_lines, dtype=float)
    v_ph, v_sc = _line_lef()
    l_ph = float(i @ v_ph / v_ph[1])  # in green equivalent rayleigh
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
    grey = np.array([0.80, 0.86, 0.82])  # faint aurora is greyish with a bit of green
    lin = (1 - s) * grey + s * chroma
    rgb = _srgb_gamma(lin * brightness_scale(lum, lo_r=300.0, hi_r=100_000.0))
    return tuple(float(x) for x in rgb)


# --------------------------------------------------------------------------------------
# lookup table
# --------------------------------------------------------------------------------------
LUT_EAVG_KEV = np.logspace(np.log10(0.1), np.log10(30.0), 31)
LUT_Q_MW_M2 = np.logspace(-2, 2, 25)


def build_lut() -> dict[str, np.ndarray]:
    """builds a table of brightness and color for a grid of mean energy x flux, so the
    website doesnt have to run the physics. brightness is just proportional to Q so each
    energy only needs one run"""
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
    """reads a value out of the table, interpolating in log space. stays at the edge values
    if you go outside the table"""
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
# how far away you can see it + is it dark
# --------------------------------------------------------------------------------------
def max_ground_range_km(h_km: float, min_elev_deg: float = 0.0) -> float:
    """how far away (km along the ground) aurora at height h_km can be and still be at
    least min_elev_deg above your horizon"""
    re, e = R_EARTH_KM, np.radians(min_elev_deg)
    # angle at the centre of the earth
    theta = np.arccos(re * np.cos(e) / (re + h_km)) - e
    return float(re * theta)


def sun_elevation_deg(
    time_utc: np.datetime64 | str, lat: np.ndarray, lon: np.ndarray
) -> np.ndarray:
    """how high the sun is in the sky in degrees (NOAA's simple formula, good to ~0.5 deg)"""
    t = np.datetime64(time_utc, "s")
    day0 = t.astype("datetime64[Y]")
    doy = (t - day0).astype("timedelta64[s]").astype(float) / 86400.0  # day of year with decimals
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
    """True if its dark enough, ie sun below -12 deg by default"""

    return sun_elevation_deg(time_utc, lat, lon) < sun_max_deg
