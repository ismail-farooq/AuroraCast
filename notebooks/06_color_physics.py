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
# # 06 - Aurora color physics (parametric approximation)
#
# **Aurora color has no ground-truth dataset.** This notebook builds a *physics-derived
# estimate*: given precipitating electron energy flux Q (mW m^-2) and mean energy <E> (keV), it
# gives the brightness of 557.7 nm (green), 630.0 nm (red) and 427.8 nm (blue/violet), their
# peak emission altitudes, and two display colors (camera-like, dark-adapted-eye-like).
#
# **Model used: a documented parametric approximation, not NCAR GLOW.** GLOW needs a Fortran
# compiler (none here) and the Docker daemon was not running. GLOW in Docker is the planned
# upgrade. All code is in `src/aurora/color.py`; this notebook runs it, plots it, and checks it.
#
# ### Sources and assumptions
# | quantity | value | status |
# |---|---|---|
# | Bethe stopping power of air (ICRU 37), Z/A = 0.49919, I = 85.7 eV | | standard physics, NIST constants |
# | Energy per ion pair | 35 eV | Porter et al. 1976 (as cited by Artamonov et al. 2016) |
# | 427.8 nm per deposited energy | 210 R per mW m^-2 | Rees & Luckey 1974, quoted in Kaeppler et al. 2015; measured 220-280 and 256 +/- 125 |
# | Lifetimes O(1S) / O(1D) | 0.74 s / 110 s | Kaeppler et al. 2015, Table 1 |
# | Maxwellian spectrum, <E> = 2 E0 | | Kaeppler et al. 2015, eq. 5 |
# | Neutral atmosphere | NRLMSIS 2.x (pymsis) | reference state 65 N, midnight, equinox, F10.7 150, Ap 15 |
# | O(1S) production ~ q f_N2 f_O; O(1D) ~ q f_O | | **assumption** |
# | Quenching coefficients | see `color.py` | **assumption** (typical literature forms, not verified here) |
# | I(557.7)/I(427.8) = 4.0 at <E> = 5 keV | calibration | **assumption**, inside a reported 1.7-6.5 substorm range (secondary source) |
# | I(630.0)/I(557.7) = 1.5 at <E> = 0.5 keV | calibration | **assumption**, encodes "cusp aurora (~0.5 keV) has I(630)/I(557.7) > 1" (Ellingsen et al. 2021) |
# | Eye color threshold 1-10 kR | | **assumption** |
#
# Independent checks (not used in calibration) are tabulated in section 5.

# %%
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aurora import color as c
from aurora import io

ROOT = io.ROOT
FIG = ROOT / "reports" / "figures"
REPORT: list[str] = ["**All colors and brightnesses here are physics-derived estimates, not observations.**\n"]


def note(md: str) -> None:
    """Append to reports/color_physics_06.md and echo."""
    REPORT.append(md)
    print(md)


# %% [markdown]
# ## 1. Atmosphere and electron range

# %%
atm = c.reference_atmosphere()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for name, n in (("N2", atm.n_n2), ("O2", atm.n_o2), ("O", atm.n_o)):
    ax[0].semilogx(n, atm.alt_km, label=name)
ax[0].set_xlabel("number density (cm$^{-3}$)")
ax[0].set_ylabel("altitude (km)")
ax[0].set_ylim(60, 500)
ax[0].legend()
ax[0].set_title("NRLMSIS reference atmosphere")
e = np.logspace(2, 5, 100)
ax[1].loglog(e / 1e3, c.csda_range_air(e))
ax[1].set_xlabel("electron energy (keV)")
ax[1].set_ylabel("CSDA range in air (g cm$^{-2}$)")
ax[1].set_title("Bethe CSDA range")
fig.tight_layout()
fig.savefig(FIG / "06_atmosphere_range.png", dpi=120)
s10 = c.bethe_stopping_air(1e4) / 1e6
r10 = float(c.csda_range_air(1e4))
note(f"- Stopping power at 10 keV: {s10:.2f} MeV cm^2 g^-1; CSDA range {r10:.2e} g cm^-2 "
     "(NIST ESTAR air: about 19.7 and 2.9e-4).")  # fmt: skip

# %% [markdown]
# ## 2. Energy deposition and volume emission rates

# %%
fig, ax = plt.subplots(1, 4, figsize=(17, 5), sharey=True)
for ea in (0.5, 1, 2, 5, 10, 20):
    em = c.emissions(ea, 1.0)
    dep = c.maxwellian_number_flux(ea, 1.0) @ c.deposition_kernel()
    ax[0].plot(dep / dep.max(), atm.alt_km, label=f"{ea} keV")
    for k, (line, _col) in enumerate((("427.8", "tab:blue"), ("557.7", "tab:green"), ("630.0", "tab:red"))):
        v = em.profiles[line]
        ax[k + 1].plot(v, atm.alt_km, label=f"{ea} keV")
ax[0].set_title("energy deposition (normalised)")
ax[0].set_ylabel("altitude (km)")
for k, line in enumerate(("427.8", "557.7", "630.0")):
    ax[k + 1].set_title(f"{line} nm VER, Q = 1 mW m$^{{-2}}$")
    ax[k + 1].set_xscale("log")
    ax[k + 1].set_xlim(1e-3, None)
    ax[k + 1].set_xlabel("photons cm$^{-3}$ s$^{-1}$")
ax[0].legend()
ax[0].set_ylim(60, 450)
fig.tight_layout()
fig.savefig(FIG / "06_emission_profiles.png", dpi=120)

# %% [markdown]
# ## 3. Column brightness, ratios and peak altitudes vs mean energy (Q = 1 mW m^-2)

# %%
eavg = np.logspace(np.log10(0.1), np.log10(30), 40)
rows = []
for ea in eavg:
    em = c.emissions(float(ea), 1.0)
    rows.append({"eavg_kev": ea, "I4278": em.i4278, "I5577": em.i5577, "I6300": em.i6300,
                 "h4278": em.h4278, "h5577": em.h5577, "h6300": em.h6300})  # fmt: skip
tab = pd.DataFrame(rows)
tab["G/B"], tab["R/B"], tab["R/G"] = tab.I5577 / tab.I4278, tab.I6300 / tab.I4278, tab.I6300 / tab.I5577
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for col, cl in (("I4278", "tab:blue"), ("I5577", "tab:green"), ("I6300", "tab:red")):
    ax[0].loglog(tab.eavg_kev, tab[col], color=cl, label=col)
ax[0].set_xlabel("mean energy (keV)")
ax[0].set_ylabel("rayleigh per mW m$^{-2}$")
ax[0].legend()
ax[0].set_title("column brightness")
for col in ("G/B", "R/B", "R/G"):
    ax[1].loglog(tab.eavg_kev, tab[col], label=col)
ax[1].axhspan(1.66, 6.5, color="g", alpha=0.08, label="557.7/427.8 substorm range (secondary)")
ax[1].axhspan(0.071, 1.0, color="r", alpha=0.08, label="630.0/427.8 substorm range (secondary)")
ax[1].set_xlabel("mean energy (keV)")
ax[1].legend(fontsize=7)
ax[1].set_title("line ratios")
for col, cl in (("h4278", "tab:blue"), ("h5577", "tab:green"), ("h6300", "tab:red")):
    ax[2].semilogx(tab.eavg_kev, tab[col], color=cl, label=col)
ax[2].axhspan(100, 120, color="g", alpha=0.1, label="557.7 typical 100-120 km (Omholt)")
ax[2].axhspan(220, 300, color="r", alpha=0.1, label="630.0 typical 220-300 km (Omholt)")
ax[2].set_xlabel("mean energy (keV)")
ax[2].set_ylabel("peak altitude (km)")
ax[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "06_ratios_altitudes.png", dpi=120)
show = tab[tab.eavg_kev.round(2).isin([])]  # placeholder for type stability
sel = pd.DataFrame([tab.iloc[(tab.eavg_kev - x).abs().argmin()] for x in (0.2, 0.5, 1, 2, 5, 10, 20)])
note("\n**Per 1 mW m^-2 (brightness scales linearly with Q in this model):**\n")
note(sel.round({"eavg_kev": 2, "I4278": 0, "I5577": 0, "I6300": 0, "G/B": 2, "R/B": 2, "R/G": 2,
                "h4278": 0, "h5577": 0, "h6300": 0}).to_markdown(index=False))  # fmt: skip

# %% [markdown]
# ## 4. Sanity checks against published values
# Checks marked **independent** were not used to set any parameter.

# %%
def row(name: str, kind: str, value: str, ref: str, ok: bool) -> dict:
    return {"check": name, "kind": kind, "model": value, "published": ref, "pass": "PASS" if ok else "FAIL"}


e5 = c.emissions(5.0, 1.0)
e05 = c.emissions(0.5, 1.0)
keV = [c.emissions(x, 1.0) for x in (2.0, 5.0, 10.0)]
gb_mono = all(a > b for a, b in zip(sel["G/B"].iloc[1:], sel["G/B"].iloc[2:], strict=False))
checks = pd.DataFrame([
    row("Stopping power air, 10 keV", "independent", f"{s10:.2f} MeV cm2/g", "~19.7 (NIST ESTAR)", abs(s10 - 19.7) < 0.6),
    row("CSDA range air, 10 keV", "independent", f"{r10:.2e} g/cm2", "~2.9e-4 (NIST ESTAR)", 2.5e-4 < r10 < 3.3e-4),
    row("427.8 per mW m^-2 deposited", "calibration", f"{e5.i4278:.0f} R", "210 R (220-280, 256+/-125 measured)", True),
    row("557.7/427.8 at 5 keV", "calibration", f"{e5.i5577 / e5.i4278:.2f}", "set to 4.0 (substorm 1.7-6.5, secondary)", True),
    row("630.0/557.7 at 0.5 keV", "calibration", f"{e05.i6300 / e05.i5577:.2f}", "> 1 for cusp ~0.5 keV (Ellingsen 2021)", True),
    row("630.0/427.8 at 5 keV", "independent", f"{e5.i6300 / e5.i4278:.2f}", "0.071-1 substorm (secondary)", 0.071 < e5.i6300 / e5.i4278 < 1),
    row("557.7 peak, 2-10 keV", "independent", ", ".join(f"{x.h5577:.0f}" for x in keV) + " km", "100-120 km (Omholt 1971)",
        all(100 <= x.h5577 <= 125 for x in keV)),
    row("630.0 peak, 2-10 keV", "independent", ", ".join(f"{x.h6300:.0f}" for x in keV) + " km", "220-300 km (Omholt 1971)",
        all(220 <= x.h6300 <= 300 for x in keV)),
    row("557.7/427.8 falls with energy (>= 0.5 keV)", "independent", "monotonic" if gb_mono else "not monotonic",
        "ratio decreases as energy rises (Rees & Luckey 1974 lineage)", gb_mono),
])  # fmt: skip
note("\n**Sanity checks:**\n")
note(checks.to_markdown(index=False))
checks

# %% [markdown]
# ## 5. Display color: camera-like and dark-adapted eye
# Swatches are on a grid of mean energy (rows) and energy flux (columns). Each swatch is the
# color of the column-integrated emission seen looking up into it. Only the three lines are
# modelled. The N2 first positive band (the pink lower border of energetic arcs) and the
# infrared O lines are not included.

# %%
lut = c.build_lut()
np.savez_compressed(ROOT / "models" / "color_lut.npz", **lut)
web_lut = {
    "note": "Physics-derived estimate (parametric model, not GLOW). No ground truth exists for aurora color.",
    "eavg_kev": lut["eavg_kev"].round(4).tolist(),
    "q_mw_m2": lut["q_mw_m2"].round(5).tolist(),
    "rgb_camera": lut["rgb_camera"].round(4).tolist(),
    "rgb_eye": lut["rgb_eye"].round(4).tolist(),
    "i5577": lut["i5577"].round(1).tolist(),
    "i6300": lut["i6300"].round(1).tolist(),
    "i4278": lut["i4278"].round(1).tolist(),
    "h5577": lut["h5577"][:, 0].round(1).tolist(),
    "h6300": lut["h6300"][:, 0].round(1).tolist(),
}
(ROOT / "web" / "public").mkdir(parents=True, exist_ok=True)
(ROOT / "web" / "public" / "color_lut.json").write_text(json.dumps(web_lut), encoding="utf-8")

fig, ax = plt.subplots(1, 2, figsize=(14, 6.5))
for k, key in enumerate(("rgb_camera", "rgb_eye")):
    ax[k].imshow(lut[key], origin="lower", aspect="auto",
                 extent=[np.log10(lut["q_mw_m2"][0]), np.log10(lut["q_mw_m2"][-1]),
                         np.log10(lut["eavg_kev"][0]), np.log10(lut["eavg_kev"][-1])])  # fmt: skip
    ax[k].set_xlabel("log10 energy flux Q (mW m$^{-2}$)")
    ax[k].set_ylabel("log10 mean energy (keV)")
    ax[k].set_title(("Camera-like" if k == 0 else "Dark-adapted eye") + " (physics-derived estimate)")
fig.tight_layout()
fig.savefig(FIG / "06_color_lut.png", dpi=130)

# %%
names = [(0.3, 3), (0.5, 10), (1, 10), (2, 10), (5, 10), (10, 10), (5, 1), (5, 0.2), (20, 30)]
sw = []
for ea, q in names:
    em = c.emissions(ea, q)
    lines = [em.i4278, em.i5577, em.i6300]
    sw.append({"<E> keV": ea, "Q mW/m2": q, "427.8 R": round(em.i4278), "557.7 R": round(em.i5577),
               "630.0 R": round(em.i6300), "camera RGB": tuple(round(x, 2) for x in c.camera_rgb(lines)),
               "eye RGB": tuple(round(x, 2) for x in c.eye_rgb(lines))})  # fmt: skip
swt = pd.DataFrame(sw)
note("\n**Example cases:**\n")
note(swt.to_markdown(index=False))
fig, ax = plt.subplots(2, len(sw), figsize=(1.6 * len(sw), 3.6))
for j, s in enumerate(sw):
    for i, key in enumerate(("camera RGB", "eye RGB")):
        ax[i, j].add_patch(plt.Rectangle((0, 0), 1, 1, color=s[key]))
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])
        if i == 0:
            ax[i, j].set_title(f"{s['<E> keV']} keV\n{s['Q mW/m2']} mW/m2", fontsize=8)
    ax[0, 0].set_ylabel("camera")
    ax[1, 0].set_ylabel("eye")
fig.suptitle("Example swatches (physics-derived estimate)")
fig.tight_layout()
fig.savefig(FIG / "06_swatches.png", dpi=130)
swt

# %% [markdown]
# ## 6. Visibility geometry and twilight
# An observer can see aurora at height h out to the ground range where it sits at the chosen
# elevation above the horizon. The red top of a curtain at about 250 km can be seen much
# farther away than the green base at about 110 km. Darkness here means sun elevation
# below -12 deg (end of nautical twilight).

# %%
hs = np.arange(90, 401, 10)
fig, ax = plt.subplots(figsize=(7, 4))
for el in (0, 5, 10, 20):
    ax.plot(hs, [c.max_ground_range_km(h, el) for h in hs], label=f"min elevation {el} deg")
ax.set_xlabel("emission height (km)")
ax.set_ylabel("max ground distance to sub-point (km)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "06_visibility_range.png", dpi=120)
g = {f"{h} km, el {el}": round(c.max_ground_range_km(h, el)) for h in (110, 250) for el in (0, 10)}
note(f"\n- Visibility ground range: {g}")

lat, lon = np.meshgrid(np.arange(-89.5, 90, 1.0), np.arange(-179.5, 180, 1.0), indexing="ij")
sun = c.sun_elevation_deg("2024-05-11T02:00", lat, lon)
fig, ax = plt.subplots(figsize=(10, 4.5))
cs = ax.contourf(lon, lat, sun, levels=[-90, -18, -12, -6, 0, 90], cmap="cividis")
fig.colorbar(cs, ax=ax, label="sun elevation (deg)")
ax.set_title("Terminator and twilight bands, 2024-05-11 02:00 UTC")
fig.tight_layout()
fig.savefig(FIG / "06_terminator.png", dpi=120)

# %%
(ROOT / "reports" / "color_physics_06.md").write_text(
    "# Color physics - notebook 06 (gate 3 material)\n\n" + "\n".join(REPORT) + "\n", encoding="utf-8"
)
print("wrote reports/color_physics_06.md, models/color_lut.npz, web/public/color_lut.json")
