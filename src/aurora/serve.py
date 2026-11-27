"""Live serving: SWPC/GFZ/DONKI feeds -> features -> predictions -> one JSON snapshot.

Used by the single poller process (`api/poller.py`); FastAPI workers only read the snapshot
(CLAUDE.md, 2026-11-25). Everything the models see is built with the same functions as in
training (`aurora.features`), from inputs the live system has (live parity, 2026-11-24):

- Solar wind: SWPC RTSW 1-min mag + wind from the *active* L1 spacecraft (~24 h of history),
  shifted to the bow-shock nose with `coords.flat_delay_s` (X from the RTSW ephemeris, Vx from
  the wind feed), then averaged onto a 1-min grid; hourly means (>= 30 of 60 min) feed the
  Kp/Dst models.
- Kp: SWPC planetary Kp (estimated, 3-h, labelled by interval start). Training: GFZ definitive.
- Dst: SWPC copy of Kyoto quick-look Dst, labelled by hour start (verified 2026-11-27 against
  Kyoto's own table: tag 12:00 = Kyoto hour 13 = 12-13 UT). The current hour is partial; the
  features only use completed hours. Training: OMNI Dst.
- F10.7: *adjusted* (1 AU) daily flux, as in training (OMNI F10.7 = GFZ F10.7adj on 99.1% of
  days). Source: the GFZ daily file (current to yesterday); days it lacks are filled from the
  SWPC noon observed flux x r^2 (r = Sun-Earth distance, AU). Verified 2026-11-27: SWPC noon
  = GFZ observed within 0.5 sfu; GFZ adjusted / observed = r^2 within 0.0023.
- CMEs: NASA DONKI CME API, last `DONKI_DAYS` days.

Flux and mean-energy predictions use the reference satellite `REFERENCE_SAT` (see the model
card) on a 1 x 1 deg geographic grid, limited to the analysis domain |AACGM| >= 45 deg.
"""

from __future__ import annotations

import gzip
import hashlib
import io as _io
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from aurora import coords, io
from aurora import features as F
from aurora import models as M
from aurora import oval as O
from aurora.cleaning import DOMAIN_MIN_ABS_AACGM

ROOT = Path(__file__).resolve().parents[2]
SWPC = io.SWPC
REFERENCE_SAT = 17  # F17: see model card ("Reference satellite")
GRID_STEP_DEG = 1.0
GRID_MIN_ABS_GEO_LAT = 30.0  # geographic cells below this never reach |AACGM| >= 45
DISPLAY_MIN_FLUX = 0.05  # mW m^-2; cells below are left out of the payload (quiet-band floor)
HOURLY_MIN_MINUTES = 30  # an hourly solar-wind mean needs >= 30 of its 60 minutes
DONKI_DAYS = 12  # covers the 240-h look-back of `cme_hours_since` and Enlil arrivals
LEAD_MIN_MINUTES = 10  # offer a "lead" frame only if propagation gives >= 10 min ahead
SNAPSHOT_VERSION = 1


@dataclass(frozen=True)
class Feed:
    """One live source: URL, refresh period (s) and payload kind ('json' or 'text')."""

    url: str
    every_s: int
    kind: str = "json"


FEEDS: dict[str, Feed] = {
    "rtsw_mag": Feed(io.URL_RTSW["mag"], 60),
    "rtsw_wind": Feed(io.URL_RTSW["wind"], 60),
    "rtsw_ephem": Feed(io.URL_RTSW["ephem"], 3600),
    "kp": Feed(f"{SWPC}/products/noaa-planetary-k-index.json", 300),
    "dst": Feed(f"{SWPC}/products/kyoto-dst.json", 300),
    "f107_swpc": Feed(f"{SWPC}/json/f107_cm_flux.json", 3600),
    "gfz_kp_f107": Feed(io.URL_GFZ_KP, 6 * 3600, "text"),
    "donki_cme": Feed(io.URL_DONKI.format(kind="CME"), 1800),
}


# --------------------------------------------------------------------------------------
# Fetchers (network for the poller, recorded files for tests)
# --------------------------------------------------------------------------------------
class HttpFetcher:
    """Fetch a feed over HTTP. DONKI gets the NASA key from the environment (never logged)."""

    def __init__(self) -> None:
        io._load_dotenv()
        self.session = io.session()

    def __call__(self, name: str, now: datetime) -> object:
        feed = FEEDS[name]
        params = None
        if name == "donki_cme":
            start = (now - timedelta(days=DONKI_DAYS)).date().isoformat()
            params = {"startDate": start, "endDate": now.date().isoformat(),
                      "api_key": os.environ.get("NASA_API_KEY", "").strip() or "DEMO_KEY"}  # fmt: skip
        r = self.session.get(feed.url, params=params, timeout=60)
        r.raise_for_status()
        if feed.kind == "text":
            return r.text
        return r.json() if r.text.strip() else []


class FixtureFetcher:
    """Read recorded feed responses `<dir>/<name>.json.gz` / `<name>.txt.gz` (tests, demos)."""

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)

    def __call__(self, name: str, now: datetime) -> object:
        kind = FEEDS[name].kind
        p = self.dir / f"{name}.{'txt' if kind == 'text' else 'json'}.gz"
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return f.read() if kind == "text" else json.load(f)


# --------------------------------------------------------------------------------------
# Parsing and propagation
# --------------------------------------------------------------------------------------
def rtsw_to_bsn(
    mag: list[dict], wind: list[dict], ephem: list[dict], x_bsn_re: float = coords.NOMINAL_BSN_X_RE
) -> tuple[pd.DataFrame, dict]:
    """Active-spacecraft RTSW at L1 -> 1-min solar wind at the bow-shock nose (BSN).

    Each L1 minute t is moved to t + dt with dt = (X_sc - X_bsn) / |Vx| (`coords.flat_delay_s`),
    rounded to the minute, and minutes landing on the same BSN minute are averaged. Returns a
    frame indexed by BSN minute with `features.SW_COLS` plus `source`, and metadata (spacecraft,
    newest L1 time, mean delay).
    """
    m, w, e = io.parse_rtsw(mag), io.parse_rtsw(wind), io.parse_rtsw(ephem)
    if m.empty or w.empty:
        raise ValueError("RTSW mag or wind feed has no active rows")
    for d in (m, w):
        d["time"] = d["time"].dt.floor("min")
    m = m.drop_duplicates("time", keep="last").set_index("time")
    w = w.drop_duplicates("time", keep="last").set_index("time")
    df = pd.DataFrame(
        {
            "by_gsm_nt": m["by_gsm"],
            "bz_gsm_nt": m["bz_gsm"],
            "b_mag_nt": m["bt"],
        }
    ).join(
        pd.DataFrame(
            {
                "v_kms": w["proton_speed"],
                "n_cc": w["proton_density"],
                "t_k": w["proton_temperature"],
                "vx_kms": w["proton_vx_gse"],
                "src_w": w["source"],
            }
        ),
        how="outer",
    )
    df["source"] = m["source"].reindex(df.index).fillna(df.pop("src_w"))
    df = df.apply(lambda c: pd.to_numeric(c, errors="coerce") if c.name != "source" else c)
    # spacecraft X (Re) from the hourly ephemeris, interpolated in time (same spacecraft only)
    e = e.drop_duplicates("time", keep="last").set_index("time")
    x_re = pd.to_numeric(e["x_gse"], errors="coerce") / coords.RE_KM
    xi = np.interp(
        df.index.asi8.astype(float), x_re.index.asi8.astype(float), x_re.to_numpy(dtype=float)
    ) if len(x_re) else np.full(len(df), np.nan)  # fmt: skip
    vx = df["vx_kms"].interpolate(limit=10, limit_direction="both")
    dt_s = coords.flat_delay_s(xi, vx.to_numpy(dtype=float), x_bsn_re)
    t_bsn = (df.index + pd.to_timedelta(dt_s, unit="s")).round("min")
    ok = ~pd.isna(t_bsn)
    num = df.loc[ok, F.SW_COLS].copy()
    num.index = t_bsn[ok]
    sw = num.groupby(level=0).mean()
    sw = sw.reindex(pd.date_range(sw.index.min(), sw.index.max(), freq="1min", name="time"))
    src = df.loc[ok, "source"]
    src.index = t_bsn[ok]
    sw["source"] = src.groupby(level=0).last().reindex(sw.index)
    meta = {
        "spacecraft": sorted(set(df["source"].dropna())),
        "newest_l1": df.index.max(),
        "newest_bsn": sw[F.SW_COLS].dropna(how="all").index.max(),
        "mean_delay_min": float(np.nanmean(dt_s) / 60) if np.isfinite(dt_s).any() else None,
        "x_sc_re": float(np.nanmean(xi)) if np.isfinite(xi).any() else None,
    }
    return sw, meta


def hourly_from_1min(sw: pd.DataFrame, min_minutes: int = HOURLY_MIN_MINUTES) -> pd.DataFrame:
    """OMNI-hourly-like frame (time = hour start) for `features.hourly_sw_features`:
    by/bz GSM, b_mag_avg_nt (mean |B|), v, n, T; an hour needs `min_minutes` valid minutes."""
    cols = {"by_gsm_nt": "by_gsm_nt", "bz_gsm_nt": "bz_gsm_nt", "b_mag_nt": "b_mag_avg_nt",
            "v_kms": "v_kms", "n_cc": "n_cc", "t_k": "t_k"}  # fmt: skip
    g = sw[list(cols)].resample("1h")
    h = g.mean().where(g.count() >= min_minutes).rename(columns=cols)
    return h.rename_axis("time").reset_index()


def parse_swpc_kp(records: list[dict]) -> pd.Series:
    """SWPC planetary Kp JSON -> Kp (float, thirds) indexed by 3-h interval start (UTC)."""
    d = pd.DataFrame.from_records(records)
    t = pd.to_datetime(d["time_tag"], utc=True)
    return pd.Series(pd.to_numeric(d["Kp"], errors="coerce").to_numpy(), index=t).dropna()


def parse_swpc_dst(records: list[dict]) -> pd.Series:
    """SWPC Kyoto Dst JSON -> Dst (nT) indexed by hour start (UTC)."""
    d = pd.DataFrame.from_records(records)
    t = pd.to_datetime(d["time_tag"], utc=True)
    return pd.Series(pd.to_numeric(d["dst"], errors="coerce").to_numpy(), index=t).dropna()


def sun_earth_distance_au(days: pd.DatetimeIndex) -> np.ndarray:
    """Sun-Earth distance (AU) from day of year, r = 1 - e cos(2 pi (doy - 4) / 365.256)."""
    doy = pd.DatetimeIndex(days).dayofyear.to_numpy()
    return 1.0 - 0.01672 * np.cos(2 * np.pi * (doy - 4) / 365.256)


def f107_adjusted_daily(gfz_text: str, swpc_records: list[dict]) -> tuple[pd.Series, dict]:
    """Daily adjusted F10.7 (sfu, index = UTC day start): GFZ F10.7adj where published, else the
    SWPC noon observed flux x r^2. Returns the series and per-day source counts."""
    g = io.parse_gfz_kp(_io.StringIO(gfz_text))
    g = g.groupby(g.time.dt.floor("1D"))["f107adj"].first()
    g = g[g > 0]
    s = pd.DataFrame.from_records(swpc_records)
    if not s.empty:
        s = s[(s.get("frequency") == 2800) & (s.get("reporting_schedule") == "Noon")]
    if not s.empty:
        day = pd.to_datetime(s["time_tag"], utc=True).dt.floor("1D")
        obs = pd.Series(pd.to_numeric(s["flux"], errors="coerce").to_numpy(), index=day)
        obs = obs[~obs.index.duplicated(keep="last")].dropna()
        adj = obs * sun_earth_distance_au(obs.index) ** 2
        fill = adj[~adj.index.isin(g.index)]
    else:
        fill = pd.Series(dtype=float)
    out = pd.concat([g, fill]).sort_index()
    return out, {"gfz_days": int(len(g)), "swpc_fill_days": int(len(fill)),
                 "newest_gfz": g.index.max() if len(g) else None}  # fmt: skip


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
MANIFEST = ROOT / "models" / "deploy_manifest.json"


@dataclass
class Bundle:
    """The deployed models: split B flux and mean energy (+ flux CQR) and the 8 Kp/Dst models."""

    flux: object
    eavg: object
    flux_cqr: M.CQR
    kpdst: dict[str, tuple[object, M.CQR]]
    info: dict = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in 1 MB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(man: dict, base: Path) -> None:
    """Check every file in the manifest's `sha256` map exists under `base` with that hash.

    Raises FileNotFoundError / ValueError naming every bad file, so a partial or corrupted
    upload stops the poller at startup instead of serving wrong predictions.
    """
    hashes = man.get("sha256") or {}
    if not hashes:
        raise ValueError("deploy manifest has no sha256 map")
    missing = [f for f in hashes if not (base / f).is_file()]
    if missing:
        raise FileNotFoundError(f"model files missing under {base}: {missing}")
    bad = [f for f, h in hashes.items() if sha256_file(base / f) != h]
    if bad:
        raise ValueError(f"model files do not match deploy_manifest.json sha256: {bad}")


def load_bundle(manifest: Path = MANIFEST, verify: bool = True) -> Bundle:
    """Load the models listed in `models/deploy_manifest.json` (paths relative to models/),
    after checking their sha256 hashes (`verify_manifest`)."""
    import lightgbm as lgb

    man = json.loads(Path(manifest).read_text(encoding="utf-8"))
    base = Path(manifest).parent
    if verify:
        verify_manifest(man, base)

    def booster(rel: str):
        return lgb.Booster(model_file=str(base / rel))

    kd = {t: (booster(v["model"]), M.CQR.load(base / v["cqr"])) for t, v in man["kpdst"].items()}
    return Bundle(flux=booster(man["flux"]["model"]), eavg=booster(man["eavg"]["model"]),
                  flux_cqr=M.CQR.load(base / man["flux"]["cqr"]), kpdst=kd, info=man)  # fmt: skip


# --------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------
_GRID_CACHE: dict[str, tuple[np.ndarray, ...]] = {}


def geo_grid(day: pd.Timestamp, step: float = GRID_STEP_DEG) -> tuple[np.ndarray, ...]:
    """Geographic cell centres with |lat| >= GRID_MIN_ABS_GEO_LAT and their AACGM mlat/mlon
    at 110 km (coefficients for `day`), limited to |AACGM| >= the analysis domain. Cached."""
    key = f"{pd.Timestamp(day):%Y-%m-%d}/{step}"
    if key not in _GRID_CACHE:
        lat = np.arange(-90 + step / 2, 90, step)
        lon = np.arange(-180 + step / 2, 180, step)
        la, lo = (a.ravel() for a in np.meshgrid(lat, lon, indexing="ij"))
        keep = np.abs(la) >= GRID_MIN_ABS_GEO_LAT
        la, lo = la[keep], lo[keep]
        t = pd.Series([pd.Timestamp(day)] * len(la))
        mlat, mlon, _ = coords.geo_to_aacgm(t, la, lo, np.full(len(la), 110.0))
        dom = np.isfinite(mlat) & (np.abs(mlat) >= DOMAIN_MIN_ABS_AACGM)
        _GRID_CACHE.clear()
        _GRID_CACHE[key] = (la[dom], lo[dom], mlat[dom], mlon[dom])
    return _GRID_CACHE[key]


def predict_oval(bundle: Bundle, inp: F.FeatureInputs, t: pd.Timestamp) -> dict:
    """Flux (point + 90% CQR interval, Kp-binned) and mean energy on the geographic grid at
    time `t`, plus the equatorward boundary per hemisphere and longitude."""
    la, lo, mlat, mlon = geo_grid(t.floor("1D"))
    mlt = coords.mlt_from_mlon(pd.Series([t] * len(mlon)), mlon)
    tl = F.time_level_flux_features(inp, pd.DatetimeIndex([t]))
    X = F.grid_flux_features(tl, mlat, mlt, REFERENCE_SAT)
    lf = bundle.flux.predict(X)
    le = bundle.eavg.predict(X)
    lev = M.kp_level(tl["kp_last"].to_numpy())[0]
    lo_f, hi_f = bundle.flux_cqr.predict(X, groups=np.full(len(X), lev))
    f, flo, fhi = 10.0**lf, 10.0 ** np.minimum(lo_f, lf), 10.0 ** np.maximum(hi_f, lf)
    show = fhi >= DISPLAY_MIN_FLUX
    cells = np.column_stack([la, lo, f, flo, fhi, 10.0**le])[show]
    return {
        "valid_at": t,
        "kp_level": M.KP_LEVEL_NAMES[lev],
        "features": {k: _num(v) for k, v in tl.iloc[0].items()},
        "cells": np.round(cells, 4).tolist(),
        "boundary": boundaries(la, lo, f, flo, fhi),
    }


def boundaries(la, lo, f, flo, fhi, threshold: float = O.BOUNDARY_THRESHOLD) -> list[dict]:
    """Equatorward boundary per hemisphere and geographic longitude: the lowest |lat| in the
    domain where predicted flux >= `threshold`. `lat_lo`/`lat_hi` use the upper/lower ends of the
    per-cell 90% flux intervals (not a calibrated interval for the boundary itself)."""
    out = []
    df = pd.DataFrame({"lat": la, "lon": lo, "f": f, "flo": flo, "fhi": fhi})
    df["hemi"] = np.where(df.lat >= 0, "N", "S")
    df["alat"] = df.lat.abs()
    for (h, lon), g in df.groupby(["hemi", "lon"], sort=True):

        def edge(col: str, g=g) -> float | None:
            v = g.alat[g[col] >= threshold]
            return float(v.min()) if len(v) else None

        b, b_lo, b_hi = edge("f"), edge("fhi"), edge("flo")
        sign = 1 if h == "N" else -1
        out.append({"hemi": h, "lon": float(lon),
                    "lat": None if b is None else sign * b,
                    "lat_lo": None if b_lo is None else sign * b_lo,
                    "lat_hi": None if b_hi is None else sign * b_hi})  # fmt: skip
    return out


def predict_kpdst(bundle: Bundle, inp: F.FeatureInputs, hourly: pd.DataFrame, t0: pd.Timestamp):
    """Kp and Dst forecasts issued at hour boundary `t0` with 90% CQR intervals (Kp-binned)."""
    hs = F.hourly_sw_features(hourly)
    row = hs[hs.time == t0].drop(columns="time").reset_index(drop=True)
    if row.empty:
        row = pd.DataFrame([dict.fromkeys(F.HOURLY_SW_FEATURES, np.nan)])
    X = pd.concat([row, F.index_features(inp, pd.DatetimeIndex([t0]))], axis=1)[F.KPDST_FEATURES]
    lev = M.kp_level(X["kp_last"].to_numpy())
    out = []
    for tgt, (mdl, cqr) in bundle.kpdst.items():
        p = float(mdl.predict(X)[0])
        lo, hi = cqr.predict(X, groups=lev)
        out.append({"target": tgt, "issued_at": t0, "value": p,
                    "lo": float(min(lo[0], p)), "hi": float(max(hi[0], p))} | _window(tgt, t0))  # fmt: skip
    return out, {k: _num(v) for k, v in X.iloc[0].items()}


def _window(tgt: str, t0: pd.Timestamp) -> dict:
    if tgt.endswith("_1h"):
        return {"start": t0, "end": t0 + pd.Timedelta(hours=1), "horizon_h": 1, "kind": "hour"}
    k = int(tgt[-1])
    return {"start": t0 + pd.Timedelta(hours=24 * (k - 1)), "end": t0 + pd.Timedelta(hours=24 * k),
            "horizon_h": 24 * k, "kind": "day_max" if tgt.startswith("kp") else "day_min"}  # fmt: skip


def _num(v):
    v = float(v)
    return None if not np.isfinite(v) else round(v, 4)


# --------------------------------------------------------------------------------------
# One poll cycle
# --------------------------------------------------------------------------------------
@dataclass
class FeedState:
    """Last successful payload of a feed and the outcome of the last attempt."""

    payload: object = None
    fetched_at: datetime | None = None
    attempted_at: datetime | None = None
    error: str | None = None


class LiveState:
    """Feed cache shared across poll cycles: each feed is refreshed when its period elapses."""

    def __init__(self, fetch: Callable[[str, datetime], object]) -> None:
        self.fetch = fetch
        self.feeds = {n: FeedState() for n in FEEDS}

    def refresh(self, now: datetime, force: bool = False) -> None:
        for name, feed in FEEDS.items():
            st = self.feeds[name]
            due = st.attempted_at is None or (now - st.attempted_at).total_seconds() >= feed.every_s
            if not (due or force):
                continue
            st.attempted_at = now
            try:
                st.payload, st.fetched_at, st.error = self.fetch(name, now), now, None
            except Exception as exc:  # keep the last good payload, report the failure
                st.error = f"{type(exc).__name__}: {exc}"[:300]


def build_snapshot(state: LiveState, bundle: Bundle, now: datetime) -> dict:
    """Features and predictions from the cached feeds. Never raises for a single failed feed:
    the failure is reported and the affected outputs are left out or NaN."""
    p = {n: s.payload for n, s in state.feeds.items()}
    notes: list[str] = []
    t_now = pd.Timestamp(now).tz_convert("UTC").floor("min")
    sw, swm = rtsw_to_bsn(p["rtsw_mag"], p["rtsw_wind"], p["rtsw_ephem"])
    kp3 = parse_swpc_kp(p["kp"]) if p["kp"] else pd.Series(dtype=float)
    dst = parse_swpc_dst(p["dst"]) if p["dst"] else pd.Series(dtype=float)
    f107, f107m = (f107_adjusted_daily(p["gfz_kp_f107"], p["f107_swpc"] or [])
                   if p["gfz_kp_f107"] else (pd.Series(dtype=float), {}))  # fmt: skip
    if p["donki_cme"] is None:
        notes.append("DONKI unavailable: CME features use 'no recent CME' values")
    cme = io.parse_donki_cme(p["donki_cme"] or [])
    if cme.empty:
        cme = pd.DataFrame(columns=["time", "speed_kms", "longitude_deg", "half_angle_deg",
                                    "enlil_arrival"])  # fmt: skip
    inp = F.FeatureInputs(omni1=sw[F.SW_COLS], kp3=kp3, dst=dst, f107=f107, cme=cme)

    newest_bsn = swm["newest_bsn"]
    frames = {"now": min(t_now, newest_bsn)}
    if newest_bsn - t_now >= pd.Timedelta(minutes=LEAD_MIN_MINUTES):
        frames["lead"] = newest_bsn
    elif newest_bsn < t_now:
        notes.append(f"solar wind at the bow shock is {(t_now - newest_bsn).total_seconds() / 60:.0f} "
                     "min old; the 'now' frame is valid at the newest solar-wind time")  # fmt: skip
    ovals = {k: predict_oval(bundle, inp, t) for k, t in frames.items()}
    t0 = t_now.floor("1h")
    kpdst, kpdst_x = predict_kpdst(bundle, inp, hourly_from_1min(sw), t0)

    last = sw[F.SW_COLS].dropna(how="all")
    cur = last.iloc[-30:].mean()  # 30-min mean at the BSN (what the flux model sees)
    conditions = {
        "time": newest_bsn,
        "window_min": 30,
        "bz_gsm_nt": _num(cur.bz_gsm_nt), "by_gsm_nt": _num(cur.by_gsm_nt),
        "bt_nt": _num(cur.b_mag_nt), "speed_kms": _num(cur.v_kms), "density_cc": _num(cur.n_cc),
        "kp": _num(kp3.iloc[-1]) if len(kp3) else None,
        "kp_time": kp3.index[-1] if len(kp3) else None,
        "dst_nt": _num(dst[dst.index <= t_now - pd.Timedelta(hours=1)].iloc[-1]) if len(dst) else None,
        "spacecraft": ",".join(swm["spacecraft"]),
        "propagation_delay_min": swm["mean_delay_min"],
        "newest_l1": swm["newest_l1"],
    }  # fmt: skip
    sources = {
        n: {
            "fetched_at": s.fetched_at,
            "attempted_at": s.attempted_at,
            "ok": s.error is None,
            "error": s.error,
            "url": FEEDS[n].url,
        }  # fmt: skip
        for n, s in state.feeds.items()
    }
    sources["rtsw_mag"]["newest_data"] = swm["newest_l1"]
    sources["kp"]["newest_data"] = kp3.index.max() if len(kp3) else None
    sources["dst"]["newest_data"] = dst.index.max() if len(dst) else None
    sources["gfz_kp_f107"]["newest_data"] = f107m.get("newest_gfz")
    sources["gfz_kp_f107"]["swpc_fill_days"] = f107m.get("swpc_fill_days")
    sources["donki_cme"]["n_cme"] = int(len(cme))
    return {
        "version": SNAPSHOT_VERSION,
        "generated_at": pd.Timestamp(now).tz_convert("UTC"),
        "conditions": conditions,
        "ovals": ovals,
        "kpdst": kpdst,
        "kpdst_features": kpdst_x,
        "sources": sources,
        "notes": notes,
        "model": {
            k: bundle.info.get(k)
            for k in ("name", "reference_sat", "flux", "eavg", "created", "caveats")
        },  # fmt: skip
    }


def _json_default(o):
    if isinstance(o, pd.Timestamp | datetime):
        return None if pd.isna(o) else pd.Timestamp(o).tz_convert("UTC").isoformat()
    if isinstance(o, np.integer | np.floating):
        return o.item()
    raise TypeError(type(o).__name__)


def write_snapshot(snap: dict, path: Path) -> None:
    """Atomic write: temp file in the same directory, then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".snap_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(snap, f, default=_json_default, separators=(",", ":"))
    os.replace(tmp, path)


def now_utc() -> datetime:
    return datetime.now(UTC)


def boundary_at(oval: dict, lat: float, lon: float) -> dict:
    """Predicted equatorward boundary near a location (snapshot oval frame): the boundary at the
    nearest grid longitude in the location's hemisphere, and whether the location is poleward of
    it (inside or under the predicted precipitation region)."""
    hemi = "N" if lat >= 0 else "S"
    pts = [b for b in oval["boundary"] if b["hemi"] == hemi]
    if not pts:
        return {"hemi": hemi, "boundary_lat": None, "poleward": False}
    b = min(pts, key=lambda p: abs(((p["lon"] - lon + 180) % 360) - 180))
    edge = b["lat"]
    return {
        "hemi": hemi,
        "grid_lon": b["lon"],
        "boundary_lat": edge,
        "boundary_lat_range": [b["lat_lo"], b["lat_hi"]],
        "poleward": edge is not None and abs(lat) >= abs(edge),
        "degrees_from_boundary": None if edge is None else round(abs(lat) - abs(edge), 1),
    }
