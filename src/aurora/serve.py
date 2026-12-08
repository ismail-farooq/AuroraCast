"""the live part. grabs the live space weather feeds, builds the features, runs the
models and saves everything into one JSON snapshot that the website/API reads.

only the poller (api/poller.py) runs this, the API just reads the snapshot file.
features use the exact same functions as training so nothing gets out of sync.

where each input comes from live:
- solar wind: NOAA SWPC real time solar wind from whichever L1 satellite is active
  (~24 h of 1 min data). gets shifted to the bow shock with coords.flat_delay_s.
  hourly averages (need 30+ min of data) go to the kp/dst models
- kp: SWPC planetary kp (3 h). training used GFZ's final kp
- dst: SWPC's copy of the kyoto dst, labelled by the start of the hour. current hour
  isnt finished so its not used
- f10.7: the adjusted one (same as training). from GFZ, and if GFZ doesnt have the day
  yet we use the SWPC noon value x r^2 (checked, they match within 0.5 sfu)
- CMEs: NASA DONKI, last 12 days

flux and mean energy are predicted for satellite F17 (see model card) on a 1x1 deg
grid, only where |aacgm| >= 45.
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
REFERENCE_SAT = 17  # F17, explained in the model card
GRID_STEP_DEG = 1.0
GRID_MIN_ABS_GEO_LAT = 30.0  # below 30 deg geographic you never get to aacgm 45 anyway
DISPLAY_MIN_FLUX = 0.05  # mW m^-2, cells under this arent sent to save space
HOURLY_MIN_MINUTES = 30  # hourly average needs at least 30 of the 60 minutes
DONKI_DAYS = 12  # enough for the 240 h CME lookback
LEAD_MIN_MINUTES = 10  # only show a "lead" (future) map if we're 10+ min ahead
SNAPSHOT_VERSION = 1


@dataclass(frozen=True)
class Feed:
    """one live feed: its url, how often to refresh it (s) and if its json or text"""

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
# fetchers (internet for the real poller, saved files for tests)
# --------------------------------------------------------------------------------------
class HttpFetcher:
    """downloads a feed from the internet. DONKI needs the NASA key from .env"""

    def __init__(self) -> None:
        """loads .env and opens a requests session"""
        io._load_dotenv()
        self.session = io.session()

    def __call__(self, name: str, now: datetime) -> object:
        """downloads one feed by name"""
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
    """reads saved copies of the feeds instead of downloading (for tests)"""

    def __init__(self, directory: Path) -> None:
        """directory = folder with the saved .json.gz / .txt.gz files"""
        self.dir = Path(directory)

    def __call__(self, name: str, now: datetime) -> object:
        """reads one saved feed"""
        kind = FEEDS[name].kind
        p = self.dir / f"{name}.{'txt' if kind == 'text' else 'json'}.gz"
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return f.read() if kind == "text" else json.load(f)


# --------------------------------------------------------------------------------------
# reading the feeds + shifting the solar wind
# --------------------------------------------------------------------------------------
def rtsw_to_bsn(
    mag: list[dict], wind: list[dict], ephem: list[dict], x_bsn_re: float = coords.NOMINAL_BSN_X_RE
) -> tuple[pd.DataFrame, dict]:
    """takes the live L1 solar wind and shifts it to when it hits the bow shock.

    each minute gets moved forward by the travel time (coords.flat_delay_s), and if two
    land on the same minute they get averaged. returns the shifted 1 min data and some
    info (which spacecraft, newest time, average delay).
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
    # where the spacecraft is (X in Re), from the hourly position feed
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
    """averages the 1 min solar wind into hours so it looks like the OMNI hourly data
    the kp/dst models trained on. an hour needs min_minutes of data"""
    cols = {"by_gsm_nt": "by_gsm_nt", "bz_gsm_nt": "bz_gsm_nt", "b_mag_nt": "b_mag_avg_nt",
            "v_kms": "v_kms", "n_cc": "n_cc", "t_k": "t_k"}  # fmt: skip
    g = sw[list(cols)].resample("1h")
    h = g.mean().where(g.count() >= min_minutes).rename(columns=cols)
    return h.rename_axis("time").reset_index()


def parse_swpc_kp(records: list[dict]) -> pd.Series:
    """reads the SWPC kp json into a series by time"""
    d = pd.DataFrame.from_records(records)
    t = pd.to_datetime(d["time_tag"], utc=True)
    return pd.Series(pd.to_numeric(d["Kp"], errors="coerce").to_numpy(), index=t).dropna()


def parse_swpc_dst(records: list[dict]) -> pd.Series:
    """reads the SWPC dst json into a series by time"""
    d = pd.DataFrame.from_records(records)
    t = pd.to_datetime(d["time_tag"], utc=True)
    return pd.Series(pd.to_numeric(d["dst"], errors="coerce").to_numpy(), index=t).dropna()


def sun_earth_distance_au(days: pd.DatetimeIndex) -> np.ndarray:
    """distance from the sun in AU for each day (earths orbit isnt a perfect circle)"""
    doy = pd.DatetimeIndex(days).dayofyear.to_numpy()
    return 1.0 - 0.01672 * np.cos(2 * np.pi * (doy - 4) / 365.256)


def f107_adjusted_daily(gfz_text: str, swpc_records: list[dict]) -> tuple[pd.Series, dict]:
    """daily f10.7 (adjusted). uses GFZ when it has the day, otherwise SWPC noon x r^2.
    returns the series and how many days came from each"""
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
# loading the models
# --------------------------------------------------------------------------------------
MANIFEST = ROOT / "models" / "deploy_manifest.json"


@dataclass
class Bundle:
    """all the models we serve: flux, mean energy, flux intervals and the 8 kp/dst models"""

    flux: object
    eavg: object
    flux_cqr: M.CQR
    kpdst: dict[str, tuple[object, M.CQR]]
    info: dict = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    """sha256 hash of a file"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(man: dict, base: Path) -> None:
    """checks every model file exists and matches its hash in the manifest.
    errors out if not, better to crash at startup than serve a broken model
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
    """loads all the models in models/deploy_manifest.json (checks hashes first)"""
    import lightgbm as lgb

    man = json.loads(Path(manifest).read_text(encoding="utf-8"))
    base = Path(manifest).parent
    if verify:
        verify_manifest(man, base)

    def booster(rel: str):
        """loads one lightgbm model"""
        return lgb.Booster(model_file=str(base / rel))

    kd = {t: (booster(v["model"]), M.CQR.load(base / v["cqr"])) for t, v in man["kpdst"].items()}
    return Bundle(flux=booster(man["flux"]["model"]), eavg=booster(man["eavg"]["model"]),
                  flux_cqr=M.CQR.load(base / man["flux"]["cqr"]), kpdst=kd, info=man)  # fmt: skip


# --------------------------------------------------------------------------------------
# predictions
# --------------------------------------------------------------------------------------
_GRID_CACHE: dict[str, tuple[np.ndarray, ...]] = {}


def geo_grid(day: pd.Timestamp, step: float = GRID_STEP_DEG) -> tuple[np.ndarray, ...]:
    """the lat/lon grid we predict on plus each cell's magnetic coords. only keeps cells
    with |aacgm| >= 45. cached since it only changes daily"""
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
    """the aurora map for time t: flux (with 90% range) and mean energy for each cell,
    plus the bottom edge of the oval"""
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
    """bottom edge of the oval for each longitude = lowest |lat| where flux >= threshold.
    lat_lo/lat_hi use the ends of the flux ranges, so theyre a rough range not a proper one"""
    out = []
    df = pd.DataFrame({"lat": la, "lon": lo, "f": f, "flo": flo, "fhi": fhi})
    df["hemi"] = np.where(df.lat >= 0, "N", "S")
    df["alat"] = df.lat.abs()
    for (h, lon), g in df.groupby(["hemi", "lon"], sort=True):

        def edge(col: str, g=g) -> float | None:
            """lowest |lat| where this column passes the threshold"""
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
    """kp and dst forecasts made at hour t0, with 90% ranges"""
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
    """what time period a forecast target covers"""
    if tgt.endswith("_1h"):
        return {"start": t0, "end": t0 + pd.Timedelta(hours=1), "horizon_h": 1, "kind": "hour"}
    k = int(tgt[-1])
    return {"start": t0 + pd.Timedelta(hours=24 * (k - 1)), "end": t0 + pd.Timedelta(hours=24 * k),
            "horizon_h": 24 * k, "kind": "day_max" if tgt.startswith("kp") else "day_min"}  # fmt: skip


def _num(v):
    """float rounded to 4 places, or None if its NaN"""
    v = float(v)
    return None if not np.isfinite(v) else round(v, 4)


# --------------------------------------------------------------------------------------
# one round of polling
# --------------------------------------------------------------------------------------
@dataclass
class FeedState:
    """last good data from a feed + what happened last time we tried"""

    payload: object = None
    fetched_at: datetime | None = None
    attempted_at: datetime | None = None
    error: str | None = None


class LiveState:
    """keeps the latest data from every feed between polls"""

    def __init__(self, fetch: Callable[[str, datetime], object]) -> None:
        """fetch = the function used to get a feed (internet or saved files)"""
        self.fetch = fetch
        self.feeds = {n: FeedState() for n in FEEDS}

    def refresh(self, now: datetime, force: bool = False) -> None:
        """refetches any feed thats due (or all of them if force)"""
        for name, feed in FEEDS.items():
            st = self.feeds[name]
            due = st.attempted_at is None or (now - st.attempted_at).total_seconds() >= feed.every_s
            if not (due or force):
                continue
            st.attempted_at = now
            try:
                st.payload, st.fetched_at, st.error = self.fetch(name, now), now, None
            except Exception as exc:  # keep the old data and just save the error
                st.error = f"{type(exc).__name__}: {exc}"[:300]


def build_snapshot(state: LiveState, bundle: Bundle, now: datetime) -> dict:
    """builds the full snapshot (conditions, maps, kp/dst forecasts, feed status).
    if one feed is down it doesnt crash, it just notes it and leaves those bits empty"""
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
    cur = last.iloc[-30:].mean()  # last 30 min average, same as what the model uses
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
    """lets json.dump handle timestamps and numpy numbers"""
    if isinstance(o, pd.Timestamp | datetime):
        return None if pd.isna(o) else pd.Timestamp(o).tz_convert("UTC").isoformat()
    if isinstance(o, np.integer | np.floating):
        return o.item()
    raise TypeError(type(o).__name__)


def write_snapshot(snap: dict, path: Path) -> None:
    """saves the snapshot to a temp file then renames it, so the API never reads half a file"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".snap_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(snap, f, default=_json_default, separators=(",", ":"))
    os.replace(tmp, path)


def now_utc() -> datetime:
    """current time in UTC"""
    return datetime.now(UTC)


def boundary_at(oval: dict, lat: float, lon: float) -> dict:
    """for a given lat/lon, finds the oval edge at the nearest longitude and says if the
    place is under/inside the oval (poleward of the edge)"""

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
