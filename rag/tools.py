"""the tools the chatbot can call. they just read numbers out of the poller snapshot and
the analog storm library, nothing new gets calculated here.

the vercel chat function (web/api/chat.py) has no numpy/pandas, so it gets a small
snapshot from chat_snapshot() instead: the analog search is already done in it (by the
github action that publishes the forecast), and the location lookup only needs
aurora.boundary.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from aurora.boundary import boundary_at

ROOT = Path(__file__).resolve().parents[1]
ANALOG_LIBRARY = ROOT / "models" / "analog_library.parquet"

SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_forecast",
            "description": (
                "Current space-weather conditions and this project's model forecasts: solar wind "
                "at Earth's bow shock (30-min means), latest Kp and Dst, Kp/Dst forecasts for the "
                "next hour and the next three days with 90% intervals, and the predicted "
                "equatorward edge of the aurora. Give lat/lon (degrees, geographic) to get the "
                "predicted edge near that place and whether the place is poleward of it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "lat": {"type": ["number", "null"], "description": "geographic latitude, deg"},
                    "lon": {
                        "type": ["number", "null"],
                        "description": "geographic longitude, deg E",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_analog_storms",
            "description": (
                "Past geomagnetic storms (1976-2026) whose onset conditions were most similar to "
                "the current conditions (nearest neighbours on solar wind, Kp and Dst of the last "
                "6-24 h). Shows how storms that started from similar conditions turned out."
            ),
            "parameters": {
                "type": "object",
                "properties": {"k": {"type": ["integer", "null"], "minimum": 1, "maximum": 10}},
            },
        },
    },
]


def load_snapshot(path: Path | None = None) -> dict:
    """reads the latest snapshot the poller wrote"""
    from api.poller import SNAPSHOT

    p = Path(path or SNAPSHOT)
    if not p.exists():
        raise FileNotFoundError("no forecast snapshot: the poller is not running")
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def analog_library():
    """loads the past storm library (only once)"""
    from aurora.analogs import AnalogLibrary

    return AnalogLibrary.load(ANALOG_LIBRARY)


def get_current_forecast(snap: dict, lat: float | None = None, lon: float | None = None) -> dict:
    """tool: current conditions + kp/dst forecasts. with a lat/lon it also says where the
    oval edge is near there"""
    c = snap["conditions"]
    out = {
        "generated_at": snap["generated_at"],
        "solar_wind_time": c["time"],
        "conditions": {
            k: c[k]
            for k in (
                "bz_gsm_nt",
                "by_gsm_nt",
                "bt_nt",
                "speed_kms",
                "density_cc",
                "kp",
                "kp_time",
                "dst_nt",
                "spacecraft",
            )
        },  # fmt: skip
        "forecasts": [
            {k: p[k] for k in ("target", "kind", "start", "end", "value", "lo", "hi")}
            for p in snap["kpdst"]
        ],  # fmt: skip
        "units_and_signs": "solar wind values are 30-min means at Earth's bow shock; bz_gsm_nt > 0 "
        "is northward (unfavourable for aurora), < 0 southward (favourable); Kp 0-9, Dst in nT",
        "interval": "90% conformal prediction interval",
        "notes": snap.get("notes", [])
        + [
            "Kp and Dst inputs are provisional (SWPC estimate, Kyoto quick-look).",
            "Day 2-3 forecasts have almost no skill for storms.",
            "Aurora colour is a physics-derived estimate; there is no ground truth.",
        ],
    }
    if lat is not None and lon is not None:
        o = snap["ovals"]["now"]
        out["location"] = {"lat": lat, "lon": lon, "valid_at": o["valid_at"],
                           **boundary_at(o, lat, lon),
                           "boundary_lat_range_meaning": "edges from the per-cell 90% flux "
                           "intervals; not a calibrated interval for the edge itself",
                           "edge_definition": "electron energy flux >= 0.25 mW m^-2; typical "
                           "error 1.7 deg (3.4 deg in G5 storms); aurora can be seen a few "
                           "degrees equatorward of the edge, low on the horizon, if it is dark"}  # fmt: skip
    return out


def find_analog_storms(snap: dict, k: int | None = 5) -> dict:
    """tool: the k past storms that started in conditions most like right now"""
    k = max(1, min(int(k or 5), 10))
    if PRECOMPUTED_ANALOGS in snap:  # light snapshot from chat_snapshot(): already searched
        out = dict(snap[PRECOMPUTED_ANALOGS])
        out["analogs"] = out["analogs"][:k]
        return out
    from aurora.analogs import ANALOG_FEATURES

    x = snap["kpdst_features"]
    cond = {f: x.get(f) for f in ANALOG_FEATURES}
    r = analog_library().query(cond, k=k)
    storms = [{"start": f"{s.start:%Y-%m-%d %H:%M} UTC", "peak_kp": round(float(s.peak_kp), 2),
               "min_dst_nt": float(s.min_dst_nt), "g_level": int(s.g_level),
               "duration_h": int(s.duration_h), "distance": round(float(s.distance), 2)}
              for s in r.itertuples()]  # fmt: skip
    return {"current_onset_conditions": cond, "analogs": storms,
            "method": "nearest neighbours (standardised Euclidean distance) on onset-hour "
            "conditions over 1,854 catalog storms; distance ~0 = very similar, >1 = loosely similar",
            "caution": "Analogs show what happened after similar conditions; they are not a forecast."}  # fmt: skip


PRECOMPUTED_ANALOGS = "analog_storms_top10"


def chat_snapshot(snap: dict) -> dict:
    """the part of a poller snapshot the tools need, with the analog search already run.
    small json the vercel chat function can use without numpy or pandas"""
    o = snap["ovals"]["now"]
    return {
        "generated_at": snap["generated_at"],
        "conditions": snap["conditions"],
        "kpdst": snap["kpdst"],
        "notes": snap.get("notes", []),
        "ovals": {"now": {"valid_at": o["valid_at"], "boundary": o["boundary"]}},
        PRECOMPUTED_ANALOGS: find_analog_storms(snap, k=10),
    }


TOOLS = {"get_current_forecast": get_current_forecast, "find_analog_storms": find_analog_storms}


def call(name: str, args: dict, snap: dict) -> dict:
    """runs a tool by name. errors get sent back to the LLM instead of crashing"""
    if name not in TOOLS:
        return {"error": f"unknown tool {name}"}
    try:
        return TOOLS[name](snap, **(args or {}))
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
