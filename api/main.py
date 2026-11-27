"""FastAPI app. Workers only read the poller's snapshot (`api/poller.py`); nothing here fetches
feeds or runs models, so any number of workers is safe. With AURORA_EMBED_POLLER=1 the poller
runs inside this process instead (then run uvicorn with --workers 1).

Run: uvicorn api.main:app --port 8000   (or `make api`; the poller: `make poller`)
"""

from __future__ import annotations

import json
import os
import re
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api import schemas as S
from api.poller import SNAPSHOT

STALE_S = 300  # snapshot older than this -> health "stale"
COLOR_NOTE = ("Aurora colour is a physics-derived estimate from predicted electron energy flux and "
              "mean energy (src/aurora/color.py); there is no ground truth.")  # fmt: skip
BOUNDARY_DEF = ("Equatorward boundary: lowest |latitude| per longitude where predicted electron "
                "energy flux >= 0.25 mW m^-2 (notebook 07 definition). latLo/latHi come from the "
                "per-cell 90% flux intervals, not from a calibrated boundary interval. Evaluation "
                "MAE vs DMSP: 1.7 deg overall, 3.4 deg in G5 storms (split B).")  # fmt: skip
CELL_COLUMNS = ["lat", "lon", "efluxMwM2", "efluxLo", "efluxHi", "eavgKev"]


class SnapshotStore:
    """Reads the snapshot file, re-parsing only when its modification time changes."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._mtime: float | None = None
        self._data: dict | None = None
        self._lock = threading.Lock()

    def get(self) -> dict | None:
        try:
            m = self.path.stat().st_mtime
        except FileNotFoundError:
            return None
        with self._lock:
            if m != self._mtime:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
                self._mtime = m
            return self._data


def _ts(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def _age(snap: dict, observed: str | None, source: str) -> S.DataAge:
    now = datetime.now(UTC)
    gen = _ts(snap["generated_at"])
    obs = _ts(observed)
    return S.DataAge(observed_at=obs, age_seconds=None if obs is None else (now - obs).total_seconds(),
                     source=source, snapshot_generated_at=gen,
                     snapshot_age_seconds=(now - gen).total_seconds())  # fmt: skip


def _web_dist() -> Path | None:
    """Built web page to serve at `/` (AURORA_WEB_DIST, default web/dist), if it exists."""
    p = Path(
        os.environ.get("AURORA_WEB_DIST", Path(__file__).resolve().parents[1] / "web" / "dist")
    )
    return p if (p / "index.html").is_file() else None


def create_app(
    snapshot_path: Path = SNAPSHOT, embed_poller: bool | None = None, web_dist: Path | None = None
) -> FastAPI:
    store = SnapshotStore(snapshot_path)
    embed = os.environ.get("AURORA_EMBED_POLLER") == "1" if embed_poller is None else embed_poller

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        stop = threading.Event()
        if embed:
            from api.poller import Poller, run_forever

            th = threading.Thread(target=run_forever, args=(Poller(out=snapshot_path), stop),
                                  daemon=True, name="poller")  # fmt: skip
            th.start()
        yield
        stop.set()

    app = FastAPI(title="Aurora Forecast API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                       allow_headers=["*"])  # fmt: skip

    def snap() -> dict:
        s = store.get()
        if s is None:
            raise HTTPException(503, "no snapshot yet: is the poller running?")
        return s

    @app.get("/api/health", response_model=S.Health)
    def health() -> S.Health:
        s = store.get()
        if s is None:
            return S.Health(status="no_snapshot", snapshot_generated_at=None,
                            snapshot_age_seconds=None, frames=[], frame_times={}, failed_feeds=[],
                notes=[])  # fmt: skip
        gen = _ts(s["generated_at"])
        age = (datetime.now(UTC) - gen).total_seconds()
        return S.Health(status="ok" if age <= STALE_S else "stale", snapshot_generated_at=gen,
                        snapshot_age_seconds=age, frames=list(s["ovals"]),
                        frame_times={k: v["valid_at"] for k, v in s["ovals"].items()},
                        failed_feeds=[n for n, f in s["sources"].items() if not f["ok"]],
                        notes=s.get("notes", []))  # fmt: skip

    @app.get("/api/conditions", response_model=S.Conditions)
    def conditions() -> S.Conditions:
        s = snap()
        c = s["conditions"]
        return S.Conditions(**{k: c[k] for k in S.Conditions.model_fields if k != "age"},
                            age=_age(s, c["newest_l1"], f"SWPC RTSW ({c['spacecraft']}), "
                                     "shifted to the bow-shock nose"))  # fmt: skip

    def forecast(quantity: str) -> S.Forecast:
        s = snap()
        pts = [S.ForecastPoint(**p) for p in s["kpdst"] if p["target"].startswith(quantity)]
        return S.Forecast(quantity=quantity, points=pts,
                          interval="90% conformal (CQR), Kp-binned by last completed Kp",
                          age=_age(s, s["conditions"]["newest_l1"], "Kp/Dst LightGBM models"))  # fmt: skip

    @app.get("/api/forecast/kp", response_model=S.Forecast)
    def forecast_kp() -> S.Forecast:
        return forecast("kp")

    @app.get("/api/forecast/dst", response_model=S.Forecast)
    def forecast_dst() -> S.Forecast:
        return forecast("dst")

    @app.get("/api/oval", response_model=S.OvalGrid)
    def oval(frame: str = Query("now", pattern="^(now|lead)$")) -> S.OvalGrid:
        s = snap()
        if frame not in s["ovals"]:
            raise HTTPException(404, f"frame '{frame}' not available; have {list(s['ovals'])}")
        o = s["ovals"][frame]
        return S.OvalGrid(frame=frame, valid_at=o["valid_at"], kp_level=o["kp_level"],
                          cell_columns=CELL_COLUMNS, cells=o["cells"],
                          boundary=[S.BoundaryPoint(**b) for b in o["boundary"]],
                          boundary_definition=BOUNDARY_DEF, color_note=COLOR_NOTE,
                          age=_age(s, s["conditions"]["newest_l1"], "split B flux model, reference "
                                   f"satellite F{s['model'].get('reference_sat')}"))  # fmt: skip

    @app.get("/api/sources", response_model=list[S.FeedStatus])
    def sources() -> list[S.FeedStatus]:
        s = snap()
        return [S.FeedStatus(name=n, **{k: v.get(k) for k in ("ok", "error", "fetched_at",
                                                             "attempted_at", "newest_data")})
                for n, v in s["sources"].items()]  # fmt: skip

    @app.get("/api/model", response_model=S.ModelInfo)
    def model() -> S.ModelInfo:
        m = snap()["model"]
        return S.ModelInfo(name=m.get("name"), reference_sat=m.get("reference_sat"),
                           created=m.get("created"), caveats=m.get("caveats") or [],
                           flux=m.get("flux"), eavg=m.get("eavg"))  # fmt: skip

    @app.post("/api/chat", response_model=S.ChatResponse)
    def chat(req: S.ChatRequest) -> S.ChatResponse:
        """Chatbot turn (RAG over SWPC/DONKI/project docs + forecast and analog tools). Calls
        the Groq API, so it is the only endpoint that leaves this machine."""
        try:
            from rag import chat as C

            r = C.answer(req.message, [h.model_dump() for h in req.history], snap=store.get())
        except RuntimeError as exc:  # not configured (model or key)
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:  # Groq errors: give the panel a readable message
            status = getattr(exc, "status_code", None)
            if status == 429:
                m = re.search(r"try again in ([\dhms.]+)", str(exc))
                wait = f" Try again in {m.group(1).rstrip('.')}." if m else ""
                raise HTTPException(
                    429, f"The chat model's Groq rate limit is reached.{wait}"
                ) from exc
            if status is not None:
                raise HTTPException(502, f"Groq API error (HTTP {status}).") from exc
            raise
        return S.ChatResponse(answer=r.answer, citations=r.citations, tool_calls=r.tool_calls,
                              model=r.model)  # fmt: skip

    # The built globe page (one service in the cloud). Mounted last so /api/* wins.
    dist = web_dist or _web_dist()
    if dist is not None:
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=dist, html=True), name="web")
    return app


app = create_app()
