"""Static export: the API's GET responses for one snapshot, written as JSON files.

Used when there is no API server (GitHub Actions publishes the files; the web page reads them
with VITE_DATA_URL). The responses come from `api.main.create_app` itself, so the static files
and the live API always have the same shapes. Ages (`ageSeconds`) are frozen at export time;
the web page recomputes them from `observedAt`.

    python -m api.export --snapshot data/live/snapshot.json --out site/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from api.poller import SNAPSHOT

# API path -> file name. The web page's static mode uses the same mapping (web/src/lib/apiSource.ts).
FILES = {
    "/api/health": "health.json",
    "/api/conditions": "conditions.json",
    "/api/forecast/kp": "forecast_kp.json",
    "/api/forecast/dst": "forecast_dst.json",
    "/api/oval?frame=now": "oval_now.json",
    "/api/oval?frame=lead": "oval_lead.json",
    "/api/sources": "sources.json",
    "/api/model": "model.json",
}


def export_static(snapshot: Path, out: Path) -> list[str]:
    """Write every FILES response for `snapshot` into `out`; returns the files written.
    Raises if there is no snapshot or a required response fails (a missing 'lead' frame is
    skipped)."""
    from fastapi.testclient import TestClient

    from api.main import create_app

    client = TestClient(create_app(Path(snapshot), embed_poller=False))
    if client.get("/api/health").json()["status"] == "no_snapshot":
        raise FileNotFoundError(f"no snapshot at {snapshot}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for path, name in FILES.items():
        r = client.get(path)
        if r.status_code == 404 and path.endswith("frame=lead"):
            continue
        r.raise_for_status()
        (out / name).write_text(json.dumps(r.json(), separators=(",", ":")), encoding="utf-8")
        written.append(name)
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    for name in export_static(a.snapshot, a.out):
        print(f"{(a.out / name).stat().st_size / 1e3:8.1f} kB  {name}")


if __name__ == "__main__":
    main()
