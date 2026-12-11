"""saves every API response as a json file so the site works without a server.

the free deployment has no backend, github actions runs this and publishes the files and
the website reads them (VITE_DATA_URL). it calls the real API code so the files are
exactly the same as the live API. the ageSeconds values get stuck at export time but the
website works them out again from observedAt.

    python -m api.export --snapshot data/live/snapshot.json --out site/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from api.poller import SNAPSHOT

# api path -> file name. web/src/lib/apiSource.ts has the same list, keep them matching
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
CHAT_SNAPSHOT = "chat_snapshot.json"  # for the vercel chat function, not the website


def export_static(snapshot: Path, out: Path) -> list[str]:
    """writes all the api responses into the out folder and returns the file names.
    errors if theres no snapshot or a request fails (missing lead map is fine, skipped)"""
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
    # small snapshot for the chatbot's tools on the vercel site (web/api/chat.py)
    from rag.tools import chat_snapshot

    snap = json.loads(Path(snapshot).read_text(encoding="utf-8"))
    (out / CHAT_SNAPSHOT).write_text(json.dumps(chat_snapshot(snap), default=str,
                                                separators=(",", ":")), encoding="utf-8")  # fmt: skip
    written.append(CHAT_SNAPSHOT)
    return written


def main(argv: list[str] | None = None) -> None:
    """command line entry"""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    for name in export_static(a.snapshot, a.out):
        print(f"{(a.out / name).stat().st_size / 1e3:8.1f} kB  {name}")


if __name__ == "__main__":
    main()
