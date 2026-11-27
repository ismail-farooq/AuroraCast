"""The single live-feed poller (CLAUDE.md, 2026-11-25: one poller only).

Every POLL_S seconds it refreshes the feeds that are due (`aurora.serve.FEEDS`), builds
features and predictions with `aurora.serve`, and writes one snapshot atomically. FastAPI
workers only read that file. Run it as its own process:

    python -m api.poller            # loop forever
    python -m api.poller --once     # one cycle (smoke test)
    python -m api.poller --fixtures tests/fixtures/live --once   # offline, recorded feeds

If the stack runs as one process, `api.main` starts `run_forever` in its lifespan instead
(AURORA_EMBED_POLLER=1, uvicorn --workers 1).
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from pathlib import Path

from aurora import serve

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path(os.environ.get("AURORA_SNAPSHOT", ROOT / "data" / "live" / "snapshot.json"))
POLL_S = 60
log = logging.getLogger("aurora.poller")


class Poller:
    """Feed cache + model bundle; `cycle()` refreshes due feeds and rewrites the snapshot."""

    def __init__(self, fetch=None, bundle: serve.Bundle | None = None, out: Path = SNAPSHOT,
                 clock=serve.now_utc) -> None:  # fmt: skip
        self.state = serve.LiveState(fetch or serve.HttpFetcher())
        self.bundle = bundle or serve.load_bundle()
        self.out = Path(out)
        self.clock = clock
        self.last_error: str | None = None

    def cycle(self) -> dict | None:
        now = self.clock()
        self.state.refresh(now)
        try:
            snap = serve.build_snapshot(self.state, self.bundle, now)
        except Exception as exc:  # keep serving the previous snapshot; report the failure
            self.last_error = f"{type(exc).__name__}: {exc}"
            log.exception("snapshot failed; previous snapshot kept")
            return None
        serve.write_snapshot(snap, self.out)
        self.last_error = None
        failed = [n for n, s in self.state.feeds.items() if s.error]
        log.info("snapshot %s written (%d failed feeds: %s)", snap["generated_at"], len(failed),
                 ", ".join(failed) or "none")  # fmt: skip
        return snap


def run_forever(
    poller: Poller, stop: threading.Event | None = None, period_s: int = POLL_S
) -> None:
    """Run cycles every `period_s` seconds (aligned to the period) until `stop` is set."""
    stop = stop or threading.Event()
    while not stop.is_set():
        t0 = time.monotonic()
        poller.cycle()
        stop.wait(max(1.0, period_s - (time.monotonic() - t0)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    ap.add_argument("--fixtures", type=Path, help="read recorded feeds from this directory")
    ap.add_argument("--out", type=Path, default=SNAPSHOT)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fetch = serve.FixtureFetcher(a.fixtures) if a.fixtures else None
    p = Poller(fetch=fetch, out=a.out)
    if a.once:
        raise SystemExit(0 if p.cycle() is not None else 1)
    run_forever(p)


if __name__ == "__main__":
    main()
