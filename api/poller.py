"""the poller - fetches the live feeds every minute and writes the snapshot file.

theres only ever one of these running, the API workers just read the file it writes
(so we dont hit SWPC once per worker). every 60 s it refreshes whatever feeds are due,
runs the models (aurora.serve) and saves the snapshot.

    python -m api.poller            # run forever
    python -m api.poller --once     # just once, to test
    python -m api.poller --fixtures tests/fixtures/live --once   # offline with saved feeds

if everything runs as one process instead, api.main starts it itself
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
    """holds the feed data and the models. cycle() does one round"""

    def __init__(self, fetch=None, bundle: serve.Bundle | None = None, out: Path = SNAPSHOT,
                 clock=serve.now_utc) -> None:  # fmt: skip
        """loads the models (and the fetcher, internet by default)"""
        self.state = serve.LiveState(fetch or serve.HttpFetcher())
        self.bundle = bundle or serve.load_bundle()
        self.out = Path(out)
        self.clock = clock
        self.last_error: str | None = None

    def cycle(self) -> dict | None:
        """refreshes due feeds, builds a new snapshot and saves it. None if it failed"""
        now = self.clock()
        self.state.refresh(now)
        try:
            snap = serve.build_snapshot(self.state, self.bundle, now)
        except Exception as exc:  # old snapshot stays, just log the error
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
    """runs cycle() every period_s seconds until stop is set"""
    stop = stop or threading.Event()
    while not stop.is_set():
        t0 = time.monotonic()
        poller.cycle()
        stop.wait(max(1.0, period_s - (time.monotonic() - t0)))


def main(argv: list[str] | None = None) -> None:
    """command line entry"""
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
