"""Runner heartbeat writer.

The sweep runner is a detached subprocess; if it crashes / is killed / the box
reboots, its SQLite row would stay RUNNING forever. A background daemon thread
refreshes ``heartbeat_at`` every ~15s so readers (SweepManager.get_status) can
treat a stale heartbeat as INTERRUPTED.

Each tick calls ``beat``: the backend RPC (``touch_heartbeat`` through
remote_store.py) or, in the standalone command line, the runner's own
``ExperimentalistStore.touch_heartbeat`` on its event loop. The database has one
writer connection per process, so the thread never opens it itself.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Callable, Iterator

HEARTBEAT_INTERVAL = 15.0
STALE_THRESHOLD = 45.0  # 3× interval; readers use this to decide INTERRUPTED


@contextmanager
def heartbeat_thread(
    run_id: str, *, beat: Callable[[], None], interval: float = HEARTBEAT_INTERVAL,
) -> Iterator[None]:
    """Run a daemon thread calling ``beat`` every ``interval`` until the context exits.

    A failed beat is skipped; the next tick retries.
    """
    stop = threading.Event()

    def _loop() -> None:
        while not stop.is_set():
            try:
                beat()
            except Exception:  # noqa: BLE001 — isolation point: a busy store or backend; next tick retries
                pass
            stop.wait(interval)

    t = threading.Thread(target=_loop, name=f"hb-{run_id}", daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=2.0)
