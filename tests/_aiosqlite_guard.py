"""Name the test that leaves an aiosqlite connection open.

aiosqlite runs each connection on a non-daemon worker thread. A connection that
is never closed keeps that thread parked, so ``threading._shutdown()`` blocks
and pytest hangs after its summary line. The thread itself says nothing about
who opened it; this records the running test at connect time, so the session
end can report the owner instead of just hanging.
"""
from __future__ import annotations

import os
import threading
import weakref

import aiosqlite.core as _core

# worker thread -> (test that was running when the connection was created, tx
# queue of that thread, weakref to the Connection)
_OWNERS: dict[threading.Thread, tuple[str, object, weakref.ref]] = {}
_orig_init = None


def install() -> None:
    global _orig_init
    if _orig_init is not None:
        return
    _orig_init = _core.Connection.__init__

    def _init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)
        test = os.environ.get("PYTEST_CURRENT_TEST", "<outside a test: collection or fixture setup>")
        _OWNERS[self._thread] = (test, self._tx, weakref.ref(self))

    _core.Connection.__init__ = _init


def uninstall() -> None:
    global _orig_init
    if _orig_init is not None:
        _core.Connection.__init__ = _orig_init
        _orig_init = None


def leaked() -> list[tuple[threading.Thread, str]]:
    """Worker threads whose connection was opened and never closed."""
    return [(t, owner[0]) for t, owner in _OWNERS.items()
            if t.is_alive() and t.ident is not None]


def stop_connection(conn) -> None:
    """Stop one connection's worker thread without going through its event loop.

    For a connection whose loop is gone or whose owner can no longer be awaited: the stop is queued
    on the thread directly, the sqlite connection is closed on that thread, and we join it.
    """
    ref = weakref.ref(conn)

    def _stop():
        c = ref()
        if c is not None:
            c._running = False
            if c._connection is not None:
                c._connection.close()
                c._connection = None
        return _core._STOP_RUNNING_SENTINEL

    conn._tx.put_nowait((None, _stop))
    conn._thread.join(timeout=5)


def stop_leaked() -> list[str]:
    """Stop every leaked worker thread so the interpreter can exit.

    Returns one report line per leaked connection, naming the owning test.
    """
    lines = []
    for thread, test in leaked():
        _, tx, ref = _OWNERS[thread]
        conn = ref()
        if conn is not None:
            stop_connection(conn)
        else:  # the Connection object is gone but its thread is not: stop it by the queue alone
            tx.put_nowait((None, lambda: _core._STOP_RUNNING_SENTINEL))
            thread.join(timeout=5)
        lines.append(f"{test} (thread {thread.name})")
    return lines
