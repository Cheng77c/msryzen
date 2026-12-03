"""Keep `langgraph dev`'s thread-store flush alive across a failed write.

The in-memory runtime persists threads by flushing each PersistentDict from a
background thread every few seconds. That loop does not catch errors: the
first OSError from `sync()` (disk full, quota exceeded) ends the thread for the
life of the process, nothing is saved again, and every thread created since
the last good flush is gone after a restart. On 2026-09-24 one EDQUOT at 15:4x
did exactly that; threads created later returned 404 after the next restart
(their messages survived only because the checkpointer is our own SQLite).

The loop calls `store.sync()` each round, and a method is looked up at call
time, so guarding `PersistentDict.sync` protects a loop that is already
running. A failed round also removes the temp file, whose inode can stay
unwritable after the quota is freed. The shipped images and the desktop build start the backend with
`langgraph dev`, so this is the production path, not just development.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def install() -> bool:
    """Wrap PersistentDict.sync so an OSError is logged instead of raised.

    Returns False when langgraph's PersistentDict is not importable.
    """
    try:
        from langgraph.checkpoint.memory import PersistentDict
    except ImportError:
        return False
    if getattr(PersistentDict.sync, "_td_guarded", False):
        return True
    original = PersistentDict.sync

    def sync(self) -> None:  # type: ignore[no-untyped-def]
        try:
            original(self)
        except OSError as exc:
            # On Windows the upstream error path removes its temp file while it
            # is still open, so the error raised is WinError 32 and the real one
            # (e.g. EDQUOT) is only its __context__: name both.
            cause = exc.__context__
            during = (f"; raised while handling {type(cause).__name__}: {cause}"
                      if isinstance(cause, BaseException) else "")
            logger.error(
                "thread store flush to %s failed (%s: %s%s); keeping the flush loop "
                "alive, the next round retries", self.filename, type(exc).__name__, exc,
                during)
            # sync() reuses one temp path, and an error raised while closing it
            # skips its own cleanup. On the NAS, the temp file created while the
            # quota was full kept returning EDQUOT for every later write while
            # a new file in the same directory wrote fine, so every retry
            # failed. Remove it so the next round writes to a fresh file.
            try:
                os.remove(self.filename + ".tmp")
            except OSError:
                pass

    def close(self) -> None:  # type: ignore[no-untyped-def]
        # close() is sync() then clear(). A failed final flush must raise before
        # the contents are cleared: only the background loop may shrug a failed
        # round off, because it gets another one.
        original(self)
        self.clear()

    sync._td_guarded = True  # type: ignore[attr-defined]
    PersistentDict.sync = sync  # type: ignore[method-assign]
    PersistentDict.close = close  # type: ignore[method-assign]
    return True
