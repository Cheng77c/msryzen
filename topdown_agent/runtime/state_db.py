"""The state directory and the process-wide stores on its database.

These live in the runtime layer (not api/) so business-layer callers
(agent/checkpointer.py, runtime/memory/) can resolve the state directory and the
shared stores without a reverse import into the frontend-facing api layer.

``api.deps`` re-exports these names so api-layer call sites and the test
fixtures' ``get_*_store.cache_clear()`` work against the SAME function objects.

Layout (L8 §4.1): ``state_dir()`` holds the files that outlive a schema version
(``config/models.yaml``, ``secrets/models/``, ``tmp/``, ``backend.lock``); ``data_dir()`` is
``<state_dir>/db-v{N}/`` and holds only ``jobs.db`` and ``checkpoints.db``.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from topdown_agent.config.settings import studio_state_dir
from topdown_agent.db import bootstrap
from topdown_agent.db.connection import Database
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadStore


def state_dir() -> Path:
    """The state directory of this process (``Settings.state_dir``)."""
    return studio_state_dir()


def data_dir() -> Path:
    """This schema version's database directory, ``<state_dir>/db-v{N}``."""
    return bootstrap.data_dir_of(state_dir())


def studio_db_path() -> str:
    """The state database file, ``<data_dir>/jobs.db``."""
    return str(data_dir() / "jobs.db")


_database: Database | None = None


def _shared_database() -> Database:
    """The one Database of the current state directory, shared by the process-wide stores.

    The job store and the thread store use one connection (L8 §9.2); after the state
    directory changes (tests switch it) a new Database is made for the new one.
    """
    global _database
    want = bootstrap.state_database(state_dir())
    if _database is None or not _database.matches_path(want.db_path):
        _database = want
    return _database


@lru_cache(maxsize=1)
def get_job_store() -> JobStore:
    """Return the process-wide JobStore, creating it on first access.

    Tests point the state directory at a tempdir and must call
    ``await aclose_stores()`` between cases — a bare ``cache_clear()`` drops a
    still-open connection and leaks its worker thread (see ``aclose_stores``).
    """
    return JobStore(_shared_database())


@lru_cache(maxsize=1)
def get_thread_store() -> ThreadStore:
    """Return the process-wide ThreadStore (same connection as the JobStore)."""
    return ThreadStore(_shared_database())


@lru_cache(maxsize=1)
def get_artifact_store() -> ArtifactStore:
    """Return the artifact store sharing the process-wide state database."""
    return ArtifactStore(get_job_store())


async def aclose_stores() -> None:
    """Close the cached stores' SQLite connection, then drop the caches.

    aiosqlite runs every connection on a background worker thread that is NOT
    a daemon and only exits once the connection is closed. ``cache_clear()``
    on its own merely drops the last reference to a still-open connection, so
    that thread stays parked on its queue, ``threading._shutdown()`` waits on
    it forever, and the interpreter never exits. Close first, clear second.
    """
    global _database
    for getter in (get_job_store, get_thread_store):
        if getter.cache_info().currsize:
            await getter().close()
    if _database is not None:
        await _database.close()
        _database = None
    get_artifact_store.cache_clear()
    get_job_store.cache_clear()
    get_thread_store.cache_clear()
