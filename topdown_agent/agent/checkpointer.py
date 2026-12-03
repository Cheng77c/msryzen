"""Custom LangGraph checkpointer for the Studio / langgraph-api deployment.

By default ``langgraph dev`` persists conversation state to pickle files under
``.langgraph_api/`` (whole-file rewrite, grows unbounded). This factory replaces
that with a SQLite-backed checkpointer so chat history is incremental, queryable,
and lands next to ``jobs.db`` on the same (off-NFS) disk.

Wired in via ``langgraph.json``::

    "checkpointer": { "path": "./topdown_agent/agent/checkpointer.py:generate_checkpointer" }

Design choices (single-machine, single-user deployment):

* **Same directory as jobs.db, separate file.** ``checkpoints.db`` is placed
  beside ``jobs.db`` in the schema version's data directory (``data_dir()``,
  L8 §4.1). Separate file = no lock contention with the state database,
  independent lifecycle.
* **The database is in WAL mode.** ``AsyncSqliteSaver.setup()`` enables it.
  The release backup command uses SQLite's online backup API to include
  committed pages from the WAL in a single-file snapshot.

NOTE: custom checkpointers are an *alpha* langgraph-api feature — pin the
langgraph version, and confirm the startup log reports the custom checkpointer
is active. Switching backends does not migrate existing ``.langgraph_api``
pickle history; in-flight threads from before the switch stay in the pickle and
are not visible to the new SQLite store.
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib.metadata
import json
import re
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import aiosqlite
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.types import _DeltaSnapshot
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from topdown_agent.agent.thread_registry import rebuild_thread_registry
from topdown_agent.db.connection import BUSY_TIMEOUT_MS, JOURNAL_SIZE_LIMIT_BYTES, log_database_size, truncate_wal
from topdown_agent.runtime.backend_lock import hold_data_dir

# ── DeltaChannel prerequisites (docs/design/m9-session-state.md §1) ──────────
#
# `state.messages` is a DeltaChannel. Two things outside this repo have to be
# in place for that to be *correct* (not merely fast); both are asserted /
# installed here, at import time, because `langgraph dev` imports this module
# before any run starts.

#: Below this, `langgraph_runtime_inmem` has no `DELTA_CHANNEL_SUPPORT` flag,
#: so the msgpack ext hook that decodes `_DeltaSnapshot` is never installed:
#: `get_state` starts returning `messages=None` and `get_history` 500s — while
#: every run still reports `success`. Measured, not inferred (m9-0 §四 坑 1).
MIN_LANGGRAPH_API_VERSION = (0, 9, 1)


def _parse_version(raw: str) -> tuple[int, ...]:
    return tuple(int(m) for m in re.findall(r"\d+", raw)[:3])


def _require_langgraph_api_floor() -> str | None:
    """Fail loudly on a langgraph-api too old for DeltaChannel."""
    try:
        raw = importlib.metadata.version("langgraph-api")
    except importlib.metadata.PackageNotFoundError:
        # Unit tests / CLI runs don't ship the server. Nothing reads delta
        # snapshots there, so there is nothing to protect.
        return None
    if _parse_version(raw) < MIN_LANGGRAPH_API_VERSION:
        floor = ".".join(str(n) for n in MIN_LANGGRAPH_API_VERSION)
        raise RuntimeError(
            f"langgraph-api {raw} is below the {floor} floor required by the "
            "DeltaChannel `messages` state channel: without DELTA_CHANNEL_SUPPORT "
            "the server silently reads back messages=None once the first "
            "snapshot is written. Upgrade langgraph-api."
        )
    return raw


def _patch_custom_checkpointer_adapter() -> bool:
    """Forward the delta-history contract to the inner saver.

    `langgraph dev` wraps a custom checkpointer in `_CustomCheckpointerAdapter`,
    which forwards unknown attributes through `__getattr__`. But
    `(a)get_delta_channel_history` already exists on `BaseCheckpointSaver` as a
    correct-but-slow generic walk, so `__getattr__` never fires and
    `AsyncSqliteSaver`'s two-phase SQL fast path is bypassed — 12–14x slower
    reads (m9-0 §四 坑 2).

    This is a monkey-patch of a private class. On every langgraph-api upgrade,
    re-run `tests/agent/test_checkpointer.py` — the upstream-still-broken test
    there turns red the moment the adapter grows its own implementation, which
    is the signal to delete this function.
    """
    global _UPSTREAM_HAS_DELTA_DELEGATION
    try:
        from langgraph_api._checkpointer._adapter import (
            _CustomCheckpointerAdapter as adapter_cls,
        )
    except Exception:
        # Standalone Server (platform-owned checkpointer), plain unit tests and
        # the CLI never import langgraph-api. Nothing to patch, nothing broken.
        return False

    installed = adapter_cls.__dict__.get("aget_delta_channel_history")
    # `langgraph dev` imports this file twice — once as the checkpointer
    # factory under a synthetic module name, once as part of the agent package
    # — so "someone already patched" must not be read as "upstream fixed it".
    _UPSTREAM_HAS_DELTA_DELEGATION = installed is not None and not getattr(
        installed, "_topdown_delta_patch", False
    )
    if installed is not None:
        return False

    def get_delta_channel_history(self, *, config, channels):  # type: ignore[no-untyped-def]
        return self._inner.get_delta_channel_history(config=config, channels=channels)

    async def aget_delta_channel_history(self, *, config, channels):  # type: ignore[no-untyped-def]
        return await self._inner.aget_delta_channel_history(
            config=config, channels=channels
        )

    get_delta_channel_history._topdown_delta_patch = True
    aget_delta_channel_history._topdown_delta_patch = True
    adapter_cls.get_delta_channel_history = get_delta_channel_history
    adapter_cls.aget_delta_channel_history = aget_delta_channel_history
    return True


#: None = langgraph-api not importable here (Standalone / unit tests).
_UPSTREAM_HAS_DELTA_DELEGATION: bool | None = None

LANGGRAPH_API_VERSION = _require_langgraph_api_floor()
DELTA_ADAPTER_PATCH_APPLIED = _patch_custom_checkpointer_adapter()


def _checkpoints_db_path() -> str:
    """``checkpoints.db`` in the data directory, next to jobs.db."""
    from topdown_agent.runtime.state_db import data_dir

    return str(data_dir() / "checkpoints.db")


class TopdownSqliteSaver(AsyncSqliteSaver):
    """`AsyncSqliteSaver` plus a delta-aware ``aprune``.

    Without an ``aprune`` of its own, langgraph-api's adapter raises on
    ``keep_latest`` (and logs a startup warning saying history pruning is
    unsupported), so trimming a thread has never actually been possible on
    this deployment.

    The naive implementation — "keep the newest checkpoint, delete the rest" —
    would *destroy* conversations now that ``messages`` is a ``DeltaChannel``:
    a non-snapshot checkpoint does not carry the messages at all, it is
    rebuilt by walking ancestors back to the nearest snapshot and replaying
    the writes in between. See ``docs/design/m9-session-state.md`` §2.2.
    """

    async def checkpoint_wal(self) -> None:
        """Truncate the WAL on the saver connection between writes."""
        async with self.lock:
            await truncate_wal(self.conn, "checkpoints.db")

    async def aprune(
        self, thread_ids: Sequence[str], *, strategy: str = "keep_latest"
    ) -> None:
        """Trim thread history.

        ``delete_all`` drops the thread. ``keep_latest`` keeps the newest
        checkpoint plus every ancestor still needed to rebuild it, and drops
        everything older.
        """
        if strategy not in ("keep_latest", "delete_all"):
            raise ValueError(f"unknown prune strategy: {strategy!r}")
        await self.setup()
        for raw in thread_ids:
            thread_id = str(raw)
            if strategy == "delete_all":
                await self.adelete_thread(thread_id)
            else:
                await self._prune_to_oldest_needed_checkpoint(thread_id)

    async def _prune_to_oldest_needed_checkpoint(self, thread_id: str) -> None:
        async with self.lock, self.conn.cursor() as cur:
            await cur.execute(
                "SELECT DISTINCT checkpoint_ns FROM checkpoints WHERE thread_id = ?",
                (thread_id,),
            )
            namespaces = [row[0] for row in await cur.fetchall()]
            pruned = False
            for checkpoint_ns in namespaces:
                cutoff = await self._oldest_needed_checkpoint_id(
                    cur, thread_id, checkpoint_ns
                )
                if cutoff is None:
                    continue
                for sql in (
                    "DELETE FROM writes WHERE thread_id = ? "
                    "AND checkpoint_ns = ? AND checkpoint_id < ?",
                    "DELETE FROM checkpoints WHERE thread_id = ? "
                    "AND checkpoint_ns = ? AND checkpoint_id < ?",
                ):
                    await cur.execute(sql, (thread_id, checkpoint_ns, cutoff))
                pruned = True
            if pruned:
                await self.conn.commit()

    async def _oldest_needed_checkpoint_id(
        self, cur: Any, thread_id: str, checkpoint_ns: str
    ) -> str | None:
        """The oldest checkpoint the newest one still needs to be rebuilt.

        Walks the parent chain from the tip, carrying the set of delta
        channels that still lack a seed. A checkpoint seeds a channel when
        the channel appears in its ``channel_values`` — either as a
        ``_DeltaSnapshot`` or, on pre-switch threads, as a plain full value.
        The first ancestor that settles the last outstanding channel is the
        cut point: it and everything after it stay, everything before it goes.

        The delta channels themselves are read off each checkpoint rather
        than guessed: upstream drops a channel from
        ``counters_since_delta_snapshot`` exactly when it snapshots it, so
        "counters ∪ snapshots in values" is the complete set. Threads written
        before the switch have neither, which collapses this to the classic
        keep-only-the-latest behaviour.

        Returns ``None`` for an empty namespace. Reaching the root without
        settling every channel returns the root, i.e. prunes nothing on the
        chain — always the safe direction.
        """
        await cur.execute(
            "SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata "
            "FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? "
            "ORDER BY checkpoint_id DESC",
            (thread_id, checkpoint_ns),
        )
        needed: set[str] = set()
        cutoff: str | None = None
        next_on_chain: str | None = None
        async for checkpoint_id, parent_id, type_tag, blob, metadata in cur:
            if cutoff is not None and checkpoint_id != next_on_chain:
                continue  # a sibling branch, not an ancestor of the tip
            values = self.serde.loads_typed((type_tag, blob))["channel_values"]
            if cutoff is None:  # the tip — take the delta channel roster here
                meta = json.loads(metadata) if metadata is not None else {}
                needed = set(meta.get("counters_since_delta_snapshot") or {})
                needed |= {
                    k for k, v in values.items() if isinstance(v, _DeltaSnapshot)
                }
            needed -= values.keys()
            cutoff = checkpoint_id
            if not needed or parent_id is None:
                break
            next_on_chain = parent_id
        return cutoff


_active_saver: TopdownSqliteSaver | None = None


def get_running_checkpointer() -> TopdownSqliteSaver | None:
    """Return the server's SQLite saver while its lifespan is active."""
    return _active_saver


@contextlib.asynccontextmanager
async def generate_checkpointer() -> AsyncIterator[BaseCheckpointSaver]:
    """Yield a SQLite checkpointer, open for the duration of the server."""
    from topdown_agent.agent import checkpointer
    from topdown_agent.runtime.state_db import state_dir

    # langgraph's lifespan enters this before anything else of ours opens the
    # state directory: take the one-backend-per-directory lock here, so a second
    # backend is refused before it touches checkpoints.db (L8 §4.1).
    state = state_dir()
    await asyncio.to_thread(hold_data_dir, state)
    # D143: langgraph dev's thread registry is flushed every 10 s; put back
    # what a crash lost, from the checkpoints that were durably committed.
    path = _checkpoints_db_path()
    await rebuild_thread_registry(path, state=state)
    await asyncio.to_thread(Path(path).parent.mkdir, parents=True, exist_ok=True)
    async with aiosqlite.connect(path) as conn:
        saver = await _configure(conn)
        await log_database_size(conn, Path(path))
        # LangGraph loads this factory under a synthetic name. Readers of the
        # handle import the canonical module.
        checkpointer._active_saver = saver
        try:
            yield saver
        finally:
            checkpointer._active_saver = None
            await saver.checkpoint_wal()


async def _configure(conn: aiosqlite.Connection) -> TopdownSqliteSaver:
    await conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    await conn.execute("PRAGMA secure_delete=ON")
    await conn.execute(f"PRAGMA journal_size_limit={JOURNAL_SIZE_LIMIT_BYTES}")
    saver = TopdownSqliteSaver(conn)
    await saver.setup()
    return saver
