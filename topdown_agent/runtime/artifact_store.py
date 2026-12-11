"""Versioned metadata storage for workspace artifacts."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import logging
import os
import stat
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from uuid import uuid4

from topdown_agent import platform_layer
from topdown_agent.common.atomic import atomic_write
from topdown_agent.path_bounds import is_link_or_junction, is_within
from topdown_agent.platform_layer import fd as fd_helpers
from topdown_agent.repos import artifacts
from topdown_agent.repos.threads import covering_keys, key_filter, locate, realpaths, root_join
from topdown_agent.runtime.store import JobStore

logger = logging.getLogger(__name__)


class _SymlinkTargetError(OSError):
    pass


def _read_regular_bytes(path: Path) -> bytes | None:
    try:
        fd = fd_helpers.open_nofollow(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _SymlinkTargetError from exc
        raise
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            return None
        return stream.read()


def _write_back_file(resolved: Path, payload_path: str) -> None:
    payload = Path(payload_path).read_bytes()
    if platform_layer.IS_WINDOWS or not hasattr(os, "O_DIRECTORY"):
        if is_link_or_junction(resolved.parent) or is_link_or_junction(resolved):
            raise _SymlinkTargetError
        with atomic_write(resolved, mode=0o666) as stream:
            stream.write(payload)
        return
    directory = os.open(resolved.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with atomic_write(resolved, mode=0o666, dst_dir_fd=directory) as stream:
            stream.write(payload)
    finally:
        os.close(directory)

KNOWN_KINDS = ("code", "html", "image", "markdown", "svg", "table", "text")

#: 'pending' ("we do not know where this came from") and 'none' ("there is no
#: live source") are kept apart so a lost source can never read as a binding.
SOURCE_STATES = ("bound", "pending", "none")


def _validate_source(source_path: str | None, source_state: str) -> None:
    if source_state not in SOURCE_STATES:
        raise ValueError(f"unknown source_state: {source_state!r}")
    if source_state == "bound" and not source_path:
        raise ValueError("source_state 'bound' requires a source_path")
    if source_state == "pending" and source_path:
        raise ValueError("source_state 'pending' cannot carry a source_path")


@dataclass(frozen=True)
class ArtifactRecord:
    artifact_id: str
    version: int
    thread_id: str
    title: str
    kind: str | None
    mime: str | None
    path: str
    sha256: str
    bytes: int
    created_at: str
    provenance: str
    source_path: str | None = None
    source_state: str = "pending"

    def __post_init__(self) -> None:
        _validate_source(self.source_path, self.source_state)

    def descriptor(self) -> dict:
        data = asdict(self)
        data.pop("thread_id")
        data.pop("path")
        data.pop("created_at")
        # The binding is backend bookkeeping: `source_path` is a filesystem
        # path, which never leaves the backend, and nothing downstream reads
        # the state yet. edit_artifact says in its message when a write-back
        # was refused, which is the part a caller can act on.
        data.pop("source_path")
        data.pop("source_state")
        query = {"version": self.version}
        if self.thread_id:
            query["thread_id"] = self.thread_id
        data["url"] = f"/artifacts/{self.artifact_id}?{urlencode(query)}"
        return data


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


#: Artifact rows with the absolute paths they stand for: the snapshot is relative to the
#: thread's workspace root, the source is a root id plus a relative path.
_SELECT = """
    SELECT a.*, w.abs_path AS ws_abs, s.abs_path AS source_abs
    FROM artifacts a
    LEFT JOIN threads t ON t.thread_id = a.thread_id
    LEFT JOIN roots w ON w.root_id = t.workspace_root_id
    LEFT JOIN roots s ON s.root_id = a.source_root_id
"""


class ArtifactStore:
    """Thin artifact-table wrapper sharing a :class:`JobStore` connection."""

    def __init__(self, job_store: JobStore) -> None:
        self._job_store = job_store

    async def register(
        self,
        *,
        thread_id: str,
        title: str,
        kind: str | None,
        mime: str | None,
        path: str | Path,
        sha256: str,
        bytes: int,
        provenance: str = "external",
        artifact_id: str | None = None,
        source_path: str | Path | None = None,
        source_state: str = "pending",
    ) -> ArtifactRecord:
        """Record a new artifact, or a new version of the one at `path`.

        `artifact_id` names a new artifact up front, for a caller that has to
        put the file under that id before registering it (a snapshot under the
        workspace artifact directory); it is ignored when `path` is already known.

        `source_path` is the workspace file this artifact was published from —
        the file later versions are written back to. It is *not* where the
        version is stored; `path` stays the snapshot.
        """
        canonical_path = str(Path(path).resolve())
        canonical_source = (
            str(Path(source_path).resolve()) if source_path is not None else None
        )
        # Reject an inconsistent pair before it reaches the table, not on the
        # next read.
        _validate_source(canonical_source, source_state)
        reals = await realpaths([canonical_source])
        async with self._job_store.transaction() as db:
            snapshot_rel = await artifacts.snapshot_relative_path(db, thread_id, canonical_path)
            async with db.execute(
                f"""
                {_SELECT}
                WHERE a.thread_id = ? AND a.snapshot_rel = ?
                ORDER BY a.version DESC LIMIT 1
                """,
                (thread_id, snapshot_rel),
            ) as cursor:
                latest = await cursor.fetchone()

            if latest is not None and latest["sha256"] == sha256:
                return _record(latest)

            if latest is not None:
                artifact_id = latest["artifact_id"]
            elif artifact_id is None:
                artifact_id = uuid4().hex
            version = int(latest["version"]) + 1 if latest is not None else 1
            created_at = _utcnow()
            source_root, source_rel = await artifacts.source_key(db, thread_id, canonical_source, reals)
            await artifacts.insert_version(db, (
                artifact_id, version, thread_id, title, kind, mime, snapshot_rel, sha256,
                bytes, created_at, provenance, source_root, source_rel, source_state,
            ))
            if source_state == "bound":
                await artifacts.claim_binding(
                    db, artifact_id, thread_id=thread_id, source=(source_root, source_rel)
                )
        return ArtifactRecord(
            artifact_id=artifact_id,
            version=version,
            thread_id=thread_id,
            title=title,
            kind=kind,
            mime=mime,
            path=canonical_path,
            sha256=sha256,
            bytes=bytes,
            created_at=created_at,
            provenance=provenance,
            source_path=canonical_source,
            source_state=source_state,
        )

    async def get(
        self, artifact_id: str, version: int | None = None
    ) -> ArtifactRecord | None:
        if version is None:
            sql = f"{_SELECT} WHERE a.artifact_id = ? ORDER BY a.version DESC LIMIT 1"
            params = (artifact_id,)
        else:
            sql = f"{_SELECT} WHERE a.artifact_id = ? AND a.version = ?"
            params = (artifact_id, version)
        async with self._job_store.read() as db, db.execute(sql, params) as cursor:
            row = await cursor.fetchone()
        return _record(row) if row is not None else None

    async def find_by_source(
        self, thread_id: str, source_path: str | Path
    ) -> ArtifactRecord | None:
        """Latest version of this thread's artifact published from `source_path`."""
        canonical = await asyncio.to_thread(lambda: str(Path(source_path).resolve()))
        reals = await realpaths([canonical])
        async with self._job_store.read() as db:
            where, params = key_filter("source_root_id", "source_rel", await covering_keys(db, canonical, reals))
            async with db.execute(
                f"""
                SELECT artifact_id FROM artifacts
                WHERE thread_id = ? AND {where}
                ORDER BY (source_state = 'bound') DESC, created_at DESC, version DESC LIMIT 1
                """,
                (thread_id, *params),
            ) as cursor:
                row = await cursor.fetchone()
        if row is None:
            return None
        return await self.get(row["artifact_id"])

    async def list_for_thread(
        self, thread_id: str, limit: int = 20
    ) -> tuple[list[ArtifactRecord], int]:
        """This thread's artifacts, each at its newest version, newest first, and how many
        there are in all. A thread id of "" lists nothing (rows with no thread belong to none)."""
        if not thread_id:
            return [], 0
        async with self._job_store.read() as db:
            async with db.execute(
                f"""
                {_SELECT}
                JOIN (SELECT artifact_id, MAX(version) AS v FROM artifacts
                      WHERE thread_id = ? GROUP BY artifact_id) m
                  ON a.artifact_id = m.artifact_id AND a.version = m.v
                WHERE a.thread_id = ?
                ORDER BY a.created_at DESC, a.rowid DESC, a.artifact_id LIMIT ?
                """,
                (thread_id, thread_id, limit),
            ) as cursor:
                rows = await cursor.fetchall()
            async with db.execute(
                "SELECT COUNT(DISTINCT artifact_id) AS n FROM artifacts WHERE thread_id = ?",
                (thread_id,),
            ) as cursor:
                total = (await cursor.fetchone())["n"]
        return [_record(row) for row in rows], int(total)

    async def list_versions(self, artifact_id: str) -> list[ArtifactRecord]:
        async with self._job_store.read() as db, db.execute(
            f"{_SELECT} WHERE a.artifact_id = ? ORDER BY a.version",
            (artifact_id,),
        ) as cursor:
            rows = await cursor.fetchall()
        return [_record(row) for row in rows]

    async def is_tool_output(self, path: str | Path) -> bool:
        """Return whether *path* lies under a persisted tool-run output dir."""
        target = Path(path).resolve()
        async with self._job_store.read() as db, db.execute(
            """
            SELECT r.abs_path, n.output_rel FROM nodes n JOIN roots r ON r.root_id = n.output_root_id
            UNION
            SELECT r.abs_path, n.output_rel FROM node_runs n JOIN roots r ON r.root_id = n.output_root_id
            """
        ) as cursor:
            rows = await cursor.fetchall()
        for row in rows:
            raw_output_dir = root_join(row["abs_path"], row["output_rel"]).strip()
            if not raw_output_dir:
                continue
            unresolved = Path(raw_output_dir)
            if not unresolved.is_absolute():
                continue
            output_dir = unresolved.resolve()
            if output_dir == Path(output_dir.anchor):
                continue
            if is_within(output_dir, target):
                return True
        return False

    async def bind_source(
        self, artifact_id: str, *, source_path: str | Path
    ) -> ArtifactRecord:
        """Bind an artifact to a workspace file — the explicit first binding.

        This is what a 'pending' artifact (anything that predates migration
        016) needs before a version is ever written back to a workspace file.
        """
        latest = await self.get(artifact_id)
        if latest is None:
            raise KeyError(artifact_id)
        canonical = str(Path(source_path).resolve())
        reals = await realpaths([canonical])
        async with self._job_store.transaction() as db:
            source = await locate(db, latest.thread_id, canonical, reals)
            await artifacts.bind_source(db, artifact_id, latest.thread_id, source)
        record = await self.get(artifact_id)
        assert record is not None
        return record

    async def add_version(
        self,
        artifact_id: str,
        *,
        path: str | Path,
        sha256: str,
        bytes: int,
    ) -> ArtifactRecord:
        async with self._job_store.transaction() as db:
            async with db.execute(
                f"{_SELECT} WHERE a.artifact_id = ? ORDER BY a.version DESC LIMIT 1",
                (artifact_id,),
            ) as cursor:
                row = await cursor.fetchone()
            if row is None:
                raise KeyError(artifact_id)
            latest = _record(row)
            record = ArtifactRecord(
                artifact_id=artifact_id,
                version=latest.version + 1,
                thread_id=latest.thread_id,
                title=latest.title,
                kind=latest.kind,
                mime=latest.mime,
                path=str(Path(path).resolve()),
                sha256=sha256,
                bytes=bytes,
                created_at=_utcnow(),
                provenance=latest.provenance,
                source_path=latest.source_path,
                source_state=latest.source_state,
            )
            await artifacts.insert_version(db, (
                record.artifact_id, record.version, record.thread_id, record.title, record.kind,
                record.mime, await artifacts.snapshot_relative_path(db, record.thread_id, record.path), record.sha256,
                record.bytes, record.created_at, record.provenance, row["source_root_id"],
                row["source_rel"], record.source_state,
            ))
        return record

    async def sync_source(
        self,
        artifact_id: str,
        *,
        workspace_root: str | Path,
        extra_shas: Iterable[str] = (),
    ) -> str:
        """Write the current version back to the bound workspace file.

        Returns a status word, never raises for an ordinary refusal:

        ``synced``    the file now holds the current version's bytes
        ``already``   it already did
        ``unbound``   nothing is bound (a 'pending' or 'none' artifact)
        ``missing``   the bound file is gone — it is *not* recreated
        ``diverged``  the file holds content this artifact never published
        ``outside``   the bound path left the workspace, or points at a managed dir
        ``symlink``   the bound path or an ancestor inside the workspace is a symlink
        ``failed``    the filesystem refused the read or the write

        The write is refused unless the file currently holds bytes this
        artifact published at some version. That single rule covers three
        things: a user's own edit is never overwritten, a moved or deleted file
        is never resurrected at its old path, and a crash between the version
        row and the file write is recoverable — the next sync still recognises
        the older version's bytes as ours.

        `extra_shas` carries digests of versions that are about to stop
        existing (a revert deletes them) but were still legitimately ours.
        """
        versions = await self.list_versions(artifact_id)
        if not versions:
            return "unbound"
        latest = versions[-1]
        if latest.source_state != "bound" or not latest.source_path:
            return "unbound"

        reason, resolved = artifacts.validate_writeback_target(workspace_root, latest.source_path)
        if reason is not None or resolved is None:
            return reason or "outside"

        try:
            current = await asyncio.to_thread(_read_regular_bytes, resolved)
        except _SymlinkTargetError:
            return "symlink"
        except OSError:
            return "failed"
        if current is None:
            return "missing"
        current_sha = hashlib.sha256(current).hexdigest()
        if current_sha == latest.sha256:
            return "already"
        ours = {version.sha256 for version in versions} | set(extra_shas)
        if current_sha not in ours:
            return "diverged"

        try:
            await asyncio.to_thread(_write_back_file, resolved, latest.path)
        except OSError as exc:  # isolation point: the stored version remains usable.
            logger.warning("could not write the artifact back to its source (errno=%s)", exc.errno)
            return "failed"
        return "synced"

    async def delete_versions_after(self, artifact_id: str, version: int) -> int:
        async with self._job_store.transaction() as db:
            return await artifacts.delete_versions_after(db, artifact_id, version)


def _record(row) -> ArtifactRecord:
    return ArtifactRecord(
        artifact_id=row["artifact_id"],
        version=int(row["version"]),
        thread_id=row["thread_id"],
        title=row["title"],
        kind=row["kind"],
        mime=row["mime"],
        path=root_join(row["ws_abs"], row["snapshot_rel"]),
        sha256=row["sha256"],
        bytes=int(row["bytes"]),
        created_at=row["created_at"],
        provenance=row["provenance"],
        source_path=(root_join(row["source_abs"], row["source_rel"])
                     if row["source_root_id"] is not None else None),
        source_state=row["source_state"],
    )
