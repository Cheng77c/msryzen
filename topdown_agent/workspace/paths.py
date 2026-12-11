"""Resolve file-tool paths to workspace or registered external roots."""
from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import sys
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from topdown_agent.db.bootstrap import sqlite_uri_path
from topdown_agent.db.connection import Database
from topdown_agent.path_bounds import is_within, resolve_windows_path, str_within
from topdown_agent.repos.threads import locate, root_paths
from topdown_agent.service.bounded_walk import WalkLimits
from topdown_agent.workspace import (
    WorkspaceError,
    WorkspaceNotSelectedError,
    WorkspacePathNotFoundError,
    check_read_access,
    layout,
    missing_path_hint,
)
from topdown_agent.workspace.names import NameValidationError, name_key, normalize_name

logger = logging.getLogger(__name__)
RESOLVE_TIMEOUT_SECONDS = WalkLimits().max_seconds
Purpose = Literal["read", "write", "create"]


@dataclass(frozen=True)
class RootRef:
    root_id: str
    abs_path: Path


@dataclass(frozen=True)
class RootPath:
    root_id: str
    rel: PurePosixPath

    def __post_init__(self) -> None:
        if self.rel.is_absolute() or ".." in self.rel.parts:
            raise ValueError("root-relative paths must not escape their root")


@dataclass(frozen=True)
class Resolved:
    # An approved external write has no registered root and must not be persisted as a RootPath.
    where: RootPath | None
    host: Path


@dataclass(frozen=True)
class PathContext:
    """A thread's selected workspace, registered roots, and database transaction handle."""

    thread_id: str
    workspace_root: RootRef
    roots: dict[str, Path]
    database: Database
    elevated_paths: tuple[str, ...] = ()

    @property
    def root(self) -> Path:
        """The selected workspace path, already resolved when it was registered."""
        return self.workspace_root.abs_path


class PathResolutionError(WorkspaceError):
    """A path refusal carrying a stable file-tool error code and optional example."""

    def __init__(self, code: str, message: str, example: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.example = example


async def path_context(thread_id: str, database: Database, *, elevated_paths: tuple[str, ...] = ()) -> PathContext:
    """Load the selected workspace and all roots belonging to it without filesystem IO."""
    async with database.read() as conn, conn.execute(
        "SELECT t.workspace_root_id, r.root_id, r.abs_path FROM threads t "
        "JOIN roots r ON r.root_id = t.workspace_root_id OR r.workspace_id = t.workspace_root_id "
        "WHERE t.thread_id = ?", (thread_id,),
    ) as cur:
        rows = await cur.fetchall()
    if not rows:
        raise WorkspaceNotSelectedError(
            f"conversation {thread_id!r} has no workspace; select one before storing files for it")
    workspace_id = rows[0][0]
    roots = {root_id: Path(path) for _, root_id, path in rows}
    return PathContext(thread_id, RootRef(workspace_id, roots[workspace_id]), roots, database, elevated_paths)


def to_host(rp: RootPath, ctx: PathContext) -> Path:
    """Convert a root-relative path back to its host path using this context's root table."""
    return ctx.roots[rp.root_id] / rp.rel


def to_model_path(rp: RootPath, ctx: PathContext) -> str:
    """Display workspace paths relatively and external root paths absolutely."""
    return str(rp.rel) if rp.root_id == ctx.workspace_root.root_id else str(to_host(rp, ctx))


def display_host(path: Path, ctx: PathContext) -> str:
    """Display an already resolved path, including an approved unregistered external write."""
    if str_within(str(ctx.root), str(path)):
        return to_model_path(RootPath(ctx.workspace_root.root_id, PurePosixPath(path.relative_to(ctx.root))), ctx)
    return str(path)


_NAME_ERRORS = {
    "NAME_EMPTY": "The new name is empty.",
    "NAME_TOO_LONG": "The new name exceeds 255 UTF-8 bytes.",
    "INVALID_NAME": "The new name contains invalid Unicode.",
}


def _normalized_component(name: str) -> str:
    try:
        return normalize_name(name).name
    except NameValidationError as exc:
        raise PathResolutionError(exc.code, _NAME_ERRORS[exc.code]) from exc


def _normalization_error(path: Path, ctx: PathContext) -> PathResolutionError:
    return PathResolutionError("INVALID_NAME", "The new path needs name normalization.", display_host(path, ctx))


def _new_names(path: Path, ctx: PathContext, *, inherited: Path | None = None) -> None:
    components: list[str] = []
    parent = path
    while not os.path.lexists(parent):
        components.append(parent.name if parent == inherited else _normalized_component(parent.name))
        parent = parent.parent
    if not components:
        return
    suggestion = parent.joinpath(*reversed(components))
    if suggestion != path:
        raise _normalization_error(suggestion, ctx)
    if parent.is_dir():
        _check_name_collision(parent / components[-1])


def _check_name_collision(path: Path) -> None:
    key = name_key(path.name)
    with os.scandir(path.parent) as entries:
        if any(name_key(entry.name) == key for entry in entries):
            raise PathResolutionError("NAME_CLASH", "A name with the same normalized spelling already exists.")


def _protected_dir_code(ctx: PathContext, target: Path) -> str | None:
    for rel, code in (
        (layout.MEMORY_DIR, "USE_MEMORY_TOOL"),
        (layout.PRESETS_DIR, "USE_PRESET_WORKFLOW"),
        (layout.STATE_DIR, "PATH_OUT_OF_SCOPE"),
        (layout.ARTIFACTS_DIR, "PATH_OUT_OF_SCOPE"),
    ):
        if str_within(str(ctx.root / rel), str(target)):
            return code
    return None


def _write_access(ctx: PathContext, lexical: Path, host: Path, purpose: Purpose) -> None:
    shown = display_host(host, ctx)
    if not str_within(str(ctx.root), str(host)) and not any(
        str_within(str(Path(item).resolve()), str(host)) for item in ctx.elevated_paths
    ):
        raise WorkspaceError(f"Write denied: '{shown}' is outside workspace.")
    for target in (lexical, host):
        if code := _protected_dir_code(ctx, target):
            raise PathResolutionError(code, f"Write denied: '{shown}' is a protected product directory.")
        if target == ctx.root / layout.PRODUCT_DIR and (purpose == "write" or not host.is_dir()):
            raise WorkspaceError(f"Write denied: '{shown}' is a protected product directory.")


def _resolve_direct(candidate: Path) -> Path:
    if sys.platform == "win32" and os.name == "nt":
        return resolve_windows_path(candidate)
    return candidate.resolve()


def _resolve_stepwise(candidate: Path) -> Path:
    """Resolve symlinks before collapsing '..' so <symlink>/.. escapes stay exposed on Windows."""
    parts = candidate.parts
    if candidate.is_absolute():
        cur: Path = Path(parts[0])
        rest = parts[1:]
    elif candidate.drive or candidate.root:
        cur = Path(os.path.abspath(candidate.anchor))
        rest = parts[1:]
    else:
        cur = Path.cwd()
        rest = parts
    for part in rest:
        if part in ("", "."):
            continue
        cur = _resolve_direct(cur).parent if part == ".." else cur / part
    return _resolve_direct(cur)


def resolve_host(candidate: Path) -> Path:
    """Return the real path without authorizing it. The caller owns blocking IO and access checks."""
    try:
        if os.name == "nt" and ".." in candidate.parts:
            return _resolve_stepwise(candidate)
        return _resolve_direct(candidate)
    except (OSError, RuntimeError, ValueError) as exc:
        raise PathResolutionError("PATH_OUT_OF_SCOPE", "The path cannot be resolved.") from exc


def _check_path_length(path: Path, *, purpose: Purpose) -> None:
    try:
        size = len(os.fsencode(path))
    except UnicodeEncodeError as exc:
        code = "INVALID_NAME" if purpose == "create" else "INVALID_ARGUMENT"
        raise PathResolutionError(code, "The path contains invalid Unicode.") from exc
    if size > 4095:
        raise PathResolutionError("PATH_TOO_LONG", "The path exceeds the filesystem limit.")


def classify(raw: str, ctx: PathContext, *, purpose: Purpose, inherited_name: bool = False) -> Path:
    """Resolve and authorize a path without database access, using blocking filesystem IO.

    Use ``create`` when an operation can create a destination. Only missing
    components are checked for name normalization and portable collisions.
    A transfer that inherits an existing basename only checks it for collisions.
    """
    if purpose not in ("read", "write", "create"):
        raise ValueError("unknown path purpose")
    candidate = ctx.root / raw
    _check_path_length(candidate, purpose=purpose)
    if purpose == "create" and "\x00" in raw:
        suggestion = Path(*(_normalized_component(part) if "\x00" in part else part for part in candidate.parts))
        raise _normalization_error(Path(os.path.normpath(suggestion)), ctx)
    host = resolve_host(candidate)
    try:
        _authorize(raw, ctx, candidate, host, purpose, inherited_name)
    except OSError as exc:
        raise PathResolutionError("FS_ERROR", "The filesystem could not check the requested path.") from exc
    return host


def _authorize(raw: str, ctx: PathContext, candidate: Path, host: Path, purpose: Purpose, inherited_name: bool) -> None:
    _check_path_length(host, purpose=purpose)
    if purpose == "read":
        check_read_access(ctx.root, raw, host)
        if not host.exists():
            shown = display_host(host, ctx)
            raise WorkspacePathNotFoundError(
                f"Path '{shown}' does not exist" + missing_path_hint(ctx.root, shown), host=host,
            )
        return
    from topdown_agent.agent import sensitive_paths

    lexical = Path(os.path.normpath(candidate))
    if any(
        sensitive_paths.sensitive_reference(
            path, workspace_root=str(ctx.root), writable_roots=(ctx.root, *ctx.elevated_paths),
        )
        for path in dict.fromkeys((raw, str(lexical), str(host)))
    ):
        raise PathResolutionError(
            "PATH_OUT_OF_SCOPE",
            f"Write denied: '{display_host(host, ctx)}' is a credential or secret location.",
        )
    _write_access(ctx, lexical, host, purpose)
    if purpose == "create":
        _new_names(host, ctx, inherited=lexical if inherited_name else None)


async def classify_user_path(raw: str, ctx: PathContext, *, purpose: Purpose, inherited_name: bool = False) -> Path:
    """Perform path classification off the event loop with a filesystem deadline."""
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(classify, raw, ctx, purpose=purpose, inherited_name=inherited_name),
            RESOLVE_TIMEOUT_SECONDS,
        )
    except TimeoutError as exc:
        logger.warning("Path resolution timed out; its worker may remain blocked on the filesystem")
        raise PathResolutionError("MOUNT_UNREACHABLE", "The requested mount is unreachable.") from exc


def registered_read_roots(ctx: PathContext) -> tuple[str, ...]:
    """Return all registered workspace and external roots in *ctx*."""
    return tuple(str(root) for root in ctx.roots.values())


def is_registered_read_path(host: str | Path, roots: Iterable[str | Path]) -> bool:
    """Whether *host* sits inside any root in *roots*."""
    target = str(host)
    return any(str_within(str(root), target) for root in roots)


def is_within_root(root: str | Path, candidate: str | Path) -> bool:
    """Whether *candidate* resolves to *root* or a path beneath it."""
    return is_within(root, candidate)


def workspace_registered_roots(workspace_root: str | Path, *, database: str | Path | None = None) -> tuple[str, ...]:
    """Return *workspace_root* and its registered external roots from the state database, if present."""
    from topdown_agent.service import sandbox

    ws_norm = os.path.normpath(str(workspace_root))
    ws_real = os.path.realpath(ws_norm)
    db_path = (
        Path(database)
        if database is not None
        else next((Path(p) for p in sandbox.product_secret_paths() if Path(p).name == "jobs.db"), None)
    )
    if db_path is None or not db_path.is_file():
        return (ws_real,)
    try:
        with closing(sqlite3.connect(
            f"{sqlite_uri_path(db_path.resolve()).as_uri()}?mode=ro", uri=True, timeout=2,
        )) as conn:
            rows = conn.execute(
                "SELECT r2.abs_path FROM roots r1 JOIN roots r2 ON r2.workspace_id = r1.root_id "
                "WHERE r1.kind = 'workspace' AND r1.abs_path IN (?, ?) AND r2.kind = 'external'",
                (ws_norm, ws_real),
            ).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return (ws_real,)
        raise
    return tuple(dict.fromkeys((ws_real, *(os.path.realpath(str(r[0])) for r in rows if r[0]))))


async def classify_registered_read(raw: str, ctx: PathContext) -> Path:
    """Resolve a read under an existing root without registering one."""
    missing = None
    try:
        host = await classify_user_path(raw, ctx, purpose="read")
    except WorkspacePathNotFoundError as exc:
        if exc.host is None:
            raise
        host, missing = exc.host, exc
    if not is_registered_read_path(host, ctx.roots.values()):
        raise WorkspaceError("The path is outside this thread's registered roots.")
    if missing is not None:
        raise missing
    return host


def file_param_paths(spec, params: dict) -> dict[str, str]:
    """Take the supplied path values from a tool's declared file parameters."""
    paths = {}
    for item in getattr(spec, "file_params", ()):
        value = params.get(item.param)
        if isinstance(value, str) and item.names_a_file(value):
            paths[item.param] = value
    return paths


def classify_file_params(paths: dict[str, str], ctx: PathContext) -> dict[str, str]:
    """Return the file parameters that can be read, without registering roots."""
    resolved = {}
    for name, raw in paths.items():
        try:
            resolved[name] = str(classify(raw, ctx, purpose="read"))
        except WorkspaceError:
            continue
    return resolved


async def resolve_file_params(paths: dict[str, str], ctx: PathContext) -> dict[str, str]:
    """Resolve the declared paths for a submission, binding external roots as needed."""
    return {name: str((await resolve_user_path(raw, ctx, purpose="read")).host) for name, raw in paths.items()}


async def resolve_user_path(raw: str, ctx: PathContext, *, purpose: Purpose) -> Resolved:
    """Resolve a path off the event loop and bind external reads to their registered root."""
    host = await classify_user_path(raw, ctx, purpose=purpose)
    if str_within(str(ctx.root), str(host)):
        return Resolved(RootPath(ctx.workspace_root.root_id, PurePosixPath(host.relative_to(ctx.root))), host)
    if purpose != "read":
        return Resolved(None, host)
    path = str(host)
    async with ctx.database.write() as tx:
        root_id, rel = await locate(tx, ctx.thread_id, path, {path: path})
        root = ctx.roots.get(root_id)
        if root is None:
            root = Path((await root_paths(tx, [root_id]))[root_id])
    ctx.roots[root_id] = root
    return Resolved(RootPath(root_id, PurePosixPath(rel or ".")), host)
