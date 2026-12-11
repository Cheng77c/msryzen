"""Workspace path validation and artifact helpers.

Security model (per thread):
  - workspace_root:  write + read inside
  - outside it:      read only (L2 §7.1 tier 3); writes are refused. Credential
                     locations, and on the sandbox profile other conversations'
                     workspaces, are refused for reading too.
  - Checks live on the path resolver.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from topdown_agent.path_bounds import str_within

if TYPE_CHECKING:
    from topdown_agent.runtime.thread_store import ThreadStore
    from topdown_agent.workspace.paths import PathContext


class WorkspaceError(ValueError):
    """Raised when a path violates workspace boundaries."""


class WorkspacePathNotFoundError(WorkspaceError):
    """The path does not exist (as opposed to existing but not being readable here)."""

    def __init__(self, message: str, *, host: Path | None = None) -> None:
        super().__init__(message)
        self.host = host


class WorkspaceNotSelectedError(WorkspaceError):
    """Thread has no workspace configured yet — cannot build a Workspace."""


class Workspace:
    """The selected workspace directory."""

    def __init__(self, workspace_root: str) -> None:
        self.root = Path(workspace_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)


def check_read_access(root: Path, user_path: str | Path, full: Path) -> None:
    """Enforce the shared credential and other-conversation read restrictions."""
    from topdown_agent.agent import bash_rules, sensitive_paths
    from topdown_agent.runtime.memory_paths import memory_root
    from topdown_agent.service import sandbox

    spelling, target = str(user_path), str(full)
    if any(sensitive_paths.sensitive_reference(path, workspace_root=str(root))
           for path in dict.fromkeys((spelling, target))):
        raise WorkspaceError("Read denied: credential or secret location; continue without that file.")
    if bash_rules.unsandboxed() or str_within(str(Path(memory_root()).resolve()), str(full)):
        return
    if sandbox.masked_thread_workspace(target, str(root)):
        raise WorkspaceError("Read denied: another conversation's project folder is isolated on this deployment.")


_CLOSE_NAMES_MAX = 3      # how many near-miss names are listed
_CLOSE_DIR_SCAN_MAX = 5000  # entries looked at in one directory


def _closest_in_same_dir(root: Path, user_path: str | Path) -> str:
    """Existing file names most similar to a missing one, from the directory the
    caller's path points into (only that directory, only inside the workspace)."""
    import difflib
    import itertools
    import os

    p = Path(user_path)
    name = p.name
    if not name:
        return ""
    try:
        from topdown_agent.path_bounds import is_within

        parent = (p.parent if p.is_absolute() else Path(root) / p.parent).resolve()
        if not is_within(root, parent):
            return ""
        if any(part.startswith(".") for part in parent.relative_to(Path(root).resolve()).parts):
            return ""
        with os.scandir(parent) as it:
            names = [e.name for e in itertools.islice(it, _CLOSE_DIR_SCAN_MAX)
                     if not e.name.startswith(".") and e.is_file()]
    except OSError:
        return ""
    close = difflib.get_close_matches(name, sorted(names), n=_CLOSE_NAMES_MAX, cutoff=0.5)
    if not close:
        return ""
    where = Path(parent).relative_to(Path(root).resolve()).as_posix()
    return f"; closest existing files in {where}/: {', '.join(close)}"


def missing_path_hint(root: Path, user_path: str | Path, with_root: bool = True) -> str:
    """Facts that help a caller correct a missing path: what the workspace
    root holds, and same-named files up to three levels down. Facts only -
    nothing is rewritten or guessed, and access rules are untouched."""
    import os

    parts: list[str] = []
    if with_root:
        try:
            entries = sorted(
                e.name + ("/" if e.is_dir() else "") for e in os.scandir(root)
                if not e.name.startswith(".")
            )
        except OSError:
            return ""
        parts.append(f"; workspace root holds: {', '.join(entries[:20])}"
                     + (f" (+{len(entries) - 20} more)" if len(entries) > 20 else ""))
    name = Path(user_path).name
    parts.append(_closest_in_same_dir(root, user_path))
    found: list[str] = []
    visited = 0
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        if depth >= 3:
            dirnames[:] = []
        visited += len(filenames)
        if name and name in filenames:
            found.append((Path(dirpath) / name).relative_to(root).as_posix())
            if len(found) >= 5:
                break
        if visited > 20000:
            break
    if found:
        parts.append(f"; same-named files: {', '.join(found)}")
        parts.append("; those are relative to the workspace root - pass the listed path as written")
    return "".join(parts)


# ── WorkspaceResolver ─────────────────────────────────────────────────────────

class WorkspaceResolver:
    """Builds a :class:`Workspace` for a thread on demand from persisted state.

    Looks up the thread's ``workspace_root`` via a :class:`ThreadStore`, then
    constructs a fresh Workspace. Cheap enough to call once per agent-tool
    invocation; no internal caching.
    """

    def __init__(self, store: ThreadStore) -> None:
        self._store = store

    async def root_for_thread(self, thread_id: str) -> Path:
        """Read the selected location without stat, mkdir or resolving a mount."""
        await self._store.initialize()
        record = await self._store.get_thread(thread_id)
        if record is None or not record.workspace_root:
            raise WorkspaceNotSelectedError(f"Thread {thread_id!r} has no workspace set")
        return Path(os.path.abspath(record.workspace_root))

    async def data_roots(self, thread_id: str) -> list[str]:
        """The data directories the user added outside the thread's workspace."""
        await self._store.initialize()
        return await self._store.data_roots(thread_id)

    async def _ensure_demo_unlinked(self, thread_id: str, workspace_root: Path | None = None) -> None:
        import asyncio
        import inspect

        from topdown_agent.runtime.demo_presets import break_demo_hardlinks, is_managed_demo_workspace

        is_demo = getattr(self._store, "is_demo", None)
        demo = await is_demo(thread_id) if inspect.iscoroutinefunction(is_demo) else False
        root = workspace_root
        if root is None and demo:
            record = await self._store.get_thread(thread_id)
            root = Path(os.path.abspath(record.workspace_root)) if record and record.workspace_root else None
        if root is not None and (demo or is_managed_demo_workspace(root)):
            await asyncio.to_thread(break_demo_hardlinks, root)

    async def path_context(self, thread_id: str, *, elevated_paths: tuple[str, ...] = ()) -> PathContext:
        """Load the thread's path context and its authorized external write grants."""
        from topdown_agent.workspace.paths import path_context

        await self._store.initialize()
        await self._ensure_demo_unlinked(thread_id)
        return await path_context(thread_id, self._store.database, elevated_paths=elevated_paths)

    async def for_thread(self, thread_id: str) -> Workspace:
        """Return a Workspace for *thread_id*.

        Raises :class:`WorkspaceNotSelectedError` if the thread has no
        workspace configured. Caller is responsible for surfacing that to
        the user (UI should prompt for workspace selection).

        Construct the workspace in a worker thread because resolving its root
        and creating directories are synchronous.
        """
        import asyncio

        root = await self.root_for_thread(thread_id)
        await self._ensure_demo_unlinked(thread_id, root)
        return await asyncio.to_thread(Workspace, workspace_root=str(root))
