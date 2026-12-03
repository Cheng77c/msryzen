"""Confined host I/O helpers over ``beneath_io`` for runtime run directories."""
from __future__ import annotations

import json
import os
import stat
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import IO, Any

from topdown_agent.service import beneath_io


def fanout_saw(paths: list[str], step_dir: Path) -> str:
    """Summarize what a mapped step produced for fan-out refusal messages."""
    if paths:
        names = [Path(p).name for p in paths]
        shown = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
        return f"it recorded only {shown}"
    try:
        entries = beneath_io.listdir(step_dir.parent, step_dir.name)
        found = sorted(entry.name for entry in entries)
    except (OSError, beneath_io.BeneathPathError):
        found = []
    if found:
        return f"it recorded no files, but its folder holds {', '.join(found[:5])}"
    return "it recorded no files and its folder is empty"


def open_append(
    root: str | os.PathLike[str] | int,
    rel: str | os.PathLike[str],
    *,
    mode: int = 0o600,
    mkdir_parents: bool = False,
) -> int:
    """Open *rel* beneath *root* for append writing without following symlinks."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    return beneath_io.open_file(root, rel, flags, mode, mkdir_parents=mkdir_parents)


def append_text(
    root: str | os.PathLike[str] | int,
    rel: str | os.PathLike[str],
    text: str,
    *,
    mode: int = 0o600,
    mkdir_parents: bool = False,
    encoding: str = "utf-8",
) -> None:
    """Append UTF-8 *text* to *rel* beneath *root* without following symlinks."""
    fd = open_append(root, rel, mode=mode, mkdir_parents=mkdir_parents)
    with os.fdopen(fd, "w", encoding=encoding) as fh:
        fh.write(text)


def open_read_stream(
    root: str | os.PathLike[str] | int,
    rel: str | os.PathLike[str],
    *,
    binary: bool = False,
    encoding: str = "utf-8",
    errors: str = "strict",
) -> IO[Any]:
    """Open *rel* read-only beneath *root* via RESOLVE_BENEATH as a file stream."""
    fd = beneath_io.open_read_beneath(root, rel)
    try:
        if binary:
            return os.fdopen(fd, "rb")
        return os.fdopen(fd, "r", encoding=encoding, errors=errors)
    except BaseException:
        os.close(fd)
        raise


def read_bytes_beneath(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str]) -> bytes:
    """Read raw bytes from *rel* beneath *root* allowing only intra-root symlinks."""
    with open_read_stream(root, rel, binary=True) as fh:
        return fh.read()


def read_text_beneath(
    root: str | os.PathLike[str] | int,
    rel: str | os.PathLike[str],
    *,
    encoding: str = "utf-8",
    errors: str = "strict",
) -> str:
    """Read decoded text from *rel* beneath *root* allowing only intra-root symlinks."""
    return read_bytes_beneath(root, rel).decode(encoding, errors=errors)


def read_json_beneath(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Read a JSON object from *rel* beneath *root*, returning None on error."""
    try:
        parsed = json.loads(read_text_beneath(root, rel))
    except (OSError, UnicodeDecodeError, ValueError, beneath_io.BeneathPathError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _open_parent_and_leaf(
    root: str | os.PathLike[str] | int, rel: str | os.PathLike[str],
) -> tuple[int, str]:
    """Open confined parent directory fd and return *(parent_fd, leaf_name)*."""
    parts = beneath_io.split_rel(rel)
    parent_rel = "/".join(parts[:-1]) if len(parts) > 1 else "."
    return beneath_io.open_dir(root, parent_rel), parts[-1]


def _assert_not_symlink(parent_fd: int, name: str, *, require_dir: bool = False) -> None:
    """Refuse symlink or non-directory child before confined directory mutation."""
    st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if stat.S_ISLNK(st.st_mode):
        raise beneath_io.BeneathPathError("path refused: symlink target")
    if require_dir and not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(os.strerror(20))


def rename_dir(
    src_root: str | os.PathLike[str] | int,
    src_rel: str | os.PathLike[str],
    dst_root: str | os.PathLike[str] | int,
    dst_rel: str | os.PathLike[str],
) -> None:
    """Rename directory *src_rel* to *dst_rel* via confined parent directory fds."""
    src_pfd, src_leaf = _open_parent_and_leaf(src_root, src_rel)
    dst_pfd = -1
    try:
        _assert_not_symlink(src_pfd, src_leaf, require_dir=True)
        dst_pfd, dst_leaf = _open_parent_and_leaf(dst_root, dst_rel)
        with suppress(FileNotFoundError):
            _assert_not_symlink(dst_pfd, dst_leaf)
        os.rename(src_leaf, dst_leaf, src_dir_fd=src_pfd, dst_dir_fd=dst_pfd)
    finally:
        os.close(src_pfd)
        if dst_pfd >= 0:
            os.close(dst_pfd)


def _rmdir_child(parent_fd: int, name: str, *, repair_dir_perms: bool) -> None:
    """Remove empty subdirectory *name* under *parent_fd*, repairing perms if allowed."""
    try:
        os.rmdir(name, dir_fd=parent_fd)
    except PermissionError:
        if not repair_dir_perms:
            raise
        st = os.fstat(parent_fd)
        os.fchmod(parent_fd, stat.S_IMODE(st.st_mode) | stat.S_IWUSR | stat.S_IXUSR)
        os.rmdir(name, dir_fd=parent_fd)


def _unlink_non_dirs(target_fd: int, *, repair_dir_perms: bool) -> list[tuple[str, str]]:
    """Walk *target_fd*, unlink non-directory entries, and list subdirs top-down."""
    subdirs: list[tuple[str, str]] = []
    unreadable: OSError | None = None

    def _record_unreadable(_rel: str, exc: OSError) -> None:
        nonlocal unreadable
        if unreadable is None:
            unreadable = exc

    for dfd, sub_rel, entries in beneath_io.walk_fd(
        target_fd, repair_dir_perms=repair_dir_perms, on_unreadable=_record_unreadable,
    ):
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                subdirs.append((sub_rel, entry.name))
            else:
                beneath_io.drop_child(dfd, entry.name, repair_dir_perm=repair_dir_perms)
    if unreadable is not None:
        raise unreadable
    return subdirs


def _remove_subdirs_reverse(
    target_fd: int, subdirs: list[tuple[str, str]], *, repair_dir_perms: bool,
) -> None:
    """Remove empty subdirectories in reverse top-down traversal order."""
    for parent_sub_rel, name in reversed(subdirs):
        pfd = beneath_io.open_dir(target_fd, parent_sub_rel)
        try:
            _rmdir_child(pfd, name, repair_dir_perms=repair_dir_perms)
        finally:
            os.close(pfd)


def rmtree_beneath(
    root: str | os.PathLike[str] | int,
    rel: str | os.PathLike[str] = ".",
    *,
    remove_root: bool = True,
    repair_dir_perms: bool = True,
) -> None:
    """Recursively delete *rel* beneath *root* via fd walk without following symlinks."""
    parts = beneath_io.split_rel(rel, allow_root=True)
    if not parts:
        rfd = beneath_io.open_dir(root, ".")
        try:
            subdirs = _unlink_non_dirs(rfd, repair_dir_perms=repair_dir_perms)
            _remove_subdirs_reverse(rfd, subdirs, repair_dir_perms=repair_dir_perms)
        finally:
            os.close(rfd)
        return
    pfd, leaf = _open_parent_and_leaf(root, rel)
    tfd = -1
    try:
        try:
            _assert_not_symlink(pfd, leaf, require_dir=True)
        except FileNotFoundError:
            return
        tfd = beneath_io._open_child_dir_for_walk(pfd, leaf, repair_dir_perms=repair_dir_perms)
        subdirs = _unlink_non_dirs(tfd, repair_dir_perms=repair_dir_perms)
        _remove_subdirs_reverse(tfd, subdirs, repair_dir_perms=repair_dir_perms)
        if remove_root:
            _rmdir_child(pfd, leaf, repair_dir_perms=repair_dir_perms)
    finally:
        if tfd >= 0:
            os.close(tfd)
        os.close(pfd)


def beneath_loc(
    target: str | os.PathLike[str],
    roots: Sequence[str | os.PathLike[str] | None] = (),
    *,
    allow_root: bool = False,
) -> tuple[Path, str]:
    """Resolve *target* to *(root, rel)* beneath *roots* or its parent directory."""
    valid = [Path(r) for r in roots if r is not None and os.fspath(r)]
    for root in valid:
        try:
            return root, beneath_io.rel_from_path(root, target, allow_root=allow_root)
        except beneath_io.BeneathPathError:
            continue
    if valid:
        raise beneath_io.BeneathPathError(f"path refused: {target} escapes root")
    p = Path(target)
    if not p.name:
        raise beneath_io.BeneathPathError("path refused: empty target name")
    return p.parent, p.name


def open_read_path(
    target: str | os.PathLike[str],
    roots: Sequence[str | os.PathLike[str] | None] = (),
    *,
    binary: bool = False,
    encoding: str = "utf-8",
    errors: str = "replace",
) -> IO[Any]:
    """Open *target* read-only beneath *roots* or its parent via RESOLVE_BENEATH."""
    root, rel = beneath_loc(target, roots)
    return open_read_stream(root, rel, binary=binary, encoding=encoding, errors=errors)


def exists_beneath(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str]) -> bool:
    """Return whether *rel* exists strictly beneath *root* via stat_beneath."""
    try:
        beneath_io.stat_beneath(root, rel)
    except (OSError, beneath_io.BeneathPathError):
        return False
    return True


def is_file_beneath(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str]) -> bool:
    """Return whether *rel* is a regular file strictly beneath *root*."""
    try:
        st = beneath_io.stat_beneath(root, rel)
    except (OSError, beneath_io.BeneathPathError):
        return False
    return stat.S_ISREG(st.st_mode)


def stat_output_beneath(target: str | os.PathLike[str]) -> os.stat_result | None:
    """Stat product *target* strictly beneath its parent within the active anchor."""
    try:
        root, rel = beneath_loc(target)
        return beneath_io.stat_beneath(root, rel)
    except (OSError, beneath_io.BeneathPathError):
        return None


def ensure_run_base(output_root: str | os.PathLike[str], base: str | os.PathLike[str]) -> None:
    """Create run *base* strictly beneath *output_root* without following symlinks."""
    beneath_io.ensure_root_dir(output_root)
    rel = beneath_io.rel_from_path(output_root, base)
    beneath_io.mkdir_p(output_root, rel, mode=0o755)


async def resolve_workspace_root(
    store: Any,
    thread_id: str | None = None,
    *,
    root_id: str | None = None,
    job_group_id: str | None = None,
) -> Path | None:
    """Look up a thread's registered workspace root from *store* if available."""
    from topdown_agent.repos import threads

    if not thread_id and root_id and hasattr(store, "get_root_thread"):
        thread_id = await store.get_root_thread(root_id)
    if not thread_id and job_group_id and hasattr(store, "get_run"):
        row = await store.get_run(job_group_id=job_group_id)
        thread_id = row.get("thread_id") if isinstance(row, dict) else None
    if not thread_id or not hasattr(store, "read"):
        return None
    async with store.read() as db:
        rec = await threads.get_thread(db, str(thread_id))
    raw = rec.workspace_root if rec is not None else None
    return Path(raw) if raw else None


def read_anchored_json(
    anchor: Any,
    root: str | os.PathLike[str] | int,
    rel: str | os.PathLike[str],
    *,
    fallback: Any = None,
) -> dict[str, Any] | None:
    """Read JSON beneath *root* under the preferred non-None anchor or *fallback*."""
    chosen = beneath_io.pick_anchor(anchor, fallback)
    return beneath_io.call_with_anchor(chosen, read_json_beneath, root, rel)


async def pick_thread_anchor(
    store: Any,
    thread_id: str | None,
    primary: Any = None,
    fallback: Any = None,
) -> Any:
    """Resolve the preferred workspace anchor for *thread_id* without losing symlink spelling."""
    raw = await resolve_workspace_root(store, thread_id)
    chosen = beneath_io.pick_anchor(primary, raw)
    return beneath_io.pick_anchor(chosen, fallback)
