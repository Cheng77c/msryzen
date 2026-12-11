"""File-system tools: read_file, write_file, list_directory, file_search,
copy_file, move_file, file_delete — rooted at per-thread workspace sandbox."""
from __future__ import annotations

import asyncio
import codecs
import contextlib
import errno
import io
import os
import re
import shutil
import stat
import sys
import threading
import uuid
import weakref
from pathlib import Path
from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.prebuilt import InjectedState
from pydantic import ConfigDict

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.common.atomic import commit_atomic
from topdown_agent.agent import sensitive_paths, bash_rules
from topdown_agent.path_bounds import str_within
from topdown_agent.platform_layer import fd as fd_helpers, fs
from topdown_agent.service import bounded_walk
from topdown_agent.workspace import (
    Workspace, WorkspaceError, WorkspaceNotSelectedError, WorkspacePathNotFoundError, layout, ledger)
from topdown_agent.agent.tools._shared import (
    Field, SkipJsonSchema, StableStructuredTool, ToolArgsSchema, exception_to_error, own_message, tool_error)
from topdown_agent.workspace.paths import PathContext, PathResolutionError, classify_user_path, display_host, resolve_user_path
from topdown_agent.runtime import table_overwrite_notice


_FILE_SEARCH_MAX_MATCHES = 500
_SEARCH_LIMITS = bounded_walk.WalkLimits(max_results=_FILE_SEARCH_MAX_MATCHES)
_READ_MAX_LINES = 2000
_READ_MAX_LINE_CHARS = 2000
# A spilled receipt would make read_file return a new file to read.
_READ_MAX_TOTAL_CHARS = 16 * 1024
_write_locks = weakref.WeakValueDictionary()
_write_locks_guard = threading.Lock()
_NEXT_FIND = "Find the path with list_directory or file_search, then send the call again with an existing path."
_NEXT_SCOPE = "Choose a path inside the workspace that is not a read-only input, for example under 'analysis/'."
_NEXT_DRAFT_DIR = ("The directory can be created by writing a draft: use write_file with file_path="
                   f"'{layout.TOOLPACK_DRAFTS_DIR}/<suite>/<version>/suite.yml' and "
                   f"'{layout.TOOLPACK_DRAFTS_DIR}/<suite>/<version>/tools/<tool>/meta.yml'; parents are created.")
_NEXT_EDIT = "Read the file, then send an old_string that occurs exactly once (include neighbouring lines)."
_NEXT_GLOB = "Send a glob relative to dir_path without '..', for example '*.mzML' or 'results/*.tsv'."
_NEXT_PARTIAL = "Use the partial matches in data, or narrow dir_path or pattern and search again."
_OVERWRITE_REFUSED = ("Refusing to overwrite non-empty multi-line file {rel} ({lines} non-empty lines, {size} bytes) "
                      "with comment/placeholder-only content while append=False. / 拒绝在 append=False 时用"
                      "仅含注释或占位的文本覆盖非空多行文件 {rel}（{lines} 个非空行，{size} 字节）。")
_NEXT_OVERWRITE = ("Pass append=True to append; use edit_file for targeted edits; provide complete substantive "
                   'content in text to overwrite the whole file; or pass text="" to clear the file intentionally.'
                   " / 如需追加请传入 append=True；如需局部修改请改用 edit_file；如需整文件覆盖请在 text 中"
                   '提供完整的非注释/非占位正文；如确认要清空文件请显式传入 text=""。')


_PATH_NEXT_STEPS = {
    "INVALID_NAME": "Use the suggested path if provided, or choose a valid new name.",
    "NAME_EMPTY": "Choose a new non-empty filename.",
    "NAME_TOO_LONG": "Choose a filename of at most 255 UTF-8 bytes.",
    "NAME_CLASH": "Choose a distinct name or use the existing file's exact name.",
    "PATH_TOO_LONG": "Use a path with fewer or shorter components.",
    "MOUNT_UNREACHABLE": "Check that the mount is reachable before retrying.",
    "USE_MEMORY_TOOL": "Use the memory tool to modify memory.",
    "NOT_A_FILE": "Choose a filename or a different directory.",
}


def _path_refused(exc: WorkspaceError, field: str | None = None, next_step: str = "") -> str:
    """Map path refusals to model-visible errors without disclosing workspace roots."""
    if isinstance(exc, WorkspaceNotSelectedError):
        return exception_to_error(exc, "file_tool")
    if isinstance(exc, PathResolutionError):
        return tool_error(exc.code, str(exc), next_step or _PATH_NEXT_STEPS.get(exc.code, _NEXT_SCOPE),
                          field=field, example=exc.example)
    found = isinstance(exc, WorkspacePathNotFoundError)
    return tool_error("FILE_NOT_FOUND" if found else "PATH_OUT_OF_SCOPE", str(exc),
                      next_step or (_NEXT_FIND if found else _NEXT_SCOPE), field=field)


def _changed_since_read(relative: str) -> str:
    return tool_error("FILE_CHANGED_SINCE_READ", f"{relative} has changed since this session read it.",
                      "Read the file again, then reapply the edit.")


def _registry_changed(workspace_root: Path, *paths: Path) -> None:
    """Called in the write worker after a candidate file changes."""
    from topdown_agent.path_bounds import str_within
    from topdown_agent.service import tool_status
    packs = workspace_root / layout.TOOLPACK_DRAFTS_DIR
    if any(str_within(str(packs), str(path)) for path in paths):
        tool_status.invalidate()


_WIN_ABS_OR_DRIVE_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|//)")


def _deleted_toolpack_name(workspace_root: Path | str, raw: str) -> str | None:
    """If *raw* points to ``.msryzen/toolpacks/<name>/...`` inside *workspace_root*, return ``<name>``."""
    from topdown_agent.path_bounds import str_within
    if not raw or "\x00" in raw:
        return None
    ws_str = os.fspath(workspace_root)
    is_win = bool(_WIN_ABS_OR_DRIVE_RE.match(raw) or _WIN_ABS_OR_DRIVE_RE.match(ws_str) or "\\" in raw)
    if is_win:
        import ntpath
        ws_norm = ntpath.normpath(ws_str.replace("/", "\\"))
        raw_win = raw.replace("/", "\\")
        cand_norm = ntpath.normpath(raw_win if ntpath.isabs(raw_win) else ntpath.join(ws_norm, raw_win))
        tp_root = ntpath.join(ws_norm, layout.TOOLPACK_DRAFTS_DIR.replace("/", "\\"))
        if not str_within(tp_root, cand_norm, windows=True):
            return None
        prefix_len = len(tp_root.rstrip("\\")) + 1
        rest = cand_norm[prefix_len:] if len(cand_norm) > prefix_len else ""
        parts = [p for p in rest.split("\\") if p]
        return parts[0] if parts else None
    ws_norm = os.path.normpath(os.path.abspath(ws_str))
    cand_norm = os.path.normpath(raw if os.path.isabs(raw) else os.path.join(ws_norm, raw))
    tp_root = os.path.join(ws_norm, layout.TOOLPACK_DRAFTS_DIR)
    if not str_within(tp_root, cand_norm, windows=False) or cand_norm == tp_root:
        return None
    prefix_len = len(tp_root.rstrip("/")) + 1
    rel = cand_norm[prefix_len:] if len(cand_norm) > prefix_len else ""
    parts = [p for p in rel.split("/") if p]
    return parts[0] if parts else None


def is_demo_deployment() -> bool:
    """Return whether the deployment has demo presets configured."""
    return bool(os.environ.get("STUDIO_DEMO_PRESETS"))


def _deleted_draft_hint(workspace_root: Path, raw: str, thread_id: str | None) -> str:
    """Return an actionable reopen/replace hint when a registered toolpack's draft was deleted."""
    from topdown_agent.service import tool_settings, toolpacks
    from topdown_agent.service.specs import TOOL_SPECS
    name = _deleted_toolpack_name(workspace_root, raw)
    if not name or toolpacks.has_draft_manifest(workspace_root / layout.TOOLPACK_DRAFTS_DIR / name):
        return ""
    if name in TOOL_SPECS:
        return ""
    reg_root: Path | None = None
    if thread_id:
        from topdown_agent.agent import goal
        try:
            demo = goal.is_demo(thread_id)
        except Exception:
            demo = None
        if demo is None:
            return ""
        if demo:
            reg_root = tool_settings.session_registry_root(workspace_root)
            if reg_root is None:
                return ""
    elif is_demo_deployment():
        return ""
    if toolpacks.find_user_pack_dir(tool_settings.user_packs_dir(reg_root), name) is None:
        return ""
    draft = f"{layout.TOOLPACK_DRAFTS_DIR}/{name}"
    return (
        f" Note: workspace draft '{draft}' was removed when '{name}' was registered. "
        f"Call register_toolpack(path='{draft}', action='reopen') to move it back for rework, "
        f"or write a complete draft at '{draft}' and call register_toolpack(path='{draft}', replace=True)."
    )


# ── Schemas ────────────────────────────────────────────────────────────────────

# InjectedState ensures LangGraph injects elevated_paths from state; SkipJsonSchema
# hides it from the LLM-facing JSON schema. tools_node injects it manually (custom
# executor), so it must be a declared field on the args_schema to pass validation.
_ElevatedPaths = Annotated[SkipJsonSchema[list[str]], InjectedState("elevated_paths")]


class FileArgsSchema(ToolArgsSchema):
    """Reject misspelled fields before resolving a path or performing an operation."""
    model_config = ConfigDict(extra="forbid")


class ReadFileSchema(FileArgsSchema):
    file_path: str = Field(description=(
        "Text file path (workspace or read-only host path); page large files via offset/limit. "
        "Do NOT use to read FASTA / mzML / spectra — pass paths directly to run_workflow datasets."
    ))
    offset: int = Field(default=1, description="1-based line number to start reading from. Use the offset hint "
                        "from a previous truncated read to continue paging.")
    limit: int = Field(default=2000, description="Maximum number of lines to return (capped at 2000).")
    elevated_paths: _ElevatedPaths = Field(default_factory=list)


class WriteFileSchema(FileArgsSchema):
    file_path: str = Field(description="Destination path, relative to the workspace root. Parent directories are created automatically.")
    text: str = Field(description="Text content to write.")
    append: bool = Field(default=False, description="If true, append instead of overwriting.")
    elevated_paths: _ElevatedPaths = Field(default_factory=list)


class ListDirectorySchema(FileArgsSchema):
    dir_path: str = Field(default=".", description="Directory to list, relative to the workspace root. Use '.' for the workspace root itself.")
    elevated_paths: _ElevatedPaths = Field(default_factory=list)


class FileSearchSchema(FileArgsSchema):
    dir_path: str = Field(default=".", description="Directory to recursively search from, relative to the workspace root.")
    pattern: str = Field(description="Glob pattern, e.g. '*.mzML' or 'results/*.tsv'.")
    elevated_paths: _ElevatedPaths = Field(default_factory=list)


class CopyFileSchema(FileArgsSchema):
    source_path: str = Field(description="Source path, relative to the workspace root.")
    destination_path: str = Field(description="Destination path, relative to the workspace root.")
    elevated_paths: _ElevatedPaths = Field(default_factory=list)


class MoveFileSchema(FileArgsSchema):
    source_path: str = Field(description="Source path, relative to the workspace root.")
    destination_path: str = Field(description="Destination path, relative to the workspace root.")
    elevated_paths: _ElevatedPaths = Field(default_factory=list)


class FileDeleteSchema(FileArgsSchema):
    file_path: str = Field(
        description="Path to the file or directory, relative to the workspace root. "
                    "A directory is removed with everything under it.")
    elevated_paths: _ElevatedPaths = Field(default_factory=list)


class EditFileSchema(FileArgsSchema):
    file_path: str = Field(description="Path to the file to edit, relative to the workspace root.")
    old_string: str = Field(description="Exact text to replace. Must match exactly once in the file.")
    new_string: str = Field(description="Replacement text.")
    elevated_paths: _ElevatedPaths = Field(default_factory=list)


# ── Shared file helpers ────────────────────────────────────────────────────────

@contextlib.contextmanager
def _serialize_file(path: Path):
    """Keep read-modify-replace operations on one target ordered in this process."""
    key = os.path.normcase(os.path.abspath(path))
    with _write_locks_guard:
        lock = _write_locks.get(key)
        if lock is None:
            lock = threading.RLock()
            _write_locks[key] = lock
    with lock:
        yield


async def _resolve_context(adapter: AgentAdapter, config: RunnableConfig | None,
                           elevated: list[str] | None = None) -> PathContext:
    """Load the selected thread workspace and approved external write grants."""
    thread_id = str((config or {}).get("configurable", {}).get("thread_id") or "")
    if not thread_id:
        raise WorkspaceNotSelectedError("No workspace is selected for this conversation")
    return await adapter.path_context(thread_id, elevated_paths=tuple(elevated or ()))


async def _transfer_destination(raw: str, source: Path, ctx: PathContext, *, moving: bool = False) -> tuple[Path, Path]:
    destination = (await resolve_user_path(raw, ctx, purpose="create")).host
    if not await asyncio.to_thread(destination.is_dir) or (moving and destination == source):
        return destination, destination
    child = destination / source.name
    if moving and await asyncio.to_thread(os.path.lexists, child):
        raise PathResolutionError("FS_ERROR", f"Move destination '{display_host(child, ctx)}' already exists.")
    target = await classify_user_path(str(child), ctx, purpose="create", inherited_name=True)
    if await asyncio.to_thread(target.is_dir):
        raise PathResolutionError("NOT_A_FILE", f"Copy destination '{display_host(target, ctx)}' is a directory.")
    return destination, target


async def _resolve_workspace(adapter: AgentAdapter, config: RunnableConfig | None) -> Workspace:
    """Resolve the workspace for tool families that have not yet migrated their entry."""
    thread_id = str((config or {}).get("configurable", {}).get("thread_id") or "")
    demo = is_demo_deployment()
    if thread_id:
        try:
            ws = await adapter.get_workspace_for_thread(thread_id)
        except WorkspaceNotSelectedError:
            if demo:
                raise
            ws = None
        if ws is not None:
            return ws
        if demo:
            ctx = await adapter.path_context(thread_id)
            return await asyncio.to_thread(Workspace, workspace_root=str(ctx.workspace_root))
    if demo and getattr(adapter, "_resolver", None) is not None:
        raise WorkspaceNotSelectedError("No workspace is selected for this conversation")
    return await asyncio.to_thread(Workspace, workspace_root=str(adapter._workspace_root))


async def resolve_tools_workspace(adapter: AgentAdapter, thread_id: str) -> tuple[str, bool]:
    """Return ``(workspace_root, demo_missing_workspace)`` for ``tools_node``."""
    demo = is_demo_deployment()
    fallback = str(getattr(adapter, "_workspace_root", "") or "")
    if not thread_id:
        return ("", True) if demo else (fallback, False)
    try:
        ws = await adapter.get_workspace_for_thread(thread_id)
        if ws is not None:
            return str(ws.root), False
        if demo:
            return str((await adapter.path_context(thread_id)).workspace_root), False
    except Exception:  # noqa: BLE001 — demo fails closed without a session workspace; non-demo keeps fallback
        if demo:
            return "", True
    return fallback, False


def _format_listing(ws: PathContext, root: Path) -> str:
    """Render ``os.scandir`` output as a directory listing.

    Directories are suffixed with '/' so the agent can distinguish them
    from files without a second ``list_directory`` call. File sizes are
    included for quick sanity checks (agents routinely look at sizes
    before attempting to ``read_file`` on something huge).
    """
    rows: list[str] = []
    try:
        with os.scandir(root) as it:
            entries = sorted(it, key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower()))
            for e in entries:
                if e.name.startswith("."):
                    continue
                try:
                    if e.is_dir(follow_symlinks=False):
                        rows.append(f"{e.name}/")
                    else:
                        try:
                            size = e.stat(follow_symlinks=False).st_size
                            rows.append(f"{e.name}\t{size} bytes")
                        except OSError:
                            rows.append(e.name)
                except OSError:
                    continue
    except OSError as exc:
        return exception_to_error(exc, "list_directory", {"dir_path": display_host(root, ws)})
    if not rows:
        return "(empty directory)"
    shown = display_host(root, ws)
    header = (f"Contents of {shown}:" if os.path.isabs(shown)
              else f"Contents of {shown or '.'} (relative to workspace root):")
    return header + "\n" + "\n".join(rows)


# ── Pure edit logic (module-level for unit testing) ───────────────────────────

def _posix_acl(path: Path) -> bytes | None:
    if not sys.platform.startswith("linux") or not hasattr(os, "getxattr"):
        return None
    try:
        return os.getxattr(path, "system.posix_acl_access")
    except OSError as exc:
        if exc.errno not in (errno.ENODATA, errno.ENOTSUP):
            raise
        return None


def _restore_posix_acl(path: Path, acl: bytes | None) -> None:
    if not sys.platform.startswith("linux") or not hasattr(os, "setxattr"):
        return
    if acl is not None:
        os.setxattr(path, "system.posix_acl_access", acl)
    else:
        try:
            os.removexattr(path, "system.posix_acl_access")
        except OSError as exc:
            if exc.errno not in (errno.ENODATA, errno.ENOTSUP):
                raise


def _existing_file(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _replace_text(resolved: Path, text: str, original: os.stat_result | None, *, append: bool = False) -> None:
    """Create exclusively, append on the same inode, or atomically replace one name."""
    bflag = getattr(os, "O_BINARY", 0)
    if original is None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | (os.O_APPEND if append else 0) | bflag
        fd = os.open(resolved, flags, 0o666)
    elif not stat.S_ISREG(original.st_mode):
        raise OSError(f"not a regular file: {resolved}")
    elif append and original.st_nlink == 1:
        fd = fd_helpers.open_nofollow(resolved, os.O_WRONLY | os.O_APPEND | bflag, 0o666)
    else:
        _replace_existing_text(resolved, text, original, append=append)
        return
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        output.write(text)


def _replace_existing_text(resolved: Path, text: str, original: os.stat_result, *, append: bool) -> None:
    acl = _posix_acl(resolved)
    # Preserve the original write permission check without truncating the inode.
    os.close(fd_helpers.open_nofollow(resolved, os.O_WRONLY))
    temp = resolved.parent / f".td-write-{uuid.uuid4().hex}.tmp"
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
    try:
        with (
            os.fdopen(fd, "wb") as output,
            (resolved.open("rb") if append else contextlib.nullcontext()) as source,
        ):
            if source is not None:
                # Appending through a shared inode would change the other names.
                shutil.copyfileobj(source, output)
            output.write(text.replace("\n", os.linesep).encode("utf-8"))
            output.flush()
            current = temp.stat()
            if hasattr(os, "chown") and (current.st_uid, current.st_gid) != (original.st_uid, original.st_gid):
                os.chown(temp, original.st_uid, original.st_gid)
            os.chmod(temp, stat.S_IMODE(original.st_mode))
            _restore_posix_acl(temp, acl)
            os.fsync(output.fileno())
        commit_atomic(temp, resolved, sync_file=False)
    finally:
        temp.unlink(missing_ok=True)


def _break_hard_link(src: Path, target: Path) -> None:
    """Before copying over an existing file that other names share (a hard link to shared data),
    remove this name so the copy lands in a new file instead of the shared one."""
    try:
        info = target.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink <= 1 or os.path.samefile(src, target):
            return
        target.unlink()
    except OSError:
        pass


def _copy_checked(src: Path, dst: Path, original: os.stat_result | None) -> None:
    if original is not None:
        _break_hard_link(src, dst)
        shutil.copy2(src, dst)
        return
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as out_f, src.open("rb") as in_f:
            shutil.copyfileobj(in_f, out_f)
        shutil.copystat(src, dst)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise


def _move_checked(src: Path, dst: Path, original: os.stat_result | None) -> Path:
    if original is not None or src.is_dir():
        return Path(shutil.move(str(src), str(dst)))
    try:
        fs.rename_noreplace(src, dst)
        return dst
    except FileExistsError:
        raise
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
    if src.is_symlink():
        shutil.copy2(src, dst, follow_symlinks=False)
    else:
        _copy_checked(src, dst, None)
    try:
        src.unlink()
    except BaseException:
        dst.unlink(missing_ok=True)
        raise
    return dst


def _apply_edit(resolved, old_string: str, new_string: str, *, workspace: PathContext | None = None) -> None:
    """Replace a unique occurrence of old_string with new_string in the file."""
    resolved = Path(resolved).resolve()
    with _serialize_file(resolved):
        with resolved.open(encoding="utf-8") as stream:
            original = os.fstat(stream.fileno())
            text = stream.read()
        if workspace is not None:
            ledger.require_unchanged(workspace.root, workspace.thread_id, resolved)
        count = text.count(old_string)
        if count == 0:
            raise ValueError("old_string not found")
        if count > 1:
            raise ValueError(f"old_string not unique ({count} matches)")
        _replace_text(resolved, text.replace(old_string, new_string, 1), original)
        if workspace is not None:
            ledger.record_file_write(workspace.root, workspace.thread_id, resolved, "edit_file")


def _binary_kind(sample: bytes) -> str | None:
    signatures = ((b"PAR1", "Parquet"), (b"\x89PNG", "PNG"), (b"PK\x03\x04", "ZIP"),
                  (b"\x1f\x8b", "gzip"), (b"\x89HDF", "HDF5"),
                  (b"SQLite format 3", "SQLite"), (b"%PDF-", "PDF"))
    for prefix, kind in signatures:
        if sample.startswith(prefix):
            return kind
    try:
        # The sample may end inside a UTF-8 character.
        codecs.getincrementaldecoder("utf-8")().decode(sample, final=False)
    except UnicodeDecodeError:
        return "binary" if b"\x00" in sample else "binary or non-UTF-8"
    return "binary" if b"\x00" in sample else None


def _render_read_window(stream: io.TextIOWrapper, start: int, end: int, size: int) -> str:
    lines: list[str] = []
    total = total_lines = 0
    next_offset: int | None = None
    for total_lines, raw in enumerate(stream, start=1):
        if next_offset is not None or total_lines < start:
            continue
        if total_lines >= end:
            next_offset = total_lines
            continue
        line = raw.rstrip("\n")
        if len(line) > _READ_MAX_LINE_CHARS:
            line = line[:_READ_MAX_LINE_CHARS] + f" …[line truncated, {len(line)} chars total]"
        rendered = f"{total_lines:>6}\t{line}"
        if total + len(rendered) > _READ_MAX_TOTAL_CHARS:
            next_offset = total_lines
            continue
        lines.append(rendered)
        total += len(rendered) + 1
    if not lines:
        return "[empty file, or no content at this offset]"
    body = "\n".join(lines)
    if next_offset is not None:
        body += (
            f"\n… [已截断，文件共 {total_lines} 行、{size} 字节；"
            f"继续读取可用 offset={next_offset}。需要具体数值时，"
            "先读摘要或 facts，再按条件查询（grep 或筛选列），不必逐页通读]"
        )
    return body


# ── Tool builder ───────────────────────────────────────────────────────────────

def build_file_tools(adapter: AgentAdapter) -> list[BaseTool]:
    """Build file-system tools: read_file, write_file, list_directory,
    file_search, copy_file, move_file, file_delete."""

    async def read_file(
        file_path: str,
        offset: int = 1,
        limit: int = _READ_MAX_LINES,
        elevated_paths: Annotated[SkipJsonSchema[list[str]], InjectedState("elevated_paths")] = [],
        config: RunnableConfig = None,
    ) -> str:
        ws = None
        try:
            ws = await _resolve_context(adapter, config)
            resolved = (await resolve_user_path(file_path, ws, purpose="read")).host
        except WorkspaceError as exc:
            hint = ""
            if ws is not None and isinstance(exc, WorkspacePathNotFoundError):
                hint = await asyncio.to_thread(_deleted_draft_hint, ws.root, file_path, ws.thread_id)
            return _path_refused(exc, "file_path", hint.strip())

        start = max(int(offset), 1)
        end = start + min(max(int(limit), 1), _READ_MAX_LINES)

        def _read_window() -> str:
            with _serialize_file(resolved), open(resolved, "rb") as binary:
                before = os.fstat(binary.fileno())
                if kind := _binary_kind(binary.read(8192)):
                    return (f"This is {kind} data, not a UTF-8 text file. Use a reader for that format "
                            "through an existing tool or script; inspect metadata or a small table preview. "
                            "read_file does not decode this format.")
                binary.seek(0)
                with io.TextIOWrapper(binary, encoding="utf-8") as stream:
                    body = _render_read_window(stream, start, end, before.st_size)
                    if str_within(str(ws.root), str(resolved)):
                        ledger.record_file_read(ws.root, ws.thread_id, resolved, binary, before)
                return body

        try:
            return await asyncio.to_thread(_read_window)
        except UnicodeDecodeError:
            return ("This file contains binary or non-UTF-8 data, not UTF-8 text. "
                    "Use a format-aware reader or specify the correct text encoding in a script.")
        except OSError as exc:
            return exception_to_error(exc, "read_file", {"file_path": display_host(resolved, ws)})

    _win_drive_path = re.compile(r"[A-Za-z]:(?:\\[^\s,\"'\t]+)+")
    _lit_tab = re.compile(r"(?<![\[\\^])\\t(?![+*?{])")
    _comment_doc_suffixes = frozenset({
        ".md", ".markdown", ".mdx", ".rst", ".txt", ".adoc", ".org", ".tex",
        ".ini", ".cfg", ".conf", ".cnf", ".toml", ".yaml", ".yml", ".env",
        ".properties", ".editorconfig", ".gitignore", ".gitattributes",
        ".dockerignore", ".gitmodules", ".npmrc", ".csv", ".tsv", ".tab",
        ".json", ".jsonl", ".log",
    })
    _comment_doc_names = frozenset({
        "readme", "license", "changelog", "copying", "authors",
        ".gitignore", ".gitattributes", ".dockerignore", ".editorconfig", ".env",
    })
    _c_preproc_suffixes = frozenset({".c", ".h", ".cpp", ".hpp", ".cc", ".hh", ".cxx"})
    _c_preproc_prefixes = (
        "#include", "#define", "#undef", "#if", "#ifdef", "#ifndef",
        "#else", "#elif", "#endif", "#pragma", "#error", "#line",
    )
    _placeholder_line_re = re.compile(
        r"^(?:pass|\.\.\.|…|raise\s+NotImplementedError\s*(?:\([^)]*\))?"
        r"|[<(\[\{]*(?:todo|tbd|fixme|xxx|placeholder|not\s+implemented|"
        r"coming\s+soon|待补充|待实现|待完善|占位|占位符)[>)\]\}:：!.\s]*)$",
        re.IGNORECASE,
    )
    _shrink_min_prev_bytes = 256
    _shrink_warn_ratio = 0.25

    def _is_comment_or_doc_target(path: Path) -> bool:
        suffix = path.suffix.lower()
        name_lower = path.name.lower()
        stem_lower = path.stem.lower()
        return (
            suffix in _comment_doc_suffixes
            or name_lower in _comment_doc_names
            or stem_lower in _comment_doc_names
            or name_lower.startswith(".env.")
        )

    def _has_trailing_substantive(after: str, suffix: str) -> bool:
        tail = after.strip().lstrip(";, \t")
        if not tail:
            return False
        if tail.startswith(("//", "--", ";;")):
            return False
        if tail.startswith("#") and not (
            suffix in _c_preproc_suffixes and tail.lower().startswith(_c_preproc_prefixes)
        ):
            return False
        return not _placeholder_line_re.match(tail)

    def _find_closing_triple(s: str, start: int, quote: str) -> int | None:
        i = start
        n = len(s)
        while i <= n - 3:
            if s[i] == "\\":
                i += 2
                continue
            if s.startswith(quote, i):
                return i + 3
            i += 1
        return None

    def _advance_triple_literal(s: str, literal_end: str | None) -> str | None:
        """Track unclosed mid-line triple-quoted string literals across lines."""
        i = 0
        n = len(s)
        in_single: str | None = None
        while i < n:
            ch = s[i]
            if literal_end is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if s.startswith(literal_end, i):
                    literal_end = None
                    i += 3
                    continue
                i += 1
                continue
            if in_single is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == in_single:
                    in_single = None
                i += 1
                continue
            if ch == "#" or s.startswith("//", i):
                break
            if s.startswith(('"""', "'''"), i):
                literal_end = s[i : i + 3]
                i += 3
                continue
            if ch in ('"', "'"):
                in_single = ch
                i += 1
                continue
            i += 1
        return literal_end

    def _classify_text_lines(content: str, suffix: str = "") -> tuple[int, int, int]:
        """Return (substantive_lines, comment_or_placeholder_lines, nonempty_lines)."""
        normalized = content.replace("\r\n", "\n").replace("\r", "\n")
        substantive = 0
        comment_or_placeholder = 0
        nonempty = 0
        block_end: str | None = None
        literal_end: str | None = None

        for raw_line in normalized.split("\n"):
            s = raw_line.strip()
            if not s:
                continue
            nonempty += 1
            if literal_end is not None:
                substantive += 1
                literal_end = _advance_triple_literal(s, literal_end)
                continue
            if block_end is not None:
                comment_or_placeholder += 1
                if block_end in ('"""', "'''"):
                    close_idx = _find_closing_triple(s, 0, block_end)
                    if close_idx is not None:
                        after = s[close_idx:]
                        block_end = None
                        if _has_trailing_substantive(after, suffix):
                            substantive += 1
                            literal_end = _advance_triple_literal(after, None)
                elif block_end in s:
                    after = s.split(block_end, 1)[1]
                    block_end = None
                    if _has_trailing_substantive(after, suffix):
                        substantive += 1
                        literal_end = _advance_triple_literal(after, None)
                continue
            if s.startswith("/*"):
                comment_or_placeholder += 1
                if "*/" not in s[2:]:
                    block_end = "*/"
                else:
                    after = s[2:].split("*/", 1)[1]
                    if _has_trailing_substantive(after, suffix):
                        substantive += 1
                        literal_end = _advance_triple_literal(after, None)
                continue
            if s.startswith("<!--"):
                comment_or_placeholder += 1
                if "-->" not in s[4:]:
                    block_end = "-->"
                else:
                    after = s[4:].split("-->", 1)[1]
                    if _has_trailing_substantive(after, suffix):
                        substantive += 1
                        literal_end = _advance_triple_literal(after, None)
                continue
            if s.startswith(('"""', "'''")):
                quote = s[:3]
                comment_or_placeholder += 1
                close_idx = _find_closing_triple(s, 3, quote)
                if close_idx is None:
                    block_end = quote
                elif _has_trailing_substantive(s[close_idx:], suffix):
                    substantive += 1
                    literal_end = _advance_triple_literal(s[close_idx:], None)
                continue
            if s.startswith(("//", "--", ";;")):
                comment_or_placeholder += 1
                continue
            if s.startswith("#") and not (
                suffix in _c_preproc_suffixes and s.lower().startswith(_c_preproc_prefixes)
            ):
                comment_or_placeholder += 1
                continue
            if _placeholder_line_re.match(s):
                comment_or_placeholder += 1
                continue
            substantive += 1
            literal_end = _advance_triple_literal(s, None)

        return substantive, comment_or_placeholder, nonempty

    def _check_overwrite_safety(resolved: Path, rel: str, text: str, append: bool) -> tuple[str | None, str]:
        """Validate append=False overwrites of existing regular files inside lock."""
        if append or not resolved.is_file():
            return None, ""
        prev_bytes = resolved.stat().st_size
        if prev_bytes <= 0:
            return None, ""
        new_bytes = len(text.encode("utf-8"))
        suffix = resolved.suffix.lower()

        # Refuse replacing an existing multi-line substantive file with comment/placeholder-only text.
        if text.strip() and not _is_comment_or_doc_target(resolved):
            new_sub, new_cp, _ = _classify_text_lines(text, suffix)
            if new_sub == 0 and new_cp >= 1:
                try:
                    with resolved.open("r", encoding="utf-8") as handle:
                        prev_sample = handle.read(131072)
                except (OSError, UnicodeDecodeError):
                    prev_sample = ""
                if prev_sample:
                    prev_sub, prev_cp, prev_nonempty = _classify_text_lines(prev_sample, suffix)
                    if prev_nonempty >= 2 and prev_sub >= 2 and prev_cp <= prev_sub:
                        err = _OVERWRITE_REFUSED.format(rel=rel, lines=prev_nonempty, size=prev_bytes)
                        return tool_error("OVERWRITE_REFUSED", err, _NEXT_OVERWRITE, field="text"), ""

        shrink_warn = ""
        if prev_bytes >= _shrink_min_prev_bytes and new_bytes < prev_bytes * _shrink_warn_ratio:
            shrink_warn = (
                f" Warning: overwrote existing {rel} ({prev_bytes} -> {new_bytes} bytes) "
                "with append=False; pass append=True or use edit_file if an incremental update "
                "was intended. (如仅需增量更新，请改用 append=True 或 edit_file)"
            )
        return None, shrink_warn

    def _delimited_escape_warning(path: Path, text: str, append: bool) -> str:
        """Warn without blocking when delimited text has literal \\t/\\n escapes instead of real separators."""
        suffix = path.suffix.lower()
        if append or not text or suffix not in {".tsv", ".tab", ".csv"}:
            return ""
        masked = _win_drive_path.sub("", text)
        has_other_backslash = bool(re.search(r"\\(?![tnr])", masked))
        literal_newline = False
        if "\n" not in text and "\r" not in text and "\\n" in masked:
            rows = [r for r in masked.split("\\n") if r]
            if len(rows) >= 2:
                if suffix == ".csv":
                    literal_newline = all("," in r for r in rows) or (
                        masked.endswith("\\n") and not any("\\" in r for r in rows)
                    )
                elif "\t" in text:
                    literal_newline = all("\t" in r for r in rows)
                else:
                    literal_newline = all(_lit_tab.search(r) for r in rows) or (
                        masked.endswith("\\n") and not any("\\" in r for r in rows)
                    )
        literal_tab = False
        if suffix in {".tsv", ".tab"} and "\t" not in text and "\\t" in masked and not has_other_backslash:
            lines = [ln for ln in masked.replace("\\n", "\n").splitlines() if ln.strip()]
            literal_tab = bool(lines) and all(_lit_tab.search(ln) for ln in lines)
        if not (literal_newline or literal_tab):
            return ""
        return (
            " Warning: wrote delimited file containing literal '\\t' or '\\n' escape sequences without "
            "matching real delimiters/newlines; if a delimited table was intended, rewrite with actual "
            "tab and newline characters."
        )

    async def write_file(
        file_path: str,
        text: str,
        append: bool = False,
        elevated_paths: Annotated[SkipJsonSchema[list[str]], InjectedState("elevated_paths")] = [],
        config: RunnableConfig = None,
    ) -> str:
        try:
            ws = await _resolve_context(adapter, config, elevated_paths)
            resolved = (await resolve_user_path(file_path, ws, purpose="create")).host
        except WorkspaceError as exc:
            return _path_refused(exc, "file_path")

        rel = display_host(resolved, ws)

        def _write() -> tuple[str | None, str, str]:
            with _serialize_file(resolved):
                original = _existing_file(resolved)
                ledger.require_unchanged(ws.root, ws.thread_id, resolved)
                err, shrink_warn = _check_overwrite_safety(resolved, rel, text, append)
                if err is not None:
                    return err, "", ""
                prev_cols = None if append else table_overwrite_notice.read_table_header_from_path(resolved)
                resolved.parent.mkdir(parents=True, exist_ok=True)
                _replace_text(resolved, text, original, append=append)
                ledger.record_file_write(ws.root, ws.thread_id, resolved, "write_file")
                col_loss_note = table_overwrite_notice.check_written_text_column_loss(
                    prev_cols, resolved.suffix, text, rel
                )
            _registry_changed(ws.root, resolved)
            return None, shrink_warn, col_loss_note
        try:
            err, shrink_warn, col_loss_note = await asyncio.to_thread(_write)
            if err is not None:
                return err
            return (f"File written successfully to {rel}." + shrink_warn
                    + _delimited_escape_warning(resolved, text, append) + col_loss_note)
        except ledger.FileChangedSinceRead:
            return _changed_since_read(rel)
        except OSError as exc:
            return exception_to_error(exc, "write_file", {"file_path": rel})

    async def edit_file(
        file_path: str,
        old_string: str,
        new_string: str,
        elevated_paths: Annotated[SkipJsonSchema[list[str]], InjectedState("elevated_paths")] = [],
        config: RunnableConfig = None,
    ) -> str:
        try:
            ws = await _resolve_context(adapter, config, elevated_paths)
            resolved = (await resolve_user_path(file_path, ws, purpose="write")).host
        except WorkspaceError as exc:
            return _path_refused(exc, "file_path")

        rel = display_host(resolved, ws)

        def _do() -> str:
            prev_cols = table_overwrite_notice.read_table_header_from_path(resolved)
            _apply_edit(resolved, old_string, new_string, workspace=ws)
            col_loss_note = table_overwrite_notice.check_path_column_loss(prev_cols, resolved, rel)
            _registry_changed(ws.root, resolved)
            return col_loss_note

        try:
            col_loss_note = await asyncio.to_thread(_do)
            return f"Edited {rel}.{col_loss_note}"
        except ledger.FileChangedSinceRead:
            return _changed_since_read(rel)
        except UnicodeDecodeError:
            return tool_error("NOT_TEXT", f"{rel} is not UTF-8 text.", "Edit it with a script that knows its format.")
        except ValueError as exc:  # _apply_edit's own refusal: no match, or several
            code = "NOT_UNIQUE" if "not unique" in str(exc) else "NO_MATCH"
            return tool_error(code, f"{own_message(exc)} in {rel}.", _NEXT_EDIT, field="old_string")
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                thread_id = str((config or {}).get("configurable", {}).get("thread_id") or "") or None
                hint = await asyncio.to_thread(_deleted_draft_hint, ws.root, file_path, thread_id)
                return tool_error("FILE_NOT_FOUND", f"{rel} does not exist.", hint.strip() or _NEXT_FIND,
                                  field="file_path")
            return exception_to_error(exc, "edit_file", {"file_path": rel})

    async def list_directory(
        dir_path: str = ".",
        elevated_paths: Annotated[SkipJsonSchema[list[str]], InjectedState("elevated_paths")] = [],
        config: RunnableConfig = None,
    ) -> str:
        ws = None
        target = dir_path or "."
        try:
            ws = await _resolve_context(adapter, config, elevated_paths)
            resolved = await classify_user_path(target, ws, purpose="read")
        except WorkspaceError as exc:
            normalized = None
            if (ws is not None and isinstance(exc, WorkspacePathNotFoundError)
                    and Path(os.path.normpath(target)).parts[-2:] == Path(layout.TOOLPACK_DRAFTS_DIR).parts):
                try:
                    normalized = (await resolve_user_path(target, ws, purpose="write")).host
                except WorkspaceError:
                    pass
            if ws and normalized == ws.root / layout.TOOLPACK_DRAFTS_DIR:
                from topdown_agent.agent import goal
                if await asyncio.to_thread(goal.is_demo, ws.thread_id) is True:
                    return _path_refused(exc, "dir_path", _NEXT_DRAFT_DIR)
            return _path_refused(exc, "dir_path")
        if not await asyncio.to_thread(resolved.is_dir):
            return tool_error("NOT_A_DIRECTORY", f"{display_host(resolved, ws)} is not a directory.",
                              "Read it with read_file, or list its parent directory.", field="dir_path")
        return await asyncio.to_thread(_format_listing, ws, resolved)

    async def file_search(
        dir_path: str = ".",
        pattern: str = "*",
        elevated_paths: Annotated[SkipJsonSchema[list[str]], InjectedState("elevated_paths")] = [],
        config: RunnableConfig = None,
    ) -> str:
        raw = dir_path or "."
        try:
            ws = await _resolve_context(adapter, config, elevated_paths)
            workspace_root = ws.root
            root = await classify_user_path(raw, ws, purpose="read")
        except WorkspaceError as exc:
            return _path_refused(exc, "dir_path")
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            return tool_error("INVALID_ARGUMENT", "pattern must be a relative glob without '..'.",
                              _NEXT_GLOB, field="pattern",
                              example={"dir_path": display_host(root, ws), "pattern": "*.tsv"})
        from dataclasses import replace
        from topdown_agent.service import sandbox
        def _deny_roots() -> list[str]:
            # Include secret ancestors off the event loop so state_dir/secrets/* stays hidden.
            base = sandbox.DEPLOYMENT_ROOT
            anc = sandbox.state_dir_secret_ancestors(include_lexical=True, session_roots=(str(workspace_root),))
            return [
                os.path.abspath(os.path.expanduser(i) if i.startswith(("/", "~")) else os.path.join(base, i))
                for i in (*sandbox.default_deny_read(), *anc)
            ]
        deny = await asyncio.to_thread(_deny_roots)
        patterns = bash_rules.credential_patterns()
        try:
            result = await bounded_walk.search(
                root, pattern, limits=replace(_SEARCH_LIMITS, max_results=_FILE_SEARCH_MAX_MATCHES),
                deny_roots=deny, workspace_root=workspace_root,
                outside_patterns=patterns,
                outside_extensions=sensitive_paths.OUTSIDE_KEY_EXTENSIONS)
        except ValueError as exc:  # bounded_walk's own refusal of the glob
            return tool_error("INVALID_ARGUMENT", own_message(exc), _NEXT_GLOB, field="pattern")
        except OSError as exc:
            return exception_to_error(exc, "file_search", {"dir_path": display_host(root, ws)})
        matches = sorted(display_host(Path(p), ws) for p in result.pop("matches"))
        text = ("\n".join(matches) if matches else
                f"No files matched pattern {pattern!r} under {display_host(root, ws)}")
        status = ", ".join(f"{key}={value}" for key, value in result.items())
        text += "\n[" + status + "]"
        if result.get("stop_reason") in ("unreadable", "timeout", "cancelled"):
            return tool_error("SEARCH_INCOMPLETE", f"The search stopped early: [{status}].", _NEXT_PARTIAL,
                              data={"matches": matches, **result})
        return text

    async def copy_file(
        source_path: str,
        destination_path: str,
        elevated_paths: Annotated[SkipJsonSchema[list[str]], InjectedState("elevated_paths")] = [],
        config: RunnableConfig = None,
    ) -> str:
        try:
            ws = await _resolve_context(adapter, config, elevated_paths)
            src = (await resolve_user_path(source_path, ws, purpose="read")).host
            requested, dst = await _transfer_destination(destination_path, src, ws)
        except WorkspaceError as exc:
            return _path_refused(exc)

        def _copy() -> str:
            with _serialize_file(dst):
                ledger.require_unchanged(ws.root, ws.thread_id, dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                prev_cols = table_overwrite_notice.read_table_header_from_path(dst)
                _copy_checked(src, dst, _existing_file(dst))
                ledger.record_file_write(ws.root, ws.thread_id, dst, "copy_file")
            col_loss_note = table_overwrite_notice.check_path_column_loss(
                prev_cols, dst, display_host(dst, ws)
            )
            _registry_changed(ws.root, dst)
            return col_loss_note
        try:
            col_loss_note = await asyncio.to_thread(_copy)
            return f"Copied {display_host(src, ws)} → {display_host(requested, ws)}.{col_loss_note}"
        except ledger.FileChangedSinceRead:
            return _changed_since_read(display_host(dst, ws))
        except OSError as exc:
            return exception_to_error(exc, "copy_file", {"source_path": display_host(src, ws),
                                                         "destination_path": display_host(dst, ws)})

    async def move_file(
        source_path: str,
        destination_path: str,
        elevated_paths: Annotated[SkipJsonSchema[list[str]], InjectedState("elevated_paths")] = [],
        config: RunnableConfig = None,
    ) -> str:
        try:
            ws = await _resolve_context(adapter, config, elevated_paths)
            src = (await resolve_user_path(source_path, ws, purpose="write")).host
            requested, dst = await _transfer_destination(destination_path, src, ws, moving=True)
        except WorkspaceError as exc:
            return _path_refused(exc)
        if not await asyncio.to_thread(src.exists):
            return tool_error("FILE_NOT_FOUND", f"{display_host(src, ws)} does not exist.",
                              _NEXT_FIND, field="source_path")

        def _move() -> str:
            with _serialize_file(dst):
                ledger.require_unchanged(ws.root, ws.thread_id, dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                prev_cols = table_overwrite_notice.read_table_header_from_path(dst)
                landed = _move_checked(src, dst, _existing_file(dst))
                ledger.record_file_write(ws.root, ws.thread_id, landed, "move_file")
            col_loss_note = table_overwrite_notice.check_path_column_loss(prev_cols, landed, display_host(landed, ws))
            _registry_changed(ws.root, src, landed)
            return col_loss_note
        try:
            col_loss_note = await asyncio.to_thread(_move)
            return f"Moved {display_host(src, ws)} → {display_host(requested, ws)}.{col_loss_note}"
        except ledger.FileChangedSinceRead:
            return _changed_since_read(display_host(dst, ws))
        except OSError as exc:
            return exception_to_error(exc, "move_file", {"source_path": display_host(src, ws),
                                                         "destination_path": display_host(dst, ws)})

    async def file_delete(
        file_path: str,
        elevated_paths: Annotated[SkipJsonSchema[list[str]], InjectedState("elevated_paths")] = [],
        config: RunnableConfig = None,
    ) -> str:
        try:
            ws = await _resolve_context(adapter, config, elevated_paths)
            resolved = (await resolve_user_path(file_path, ws, purpose="write")).host
        except WorkspaceError as exc:
            return _path_refused(exc, "file_path")
        if not await asyncio.to_thread(resolved.exists):
            return tool_error("FILE_NOT_FOUND", f"{display_host(resolved, ws)} does not exist.",
                              _NEXT_FIND, field="file_path")
        # 目录递归删：集成卡片要求注册后删掉 `toolpacks/<name>/`，而 unlink()
        # 对目录抛 IsADirectoryError，agent 只能另外申请一次 bash rmdir。删除
        # 本来就要过审批、也仍受工作区边界限制，递归不会多放开什么——但把整个
        # 工作区根删掉只可能是搞错了。
        if await asyncio.to_thread(resolved.is_dir):
            if resolved == ws.root:
                return tool_error("INVALID_ARGUMENT", "Refusing to delete the workspace root itself.",
                                  "Name the file or directory inside the workspace to delete.", field="file_path")

            def _rmtree() -> None:
                try:
                    shutil.rmtree(resolved)
                finally:
                    _registry_changed(ws.root, resolved)

            try:
                await asyncio.to_thread(_rmtree)
                return f"Deleted directory {display_host(resolved, ws)}."
            except OSError as exc:
                return exception_to_error(exc, "file_delete", {"file_path": display_host(resolved, ws)})

        def _unlink() -> None:
            resolved.unlink()
            _registry_changed(ws.root, resolved)
        try:
            await asyncio.to_thread(_unlink)
            return f"Deleted {display_host(resolved, ws)}."
        except OSError as exc:
            return exception_to_error(exc, "file_delete", {"file_path": display_host(resolved, ws)})

    return [
        StableStructuredTool.from_function(
            coroutine=read_file, name="read_file", args_schema=ReadFileSchema,
            description=(
                "Read a UTF-8 text file as a line-numbered window (default 2000 lines; page via offset/limit). "
                "Reads workspace or host text files read-only; binary formats return a hint and "
                "credential paths are refused. Not for loading FASTA / mzML / msalign / "
                "feature files into context — pass paths to run_workflow datasets."
            ),
        ),
        StableStructuredTool.from_function(
            coroutine=write_file, name="write_file", args_schema=WriteFileSchema,
            description=(
                "Write text to a file in the workspace. Parent directories are "
                "created automatically. Set append=True to append instead of "
                "overwrite. Put what you generate under `analysis/` (scripts, "
                "intermediate tables, reports) or under `.msryzen/toolpacks/<name>/` (files "
                "a tool pack carries). Overwriting an existing customer file asks "
                "for approval. Concurrent bash writes are unlocked; the last writer "
                "wins. Writing outside the workspace asks the user for write "
                "permission; if they refuse, write inside the workspace instead of retrying."
            ),
        ),
        StableStructuredTool.from_function(
            coroutine=edit_file, name="edit_file", args_schema=EditFileSchema,
            description="Replace a unique snippet in a file. old_string must match exactly once; otherwise the edit fails. Use for modifying one line/section without rewriting the whole file.",
        ),
        StableStructuredTool.from_function(
            coroutine=list_directory, name="list_directory", args_schema=ListDirectorySchema,
            description="List the contents of a directory in the workspace (directories outside it can be listed read-only). Directories are shown with a trailing '/'. File sizes are included. Folder names may be Chinese or non-English: read them from this listing, do not guess an English name.",
        ),
        StableStructuredTool.from_function(
            coroutine=file_search, name="file_search", args_schema=FileSearchSchema,
            description="Recursively find files matching a glob pattern under a directory in the workspace (or, read-only, outside it). The pattern must not contain '..'. Traversal has entry, depth, time and result limits; partial results report stop_reason. Cancellation stops the worker.",
        ),
        StableStructuredTool.from_function(
            coroutine=copy_file, name="copy_file", args_schema=CopyFileSchema,
            description="Copy a file into the workspace; the source may be outside it (read-only). Parent directory of the destination is created automatically.",
        ),
        StableStructuredTool.from_function(
            coroutine=move_file, name="move_file", args_schema=MoveFileSchema,
            description="Move or rename a file inside the workspace.",
        ),
        StableStructuredTool.from_function(
            coroutine=file_delete, name="file_delete", args_schema=FileDeleteSchema,
            description="Delete a file in the workspace, or a directory with everything under it.",
        ),
    ]
