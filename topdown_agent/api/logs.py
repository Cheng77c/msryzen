"""/log-content endpoint and log-file discovery."""
from __future__ import annotations

import asyncio
import codecs
import hashlib
import json
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from topdown_agent.api.deps import allowed_read_roots, get_job_store, get_sweep_manager, get_thread_store
from topdown_agent.api.workspace_file import _handle_path
from topdown_agent.path_bounds import PathBoundsError, check_ident, check_path_text, contains_resolved, str_within
from topdown_agent.runtime import run_table
from topdown_agent.runtime.models import TERMINAL_STATES
from topdown_agent.runtime.run_naming import group_dirname
from topdown_agent.service import library_conversion as lc
from topdown_agent.service.log_text import decode_text
from topdown_agent.workspace import WorkspaceError, WorkspacePathNotFoundError, layout, read_roots
from topdown_agent.workspace.paths import (
    PathContext,
    classify,
    classify_registered_read,
    display_host,
    path_context,
    resolve_host,
)

router = APIRouter()


# ── Log file discovery ────────────────────────────────────────────────────────

def _find_active_log_sync(output_dir: str, tool: str | None) -> Path | None:
    """Synchronous scan — must be called via asyncio.to_thread().

    Supports three layouts:
        {output_dir}/{tool}_stdout.log
        {output_dir}/attempt-01/{tool}_stdout.log
        {output_dir}/{tool}/attempt-01/{tool}_stdout.log
    """
    base = Path(output_dir)

    if tool:
        direct = base / f"{tool}_stdout.log"
        if direct.exists():
            return direct
    direct_logs = sorted(
        base.glob("*_stdout.log"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if direct_logs:
        return direct_logs[0]

    attempt_dir = base / "attempt-01"
    if attempt_dir.exists():
        if tool:
            candidate = attempt_dir / f"{tool}_stdout.log"
            if candidate.exists():
                return candidate
        logs = sorted(
            attempt_dir.glob("*_stdout.log"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if logs:
            return logs[0]

    all_logs = sorted(
        base.glob("*/attempt-01/*_stdout.log"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not all_logs:
        return None
    if tool:
        for log in all_logs:
            if log.parent.parent.name == tool:
                return log
    return all_logs[0]


def _tool_from_path(p: Path) -> str | None:
    stem = p.stem  # e.g. "msconvert_stdout"
    if stem.endswith("_stdout"):
        return stem[: -len("_stdout")]
    return None


#: Most of a log one response carries; earlier output is summarised in one line.
LOG_TAIL_BYTES = 512 * 1024


def _file_token(info: os.stat_result, head: bytes, offset: int, preceding: bytes) -> str:
    # Bind the cursor to bytes actually returned, not just the (often fixed) header.
    return (f"{info.st_dev}:{info.st_ino}:{len(head)}:{hashlib.sha256(head).hexdigest()}:"
            f"{offset}:{hashlib.sha256(preceding).hexdigest()}")


def _preceding(fh, offset: int) -> bytes:
    fh.seek(max(0, offset - 64))
    return fh.read(min(64, offset))


def _same_file(token: str, info: os.stat_result, head: bytes, fh) -> bool:
    try:
        dev, ino, length, digest, position, fingerprint = token.split(":")
        n, offset = int(length), int(position)
        if not (0 <= n <= len(head) and 0 <= offset <= info.st_size):
            return False
        preceding = _preceding(fh, offset)
        return (len(preceding) == min(64, offset)
                and token == _file_token(info, head[:n], offset, preceding))
    except (ValueError, TypeError):
        return False


def _stamp_cursor(result, info, head, fh, start: int, chunk: bytes) -> None:
    offset = result["offset"]
    anchor = max(0, offset - 64)
    # Prefer the bytes of the page itself so a later rewrite cannot stamp old
    # lines with the fingerprint of a new generation.
    preceding = (chunk[anchor - start:offset - start]
                 if start <= anchor <= offset <= start + len(chunk)
                 else _preceding(fh, offset))
    if len(preceding) != min(64, offset):
        result.update(lines=[], reset=True, offset=0, start=0)
        return
    result["file_token"] = _file_token(info, head, offset, preceding)


def _read_log_sync(
    base: Path, tool: str | None, offset: int, tail: int,
    before: int | None, file_token: str | None, ctx: PathContext | None,
    done: bool, node_status: str | None,
) -> JSONResponse:
    """One thread, one authorized handle, one bounded snapshot of the log."""
    result = {"lines": [], "offset": offset, "done": done, "status": node_status,
              "size": 0, "start": offset, "has_more_before": False,
              "encoding": "utf-8", "reset": False, "busy": False, "partial_tail": False}
    try:
        path = _find_active_log_sync(str(base), tool)
        if path is None:
            return JSONResponse(result)
        real = classify(str(path), ctx, purpose="read") if ctx else resolve_host(path)
        if not str_within(str(base), str(real)):
            return JSONResponse({"error": "log is outside the run directory"}, status_code=403)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(real, flags)
        with os.fdopen(fd, "rb", buffering=0) as fh:
            info = os.fstat(fh.fileno())
            named = os.stat(real)
            if ((info.st_dev, info.st_ino) != (named.st_dev, named.st_ino)
                    or not str_within(str(base), str(_handle_path(fh.fileno())))):
                return JSONResponse({"error": "log changed after the access check"}, status_code=403)
            if not stat.S_ISREG(info.st_mode):
                return JSONResponse(result)
            result.update(size=info.st_size, tool=_tool_from_path(path))
            head = fh.read(min(64, info.st_size))
            if len(head) != min(64, info.st_size):
                result.update(reset=True, offset=0, start=0)
                return JSONResponse(result)
            reset = info.st_size < offset or (file_token is not None and not _same_file(file_token, info, head, fh))
            cursor = 0 if reset else offset
            result.update(reset=reset, offset=cursor, start=cursor)
            end = min(before, info.st_size) if before is not None and not reset else info.st_size
            start = max(0 if before is not None else cursor, end - tail)
            fh.seek(max(0, start - 1))
            previous = fh.read(1) if start else b"\n"
            fh.seek(start)
            chunk = fh.read(end - start)
            if len(chunk) != end - start:
                # Truncated between fstat and read; never publish this torn page.
                result.update(reset=True, offset=0, start=0)
                return JSONResponse(result)
            # The writer can rewrite even an equal-sized file after the first
            # head read. Refuse that torn page and let the client reread at zero.
            fh.seek(0)
            if (fh.read(len(head)) != head or
                    (not reset and file_token is not None
                     and not _same_file(file_token, info, head, fh))):
                result.update(reset=True, offset=0, start=0)
                return JSONResponse(result)
            page_start, page_chunk = start, chunk
            if start and (start > cursor or before is not None) and previous != b"\n":
                boundary = chunk.find(b"\n") + 1
                if boundary:
                    start += boundary
                    chunk = chunk[boundary:]
                elif before is not None or end - cursor <= 64 * 1024:
                    # No complete line fits in this page. Do not expose a cut head.
                    result.update(start=start, has_more_before=start > 0, partial_tail=True)
                    _stamp_cursor(result, info, head, fh, page_start, page_chunk)
                    return JSONResponse(result)
                else:
                    # Long-line escape may start inside UTF-8; drop continuation bytes.
                    while chunk and chunk[0] & 0xC0 == 0x80:
                        chunk = chunk[1:]
                        start += 1
            complete = len(chunk)
            if (not done or before is not None) and not chunk.endswith(b"\n"):
                complete = chunk.rfind(b"\n") + 1
                if (len(chunk) - complete > 64 * 1024
                        or (complete == 0 and before is None and end - cursor > 64 * 1024)):
                    complete = len(chunk)  # bounded escape for pathological long lines
                result["partial_tail"] = complete < len(chunk)
            if not done and complete == len(chunk) and chunk and not chunk.endswith(b"\n"):
                decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                decoder.decode(chunk, final=False)
                complete -= len(decoder.getstate()[0])
                result["partial_tail"] = complete < len(chunk)
            data = chunk[:complete]
            lines = decode_text(data, fallback=False, truncated=not data.endswith(b"\n") and not done).split("\n") if data else []
            if data.endswith(b"\n"):
                lines.pop()
            lines = [line.rstrip("\r") for line in lines]
            if start > cursor and before is None:
                shown = display_host(real, ctx) if ctx else str(path)
                lines.insert(0, f"… {(start - cursor) / 1e6:.1f} MB of earlier output not shown (full log: {shown})")
            result.update(lines=lines, start=start, offset=start + complete, has_more_before=start > 0)
            _stamp_cursor(result, info, head, fh, page_start, page_chunk)
    except PermissionError:
        result["busy"] = True
    except (FileNotFoundError, NotADirectoryError, WorkspacePathNotFoundError):
        pass
    except WorkspaceError:
        if ctx is not None:
            return JSONResponse({"error": "log is outside the run directory"}, status_code=403)
    except (OSError, RuntimeError, ValueError):
        # Discovery/read races retain the previous cursor for retry.
        pass
    return JSONResponse(result)


# ── Endpoint ──────────────────────────────────────────────────────────────────

async def _log_directory(output_dir: str, thread_id: str | None) -> tuple[Path, PathContext | None]:
    if thread_id is None:
        return await asyncio.to_thread(resolve_host, Path(output_dir)), None
    store = get_thread_store()
    await store.initialize()
    ctx = await path_context(thread_id, store.database)
    try:
        return await classify_registered_read(output_dir, ctx), ctx
    except WorkspacePathNotFoundError as exc:
        if exc.host is None:
            raise
        return exc.host, ctx


async def _demo_log_allowed(target: Path, thread_id: str | None) -> bool:
    from topdown_agent.workspace.read_roots import demo_path_allowed, demo_read_roots

    setting = os.environ.get
    if not setting("STUDIO_DEMO_PRESETS"):
        return True
    try:
        return demo_path_allowed(target, await demo_read_roots(thread_id, setting))
    except Exception:  # noqa: BLE001 — an unavailable session or root cannot be read
        return False


@router.get("/log-content")
async def log_content(
    output_dir: str,
    offset: int = 0,
    tool: str | None = None,
    run_id: str | None = None,  # kept for API compatibility, not used
    tail: int = LOG_TAIL_BYTES,
    before: int | None = None,
    file_token: str | None = None,
    thread_id: str | None = None,
) -> JSONResponse:
    """Return incremental log lines starting from byte ``offset``.

    The caller should pass the returned ``offset`` as the next request's
    ``offset`` parameter to receive only new content. Echo ``file_token`` too
    to detect replacements and truncate/regrow between polls. ``before`` pages
    backwards using the previous page's ``start``; ``tail`` caps bytes read.
    """
    if tool:
        try:
            check_ident(tool, "tool")
        except PathBoundsError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
    try:
        check_path_text(output_dir, "output_dir")
    except PathBoundsError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    if offset < 0 or tail < 1 or tail > 4 * 1024 * 1024 or (before is not None and before < 0):
        return JSONResponse({"error": "invalid offset, tail or before"}, status_code=400)
    try:
        base, ctx = await _log_directory(output_dir, thread_id)
    except WorkspaceError:
        return JSONResponse({"error": "output_dir is outside the workspace"}, status_code=403)
    if not await _demo_log_allowed(base, thread_id):
        return JSONResponse({"error": "output_dir is outside the workspace"}, status_code=403)
    node = await get_job_store().get_node_by_output_dir(output_dir if ctx is None else str(base))
    if ctx is None and node is None:
        roots = await allowed_read_roots()
        if not await asyncio.to_thread(lambda: any(contains_resolved(root, base) for root in roots)):
            return JSONResponse({"error": "output_dir is outside the workspace"}, status_code=403)
    done = node is None or node.status in TERMINAL_STATES
    return await asyncio.to_thread(
        _read_log_sync, base, tool, offset, tail, before, file_token, ctx,
        done, node.status if node is not None else None,
    )


_WINDOWS_DEVICES = frozenset({
    "CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10)),
})
_JOB_ID_RE = re.compile(r"(?:[A-Za-z0-9_.-]+|[A-Za-z0-9_.-]{2,}:[A-Za-z0-9_.-]+)")
_SUBAGENT_MAX_JSONL_BYTES = 8 * 1024 * 1024
_CONVERSION_MAX_PROGRESS_BYTES = 256 * 1024
_ACTIVE_NODE_STATES = frozenset({"RUNNING", "CANCEL_REQUESTED", "PENDING", "QUEUED"})


@dataclass(frozen=True)
class _LogCursor:
    offset: int
    tail: int
    before: int | None
    file_token: str | None


@dataclass(frozen=True)
class _JobView:
    done: bool
    status: str | None
    tool: str | None = None


@dataclass(frozen=True)
class _JobAccess:
    ws_root: Path | None
    roots: tuple[Path, ...]
    ctx: PathContext | None


def _valid_job_id(value: str) -> bool:
    if not value or len(value) > 128 or value.startswith(".") or ".." in value or not _JOB_ID_RE.fullmatch(value):
        return False
    return value.split(":", 1)[0].split(".", 1)[0].upper() not in _WINDOWS_DEVICES


def _empty_log_result(cursor: _LogCursor, view: _JobView, *, reset: bool = False) -> dict[str, Any]:
    pos = 0 if reset else cursor.offset
    out: dict[str, Any] = {
        "lines": [], "offset": pos, "done": view.done, "status": view.status,
        "size": 0, "start": pos, "has_more_before": False,
        "encoding": "utf-8", "reset": reset, "busy": False, "partial_tail": False,
    }
    if view.tool:
        out["tool"] = view.tool
    return out


def _virtual_token(prefix: str, head: bytes, offset: int, preceding: bytes) -> str:
    return f"{prefix}:{len(head)}:{hashlib.sha256(head).hexdigest()}:{offset}:{hashlib.sha256(preceding).hexdigest()}"


def _same_virtual_token(token: str, prefix: str, raw: bytes, offset: int) -> bool:
    try:
        tok_prefix, length, _, pos, _ = token.split(":")
        n, off = int(length), int(pos)
    except ValueError:
        return False
    if tok_prefix != prefix or not (0 <= n <= min(64, len(raw)) and 0 <= off <= len(raw)):
        return False
    preceding = raw[max(0, off - 64):off]
    return token == _virtual_token(prefix, raw[:n], off, preceding)


def _slice_virtual_bytes(raw: bytes, prefix: str, cursor: _LogCursor, view: _JobView) -> dict[str, Any]:
    head = raw[:min(64, len(raw))]
    reset = len(raw) < cursor.offset or (
        cursor.file_token is not None and not _same_virtual_token(cursor.file_token, prefix, raw, cursor.offset)
    )
    pos = 0 if reset else cursor.offset
    end = min(cursor.before, len(raw)) if cursor.before is not None and not reset else len(raw)
    start = max(0 if cursor.before is not None else pos, end - cursor.tail)
    chunk = raw[start:end]
    if start and (start > pos or cursor.before is not None) and raw[start - 1:start] != b"\n":
        boundary = chunk.find(b"\n") + 1
        if boundary:
            start += boundary
            chunk = chunk[boundary:]
        else:
            out = _empty_log_result(cursor, view, reset=reset)
            out.update(size=len(raw), start=start, offset=start, has_more_before=start > 0, partial_tail=True)
            out["file_token"] = _virtual_token(prefix, head, start, raw[max(0, start - 64):start])
            return out
    lines = chunk.decode("utf-8", errors="replace").splitlines() if chunk else []
    out = _empty_log_result(cursor, view, reset=reset)
    out.update(lines=lines, size=len(raw), start=start, offset=end, has_more_before=start > 0)
    out["file_token"] = _virtual_token(prefix, head, end, raw[max(0, end - 64):end])
    return out


def _tool_outcome_word(content: Any) -> str:
    text = content if isinstance(content, str) else str(content)
    try:
        obj = json.loads(text)
    except ValueError:
        return "error" if text.lstrip().startswith("Error") else "ok"
    if not isinstance(obj, dict) or obj.get("ok") is True:
        return "ok"
    code = obj.get("error_code")
    if isinstance(code, str) and code.strip():
        return code.strip()
    return "error" if obj.get("ok") is False else "ok"


def _match_tool_result(entries: list[list[Any]], name: str, outcome: str, round_no: int) -> None:
    for match_name in (True, False):
        for entry in entries:
            if entry[2] is None and (not match_name or not name or entry[1] == name):
                entry[2] = outcome
                return
    entries.append([max(1, round_no), name or "tool", outcome])


def _append_ai_calls(entries: list[list[Any]], calls: list[Any], round_no: int) -> int:
    next_round = round_no + 1
    entries.extend([next_round, str(c.get("name") or "tool"), None] for c in calls if isinstance(c, dict))
    return next_round


def _format_subagent_jsonl(raw_text: str) -> bytes:
    round_no, entries = 0, []
    for raw_line in raw_text.splitlines():
        if not raw_line.strip():
            continue
        try:
            row = json.loads(raw_line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        role, calls = row.get("role"), row.get("tool_calls")
        if role == "AIMessage" and isinstance(calls, list) and calls:
            round_no = _append_ai_calls(entries, calls, round_no)
        elif role == "ToolMessage":
            outcome = _tool_outcome_word(row.get("content", ""))
            _match_tool_result(entries, str(row.get("tool") or ""), outcome, round_no)
    lines = [f"第 {r} 轮 · {name} · {out or 'running'}" for r, name, out in entries]
    return ("\n".join(lines) + "\n").encode("utf-8") if lines else b""


def _format_conversion_progress(raw_text: str) -> bytes | None:
    try:
        data = json.loads(raw_text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    stage = str(data.get("status") or data.get("stage") or data.get("phase") or "running")
    rows, total = data.get("rows"), data.get("total_rows")
    count = "" if rows is None else (f"{rows}/{total} rows" if total is not None else f"{rows} rows")
    pct = f" ({data['percent']}%)" if isinstance(data.get("percent"), (int, float)) else ""
    parts = [p for p in (stage, f"{count}{pct}".strip()) if p]
    return (" · ".join(parts) + "\n").encode("utf-8") if parts else None


def _authorized_open(
    path: Path, roots: Sequence[Path], ctx: PathContext | None,
) -> tuple[Any, os.stat_result, Path, Path]:
    real = classify(str(path), ctx, purpose="read") if ctx else resolve_host(path)
    base = next((r for r in roots if contains_resolved(r, real)), None)
    if base is None:
        raise WorkspaceError("log is outside allowed workspace")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(real, flags)
    fh = os.fdopen(fd, "rb", buffering=0)
    try:
        info = os.fstat(fh.fileno())
        named = os.stat(real)
        if ((info.st_dev, info.st_ino) != (named.st_dev, named.st_ino)
                or not str_within(str(resolve_host(base)), str(_handle_path(fh.fileno())))):
            raise WorkspaceError("log changed after access check")
        return fh, info, real, base
    except Exception:
        fh.close()
        raise


def _trim_page_bounds(
    chunk: bytes, previous: bytes, bounds: tuple[int, int], cursor: _LogCursor, done: bool,
) -> tuple[int, bytes, int, bool, bool]:
    start, cursor_pos = bounds
    if start and (start > cursor_pos or cursor.before is not None) and previous != b"\n":
        boundary = chunk.find(b"\n") + 1
        if boundary:
            start += boundary
            chunk = chunk[boundary:]
        elif cursor.before is not None or len(chunk) <= 64 * 1024:
            return start, chunk, 0, True, False
        else:
            while chunk and chunk[0] & 0xC0 == 0x80:
                chunk = chunk[1:]
                start += 1
    complete = len(chunk)
    partial_tail = False
    if (not done or cursor.before is not None) and not chunk.endswith(b"\n"):
        complete = chunk.rfind(b"\n") + 1
        if len(chunk) - complete > 64 * 1024 or (complete == 0 and cursor.before is None and len(chunk) > 64 * 1024):
            complete = len(chunk)
        partial_tail = complete < len(chunk)
    if not done and complete == len(chunk) and chunk and not chunk.endswith(b"\n"):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        decoder.decode(chunk, final=False)
        complete -= len(decoder.getstate()[0])
        partial_tail = complete < len(chunk)
    return start, chunk, complete, False, partial_tail


def _safe_shown_path(real: Path, base: Path, ctx: PathContext | None) -> str:
    for root in ((ctx.root, base) if ctx is not None else (base,)):
        resolved = resolve_host(root)
        if contains_resolved(resolved, real):
            rel = real.relative_to(resolved).as_posix()
            return real.name if rel == "." else rel
    return real.name


def _compute_read_window(info_size: int, reset: bool, cursor: _LogCursor) -> tuple[int, int, int]:
    cur_pos = 0 if reset else cursor.offset
    end = min(cursor.before, info_size) if cursor.before is not None and not reset else info_size
    start = max(0 if cursor.before is not None else cur_pos, end - cursor.tail)
    return cur_pos, start, end


def _decode_page_lines(data: bytes, done: bool, banner_args: tuple[int, int, _LogCursor, str]) -> list[str]:
    if not data:
        return []
    cur_pos, start, cursor, shown = banner_args
    lines = decode_text(data, fallback=False, truncated=not data.endswith(b"\n") and not done).split("\n")
    if data.endswith(b"\n"):
        lines.pop()
    out = [line.rstrip("\r") for line in lines]
    if start > cur_pos and cursor.before is None:
        out.insert(0, f"… {(start - cur_pos) / 1e6:.1f} MB of earlier output not shown (full log: {shown})")
    return out


def _read_opened_page_sync(
    opened: tuple[Any, os.stat_result, Path, Path], access: _JobAccess, cursor: _LogCursor, view: _JobView,
) -> JSONResponse:
    fh, info, real, base = opened
    result = _empty_log_result(cursor, view)
    if not stat.S_ISREG(info.st_mode):
        return JSONResponse(result)
    result.update(size=info.st_size, tool=view.tool or _tool_from_path(real))
    head = fh.read(min(64, info.st_size))
    if len(head) != min(64, info.st_size):
        return JSONResponse({**result, "reset": True, "offset": 0, "start": 0})
    same = cursor.file_token is None or _same_file(cursor.file_token, info, head, fh)
    reset = info.st_size < cursor.offset or not same
    cur_pos, start, end = _compute_read_window(info.st_size, reset, cursor)
    fh.seek(max(0, start - 1))
    previous = fh.read(1) if start else b"\n"
    fh.seek(start)
    chunk = fh.read(end - start)
    fh.seek(0)
    if len(chunk) != end - start or fh.read(len(head)) != head:
        return JSONResponse({**result, "reset": True, "offset": 0, "start": 0})
    start, page, complete, partial_head, partial_tail = _trim_page_bounds(
        chunk, previous, (start, cur_pos), cursor, view.done,
    )
    if partial_head:
        result.update(reset=reset, start=start, offset=cur_pos, has_more_before=start > 0, partial_tail=True)
        _stamp_cursor(result, info, head, fh, start, page)
        return JSONResponse(result)
    shown = _safe_shown_path(real, base, access.ctx)
    lines = _decode_page_lines(page[:complete], view.done, (cur_pos, start, cursor, shown))
    result.update(
        reset=reset, lines=lines, start=start, offset=start + complete,
        has_more_before=start > 0, partial_tail=partial_tail,
    )
    _stamp_cursor(result, info, head, fh, start, page)
    return JSONResponse(result)


def _read_exact_file_sync(path: Path, access: _JobAccess, cursor: _LogCursor, view: _JobView) -> JSONResponse:
    result = _empty_log_result(cursor, view)
    if not path.exists() and not path.is_symlink():
        return JSONResponse(result)
    try:
        opened = _authorized_open(path, access.roots, access.ctx)
    except WorkspaceError:
        return JSONResponse({"error": "log is outside the workspace"}, status_code=403)
    except (FileNotFoundError, NotADirectoryError, WorkspacePathNotFoundError):
        return JSONResponse(result)
    except PermissionError:
        result["busy"] = True
        return JSONResponse(result)
    except OSError:
        if path.is_symlink():
            return JSONResponse({"error": "log is outside the workspace"}, status_code=403)
        return JSONResponse(result)
    with opened[0]:
        tagged = _JobView(view.done, view.status, view.tool or _tool_from_path(path))
        return _read_opened_page_sync(opened, access, cursor, tagged)


def _read_bounded_text_sync(path: Path, roots: Sequence[Path], ctx: PathContext | None, cap: int) -> str | None:
    if not path.exists() and not path.is_symlink():
        return None
    try:
        fh, _, _, _ = _authorized_open(path, roots, ctx)
    except (FileNotFoundError, NotADirectoryError, WorkspacePathNotFoundError):
        return None
    except OSError:
        if path.is_symlink():
            raise WorkspaceError("log is outside the workspace") from None
        return None
    with fh:
        return fh.read(cap).decode("utf-8", errors="replace")


def _confined_access(access: _JobAccess, root: Path) -> _JobAccess:
    eff_ctx = access.ctx if (access.ctx is not None and contains_resolved(access.ctx.root, root)) else None
    return _JobAccess(ws_root=access.ws_root, roots=(root,), ctx=eff_ctx)


def _thread_matches_owner(caller_tid: str | None, owner_tid: str) -> bool:
    if not owner_tid or owner_tid == "_standalone":
        return caller_tid is None or caller_tid == owner_tid
    if not caller_tid:
        return False
    return read_roots.thread_identity(caller_tid) == read_roots.thread_identity(owner_tid)


async def _load_job_access(thread_id: str, extra_roots: Sequence[Path] = ()) -> _JobAccess:
    if thread_id and thread_id != "_standalone":
        try:
            store = get_thread_store()
            await store.initialize()
            ctx = await path_context(thread_id, store.database)
        except WorkspaceError:
            return _JobAccess(ws_root=None, roots=tuple(dict.fromkeys(extra_roots)), ctx=None)
        ordered = tuple(dict.fromkeys([ctx.root, *ctx.roots.values(), *extra_roots]))
        return _JobAccess(ws_root=ctx.root, roots=ordered, ctx=ctx)
    roots = await allowed_read_roots()
    return _JobAccess(ws_root=roots[0] if roots else None, roots=tuple(dict.fromkeys([*roots, *extra_roots])), ctx=None)


def _fallback_log_path(ws_root: Path | None, run_id: str) -> Path | None:
    if ws_root is None:
        return None
    try:
        return layout.run_dir(ws_root, check_ident(run_id, "id")) / "output.log"
    except PathBoundsError:
        return None


async def _read_fallback_log(access: _JobAccess, run_id: str, cursor: _LogCursor, view: _JobView) -> JSONResponse:
    fb = _fallback_log_path(access.ws_root, run_id)
    if fb is None:
        return JSONResponse(_empty_log_result(cursor, view))
    return await asyncio.to_thread(_read_exact_file_sync, fb, _confined_access(access, fb.parent), cursor, view)


async def _read_subagent_job_log(
    run: dict[str, Any], access: _JobAccess, cursor: _LogCursor, view: _JobView,
) -> JSONResponse:
    tid, run_id = str(run.get("thread_id") or ""), str(run["run_id"])
    if access.ws_root and tid:
        try:
            sub_dir = layout.subagents_dir(access.ws_root, check_ident(tid, "thread_id"))
            jpath: Path | None = sub_dir / f"{check_ident(run_id, 'id')}.jsonl"
        except PathBoundsError:
            sub_dir, jpath = None, None
        if jpath and sub_dir and await asyncio.to_thread(lambda: jpath.exists() or jpath.is_symlink()):
            try:
                raw = await asyncio.to_thread(
                    _read_bounded_text_sync, jpath, (sub_dir,), access.ctx, _SUBAGENT_MAX_JSONL_BYTES,
                )
            except WorkspaceError:
                return JSONResponse({"error": "log is outside the workspace"}, status_code=403)
            if raw is not None:
                return JSONResponse(_slice_virtual_bytes(_format_subagent_jsonl(raw), "subagent", cursor, view))
    return await _read_fallback_log(access, run_id, cursor, view)


async def _read_conversion_job_log(
    run_id: str, meta: dict[str, Any], access: _JobAccess, cursor: _LogCursor, view: _JobView,
) -> JSONResponse:
    target = Path(str(meta["output_abs"])) if meta.get("output_abs") else (
        access.ws_root / str(meta["output_path"]) if access.ws_root and meta.get("output_path") else None
    )
    if target is not None:
        def _load_prog() -> bytes | None:
            if not any(contains_resolved(r, target) for r in access.roots):
                raise WorkspaceError("log is outside the workspace")
            p = lc.state_dir(target) / "progress.json"
            if not any(contains_resolved(r, p.parent) for r in access.roots):
                raise WorkspaceError("log is outside the workspace")
            text = _read_bounded_text_sync(p, (p.parent,), access.ctx, _CONVERSION_MAX_PROGRESS_BYTES)
            return _format_conversion_progress(text) if text is not None else None

        try:
            prog_bytes = await asyncio.to_thread(_load_prog)
        except WorkspaceError:
            return JSONResponse({"error": "log is outside the workspace"}, status_code=403)
        if prog_bytes is not None:
            return JSONResponse(_slice_virtual_bytes(prog_bytes, "conv", cursor, view))
    return await _read_fallback_log(access, run_id, cursor, view)


async def _read_workflow_job_log(
    run: dict[str, Any], meta: dict[str, Any], access: _JobAccess, cursor: _LogCursor, view: _JobView,
) -> JSONResponse:
    group_id = str(run.get("job_group_id") or run["run_id"])
    nodes = await get_job_store().list_nodes_by_job_group(group_id)
    candidates: list[tuple[Path, str | None]] = [
        (Path(n.output_dir), n.tool) for n in reversed(nodes) if n.output_dir and n.status in _ACTIVE_NODE_STATES
    ] + [
        (Path(n.output_dir), n.tool) for n in reversed(nodes) if n.output_dir and n.status not in _ACTIVE_NODE_STATES
    ]
    if meta.get("output_dir"):
        out_base = Path(str(meta["output_dir"]))
        if meta.get("oneshot_id"):
            candidates.append((out_base / group_dirname(str(meta["oneshot_id"]), group_id), None))
        candidates.append((out_base, None))

    def _find_and_read() -> JSONResponse:
        allowed = [(d, t) for d, t in candidates if any(contains_resolved(r, d) for r in access.roots)]
        if candidates and not allowed:
            return JSONResponse({"error": "log is outside the workspace"}, status_code=403)
        for cand_dir, cand_tool in allowed:
            if (found := _find_active_log_sync(str(cand_dir), cand_tool)) is not None:
                return _read_exact_file_sync(
                    found, _confined_access(access, cand_dir), cursor, _JobView(view.done, view.status, cand_tool),
                )
        return JSONResponse(_empty_log_result(cursor, view))

    return await asyncio.to_thread(_find_and_read)


async def _read_autosearch_job_log(
    run_id: str, meta: dict[str, Any], access: _JobAccess, cursor: _LogCursor, view: _JobView,
) -> JSONResponse:
    sweep_id = str(meta.get("sweep_run_id") or run_id)
    sm = await get_sweep_manager()
    sweep_row = await sm._store.get_run(sweep_id)
    as_roots = tuple(dict.fromkeys([*access.roots, sm._outputs_root]))
    meta_out = meta.get("outputs_dir")
    base_dir = Path(str(meta_out)) if (sweep_row is None and meta_out) else sm._dir_for(sweep_id, sweep_row)

    def _read_as() -> JSONResponse:
        if not any(contains_resolved(r, base_dir) for r in as_roots):
            return JSONResponse({"error": "log is outside the workspace"}, status_code=403)
        return _read_exact_file_sync(base_dir / "runner.log", _confined_access(access, base_dir), cursor, view)

    return await asyncio.to_thread(_read_as)


@router.get("/job-log")
async def job_log(
    id: str, offset: int = 0, tail: int = LOG_TAIL_BYTES,
    before: int | None = None, file_token: str | None = None, thread_id: str | None = None,
) -> JSONResponse:
    """Return bounded incremental log output for any job tracked in ``runs``."""
    if not _valid_job_id(id) or (thread_id is not None and not _valid_job_id(thread_id)):
        return JSONResponse({"error": "invalid job id or thread_id"}, status_code=400)
    if offset < 0 or tail < 1 or tail > 4 * 1024 * 1024 or (before is not None and before < 0):
        return JSONResponse({"error": "invalid offset, tail or before"}, status_code=400)
    store = get_job_store()
    run = await store.get_run(run_id=id)
    if run is None:
        return JSONResponse({"error": "job not found"}, status_code=404)
    owner_tid = str(run.get("thread_id") or "")
    if not _thread_matches_owner(thread_id, owner_tid):
        return JSONResponse({"error": "job does not belong to this conversation"}, status_code=403)
    meta = await store.get_run_metadata(id) or {}
    cursor = _LogCursor(offset=offset, tail=tail, before=before, file_token=file_token)
    view = _JobView(done=run["state"] in run_table.FINAL_STATES, status=str(run["state"]))
    access = await _load_job_access(owner_tid)
    kind = str(run["kind"])
    if kind == "workflow":
        return await _read_workflow_job_log(run, meta, access, cursor, view)
    if kind == "autosearch":
        return await _read_autosearch_job_log(id, meta, access, cursor, view)
    if kind == "subagent":
        return await _read_subagent_job_log(run, access, cursor, view)
    if kind == "conversion":
        return await _read_conversion_job_log(id, meta, access, cursor, view)
    return await _read_fallback_log(access, id, cursor, view)
