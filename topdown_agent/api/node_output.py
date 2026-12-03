"""GET /node-output — fetch a page of a node's output file (deferred #9); GET /node-artifacts.

Used by the Bottom-up panel Inspector "Output" tab to preview the first
N lines of a tool's output without downloading the whole file. Path
must belong to the node's output_files list (defence against path
traversal — workspace is shared across threads).
"""
from __future__ import annotations

import asyncio
import logging
import os
import stat
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from topdown_agent.api.deps import allowed_read_roots, get_job_store, get_thread_store
from topdown_agent.api import workspace_file as wf
from topdown_agent.runtime.node_origin import resolve_origin
from topdown_agent.service import artifact_types, registry, log_text
from topdown_agent.service import viewer_client as vc
from topdown_agent.service.facts import _matches

logger = logging.getLogger(__name__)

router = APIRouter()


_MAX_PREVIEW_LINES = 500
_MAX_PREVIEW_BYTES = 256 * 1024  # 256 KB cap
_MAX_COUNT_BYTES = 64 * 1024 * 1024  # rows_total is only counted for files up to this size
_TABLE_SUFFIXES = (".tsv", ".csv")
_CHUNK = 1 << 20


class _Refused(Exception):
    def __init__(self, status: int, body: dict[str, Any]) -> None:
        self.status, self.body = status, body


def _skip_line(fh: Any, encoding: str = "utf-8") -> bool:
    """Advance past one line without holding it in memory. False at end of file."""
    got = False
    while True:
        part = log_text.read_line(fh, _CHUNK, encoding)
        if not part:
            return got
        got = True
        if log_text.line_ending(part, encoding):
            return True


def _text(raw: bytes, encoding: str = "utf-8", *, truncated: bool = False) -> str:
    return log_text.decode_text(raw, encoding, truncated=truncated).rstrip("\r\n")


async def _read_roots(node) -> list[Path]:
    roots = await allowed_read_roots()
    if node.output_dir:
        roots.append(Path(node.output_dir))
    reused_dir = (node.metadata or {}).get("reused_output_dir")
    if not node.output_dir and reused_dir:
        roots.append(Path(str(reused_dir)))
    return roots


def _product_path(path: str, roots: list[Path]) -> tuple[Path, str]:
    try:
        p = wf._preview_path(path)
    except (OSError, RuntimeError, ValueError):
        raise wf._Refused(403, "path resolves outside the workspace — refusing to read")
    root = next((str(r) for r in roots if wf._authorized(p, str(r), ())), None)
    if root is None:
        raise wf._Refused(403, "path resolves outside the workspace — refusing to read")
    return p, root


def _read_page(path: str, roots: list[Path], offset: int, lines: int, header: bool) -> dict[str, Any]:
    """Sync: call through to_thread. Judges and opens the same resolved path with no
    await in between.

    Pages are counted in rows, never byte-offset, so a CRLF file and an LF file page
    identically. A table (.tsv/.csv) with ``header`` keeps its first line out of the
    row count and puts it on every page; ``offset`` is then a data-row index and each
    page is ``lines`` lines long including the header, so offset 0 is what this
    endpoint always returned. Any other file pages by raw line.
    """
    try:
        p, root = _product_path(path, roots)
        real, fh, info = wf._open_authorized(str(p), root, ())
    except wf._Refused as exc:
        if exc.status == 403:
            raise HTTPException(403, exc.message)
        status = 400 if exc.status == 404 and exc.message == "path is not a regular file" else exc.status
        raise _Refused(status, {"ok": False, "error": exc.message})
    is_table = header and p.suffix.lower() in _TABLE_SUFFIXES
    with fh:
        size = info.st_size
        encoding = log_text.detect_encoding(fh.read(4096), (str(real), info.st_dev, info.st_ino, info.st_mtime_ns, size))
        fh.seek(0)
        header_row: str | None = None
        want, budget = lines, _MAX_PREVIEW_BYTES
        if is_table:
            if lines < 2:  # header + 0 rows: next_offset could not advance
                raise _Refused(400, {"ok": False,
                                     "error": "lines must be >= 2 when the table header is kept"})
            first = log_text.read_line(fh, _MAX_PREVIEW_BYTES, encoding)
            if len(first) > _MAX_PREVIEW_BYTES // 2:  # leaves no room for a row
                raise _Refused(413, {"ok": False,
                                     "error": "header line exceeds the preview limit"})
            header_row = _text(first, encoding) if first else None  # an empty file has no header
            want, budget = lines - 1, _MAX_PREVIEW_BYTES - len(first)
        skipped = 0
        while skipped < offset and _skip_line(fh, encoding):
            skipped += 1
        rows: list[str] = []
        used = 0
        truncated = False
        while skipped >= offset and len(rows) < want:
            raw = log_text.read_line(fh, _MAX_PREVIEW_BYTES + 2, encoding)
            if not raw:
                break
            clipped = False
            if used + len(raw) > budget:
                if rows:
                    fh.seek(-len(raw), os.SEEK_CUR)
                    truncated = True
                    break
                if not log_text.line_ending(raw, encoding):
                    _skip_line(fh, encoding)
                raw, truncated, clipped = raw[:budget], True, True
            used += len(raw)
            rows.append(_text(raw, encoding, truncated=clipped))
        reached = skipped >= offset
        next_offset = offset + len(rows) if reached and fh.peek(1) else None
        rows_total: int | None = None
        if size <= _MAX_COUNT_BYTES:
            n = skipped + len(rows)
            while reached and _skip_line(fh, encoding):
                n += 1
            rows_total = n
    out_rows = ([header_row] if header_row is not None else []) + rows
    return {
        "ok": True, "path": path, "size_bytes": size,
        "preview": "\n".join(out_rows),
        "truncated_bytes": truncated,
        "lines_returned": len(out_rows),
        "offset": offset, "next_offset": next_offset,
        "rows_total": rows_total, "rows_total_complete": rows_total is not None,
        "header_row": header_row,
    }


@router.get("/node-output")
async def node_output(
    node_id: str, path: str, lines: int = 100, offset: int = 0, header: bool = True,
) -> JSONResponse:
    """Return ``lines`` lines of the file at ``path`` starting at row ``offset``.

    ``path`` must be present in the node's ``output_files`` list — this
    prevents an attacker from reading arbitrary workspace files via this
    endpoint just by knowing a node_id.
    """
    if lines < 1 or lines > _MAX_PREVIEW_LINES:
        raise HTTPException(400, f"lines must be in [1, {_MAX_PREVIEW_LINES}]")
    if offset < 0:
        raise HTTPException(400, "offset must be >= 0")

    store = get_job_store()
    node = await store.get_node(node_id)
    if node is None:
        raise HTTPException(404, f"unknown node_id: {node_id!r}")

    if path not in (node.output_files or ()):
        raise HTTPException(
            403,
            f"path {path!r} not in node's output_files — refusing to read",
        )

    # Resolve symlinks before reading: a tool in the sandbox can leave a link to
    # any file in its output. Same rule as /workspace-file.
    roots = await _read_roots(node)

    try:
        return JSONResponse(await asyncio.to_thread(_read_page, path, roots, offset, lines, header))
    except _Refused as exc:
        return JSONResponse(exc.body, status_code=exc.status)
    except OSError as exc:
        logger.exception("/node-output read failed")
        return JSONResponse({
            "ok": False, "error": exc.strerror or type(exc).__name__,
        }, status_code=500)


# ── GET /node-artifacts ──────────────────────────────────────────────────────

def _stat_files(files: list[str], roots: list[Path]) -> list[tuple[int | None, str]]:
    """Sync: ``(size, kind)`` per path; kind is file / dir / missing."""
    out: list[tuple[int | None, str]] = []
    for f in files:
        try:
            p, root = _product_path(f, roots)
            st = os.stat(wf._preview_io_path(p))
            if stat.S_ISDIR(st.st_mode):
                out.append((st.st_size, "dir"))
                continue
            _, fh, st = wf._open_authorized(str(p), root, ())
            fh.close()
        except (OSError, ValueError, wf._Refused):  # includes untrusted/changed registered paths
            out.append((None, "missing"))
            continue
        out.append((st.st_size, "file"))
    return out


async def _workspace_of(root_id: str) -> str | None:
    store = get_job_store()
    thread_id = await store.get_root_thread(root_id)
    if not thread_id:
        return None
    ts = get_thread_store()
    await ts.initialize()
    record = await ts.get_thread(thread_id)
    return record.workspace_root if record is not None else None


@router.get("/node-artifacts")
async def node_artifacts(node_id: str) -> JSONResponse:
    """Each product of a node with its artifact type and the viewers that can show it."""
    store = get_job_store()
    node = await store.get_node(node_id)
    if node is None:
        raise HTTPException(404, f"unknown node_id: {node_id!r}")
    origin = await resolve_origin(store, node)
    head: dict[str, Any] = {
        "node_id": node_id, "via": origin.via,
        "origin_node_id": origin.node.node_id if origin.node is not None else None,
    }
    if origin.node is None:
        return JSONResponse({
            **head,
            "recipe_available": False,
            "recipe_name": None,
            "adapt_available": False,
            "artifacts": [],
        })

    candidates = vc.node_candidates(origin.node)
    matched_recipe, adapt_available = None, False
    recipe_candidates: list[dict] = []
    if not candidates and node.status == "COMPLETED":
        try:
            matched_recipe, adapt_available = await asyncio.to_thread(vc.probe_node_recipe_and_adapt, origin.node)
            if matched_recipe is None:
                recipe_candidates = vc.recipe_candidates_for_node(origin.node)
                if recipe_candidates:
                    adapt_available = False
        except Exception:  # noqa: BLE001 — product declarations remain available without the viewer
            logger.warning("visualization capability probe failed", exc_info=True)
    td_reason = None if candidates else vc.no_view_hint(origin.node)
    workspace = await _workspace_of(origin.node.root_id)
    view = await asyncio.to_thread(registry.view, workspace)
    spec = view.tools.get(origin.node.tool) or view.disabled.get(origin.node.tool)
    try:
        table = await asyncio.to_thread(artifact_types.load)
    except artifact_types.ArtifactTypeError:
        logger.exception("artifact type table is malformed; viewers fall back to the plain table")
        table = {}

    files = list(node.output_files or origin.node.output_files or ())
    roots = await _read_roots(node)
    stats = await asyncio.to_thread(_stat_files, files, roots)
    artifacts = []
    for f, (size, kind) in zip(files, stats):
        decl = next((o for o in (spec.outputs if spec is not None else ())
                     if _matches(f, o.pattern)), None)
        type_id = decl.type if decl is not None and decl.type in table else None
        viewers = []
        for vid in artifact_types.viewers_of(table, type_id):
            if vid == "viewer-td":
                viewers.append({"id": vid, "available": bool(candidates), "reason": td_reason})
            else:
                viewers.append({"id": vid, "available": kind == "file",
                                "reason": None if kind == "file" else "not a readable file"})
        artifacts.append({"path": f, "type": type_id, "size": size, "kind": kind,
                          "viewers": viewers})
    return JSONResponse({
        **head,
        "recipe_available": matched_recipe is not None and node.status == "COMPLETED",
        "recipe_name": matched_recipe.get("name") if matched_recipe else None,
        "recipe_candidates": recipe_candidates,
        "adapt_available": bool(adapt_available and node.status == "COMPLETED"),
        "artifacts": artifacts,
    })
