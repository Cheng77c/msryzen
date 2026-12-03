"""Filesystem browsing for the web file picker.

In ordinary deployments any path the backend process can read is listable.
Demo deployments limit listings to the session workspace and shared roots.

All filesystem work runs on a threadpool via ``asyncio.to_thread`` so
LangGraph's blockbuster middleware doesn't trip on ``os.readlink`` /
``os.stat``.

``/list-dir``        POST — list one directory (returns entries)
``/browse-default``  GET  — landing path for the UI (single value)
"""
from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from topdown_agent.workspace.paths import resolve_host
from topdown_agent.workspace.read_roots import DemoSessionUnavailable, demo_path_allowed, demo_read_roots

router = APIRouter()

_SLASHED_DRIVE = re.compile(r"^[\\/]+(?=[A-Za-z]:(?:[\\/]|$))")


def _strip_slashed_drive(raw: str) -> str:
    """``/C:\\Users\\x`` -> ``C:\\Users\\x``: drop the leading slash a picker
    that split a Windows path on ``/`` put in front of the drive letter."""
    return _SLASHED_DRIVE.sub("", raw)


def _default_landing_sync() -> str:
    """Path the file picker should open at by default.

    Priority:
      1. ``$TOPDOWN_BROWSE_DEFAULT`` if set and exists
      2. ``$STUDIO_WORKSPACE`` if set and exists
      3. ``$HOME`` if exists
      4. ``/``
    """
    candidates: list[str] = []
    for var in ("TOPDOWN_BROWSE_DEFAULT", "STUDIO_WORKSPACE"):
        value = os.environ.get(var)
        if value:
            candidates.append(value)
    home = os.environ.get("HOME")
    if home:
        candidates.append(home)
    for c in candidates:
        p = Path(c).expanduser()
        if p.is_dir():
            return str(resolve_host(p))
    return "/"


def _studio_workspace_sync() -> str | None:
    """The deployment's workspace root (``$STUDIO_WORKSPACE``), if it exists."""
    value = os.environ.get("STUDIO_WORKSPACE")
    if value:
        p = Path(value).expanduser()
        if p.is_dir():
            return str(resolve_host(p))
    return None


@router.get("/browse-default")
async def browse_default() -> JSONResponse:
    """Return the path the UI should open the tree at by default.

    ``workspace`` is the deployment's workspace root, or null. The picker that
    chooses a conversation's working directory opens there; file pickers keep
    ``path``, which ``$TOPDOWN_BROWSE_DEFAULT`` may point at a data root.
    """
    path = await asyncio.to_thread(_default_landing_sync)
    workspace = await asyncio.to_thread(_studio_workspace_sync)
    return JSONResponse({"path": path, "workspace": workspace})


def _list_dir_sync(
    raw: str, want_stat: bool = False,
    demo_roots: tuple[list[Path], list[Path]] | None = None,
) -> dict:
    """Perform the full directory listing on a worker thread.

    Returns one of:
        {"ok": True, "path": str, "entries": [...]}
        {"ok": False, "status": int, "error": str}

    Uses :func:`os.scandir` so the kernel-side ``readdir`` response is
    enough to decide is_dir/size for most entries (Linux ``d_type``,
    Windows ``FindFirstFile`` attributes) — no per-entry ``stat``
    syscall. On slow filesystems (NFS, Docker bind-mounts, network
    shares) this is an order-of-magnitude win for large directories.
    ``follow_symlinks=False`` keeps us from walking into slow targets
    just to classify the entry.

    ``want_stat`` turns the per-entry ``stat`` back on for the one caller
    that needs size / mtime columns (the Files tab). It is **off by
    default** for exactly the reason above — every other caller, the
    modal file picker included, must not pay for it.
    """
    try:
        target = resolve_host(Path(_strip_slashed_drive(raw) if os.name == "nt" else raw).expanduser())
    except (RuntimeError, ValueError, OSError):
        if demo_roots is not None:
            return {"ok": False, "status": 403, "error": "directory is not available"}
        return {"ok": False, "status": 400, "error": "invalid path"}

    if demo_roots is not None:
        if not demo_path_allowed(target, demo_roots):
            return {"ok": False, "status": 403, "error": "directory is not available"}

    if not target.exists():
        return {"ok": False, "status": 400, "error": "path does not exist"}
    if not target.is_dir():
        return {"ok": False, "status": 400, "error": "not a directory"}

    entries: list[dict] = []
    try:
        with os.scandir(target) as it:
            for e in it:
                if e.name.startswith("."):
                    continue  # hide dotfiles in v1 UI
                try:
                    is_dir = e.is_dir(follow_symlinks=False)
                except OSError:
                    continue
                info: dict = {"name": e.name, "is_dir": is_dir}
                if want_stat:
                    try:
                        st = e.stat(follow_symlinks=False)
                        info["size"] = st.st_size
                        info["mtime"] = st.st_mtime
                    except OSError:
                        pass
                entries.append(info)
    except PermissionError:
        return {"ok": False, "status": 403, "error": "permission denied"}

    entries.sort(key=lambda d: (not d["is_dir"], d["name"].lower()))
    return {"ok": True, "path": str(target), "entries": entries}


@router.post("/list-dir")
async def list_dir(request: Request) -> JSONResponse:
    """List one directory.

    Body: ``{"path": "/absolute/dir", "stat": false}``

    Response:
        200 {"path": "/resolved", "entries": [{"name", "is_dir", "size?", "mtime?"}]}
        400 invalid / missing / not-a-directory
        403 filesystem permission denied
    """
    body = await request.json()
    raw = body.get("path")
    if not isinstance(raw, str) or not raw:
        return JSONResponse({"error": "path is required"}, status_code=400)

    demo_roots = None
    setting = os.environ.get
    if setting("STUDIO_DEMO_PRESETS"):
        from topdown_agent.runtime import demo_presets

        try:
            demo_roots = await demo_read_roots(body.get("thread_id"), setting)
        except DemoSessionUnavailable:
            return JSONResponse({"code": "DEMO_SESSION_UNAVAILABLE", "error": "session is unavailable"}, status_code=503)
        except demo_presets.DemoConfigError:
            return JSONResponse({"code": "DEMO_CONFIG_UNAVAILABLE", "error": "demo configuration is unavailable"}, status_code=503)
        except Exception:  # noqa: BLE001 — an unavailable store or root cannot be listed
            return JSONResponse({"code": "DEMO_STORE_UNAVAILABLE", "error": "session storage is unavailable"}, status_code=503)

    result = await asyncio.to_thread(_list_dir_sync, raw, body.get("stat") is True, demo_roots)
    if not result["ok"]:
        return JSONResponse({"error": result["error"]}, status_code=result["status"])
    return JSONResponse({"path": result["path"], "entries": result["entries"]})
