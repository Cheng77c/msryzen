"""The job manager's view of the process layer (P0-3a), behind one thin seam.

``platform_layer`` (P0-3a) offers identity-checked calls:

* ``is_alive(identity) -> bool``
* ``terminate_residual(identity) -> {"terminated": [...], "skipped": [...]}``

Both are **blocking** (they scan the process table and sleep between rounds), so
they are always called through ``asyncio.to_thread``. With no identity to check
the answer is "cannot verify" (``None``) and **nothing is terminated**: a process
is only ever ended once its identity matched and the hard guards (DEC-029) passed.
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def _api(name: str) -> Any:
    try:
        from topdown_agent import platform_layer
    except Exception:  # noqa: BLE001
        return None
    return getattr(platform_layer, name, None)


async def _call(fn: Any, *args: Any) -> Any:
    return await asyncio.to_thread(fn, *args)


async def is_alive(identity: dict[str, Any] | None) -> bool | None:
    """Whether the process the identity names is still running; ``None`` when
    that cannot be checked (no identity, or no process layer to ask)."""
    fn = _api("is_alive")
    if not identity or fn is None:
        return None
    try:
        return bool(await _call(fn, identity))
    except Exception:  # noqa: BLE001
        logger.exception("is_alive failed")
        return None


async def terminate_residual(identity: dict[str, Any] | None) -> dict[str, Any]:
    """End the residual process of ``identity`` after the layer verified it.
    ``{"verified": False, ...}`` and nothing ended when it could not."""
    fn = _api("terminate_residual")
    if not identity:
        return {"verified": False, "reason": "no process identity recorded"}
    if fn is None:
        return {"verified": False, "reason": "process layer has no residual termination"}
    try:
        res = await _call(fn, identity)
    except Exception as exc:  # noqa: BLE001
        logger.exception("terminate_residual failed")
        return {"verified": False, "reason": f"termination raised {type(exc).__name__}: {exc}"}
    out = dict(res) if isinstance(res, dict) else {"result": res}
    out.setdefault("verified", True)
    return out


def self_owner() -> tuple[int, float | None]:
    """This backend's pid and process creation time (``psutil``)."""
    pid = os.getpid()
    try:
        import psutil
        return pid, psutil.Process(pid).create_time()
    except Exception:  # noqa: BLE001
        return pid, None


def other_live_owner(owner_pid: int | None, owner_ctime: float | None) -> bool:
    """Whether the backend that registered a run is another process that is
    still alive (two backends on one database must not end each other's runs,
    DEC-012d §11). A dead owner, no owner, or this very process: False."""
    if owner_pid is None:
        return False
    me, my_ctime = self_owner()
    if owner_pid == me and (owner_ctime is None or my_ctime is None
                            or abs(owner_ctime - my_ctime) < 2.0):
        return False
    try:
        import psutil
        proc = psutil.Process(owner_pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False                    # dead, only not yet reaped
        ctime = proc.create_time()
    except Exception:  # noqa: BLE001 - psutil.NoSuchProcess and the like: it is gone
        return False
    return owner_ctime is None or abs(ctime - owner_ctime) < 2.0
