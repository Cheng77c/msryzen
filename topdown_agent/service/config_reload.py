"""Hot-reload support for ToolService configuration from TOOL_SERVICE_CONFIG."""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from topdown_agent.config import settings
from topdown_agent.service import limits, tool_supply

logger = logging.getLogger(__name__)

RELOAD_LOCK = threading.RLock()


def resolve_reload_target(path: str | Path | None = None) -> Path | None:
    """Return the explicit reload path or ``$TOOL_SERVICE_CONFIG``, or ``None`` when unset."""
    if path is not None:
        return Path(path).expanduser()
    raw = (settings.tool_service_config_env() or "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def reload_tool_service(service: Any, *, path: str | Path | None = None) -> bool:
    """Re-read ``tool_service.toml`` into ``service`` without restarting the backend process.

    Serialized under ``RELOAD_LOCK`` and fail-safe: the candidate file is fully parsed and
    validated before updating ``limits`` or swapping ``service._config``, so a broken file
    leaves both the active config and cached limits resolution intact.
    """
    with RELOAD_LOCK:
        target = resolve_reload_target(path)
        if target is None or not target.is_file():
            return False
        try:
            fresh = type(service).from_config_file(target)
        except (ValueError, OSError):
            logger.warning("tool config reload ignored for %s: %s", target, limits.KIND_VALUE)
            return False
        limits.reset_resolution()
        service._config = fresh._config
        service._resolved = fresh._resolved
        limits.resolve_config()
        tool_supply.changed()
        return True
