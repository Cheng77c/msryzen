"""Registry-backed binary lookup for AutoSearch v1 subprocess runners."""
from __future__ import annotations

import shutil
from pathlib import Path


def resolve_registered_binary(tool_id: str) -> str:
    """Resolve *tool_id*'s executable from ToolService/TOOL_SPECS without hardcoded paths."""
    from topdown_agent.service.registry import view as registry_view
    from topdown_agent.service.service import ToolService

    spec = registry_view(None).tools.get(tool_id)
    if spec is None:
        raise KeyError(f"unknown tool in registry: {tool_id!r}")
    try:
        located = ToolService.auto().introspect(tool_id).binary
    except (KeyError, OSError, RuntimeError, ValueError):
        located = spec.default_binary
    if located and Path(located).exists():
        return str(located)
    if on_path := shutil.which(located or spec.default_binary):
        return on_path
    return spec.default_binary


__all__ = ["resolve_registered_binary"]
