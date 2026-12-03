"""config_file executor (design §6.2): argv plus a rendered config file.

The rendering itself is `declarative.render_config`; the argv half is shared
with the argv executor, because in the original `build_callbacks` the config
path, the `after_config` slots and `argv_params` are woven into the argv
assembly and cannot be lifted out without changing what gets built. What this
entry adds is the check that the section it exists for is actually there.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..declarative import DeclarationError
from .argv import callbacks as _argv_callbacks


def callbacks(manifest: Path, tool: str, cmd: dict, *,
              from_adapter: bool = False, validate: bool = False,
              staged_roles: Any = ()) -> dict[str, Any]:
    if not isinstance(cmd, dict) or cmd.get("config") is None:
        raise DeclarationError(f"{manifest}: kind config_file needs a `config:` section")
    # Forwarded, not defaulted: this entry is reached from both carriers —
    # `declarative.py:631` for a `command:` section and `build_callbacks` below
    # for `adapter: {kind: config_file}` — and swallowing the flag here would
    # let a `command:` section declare a `kind` again by routing through it.
    extra: dict[str, Any] = {}
    if validate:
        extra["validate"] = True
    if staged_roles:
        extra["staged_roles"] = staged_roles
    return _argv_callbacks(manifest, tool, cmd, from_adapter=from_adapter, **extra)


def build_callbacks(manifest_dir: Path, name: str, adapter: dict,
                    spec: Any = None, *, validate: bool = False,
                    staged_roles: Any = ()) -> dict[str, Any]:
    """Registry entry (design §6.5)."""
    del spec
    extra: dict[str, Any] = {}
    if validate:
        extra["validate"] = True
    if staged_roles:
        extra["staged_roles"] = staged_roles
    return callbacks(Path(manifest_dir) / "tool.yaml", name, adapter,
                     from_adapter=True, **extra)
