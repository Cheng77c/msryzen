"""Executor registry (design §6.5): executor kind -> the ToolSpec callbacks.

This is where "one class" actually lands: a single ToolSpec, plus this map
from `kind` to the function that builds its callbacks — the same shape as
ToolUniverse's `type` field selecting a tool class.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..declarative import DeclarationError
from . import argv, config_file, hooks, steps

EXECUTORS = {
    "argv": argv.build_callbacks,
    "config_file": config_file.build_callbacks,
    "steps": steps.build_callbacks,
    "hooks": hooks.build_callbacks,
}


# Where each executor's declaration keeps its input slots. `hooks` has none:
# a Python callback declares nothing the DAG can read.
SLOTS = {
    "argv": argv.input_roles,
    "config_file": argv.input_roles,     # same `inputs:` shape
    "steps": steps.input_roles,
}


def input_roles(kind: str, adapter: Any) -> tuple:
    """The typed input slots an `adapter:` declares (design §5.1).

    Derived, never declared twice: a second copy beside the executor's own
    `inputs:` would be free to disagree with the one the callbacks bind by.
    """
    fn = SLOTS.get(kind)
    if fn is None or not isinstance(adapter, dict):
        return ()
    return fn(adapter)


def build_callbacks(kind: str, manifest_dir: Path | None, name: str, adapter: Any,
                    spec: Callable[[], Any] | None = None, *,
                    validate: bool = False, staged_roles: Any = ()) -> dict[str, Any]:
    """``spec`` returns the tool's ToolSpec data fields; only steps reads it."""
    fn = EXECUTORS.get(kind)
    if fn is None:
        raise DeclarationError(
            f"{name}: unknown executor kind {kind!r}; one of {sorted(EXECUTORS)}")
    extra: dict[str, Any] = {}
    if validate:
        extra["validate"] = True
    if staged_roles:
        extra["staged_roles"] = staged_roles
    return fn(manifest_dir, name, adapter, spec, **extra)

