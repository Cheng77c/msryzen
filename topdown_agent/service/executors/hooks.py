"""hooks executor (design §6.2, §6.4): the Python callbacks, handed over as-is.

The escape hatch. `adapter` is whatever already carries the callables: a
reviewed repo toolpack's `hooks.py` module, or a mapping of the functions a
`specs.py` entry wires up. Nothing is generated; the executor only checks that
they are all there, so a missing one fails at load rather than at the first run.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..declarative import DeclarationError
from ..toolpacks import CALLBACKS


def build_callbacks(manifest_dir: Path | None, name: str, adapter: Any,
                    spec: Any = None, *, validate: bool = False,
                    staged_roles: Any = ()) -> dict[str, Any]:
    del manifest_dir, spec, validate, staged_roles
    out: dict[str, Any] = {}
    for cb in CALLBACKS:
        fn = adapter.get(cb) if isinstance(adapter, dict) else getattr(adapter, cb, None)
        if not callable(fn):
            raise DeclarationError(f"{name}: hooks must define a callable {cb}()")
        out[cb] = fn
    return out
