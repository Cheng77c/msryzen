"""Builtin-only golden harness probe pins: strict JSON validation and dry-run ContextVar scoping.

Scopes ``golden.pin_probes`` to golden dry-runs of ``run.form: wrapper`` packs without ever exposing
pinned values to production runs, ``--validate``, or ``hookkit.preview()``.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

GOLDEN_PINS_CONTEXT_KEY = "golden_pins"
PROBE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
MAX_PIN_PROBES_BYTES = 64 * 1024
MAX_PIN_PROBES_DEPTH = 32

_GOLDEN_DRY_RUN_PINS: ContextVar[tuple[str, Mapping[str, Any]] | None] = ContextVar(
    "_golden_dry_run_pins",
    default=None,
)
_GOLDEN_DRY_RUN_MOUNT_ROOT: ContextVar[tuple[str, str] | None] = ContextVar(
    "_golden_dry_run_mount_root",
    default=None,
)
_IN_DRY_RUN: ContextVar[bool] = ContextVar("_in_wrapper_dry_run", default=False)


def _dict_problems(val: dict[Any, Any], path: str, depth: int) -> list[str]:
    out: list[str] = []
    for key, item in val.items():
        if type(key) is not str:
            out.append(f"{path}: dict keys must be strings (got {type(key).__name__})")
            continue
        out.extend(_value_problems(item, f"{path}.{key}", depth + 1))
    return out


def _value_problems(val: Any, path: str, depth: int = 0) -> list[str]:
    if depth > MAX_PIN_PROBES_DEPTH:
        return [f"{path}: exceeds maximum nesting depth ({MAX_PIN_PROBES_DEPTH})"]
    if val is None or type(val) in (bool, int, str):
        return []
    if type(val) is float:
        return [] if math.isfinite(val) else [f"{path}: float must be finite (got {val!r})"]
    if type(val) is list:
        out: list[str] = []
        for idx, item in enumerate(val):
            out.extend(_value_problems(item, f"{path}[{idx}]", depth + 1))
        return out
    if type(val) is dict:
        return _dict_problems(val, path, depth)
    return [f"{path}: unsupported non-JSON value type {type(val).__name__}"]


def probe_pins_problems(raw: Any, *, prefix: str = "golden.pin_probes") -> list[str]:
    """Validate probe pins: key regex, recursive strict JSON values, and 64 KiB serialized cap."""
    if not isinstance(raw, Mapping) or not raw:
        return [f"{prefix}: must be a non-empty mapping"]
    out: list[str] = []
    plain: dict[str, Any] = {}
    for key, val in raw.items():
        if type(key) is not str or not PROBE_KEY_RE.fullmatch(key):
            out.append(f"{prefix}: invalid probe key {key!r} (expected {PROBE_KEY_RE.pattern})")
            continue
        item_errs = _value_problems(val, f"{prefix}.{key}")
        out.extend(item_errs)
        if not item_errs:
            plain[key] = val
    if out:
        return out
    try:
        encoded = json.dumps(plain, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        return [f"{prefix}: value is not strict JSON ({exc})"]
    if len(encoded) > MAX_PIN_PROBES_BYTES:
        return [f"{prefix}: serialized JSON exceeds {MAX_PIN_PROBES_BYTES} bytes (got {len(encoded)})"]
    return []


@contextmanager
def dry_run_context_scope() -> Iterator[None]:
    """Mark context creation as executing inside ``executors.script.dry_run``."""
    token = _IN_DRY_RUN.set(True)
    try:
        yield
    finally:
        _IN_DRY_RUN.reset(token)


@contextmanager
def golden_dry_run_pins(tool_id: str, pins: Mapping[str, Any]) -> Iterator[None]:
    """Scope validated golden-harness probe pins for ``tool_id`` during wrapper dry-run only."""
    if type(tool_id) is not str or not tool_id:
        raise ValueError("golden_dry_run_pins requires a non-empty string tool_id")
    problems = probe_pins_problems(pins, prefix="golden_dry_run_pins")
    if problems:
        raise ValueError("; ".join(problems))
    token = _GOLDEN_DRY_RUN_PINS.set((tool_id, copy.deepcopy(dict(pins))))
    try:
        yield
    finally:
        _GOLDEN_DRY_RUN_PINS.reset(token)


def finalize_context_payload(spec: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Attach harness-scoped ``golden_pins`` only during builtin wrapper dry-run."""
    if not _IN_DRY_RUN.get():
        return payload
    active = _GOLDEN_DRY_RUN_PINS.get()
    if active is None:
        return payload
    pinned_tool, pins = active
    if getattr(spec, "origin", None) != "builtin" or getattr(spec, "name", None) != pinned_tool:
        return payload
    return {**payload, GOLDEN_PINS_CONTEXT_KEY: copy.deepcopy(dict(pins))}


@contextmanager
def golden_dry_run_mount_root(tool_id: str, root: str | Path) -> Iterator[None]:
    """Scope a golden sandbox mount root for ``tool_id`` without fabricating ``ctx['workspace_root']``."""
    if type(tool_id) is not str or not tool_id:
        raise ValueError("golden_dry_run_mount_root requires a non-empty string tool_id")
    raw = os.fspath(root)
    if not raw or not os.path.isabs(raw):
        raise ValueError(f"golden_dry_run_mount_root requires an absolute path, got {raw!r}")
    token = _GOLDEN_DRY_RUN_MOUNT_ROOT.set((tool_id, raw))
    try:
        yield
    finally:
        _GOLDEN_DRY_RUN_MOUNT_ROOT.reset(token)


def active_dry_run_mount_root(spec: Any) -> str | None:
    """Return the harness-scoped sandbox mount root during builtin wrapper dry-run, else ``None``."""
    if not _IN_DRY_RUN.get():
        return None
    active = _GOLDEN_DRY_RUN_MOUNT_ROOT.get()
    if active is None:
        return None
    pinned_tool, mount_root = active
    if getattr(spec, "origin", None) != "builtin" or getattr(spec, "name", None) != pinned_tool:
        return None
    return mount_root
