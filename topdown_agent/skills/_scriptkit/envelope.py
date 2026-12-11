"""Shared JSON envelope, exit codes, and output-path guard for skill scripts.

Imported via ``sys.path`` from ``topdown_agent/skills`` so scripts run inside
the bash sandbox where host packages are masked.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

_CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_ALLOWED_ERROR_EXTRAS = frozenset({"example", "needs_human"})


class OutPathError(ValueError):
    """Raised when an output path resolves outside ``/tmp`` and the workspace."""


def ok_envelope(data: dict[str, Any], next: str = "") -> dict[str, Any]:
    """Build a standard success envelope."""
    return {"ok": True, "data": data, "next": next}


def _validate_error_inputs(
    error_code: str,
    message: str,
    next_step: str,
    extra: dict[str, Any],
) -> None:
    if not isinstance(error_code, str) or not _CODE_RE.fullmatch(error_code):
        raise ValueError(f"error_code must be an uppercase constant, got {error_code!r}")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string")
    if not isinstance(next_step, str) or not next_step.strip():
        raise ValueError("next_step must be a non-empty string")
    unexpected = set(extra) - _ALLOWED_ERROR_EXTRAS
    if unexpected:
        raise TypeError(f"unexpected keyword argument(s): {', '.join(sorted(unexpected))}")
    if "needs_human" in extra and not isinstance(extra["needs_human"], bool):
        raise TypeError("needs_human must be a bool")


def error_envelope(
    error_code: str,
    message: str,
    next_step: str,
    *,
    field: str | None = None,
    data: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a flat error envelope matching the platform tool-error contract.

    Accepts optional ``example`` and boolean ``needs_human`` keyword extras;
    raises ``ValueError`` for invalid required fields and ``TypeError`` for
    unsupported extra arguments.
    """
    _validate_error_inputs(error_code, message, next_step, extra)

    payload: dict[str, Any] = {
        "ok": False,
        "error_code": error_code,
        "message": message,
        "next_step": next_step,
    }
    if field is not None:
        payload["field"] = field
    if extra.get("example") is not None:
        payload["example"] = extra["example"]
    if extra.get("needs_human"):
        payload["needs_human"] = True
    if data is not None:
        payload["data"] = data
    return payload


def emit_ok(data: dict[str, Any], next: str = "") -> int:
    """Write a single JSON success envelope to stdout and return ``EXIT_OK``."""
    print(json.dumps(ok_envelope(data, next=next), ensure_ascii=False))
    return EXIT_OK


def emit_error(
    error_code: str,
    message: str,
    next_step: str,
    *,
    field: str | None = None,
    data: dict[str, Any] | None = None,
    **extra: Any,
) -> int:
    """Write a single JSON error envelope to stdout and return ``EXIT_ERROR``."""
    payload = error_envelope(error_code, message, next_step, field=field, data=data, **extra)
    print(json.dumps(payload, ensure_ascii=False))
    return EXIT_ERROR


def _allowed_tmp_roots(tmp_root: str | os.PathLike[str] | None) -> tuple[Path, ...]:
    if tmp_root is not None:
        return (Path(tmp_root).resolve(),)
    roots = [Path(tempfile.gettempdir()).resolve()]
    if os.name != "nt":
        posix_tmp = Path("/tmp").resolve()
        if posix_tmp not in roots:
            roots.append(posix_tmp)
    return tuple(roots)


def resolve_out_dir(
    path: str | os.PathLike[str],
    *,
    workspace: str | os.PathLike[str] | None = None,
    tmp_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve an output directory and verify it lies under ``tmp_root`` or ``workspace``.

    Raises ``OutPathError`` if the resolved target escapes both roots (including via
    symlinks or parent traversal).
    """
    raw = os.fspath(path)
    if not raw or not raw.strip() or "\x00" in raw:
        raise OutPathError("output path must be a non-empty path without NUL bytes")
    try:
        ws = Path(workspace).resolve() if workspace is not None else Path.cwd().resolve()
        tmp_roots = _allowed_tmp_roots(tmp_root)
        candidate = Path(raw)
        resolved = candidate.resolve() if candidate.is_absolute() else (ws / candidate).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise OutPathError(f"cannot resolve output path {raw!r}: {exc}") from exc
    if not (any(resolved.is_relative_to(root) for root in tmp_roots) or resolved.is_relative_to(ws)):
        raise OutPathError(f"output directory {raw!r} resolves outside workspace {ws} and {tmp_roots[0]}")
    return resolved
