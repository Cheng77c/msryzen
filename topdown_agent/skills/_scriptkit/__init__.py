"""Shared infrastructure for skill CLI scripts."""
from __future__ import annotations

from .envelope import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    OutPathError,
    emit_error,
    emit_ok,
    error_envelope,
    ok_envelope,
    resolve_out_dir,
)

__all__ = [
    "EXIT_ERROR",
    "EXIT_OK",
    "EXIT_USAGE",
    "OutPathError",
    "emit_error",
    "emit_ok",
    "error_envelope",
    "ok_envelope",
    "resolve_out_dir",
]
