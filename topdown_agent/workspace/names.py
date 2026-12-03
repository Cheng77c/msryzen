"""Normalize names the product creates without renaming existing customer files."""
from __future__ import annotations

import os
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class NameResult:
    name: str
    changed: bool


class NameValidationError(ValueError):
    """A new name cannot be encoded, is empty, or exceeds the component limit."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def normalize_name(raw: str) -> NameResult:
    """Return a normalized basename, rejecting empty names and names over 255 UTF-8 bytes."""
    name = unicodedata.normalize("NFC", os.path.basename(raw))
    name = "".join("_" if ord(c) < 32 or ord(c) == 127 or c == "/" else c for c in name).rstrip(". ")
    if not name:
        raise NameValidationError("NAME_EMPTY")
    try:
        size = len(name.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise NameValidationError("INVALID_NAME") from exc
    if size > 255:
        raise NameValidationError("NAME_TOO_LONG")
    return NameResult(name, name != raw)


def name_key(name: str) -> str:
    """Return the NFC, case-folded key used to identify portable name collisions."""
    return unicodedata.normalize("NFC", name).casefold()
