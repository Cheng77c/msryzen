"""The data-kinds table (schemas/data-kinds.json) and what is derived from it.

One table; the upload whitelist, the backend's spectra typing and the
workbench data slots all read it. Extensions are matched case-insensitively.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

TABLE_PATH = Path(__file__).parent / "schemas" / "data-kinds.json"


class DataKind(NamedTuple):
    kind: str
    extensions: tuple[str, ...]
    role: str | None
    spectra: bool
    directory: bool
    description: str


@lru_cache(maxsize=1)
def data_kinds() -> tuple[DataKind, ...]:
    raw = json.loads(TABLE_PATH.read_text(encoding="utf-8"))["kinds"]
    return tuple(DataKind(k["kind"], tuple(k["extensions"]), k["role"], bool(k["spectra"]),
                          bool(k["directory"]), k["description"]) for k in raw)


def upload_extensions() -> frozenset[str]:
    """Lower-cased extensions /uploads accepts: every extension in the table."""
    return frozenset(e.lower() for k in data_kinds() for e in k.extensions)


def spectra_types() -> dict[str, str]:
    """Lower-cased extension -> artifact type, for the spectra kinds."""
    return {e.lower(): k.kind for k in data_kinds() if k.spectra for e in k.extensions}
