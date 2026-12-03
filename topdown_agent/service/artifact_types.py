"""The artifact type table.

One level of refinement only: `a.b` satisfies a slot that asks for `a`, never
the reverse. There is no inheritance tree beyond that on purpose.

Extension alone decides a type; nothing here reads a file. Content sniffing
was removed because extensions and tool output declarations already identify
every produced artifact cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from topdown_agent import yaml_fast

#: Viewer ids a type may declare (the frontend registry is keyed by the same ids).
KNOWN_VIEWERS = frozenset({"table", "facts_table", "viewer-td"})

TYPES_PATH = Path(__file__).resolve().parents[1] / "schemas" / "artifact-types.yaml"


class ArtifactTypeError(ValueError):
    """The type table is malformed."""


@dataclass(frozen=True, slots=True)
class ArtifactType:
    id: str
    extensions: tuple[str, ...]
    description: str
    viewers: tuple[str, ...] = ()

    @property
    def parent(self) -> str | None:
        return self.id.rsplit(".", 1)[0] if "." in self.id else None


def load(path: Path = TYPES_PATH) -> dict[str, ArtifactType]:
    """Read and check the table. Sync: call through asyncio.to_thread."""
    data = yaml_fast.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ArtifactTypeError(f"{path}: schema_version must be 1")
    table: dict[str, ArtifactType] = {}
    for raw in data.get("types") or []:
        tid = str((raw or {}).get("id") or "")
        if not tid or tid in table:
            raise ArtifactTypeError(f"{path}: empty or duplicate id {tid!r}")
        if tid.count(".") > 1:
            raise ArtifactTypeError(f"{path}: {tid!r} refines more than one level")
        exts = tuple(str(e).lower() for e in (raw.get("extensions") or ()))
        raw_viewers = raw.get("viewers") or ()
        if not isinstance(raw_viewers, (list, tuple)):
            raise ArtifactTypeError(f"{path}: {tid!r} viewers must be a list")
        viewers = tuple(str(v) for v in raw_viewers)
        unknown = [v for v in viewers if v not in KNOWN_VIEWERS]
        if unknown:
            raise ArtifactTypeError(f"{path}: {tid!r} declares unknown viewer {unknown[0]!r}")
        table[tid] = ArtifactType(tid, exts, str(raw.get("description") or ""), viewers)
    for t in table.values():
        if t.parent is not None and t.parent not in table:
            raise ArtifactTypeError(f"{path}: {t.id!r} refines unknown type {t.parent!r}")
    return table


def satisfies(have: str, want: str) -> bool:
    """Whether an artifact of type `have` can fill a slot asking for `want`."""
    return have == want or have.startswith(want + ".")



def viewers_of(table: dict[str, ArtifactType], type_id: str | None) -> tuple[str, ...]:
    """The viewers declared for `type_id`: its own, else its parent's (`a.b` -> `a`),
    else just the plain table. An undeclared or unknown type is never an error."""
    t = table.get(type_id) if type_id else None
    if t is not None and t.viewers:
        return t.viewers
    parent = table.get(t.parent) if t is not None and t.parent else None
    if parent is not None and parent.viewers:
        return parent.viewers
    return ("table",)
