"""The artifact type table.

One level of refinement only: `a.b` satisfies a slot that asks for `a`, never
the reverse. There is no inheritance tree beyond that on purpose.

Extension alone decides a type; nothing here reads a file. Content sniffing
was removed because extensions and tool output declarations already identify
every produced artifact cleanly.
"""
from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from topdown_agent import yaml_fast

from .fact_vocab import FACT_FIELDS as KNOWN_FACT_FIELDS
from .fact_vocab import OUTPUT_FACT_KINDS as KNOWN_FACT_KINDS

#: Viewer ids a type may declare (the frontend registry is keyed by the same ids).
KNOWN_VIEWERS = frozenset({"table", "facts_table", "viewer-td"})

KNOWN_COMPARE_FIELDS: frozenset[str] = frozenset({"metrics", "overlap", "unsupported"})
_COMPARE_METRIC_REQUIRED: tuple[str, ...] = ("metric", "level", "fact", "value", "definition")
_COMPARE_METRIC_FIELDS: frozenset[str] = frozenset((*_COMPARE_METRIC_REQUIRED, "scopes"))
_COMPARE_OVERLAP_FIELDS: tuple[str, ...] = ("role", "pattern", "metric", "key_rule", "method")

_EMPTY_FACTS: Mapping[str, Mapping[str, Any]] = MappingProxyType({})
_EMPTY_COMPARE: Mapping[str, Any] = MappingProxyType({})

PACKS_DIR = Path(__file__).resolve().parents[2] / "packs"
TYPES_PATH = PACKS_DIR / "_formats" / "types.yaml"


class ArtifactTypeError(ValueError):
    """The type table is malformed."""


@dataclass(frozen=True, slots=True)
class ArtifactType:
    id: str
    extensions: tuple[str, ...]
    description: str
    viewers: tuple[str, ...] = ()
    facts: Mapping[str, Mapping[str, Any]] = field(default_factory=lambda: _EMPTY_FACTS)
    compare: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_COMPARE)

    @property
    def parent(self) -> str | None:
        return self.id.rsplit(".", 1)[0] if "." in self.id else None


def _parse_fact_entry(path: Path, tid: str, name: Any, conf: Any) -> tuple[str, Mapping[str, Any]]:
    """Validate and freeze one fact entry inside a type's `facts` mapping."""
    if not isinstance(name, str) or not name:
        raise ArtifactTypeError(f"{path}: {tid!r} fact key must be a non-empty string")
    if not isinstance(conf, dict):
        raise ArtifactTypeError(f"{path}: {tid!r} fact {name!r} must be a mapping")
    unknown = sorted(k for k in conf if k not in KNOWN_FACT_FIELDS)
    if unknown:
        raise ArtifactTypeError(f"{path}: {tid!r} fact {name!r} has unknown field {unknown[0]!r}")
    kind = conf.get("kind") or name
    if not isinstance(kind, str) or kind not in KNOWN_FACT_KINDS:
        raise ArtifactTypeError(f"{path}: {tid!r} fact {name!r} has unknown kind {kind!r}")
    return name, MappingProxyType(copy.deepcopy(conf))


def _parse_facts(path: Path, tid: str, raw_facts: Any) -> Mapping[str, Mapping[str, Any]]:
    """Validate and freeze type-level default facts (fail-closed on unknown fields/kinds)."""
    if raw_facts is None:
        return _EMPTY_FACTS
    if not isinstance(raw_facts, dict):
        raise ArtifactTypeError(f"{path}: {tid!r} facts must be a mapping")
    parsed = dict(_parse_fact_entry(path, tid, name, conf) for name, conf in raw_facts.items())
    return MappingProxyType(parsed)


def _check_required_strings(
    path: Path, where: str, raw: dict[str, Any], required: tuple[str, ...], allowed: frozenset[str],
) -> None:
    """Validate required non-empty string keys and reject unknown fields."""
    unknown = sorted(k for k in raw if k not in allowed)
    if unknown:
        raise ArtifactTypeError(f"{path}: {where} has unknown field {unknown[0]!r}")
    missing = [k for k in required if k not in raw]
    if missing:
        raise ArtifactTypeError(f"{path}: {where} missing required field {missing[0]!r}")
    for key in required:
        if not isinstance(raw[key], str) or not raw[key]:
            raise ArtifactTypeError(f"{path}: {where}.{key} must be a non-empty string")


def _parse_compare_metric(path: Path, tid: str, idx: int, raw: Any) -> Mapping[str, Any]:
    """Validate and freeze one metric entry inside a type's `compare.metrics` list."""
    where = f"{tid!r} compare.metrics[{idx}]"
    if not isinstance(raw, dict):
        raise ArtifactTypeError(f"{path}: {where} must be a mapping")
    _check_required_strings(path, where, raw, _COMPARE_METRIC_REQUIRED, _COMPARE_METRIC_FIELDS)
    if "scopes" in raw:
        scopes = raw["scopes"]
        if not isinstance(scopes, list) or not all(isinstance(s, str) and s for s in scopes):
            raise ArtifactTypeError(f"{path}: {where}.scopes must be a list of non-empty strings")
    return MappingProxyType(copy.deepcopy(raw))


def _parse_compare_overlap(path: Path, tid: str, raw: Any) -> Mapping[str, Any]:
    """Validate and freeze a type's `compare.overlap` mapping."""
    where = f"{tid!r} compare.overlap"
    if not isinstance(raw, dict):
        raise ArtifactTypeError(f"{path}: {where} must be a mapping")
    _check_required_strings(path, where, raw, _COMPARE_OVERLAP_FIELDS, frozenset(_COMPARE_OVERLAP_FIELDS))
    return MappingProxyType(copy.deepcopy(raw))


def _parse_compare(path: Path, tid: str, raw_compare: Any) -> Mapping[str, Any]:
    """Validate and freeze type-level default compare config (fail-closed on unknown/bad fields)."""
    if raw_compare is None:
        return _EMPTY_COMPARE
    if not isinstance(raw_compare, dict):
        raise ArtifactTypeError(f"{path}: {tid!r} compare must be a mapping")
    unknown = sorted(k for k in raw_compare if k not in KNOWN_COMPARE_FIELDS)
    if unknown:
        raise ArtifactTypeError(f"{path}: {tid!r} compare has unknown field {unknown[0]!r}")
    parsed: dict[str, Any] = {}
    for key, val in raw_compare.items():
        if key == "metrics":
            if not isinstance(val, list):
                raise ArtifactTypeError(f"{path}: {tid!r} compare.metrics must be a list")
            parsed[key] = tuple(_parse_compare_metric(path, tid, idx, item) for idx, item in enumerate(val))
        elif key == "overlap":
            parsed[key] = _parse_compare_overlap(path, tid, val)
        elif not isinstance(val, str) or not val:
            raise ArtifactTypeError(f"{path}: {tid!r} compare.{key} must be a non-empty string")
        else:
            parsed[key] = val
    return MappingProxyType(parsed)


def _check_fact_output_types(path: Path, table: dict[str, ArtifactType]) -> None:
    """Verify any explicit output_type in type-level facts references a declared type."""
    entries = (
        (t.id, name, conf["output_type"])
        for t in table.values()
        for name, conf in t.facts.items()
        if "output_type" in conf
    )
    for tid, name, raw_ot in entries:
        ots = raw_ot if isinstance(raw_ot, list) else [raw_ot]
        bad = next((ot for ot in ots if not isinstance(ot, str) or ot not in table), None)
        if bad is not None:
            raise ArtifactTypeError(
                f"{path}: {tid!r} fact {name!r} references unknown output_type {bad!r}"
            )


def _parse_type_file(path: Path, table: dict[str, ArtifactType]) -> None:
    data = yaml_fast.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ArtifactTypeError(f"{path}: schema_version must be 1")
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
        facts = _parse_facts(path, tid, raw.get("facts"))
        compare = _parse_compare(path, tid, raw.get("compare"))
        table[tid] = ArtifactType(tid, exts, str(raw.get("description") or ""), viewers, facts, compare)


def _yaml_files_in(types_dir: Path) -> list[Path]:
    if not os.path.isdir(types_dir) or types_dir.is_symlink():
        return []
    out: list[Path] = []
    for name in sorted(os.listdir(types_dir)):
        cand = types_dir / name
        if name.endswith(".yaml") and os.path.isfile(cand) and not cand.is_symlink():
            out.append(cand)
    return out


def _pack_type_files(base_path: Path) -> tuple[Path, ...]:
    """List builtin pack-local ``types/*.yaml`` files using ``os.listdir`` (blockbuster-safe)."""
    if base_path != TYPES_PATH.resolve() or not os.path.isdir(PACKS_DIR):
        return ()
    out: list[Path] = []
    for suite_name in sorted(os.listdir(PACKS_DIR)):
        if suite_name.startswith(("_", ".")):
            continue
        suite_dir = PACKS_DIR / suite_name
        if not os.path.isdir(suite_dir) or suite_dir.is_symlink():
            continue
        for ver_name in sorted(os.listdir(suite_dir)):
            ver_dir = suite_dir / ver_name
            if os.path.isdir(ver_dir) and not ver_dir.is_symlink():
                out.extend(_yaml_files_in(ver_dir / "types"))
    return tuple(out)


@lru_cache(maxsize=16)
def _load_cached(
    files: tuple[tuple[Path, int, int], ...],
) -> tuple[tuple[str, ArtifactType], ...]:
    table: dict[str, ArtifactType] = {}
    for resolved, _mtime_ns, _size in files:
        _parse_type_file(resolved, table)
    primary = files[0][0]
    for t in table.values():
        if t.parent is not None and t.parent not in table:
            raise ArtifactTypeError(f"{primary}: {t.id!r} refines unknown type {t.parent!r}")
    _check_fact_output_types(primary, table)
    return tuple(table.items())


def load(path: Path = TYPES_PATH) -> dict[str, ArtifactType]:
    """Read and check the shared and pack-local type tables, cached by resolved path and stat."""
    resolved = Path(path).resolve()
    paths = (resolved, *_pack_type_files(resolved))
    sig = tuple((p, (st := p.stat()).st_mtime_ns, st.st_size) for p in paths)
    return dict(_load_cached(sig))


def satisfies(have: str, want: str) -> bool:
    """Whether an artifact of type `have` can fill a slot asking for `want`."""
    return have == want or have.startswith(want + ".")


def _inherited(table: dict[str, ArtifactType], type_id: str | None, attr: str) -> tuple[ArtifactType | None, Any]:
    """Return `(artifact_type, value)` for `attr`, falling back to `a.b -> a` when own is empty."""
    t = table.get(type_id) if type_id else None
    if t is None:
        return None, None
    val = getattr(t, attr)
    if val:
        return t, val
    parent = table.get(t.parent) if t.parent else None
    return t, getattr(parent, attr) if parent is not None else None


def viewers_of(table: dict[str, ArtifactType], type_id: str | None) -> tuple[str, ...]:
    """The viewers declared for `type_id`: its own, else its parent's (`a.b` -> `a`),
    else just the plain table. An undeclared or unknown type is never an error."""
    _, val = _inherited(table, type_id, "viewers")
    return val or ("table",)


def _expand_fact(conf: Mapping[str, Any], default_output_type: str) -> dict[str, Any]:
    """Return a mutable copy of a type-default fact with `output_type` placed after `kind`."""
    copied = copy.deepcopy(dict(conf))
    if "output_type" in copied:
        return copied
    out: dict[str, Any] = {}
    if "kind" in copied:
        out["kind"] = copied.pop("kind")
    out["output_type"] = default_output_type
    out.update(copied)
    return out


def facts_of(table: dict[str, ArtifactType], type_id: str | None) -> dict[str, dict[str, Any]]:
    """Default facts for `type_id` (own, else parent `a.b` -> `a`), returning fresh copies
    with `output_type` defaulted to `type_id`. An undeclared or unknown type returns `{}`."""
    t, raw = _inherited(table, type_id, "facts")
    if t is None or not raw:
        return {}
    return {name: _expand_fact(conf, t.id) for name, conf in raw.items()}


def _thaw_compare(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return a fresh mutable copy of a frozen type-level compare mapping."""
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if key == "metrics":
            out[key] = [copy.deepcopy(dict(entry)) for entry in val]
        elif isinstance(val, Mapping):
            out[key] = copy.deepcopy(dict(val))
        else:
            out[key] = copy.deepcopy(val)
    return out


def compare_of(table: dict[str, ArtifactType], type_id: str | None) -> dict[str, Any]:
    """Default compare config for `type_id` (own, else parent `a.b` -> `a`), as a fresh copy.
    An undeclared or unknown type returns `{}`."""
    _, raw = _inherited(table, type_id, "compare")
    return _thaw_compare(raw) if raw else {}


def extensions_of(table: dict[str, ArtifactType], type_id: str | None) -> tuple[str, ...]:
    """Declared extensions for ``type_id`` and its parent (``a.b`` -> ``a``), or empty."""
    t = table.get(type_id) if type_id else None
    if t is None:
        return ()
    parent = table.get(t.parent) if t.parent else None
    if parent is None:
        return t.extensions
    return t.extensions + tuple(ext for ext in parent.extensions if ext not in t.extensions)
