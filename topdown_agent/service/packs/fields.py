"""Pack sections that describe what a tool *is* to generic platform modules.

Each section is read into frozen data on ToolSpec once by the pack builder. Generic
modules (runner, preflight, input derivation, viewer, compare) read these fields and
never branch on a tool's name: a user pack declaring the same section gets the same
behavior.
"""
from __future__ import annotations

import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


def effective_values(spec: Any, params: dict[str, Any]) -> dict[str, Any]:
    """Params with defaults plus values set by argv escape-hatch aliases."""
    values = {name: definition.default for name, definition in spec.param_defs.items()}
    values.update(params)
    values.update(hatch_alias_values(spec, params))
    return values


def hatch_alias_values(spec: Any, params: Mapping[str, Any]) -> dict[str, str]:
    """Map param -> value for each declared param set through an argv escape-hatch alias."""
    return {name: value for name, (_, _, value) in hatch_alias_settings(spec, params).items()}


def hatch_alias_settings(spec: Any, params: Mapping[str, Any]) -> dict[str, tuple[str, str, str]]:
    """Map param -> (hatch param, native flag, value) for each argv escape-hatch alias."""
    out: dict[str, tuple[str, str, str]] = {}
    for hatch in getattr(spec, "escape_hatches", ()):
        if hatch.style == "argv" and hatch.aliases:
            for name, (flag, value) in hatch.settings(params.get(hatch.param)).items():
                out[name] = (hatch.param, flag, value)
    return out


def capable(spec: Any, capability: str) -> bool:
    """Whether ``spec`` declares ``capability``; a missing spec does not."""
    return capability in getattr(spec, "capabilities", ())


@dataclass(frozen=True, slots=True)
class Analyzer:
    """One product analyzer a finished run is passed through (``analysis.analyzers``)."""

    analyzer: str
    files: tuple[str, ...]
    ignore_case: bool = False
    passes: tuple[tuple[str, str], ...] = ()

    def pick(self, output_files: tuple[str, ...] | list[str]) -> str | None:
        """First product ending with the first matching suffix."""
        for suffix in self.files:
            want = suffix.lower() if self.ignore_case else suffix
            hit = next(
                (f for f in output_files if (f.lower() if self.ignore_case else f).endswith(want)),
                None,
            )
            if hit is not None:
                return hit
        return None


def analyzers(raw: Mapping[str, Any] | None) -> tuple[Analyzer, ...]:
    """Parse ``analysis:`` into Analyzer records in declaration order."""
    out = []
    for item in (raw or {}).get("analyzers") or ():
        files = item["file"]
        out.append(Analyzer(
            analyzer=item["analyzer"],
            files=(files,) if isinstance(files, str) else tuple(files),
            ignore_case=bool(item.get("ignore_case", False)),
            passes=tuple((k, v) for k, v in (item.get("pass") or {}).items()),
        ))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class FileParam:
    """A parameter whose value is a file of a known format (``params[].file_format``)."""

    param: str
    format: str
    named_values: tuple[str, ...] = ()
    check_params: tuple[tuple[str, str], ...] = ()

    def names_a_file(self, value: Any) -> bool:
        """Whether ``value`` is a path to check (set and not one of the built-in names)."""
        return bool(value) and value not in self.named_values


def file_params(raw_params: list[dict[str, Any]] | tuple[Mapping[str, Any], ...]) -> tuple[FileParam, ...]:
    """Return params declaring ``file_format`` in declaration order."""
    return tuple(
        FileParam(
            param=p["name"],
            format=p["file_format"],
            named_values=tuple(p.get("named_values") or ()),
            check_params=tuple((p.get("check_params") or {}).items()),
        )
        for p in raw_params
        if p.get("file_format")
    )


@dataclass(frozen=True, slots=True)
class KnownFailure:
    """A runtime-caused failure with guidance (``exit.known_failures``)."""

    pattern: str
    note: str


def known_failures(raw_exit: Mapping[str, Any] | None) -> tuple[KnownFailure, ...]:
    """Parse ``exit.known_failures`` entries."""
    return tuple(
        KnownFailure(item["pattern"], item["note"])
        for item in (raw_exit or {}).get("known_failures") or ()
    )


@dataclass(frozen=True, slots=True)
class Viewer:
    """How the external viewer shows the tool's products (``viewer``)."""

    imports: tuple[tuple[str, str], ...] = ()
    staged_chain: bool = False
    no_view_hint: str = ""
    adaptable: bool = True
    recipe_aliases: tuple[str, ...] = ()


def viewer(raw: Mapping[str, Any] | None) -> Viewer:
    """Parse ``viewer`` section."""
    raw = raw or {}
    return Viewer(
        imports=tuple((i["root"], i["type"]) for i in raw.get("imports") or ()),
        staged_chain=bool(raw.get("staged_chain", False)),
        no_view_hint=str(raw.get("no_view_hint") or ""),
        adaptable=bool(raw.get("adaptable", True)),
        recipe_aliases=tuple(raw.get("recipe_aliases") or ()),
    )


@dataclass(frozen=True, slots=True)
class Samples:
    """What a step derives from the run's sample manifest (``samples``)."""

    derives: str
    param: str
    check_plex: bool = False
    when: str = ""


def samples(raw: Mapping[str, Any] | None) -> Samples | None:
    """Parse ``samples`` section."""
    if not raw:
        return None
    return Samples(
        derives=raw["derives"],
        param=raw["param"],
        check_plex=bool(raw.get("check_plex", False)),
        when=str(raw.get("when") or ""),
    )


@dataclass(frozen=True, slots=True)
class ParentInput:
    """How a canvas step's input slot is filled from upstream products (``inputs[].derive``)."""

    name: str
    match: tuple[tuple[str, ...], ...] = ()
    source: str = "parent"
    external: bool = False
    every: bool = False
    missing: str = ""
    stage_as: str = ""

    def matches(self, path: str, group: tuple[str, ...]) -> bool:
        """Whether ``path`` ends with one of ``group`` (alphanumeric entry matches basename)."""
        low = path.lower()
        name = low.replace("\\", "/").rsplit("/", 1)[-1]
        return any(name == e.lower() if e[:1].isalnum() else low.endswith(e.lower()) for e in group)


def parent_input(raw: Mapping[str, Any]) -> ParentInput:
    """Parse an input slot's ``derive`` entry."""
    return ParentInput(
        name=raw["name"],
        match=tuple(tuple(g) for g in raw.get("match") or ()),
        source=raw.get("from", "parent"),
        external=bool(raw.get("external", False)),
        every=bool(raw.get("every", False)),
        missing=str(raw.get("missing") or ""),
        stage_as=str(raw.get("stage_as") or ""),
    )


@dataclass(frozen=True, slots=True)
class EscapeHatch:
    """A param that passes native options through to one program (``extra``)."""

    param: str
    style: str
    program: str = ""
    value_options: tuple[str, ...] = ()
    aliases: tuple[tuple[str, str], ...] = ()
    not_keys: tuple[str, ...] = ()
    splits: tuple[tuple[str, tuple[str, ...]], ...] = ()
    conflicts: tuple[str, ...] = ()
    conflict_patterns: tuple[str, ...] = ()
    file_keys: tuple[str, ...] = ()
    program_keys: tuple[str, ...] = ()
    multi_value_options: tuple[str, ...] = ()

    def values(self, text: Any) -> dict[str, str]:
        """Map param -> value for each aliased value option on ``text``."""
        return {name: value for name, (_, value) in self.settings(text).items()}

    def settings(self, text: Any) -> dict[str, tuple[str, str]]:
        """Map param -> (flag, value) for each aliased value option on ``text``."""
        options, aliases, out = set(self.value_options), dict(self.aliases), {}
        try:
            args = shlex.split(str(text or ""))
        except ValueError:
            return out
        i = 0
        while i < len(args) and args[i] != "--":
            flag, value, i = _option_value(args, i, options)
            if flag in self.multi_value_options:
                while i < len(args) and not args[i].startswith("-"):
                    i += 1
            if flag in aliases and flag is not None and value is not None:
                out[aliases[flag]] = (flag, value)
        return out


def _option_value(args: list[str], i: int, options: set[str]) -> tuple[str | None, str | None, int]:
    """Return ``(flag, value, next_index)`` for the token at ``i``."""
    token = args[i]
    i += 1
    flag, equals, value = token.partition("=")
    if flag in options:
        if not equals:
            if i == len(args):
                return None, None, i
            value, i = args[i], i + 1
    elif token[:2] in options and len(token) > 2:
        flag, value = token[:2], token[2:]
    else:
        return None, None, i
    return flag, value, i


def escape_hatches(raw: Any) -> tuple[EscapeHatch, ...]:
    """Parse one hatch mapping or a sequence of hatch mappings into frozen records."""
    items = [raw] if isinstance(raw, Mapping) else list(raw or ())
    return tuple(
        EscapeHatch(
            param=i["param"],
            style=i["style"],
            program=str(i.get("program") or "").strip(),
            value_options=tuple(i.get("value_options") or ()),
            aliases=tuple((i.get("aliases") or {}).items()),
            not_keys=tuple(i.get("not_keys") or ()),
            splits=tuple((k, tuple(v)) for k, v in (i.get("splits") or {}).items()),
            conflicts=tuple(i.get("conflicts") or ()),
            conflict_patterns=tuple(i.get("conflict_patterns") or ()),
            file_keys=tuple(i.get("file_keys") or ()),
            program_keys=tuple(i.get("program_keys") or ()),
            multi_value_options=tuple(i.get("multi_value_options") or ()),
        )
        for i in items
    )


def wrapper_hatch_program_error(
    hatches: tuple[EscapeHatch, ...],
    wrapper_programs: tuple[str, ...] | None,
) -> str | None:
    """Return an error suffix when wrapper escape hatches disagree with ``run.programs``."""
    if wrapper_programs is None or not hatches:
        return None
    declared = set(wrapper_programs)
    if declared:
        missing = [h.param for h in hatches if not h.program]
        if missing:
            return (
                f"escape_hatch: wrapper declares run.programs {list(wrapper_programs)}; "
                f"every hatch must name a program (missing on {missing})"
            )
    unknown = sorted({h.program for h in hatches if h.program and h.program not in declared})
    if unknown:
        return (
            f"escape_hatch: program(s) {unknown} are not declared in run.programs "
            f"{list(wrapper_programs)}"
        )
    return None


@dataclass(frozen=True, slots=True)
class ModDefinitions:
    """Where variable modification definitions are read from (``modifications.definitions``)."""

    param: str
    kind: str
    inline: str = ""


@dataclass(frozen=True, slots=True)
class Modifications:
    """What a run records about modifications and which hints the settings get."""

    params: tuple[str, ...]
    limit_param: str = ""
    engine_default_limit: int | None = None
    definitions: tuple[ModDefinitions, ...] = ()
    record_key: str = "definition"
    record_limit: int | None = None
    localization: tuple[str, str] | None = None
    tables: tuple[tuple[str, str], ...] = ()
    builtin_definitions: tuple[tuple[str, dict[str, Any]], ...] = ()
    files: tuple[str, ...] = ()
    evidence: str = "none"

    def builtin(self, value: Any) -> dict[str, Any] | None:
        """Return built-in definition metadata for a named value, if declared."""
        return dict(self.builtin_definitions).get(value) if isinstance(value, str) else None


def modifications(raw: Mapping[str, Any] | None) -> Modifications | None:
    """Parse ``modifications`` section into a frozen record."""
    if not raw:
        return None
    record = raw.get("record") or {}
    loc = raw.get("localization")
    raw_evidence = raw.get("evidence")
    evidence = (
        "none"
        if isinstance(raw_evidence, str) and raw_evidence.replace("\\", "/").startswith("checks/")
        else str(raw_evidence or "none")
    )
    return Modifications(
        params=tuple(raw["params"]),
        limit_param=str(raw.get("limit_param") or ""),
        engine_default_limit=raw.get("engine_default_limit"),
        definitions=tuple(
            ModDefinitions(d["param"], d["as"], str(d.get("inline") or ""))
            for d in raw.get("definitions") or ()
        ),
        record_key=str(record.get("key") or "definition"),
        record_limit=record.get("limit"),
        localization=(loc["when"], loc["file"]) if loc else None,
        tables=tuple((t["param"], t["role"]) for t in raw.get("tables") or ()),
        builtin_definitions=tuple((k, dict(v)) for k, v in (raw.get("builtin_definitions") or {}).items()),
        files=tuple(raw.get("files") or ()),
        evidence=evidence,
    )


def _type_default_conflict(
    tool_name: str, section: str, item: str, types: tuple[Any, Any], override_key: str,
) -> Exception:
    from ..toolpacks import ToolpackError

    prev_tid, curr_tid = types
    return ToolpackError(
        f"tool {tool_name!r}: conflicting default {section} ({item}) from output types "
        f"{prev_tid!r} and {curr_tid!r}; declare {section}.{override_key} explicitly in meta.yml",
    )


def fill_type_defaults(
    outputs: tuple[Any, ...], declared: dict[str, Any] | None, lookup: Any, merge: Any,
) -> dict[str, Any]:
    """Fill missing section keys from output artifact types; tool-declared keys override by name."""
    from .. import artifact_types

    explicit = dict(declared) if declared else {}
    table = artifact_types.load()
    filled: dict[str, Any] = {}
    for type_id in dict.fromkeys(o.type for o in outputs):
        for key, val in lookup(table, type_id).items():
            if key in explicit:
                filled.setdefault(key, explicit[key])
            else:
                merge(filled, type_id, key, val)
    return {**filled, **explicit}


def merge_default_fact(tool_name: str, filled: dict[str, Any], key: str, conf: dict[str, Any]) -> None:
    """Merge a type-default fact by widening matching output_type into a list; fail closed on conflicts."""
    if key not in filled:
        filled[key] = conf
        return
    prev = filled[key]
    prev_ot, curr_ot = prev.get("output_type"), conf.get("output_type")
    if {k: v for k, v in prev.items() if k != "output_type"} != {k: v for k, v in conf.items() if k != "output_type"}:
        raise _type_default_conflict(tool_name, "facts", repr(key), (prev_ot, curr_ot), key)
    if isinstance(prev_ot, list):
        if curr_ot not in prev_ot:
            prev_ot.append(curr_ot)
    elif prev_ot != curr_ot:
        prev["output_type"] = [prev_ot, curr_ot]


def preflight_referenced_params(meta: Mapping[str, Any] | None) -> set[str]:
    """Return declared params that configure preflight checks (``inputs[].checks[].sample_param``)."""
    if not isinstance(meta, Mapping):
        return set()
    return {
        chk["sample_param"]
        for slot in (meta.get("inputs") or ())
        if isinstance(slot, Mapping)
        for chk in (slot.get("checks") or ())
        if isinstance(chk, Mapping) and isinstance(chk.get("sample_param"), str)
    }


def make_compare_merger(tool_name: str) -> Any:
    """Return a stateful merger for type-default compare sections (metrics list and scalar keys)."""
    metric_seen: dict[str, tuple[str, dict[str, Any]]] = {}
    scalar_sources: dict[str, str] = {}

    def merge(filled: dict[str, Any], type_id: str, key: str, val: Any) -> None:
        if key == "metrics":
            metrics = filled.setdefault("metrics", [])
            for entry in val:
                name = entry["metric"]
                prev_tid, prev_entry = metric_seen.setdefault(name, (type_id, entry))
                if prev_entry is entry:
                    metrics.append(entry)
                elif prev_entry != entry:
                    raise _type_default_conflict(tool_name, "compare", f"metric {name!r}", (prev_tid, type_id), key)
            return
        if key not in filled:
            filled[key], scalar_sources[key] = val, type_id
        elif filled[key] != val:
            raise _type_default_conflict(tool_name, "compare", key, (scalar_sources[key], type_id), key)

    return merge
