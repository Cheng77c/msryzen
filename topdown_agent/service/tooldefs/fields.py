"""The tool.yaml sections that say what a tool *is* to the generic modules (L2b §3.2, §5).

Each section is read into frozen data on the ToolSpec, once, by the loader. The generic modules
(runner, preflight, input derivation, viewer, compare ...) read these fields and never the
tool's name: a user pack that declares the same section gets the same treatment.
"""
from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import Any


def effective_values(spec: Any, params: dict[str, Any]) -> dict[str, Any]:
    """The params with their defaults, plus what an argv escape hatch sets through the aliases
    its tool.yaml declares (a value option given on the native command line)."""
    values = {name: definition.default for name, definition in spec.param_defs.items()}
    values.update(params)
    for hatch in getattr(spec, "escape_hatches", ()):
        if hatch.style == "argv" and hatch.aliases:
            values.update(hatch.values(params.get(hatch.param)))
    return values


def capable(spec: Any, capability: str) -> bool:
    """Whether ``spec`` declares ``capability`` (schema.CAPABILITIES); a missing spec does not."""
    return capability in getattr(spec, "capabilities", ())


@dataclass(frozen=True, slots=True)
class Analyzer:
    """One product analyzer a finished run is passed through (``analysis.analyzers``)."""
    analyzer: str                         # id in topdown_agent.analysis.registry.ANALYZERS
    files: tuple[str, ...]                # name suffixes, in order of preference
    ignore_case: bool = False
    passes: tuple[tuple[str, str], ...] = ()   # (keyword, dotted source such as facts.spectra.count)

    def pick(self, output_files: tuple[str, ...] | list[str]) -> str | None:
        """The first product ending with the first suffix that any product ends with."""
        for suffix in self.files:
            want = suffix.lower() if self.ignore_case else suffix
            hit = next((f for f in output_files
                        if (f.lower() if self.ignore_case else f).endswith(want)), None)
            if hit is not None:
                return hit
        return None


def analyzers(raw: dict[str, Any] | None) -> tuple[Analyzer, ...]:
    """``analysis:`` as Analyzer records, in declaration order."""
    out = []
    for item in (raw or {}).get("analyzers") or ():
        files = item["file"]
        out.append(Analyzer(
            analyzer=item["analyzer"],
            files=(files,) if isinstance(files, str) else tuple(files),
            ignore_case=bool(item.get("ignore_case", False)),
            passes=tuple((k, v) for k, v in (item.get("pass") or {}).items())))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class FileParam:
    """A parameter whose value is a file of a known format (``params[].file_format``)."""
    param: str
    format: str
    named_values: tuple[str, ...] = ()               # values that name a built-in, not a file
    check_params: tuple[tuple[str, str], ...] = ()   # (check argument, param it is read from)

    def names_a_file(self, value: Any) -> bool:
        """Whether ``value`` is a path to check (set, and not one of the built-in names)."""
        return bool(value) and value not in self.named_values


def file_params(raw_params: list[dict[str, Any]]) -> tuple[FileParam, ...]:
    """The params that declare ``file_format``, in declaration order."""
    return tuple(
        FileParam(param=p["name"], format=p["file_format"],
                  named_values=tuple(p.get("named_values") or ()),
                  check_params=tuple((p.get("check_params") or {}).items()))
        for p in raw_params if p.get("file_format"))


@dataclass(frozen=True, slots=True)
class KnownFailure:
    """A failure the tool's runtime causes, with what to do instead (``success.known_failures``)."""
    pattern: str
    note: str


def known_failures(raw_success: dict[str, Any] | None) -> tuple[KnownFailure, ...]:
    return tuple(KnownFailure(item["pattern"], item["note"])
                 for item in (raw_success or {}).get("known_failures") or ())


@dataclass(frozen=True, slots=True)
class Viewer:
    """How the external viewer shows the tool's products (``viewer``)."""
    imports: tuple[tuple[str, str], ...] = ()     # (self | parent, import type), tried in order
    staged_chain: bool = False      # the viewer reads a staged tree of the chain, not one folder
    no_view_hint: str = ""          # what to say when the products have no interactive view
    adaptable: bool = True          # whether an import may be adapted from a recipe
    recipe_aliases: tuple[str, ...] = ()   # names the viewer's import recipes use for the tool


def viewer(raw: dict[str, Any] | None) -> Viewer:
    raw = raw or {}
    return Viewer(imports=tuple((i["root"], i["type"]) for i in raw.get("imports") or ()),
                  staged_chain=bool(raw.get("staged_chain", False)),
                  no_view_hint=str(raw.get("no_view_hint") or ""),
                  adaptable=bool(raw.get("adaptable", True)),
                  recipe_aliases=tuple(raw.get("recipe_aliases") or ()))


@dataclass(frozen=True, slots=True)
class Samples:
    """What a step takes from the run's sample manifest (``samples``)."""
    derives: str        # experiments | by_group | plex_file (runtime/sample_derive.py)
    param: str          # the one parameter it derives
    check_plex: bool = False    # the manifest's plexes must share one specification
    when: str = ""      # derived only when this parameter is set (empty: always)


def samples(raw: dict[str, Any] | None) -> Samples | None:
    if not raw:
        return None
    return Samples(derives=raw["derives"], param=raw["param"],
                   check_plex=bool(raw.get("check_plex", False)), when=str(raw.get("when") or ""))


@dataclass(frozen=True, slots=True)
class ParentInput:
    """How a canvas step's input slot is filled from upstream products (``inputs[].derive``)."""
    name: str
    match: tuple[tuple[str, ...], ...] = ()   # groups of name endings, tried in turn
    source: str = "parent"          # parent | ancestors | external (a caller-supplied path)
    external: bool = False          # the InputSpec is EXTERNAL rather than PRIMARY
    every: bool = False             # every matching product, not the first
    missing: str = ""               # the key reported when nothing fills it
    stage_as: str = ""              # "{stem_of:<name>}<suffix>": staged under that name

    def matches(self, path: str, group: tuple[str, ...]) -> bool:
        """Whether ``path`` ends with one of ``group``, case-insensitively; an ending that
        starts with a letter or digit must be the whole file name."""
        low = path.lower()
        name = low.replace("\\", "/").rsplit("/", 1)[-1]
        return any(name == e.lower() if e[:1].isalnum() else low.endswith(e.lower()) for e in group)


def parent_input(raw: dict[str, Any]) -> ParentInput:
    """An input slot's ``derive`` entry."""
    return ParentInput(
        name=raw["name"], match=tuple(tuple(g) for g in raw.get("match") or ()),
        source=raw.get("from", "parent"), external=bool(raw.get("external", False)),
        every=bool(raw.get("every", False)), missing=str(raw.get("missing") or ""),
        stage_as=str(raw.get("stage_as") or ""))


@dataclass(frozen=True, slots=True)
class EscapeHatch:
    """A param that passes native options through to one program (``escape_hatch``)."""
    param: str
    style: str                      # argv | key_value | config
    program: str = ""               # the program it reaches, when the tool runs several
    value_options: tuple[str, ...] = ()            # native flags that take a value
    aliases: tuple[tuple[str, str], ...] = ()      # native key or flag -> declared param
    not_keys: tuple[str, ...] = ()                 # declared params no native key is named after
    splits: tuple[tuple[str, tuple[str, ...]], ...] = ()   # native key -> params it spells together
    conflicts: tuple[str, ...] = ()                # native keys params render, none of them alone
    conflict_patterns: tuple[str, ...] = ()        # regular expressions of such key families
    file_keys: tuple[str, ...] = ()                # every key of the shipped parameter-file template
    program_keys: tuple[str, ...] = ()             # keys the program reads that the template lacks
    multi_value_options: tuple[str, ...] = ()      # value options followed by several values

    def values(self, text: Any) -> dict[str, str]:
        """param -> value for each aliased value option on the native command line ``text``."""
        options, aliases, out = set(self.value_options), dict(self.aliases), {}
        try:
            args = shlex.split(str(text or ""))
        except ValueError:
            return out  # The command builder reports malformed quoting.
        i = 0
        while i < len(args) and args[i] != "--":
            flag, value, i = _option_value(args, i, options)
            if flag in self.multi_value_options:
                while i < len(args) and not args[i].startswith("-"):
                    i += 1
            if flag in aliases:
                out[aliases[flag]] = value
        return out


def _option_value(args: list[str], i: int, options: set) -> tuple[str | None, str | None, int]:
    """(flag, value, next index) for the token at ``i``; flag None when it is no value option."""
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
    """``escape_hatch:`` (one mapping or a list of them) as a tuple, in declaration order."""
    items = [raw] if isinstance(raw, dict) else list(raw or ())
    return tuple(EscapeHatch(
        param=i["param"], style=i["style"], program=str(i.get("program") or "").strip(),
        value_options=tuple(i.get("value_options") or ()),
        aliases=tuple((i.get("aliases") or {}).items()),
        not_keys=tuple(i.get("not_keys") or ()),
        splits=tuple((k, tuple(v)) for k, v in (i.get("splits") or {}).items()),
        conflicts=tuple(i.get("conflicts") or ()),
        conflict_patterns=tuple(i.get("conflict_patterns") or ()),
        file_keys=tuple(i.get("file_keys") or ()),
        program_keys=tuple(i.get("program_keys") or ()),
        multi_value_options=tuple(i.get("multi_value_options") or ())) for i in items)


@dataclass(frozen=True, slots=True)
class ModDefinitions:
    """Where variable modification definitions are read from (``modifications.definitions``)."""
    param: str
    kind: str                # entries (';'-separated) | flag (a definition when truthy) | value
    inline: str = ""         # the definition a flag stands for, as the run record lists it


@dataclass(frozen=True, slots=True)
class Modifications:
    """What a run records about modifications and which hints the settings get."""
    params: tuple[str, ...]
    limit_param: str = ""
    engine_default_limit: int | None = None
    definitions: tuple[ModDefinitions, ...] = ()
    record_key: str = "definition"           # definition | name: how a configured one is listed
    record_limit: int | None = None
    localization: tuple[str, str] | None = None            # (when param, the table param it needs)
    tables: tuple[tuple[str, str], ...] = ()               # (param, variable|fixed|local)
    builtin_definitions: tuple[tuple[str, dict[str, Any]], ...] = ()
    files: tuple[str, ...] = ()
    evidence: str = "none"                  # hook: the engine log confirms what ran

    def builtin(self, value: Any) -> dict[str, Any] | None:
        return dict(self.builtin_definitions).get(value) if isinstance(value, str) else None


def modifications(raw: dict[str, Any] | None) -> Modifications | None:
    if not raw:
        return None
    record = raw.get("record") or {}
    loc = raw.get("localization")
    return Modifications(
        params=tuple(raw["params"]), limit_param=str(raw.get("limit_param") or ""),
        engine_default_limit=raw.get("engine_default_limit"),
        definitions=tuple(ModDefinitions(d["param"], d["as"], str(d.get("inline") or ""))
                          for d in raw.get("definitions") or ()),
        record_key=str(record.get("key") or "definition"), record_limit=record.get("limit"),
        localization=(loc["when"], loc["file"]) if loc else None,
        tables=tuple((t["param"], t["role"]) for t in raw.get("tables") or ()),
        builtin_definitions=tuple((k, dict(v)) for k, v in (raw.get("builtin_definitions") or {}).items()),
        files=tuple(raw.get("files") or ()), evidence=str(raw.get("evidence") or "none"))
