"""Shared toolpack declaration builders, static validation, and user/workspace pack entry points.

Builtin, user, and workspace tool packs all use the versioned suite layout
``<root>/<suite>/<version>/{suite.yml, tools/<tool>/meta.yml}`` and are loaded
by :mod:`topdown_agent.service.packs`. Suite scanning, legacy ``tool.yaml``
rejection, and admission checks for unreviewed user packs (under the registry's
``toolpacks/``) and workspace drafts (under ``<workspace>/.msryzen/toolpacks/``)
live in :mod:`topdown_agent.service.packs.user_scan`; neither may carry hooks.py.

This module stays a LEAF (importing stdlib, ``yaml`` and ``.models`` only at
module load time) so it never introduces a ``.specs`` or ``service -> runtime``
import cycle (guarded by ``tests/runtime/test_service_import_is_standalone.py``).

Every failure is raised at import time (``ToolpackError``) with the offending
manifest's absolute path. A toolpack that silently fails to load would
surface much later and far from its cause when a step validates or runs.
"""
from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import ntpath
import os
import posixpath
import re
import shutil
import sys
from pathlib import Path, PurePath
from typing import Any

from topdown_agent.path_bounds import is_within
from topdown_agent.platform_layer import foreign_absolute
from topdown_agent.workspace.layout import TOOLPACK_DRAFTS_DIR as WORKSPACE_SUBDIR

from .declarative import (
    MultiDeclarationError,
    bound_static_errors,
    format_static_errors,
)
from .models import ParamDef

#: The drafts folder as path components; a draft sits one level below them.
_DRAFT_PARTS = PurePath(WORKSPACE_SUBDIR).parts


_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
LEGACY_PACK_FORMAT = "LEGACY_PACK_FORMAT"
SUITE_FILENAME = "suite.yml"
META_FILENAME = "meta.yml"

_MAX_CORE_PARAMS = 25

_PARAM_TYPES = frozenset({"str", "int", "float", "bool", "enum", "str_list"})
_PARAM_EFFECTS = frozenset({"result", "resource", "output_format", ""})
_PARAM_KEYS = frozenset(f.name for f in dataclasses.fields(ParamDef)) | {"primary", "deprecated"}


class ToolpackError(RuntimeError):
    """A toolpack directory is malformed. Raised at import time."""

    #: The Chinese text of messages that come in both languages, by the English one.
    zh: dict[str, str] = {}


class MultiToolpackError(ToolpackError):
    """Bounded aggregation of independent toolpack declaration/template errors."""

    def __init__(self, errors: Sequence[str], *, base_overflow: int = 0) -> None:
        kept, overflow = bound_static_errors(errors, base_overflow=base_overflow)
        self.errors: tuple[str, ...] = kept
        self.overflow: int = overflow
        super().__init__(format_static_errors(kept, overflow=overflow))


def _record_toolpack_error(errors: list[str], exc: Exception) -> int:
    if isinstance(exc, (MultiToolpackError, MultiDeclarationError)):
        errors.extend(exc.errors)
        return max(0, int(getattr(exc, "overflow", 0) or 0))
    errors.append(str(exc))
    return 0


def _raise_collected_toolpack_errors(errors: list[str], *, base_overflow: int = 0) -> None:
    if base_overflow > 0 or len(errors) > 1:
        raise MultiToolpackError(errors, base_overflow=base_overflow)
    if len(errors) == 1:
        raise ToolpackError(errors[0])


def _fail(manifest: Path, msg: str) -> None:
    raise ToolpackError(f"{manifest}: {msg}")


def _build_param(manifest: Path, raw: Any, index: int) -> ParamDef:
    if not isinstance(raw, dict):
        _fail(manifest, f"params[{index}] must be a mapping, got {type(raw).__name__}")
    unknown = set(raw) - _PARAM_KEYS
    if unknown:
        _fail(manifest, f"params[{index}] has unknown keys: {sorted(unknown)}")
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        _fail(manifest, f"params[{index}] needs a non-empty string name")
    ptype = raw.get("type")
    if ptype not in _PARAM_TYPES:
        _fail(manifest, f"param {name!r}: type must be one of {sorted(_PARAM_TYPES)}, got {ptype!r}")

    kwargs: dict[str, Any] = {"name": name, "type": ptype}
    # `default` is deliberately read with a sentinel: an explicit `default: ""`
    # must survive as the empty string. Collapsing it to None would drop
    # `"default": ""` from the generated JSON Schema and trip the drift tests.
    if "default" in raw:
        default = raw["default"]
        kwargs["default"] = tuple(default) if isinstance(default, list) else default
    for key in ("required", "description", "exclusive_min"):
        if key in raw:
            kwargs[key] = raw[key]
    if "effect" in raw:
        if raw["effect"] not in _PARAM_EFFECTS:
            _fail(manifest, f"param {name!r}: effect must be one of {sorted(_PARAM_EFFECTS)}, got {raw['effect']!r}")
        kwargs["effect"] = raw["effect"]
    # min/max are passed through as authored: specs.py writes ints for some
    # bounds, and coercing to float would change comparison behaviour.
    for key in ("min_value", "max_value"):
        if key in raw:
            kwargs[key] = raw[key]
    if "enum_values" in raw:
        values = raw["enum_values"]
        if not isinstance(values, list) or not values:
            _fail(manifest, f"param {name!r}: enum_values must be a non-empty list")
        kwargs["enum_values"] = tuple(values)
    if ptype == "enum" and "enum_values" not in kwargs:
        _fail(manifest, f"param {name!r}: type 'enum' requires enum_values")
    return ParamDef(**kwargs)


# Manifest spelling -> dataclass field: `from` and `as` are Python keywords.
_IO_KEY_ALIASES = {"from": "from_", "as": "as_"}


def _build_io(manifest: Path, key: str, raw: Any) -> tuple:
    """Manifest `inputs:` / `outputs:` -> InputRole / OutputDecl (design §5.1)."""
    # Lazy, as in declarative.input_roles: specs is mid-import when the repo
    # packs register, and both classes are defined at its top.
    from .specs import InputRole, OutputDecl
    from .packs.schema_common import is_validate_only_slot
    cls = InputRole if key == "inputs" else OutputDecl
    names = {f.name for f in dataclasses.fields(cls)}
    if not isinstance(raw, list):
        _fail(manifest, f"{key} must be a list, got {type(raw).__name__}")
    out = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            _fail(manifest, f"{key}[{i}] must be a mapping, got {type(item).__name__}")
        if cls is InputRole and is_validate_only_slot(item):
            continue
        kw = {_IO_KEY_ALIASES.get(k, k): v for k, v in item.items() if not (cls is InputRole and k == "validate_only")}
        unknown = set(kw) - names
        if unknown:
            _fail(manifest, f"{key}[{i}] has unknown keys: {sorted(unknown)}")
        if cls is InputRole:
            kw["extensions"] = tuple(kw.get("extensions") or ())
            kw["checks"] = tuple(kw.get("checks") or ())
            kw["reject_types"] = tuple(kw.get("reject_types") or ())
            if kw.get("derive"):
                from .packs.fields import parent_input
                kw["derive"] = parent_input(kw["derive"])
            if kw.get("stage_as") is not None:
                from .declarative import DeclarationError, check_output_name
                try:
                    check_output_name(re.sub(r"\{stem:\w+\}", "stem", str(kw["stage_as"])), f"{key}[{i}].stage_as")
                except DeclarationError as exc:
                    _fail(manifest, str(exc))
        try:
            out.append(cls(**kw))
        except TypeError as exc:
            _fail(manifest, f"{key}[{i}]: {exc}")
    return tuple(out)


def _suffixes_of(pattern: str) -> list[str]:
    """Every tail a glob could match: `*.pep.xml` -> ['.pep.xml', '.xml']."""
    parts = str(pattern).rsplit("/", 1)[-1].lstrip("*").split(".")
    return ["." + ".".join(parts[i:]) for i in range(1, len(parts))]


def _type_hint(table: dict, extensions) -> str:
    """The types worth suggesting, narrowed by extension when that is possible.

    Measured: `*.pep.xml` narrows 45 types to 3, `*_out.fasta` to 2, `*.mzML`
    to 1 — and `*_fileinfo.txt` to `annotation_tsv, maxquant_txt`, which says
    "nothing here fits plain text" far faster than guessing does. A pattern no
    extension covers gets the full list instead of nothing; a shorter wrong
    answer is worse than a long right one.
    """
    wanted = {e.lower() for e in extensions}
    near = sorted(k for k, v in table.items()
                  if any(e.lower() in wanted for e in v.extensions))
    if near:
        return ("Types matching that extension: "
                + ", ".join(f"{k} ({'/'.join(table[k].extensions)})" for k in near))
    roots = sorted(k for k in table if "." not in k)
    return f"No type covers that extension. All base types: {roots}"


def _check_types(manifest: Path, kwargs: dict) -> None:
    """Every artifact type a manifest names must exist in the type table.

    The list of valid ids lives in `packs/_formats/types.yaml` and is easy for
    an agent to miss (`artifact_types` is not always repeated in skill docs).
    So a pack drafting `type: txt` used to be told only that `txt` is unknown —
    it then tried `text`, was refused again, and finally copied a value from an
    existing declaration. Naming the candidates turns three round trips into one.
    """
    from .artifact_types import load
    table = load()
    named = [(f"inputs[{s.role}]", s.type, getattr(s, "extensions", ()))
             for s in kwargs.get("inputs", ())]
    named += [(f"inputs[{s.role}].reject_types", rt, getattr(s, "extensions", ()))
              for s in kwargs.get("inputs", ())
              for rt in (getattr(s, "reject_types", ()) or ())]
    named += [(f"outputs[{o.pattern}]", o.type, _suffixes_of(o.pattern))
              for o in kwargs.get("outputs", ())]
    named += [(f"contract.facts.{k}", ot, ())
              for k, c in kwargs.get("facts", {}).items() if c.get("kind") != "input_spectra"
              for ot in (c.get("output_type") if isinstance(c.get("output_type"), list) else [c.get("output_type")])]
    errors: list[str] = []
    for where, type_id, extensions in named:
        if type_id not in table:
            errors.append(f"{manifest}: {where} names unknown artifact type {type_id!r}. "
                          f"{_type_hint(table, extensions)}")
    _raise_collected_toolpack_errors(errors)


def _check_positional_contract(manifest: Path, kwargs: dict) -> None:
    roles = kwargs.get("positional_roles", ())
    if not roles:
        return
    from .binding import _group_of

    slots = kwargs.get("inputs", ())
    groups = _group_of(slots)
    if not slots or any(groups[s.role] not in roles for s in slots
                        if not (s.as_ or "").startswith("param:")):
        _fail(manifest, "positional_roles must cover every file input role")
    optional_seen = False
    for index, role in enumerate(roles):
        members = [s for s in slots if groups[s.role] == role]
        if not members or any(not s.extensions or any(
                not isinstance(ext, str) or not ext.startswith(".") for ext in s.extensions)
                or (s.as_ or "").startswith("param:") for s in members):
            _fail(manifest, f"positional role {role} needs file slots with extensions")
        if any(s.multiple for s in members) and index != len(roles) - 1:
            _fail(manifest, f"positional role {role} can take multiple files only at the end")
        if all(not s.required for s in members):
            optional_seen = True
        elif optional_seen:
            _fail(manifest, "positional required roles must precede optional roles")


def _resolve_binary(manifest: Path, value: str) -> str:
    """Where `default_binary` points, with a program the pack ships resolved.

    Registration copies the pack into the registry and deletes the workspace
    draft (`user_packs.install`, then `_remove_draft`), so a pack that named
    its own program by absolute path ended up pointing at the directory
    registration had just removed: the tool registered, reported
    `available: true` while the draft still existed, and later conversations
    failed to find the program. Naming it relatively was no help — nothing
    resolved that either. Both ways were dead ends, so a pack had no way at
    all to name a program it ships. `config.template` already resolves against
    the pack directory; this gives the manifest's other path field the same
    treatment.

    Three shapes, deliberately not two:

    * absolute — a deployment path (`/opt/tool/bin`), used as written. That
      includes a POSIX absolute path read on Windows, where it is not absolute
      (`platform_layer.foreign_absolute`): it names a program for another
      platform, so the pack loads and `pack_check` reports the tool as not
      available here. Resolving it against the pack would instead raise, and
      this runs while `specs` is being imported;
    * written as a path (`./comet`, `bin/comet`) — it says "in this pack", so
      it resolves there and a miss is an error. Falling back to PATH would
      turn a typo into a different program;
    * a bare name — a PATH lookup (e.g. `java`) unless this pack ships a
      file by that name.
    """
    pack = manifest.parent
    if ".." in re.split(r"[\\/]", value):
        _fail(
            manifest,
            f"default_binary {value!r} must be a file inside the toolpack or an explicit path without '..'",
        )
    if Path(value).is_absolute() or foreign_absolute(value):
        return value
    if "/" in value:
        src = (pack / value).resolve()
        if pack.resolve() not in src.parents or not src.is_file():
            _fail(manifest, f"default_binary {value!r} must be a file inside the toolpack")
        if not os.access(src, os.X_OK):
            _fail(manifest, f"default_binary {value!r} is not executable")
        return str(src)
    src = pack / value
    if not os.path.lexists(src):
        return value
    if not is_within(pack, src):
        _fail(manifest, f"default_binary {value!r} must be a file inside the toolpack")
    resolved = src.resolve()
    if not resolved.is_file():
        if src.is_symlink():
            _fail(manifest, f"default_binary {value!r} must be a file inside the toolpack")
        return value
    if not os.access(resolved, os.X_OK):
        # Quietly going to PATH here would run a DIFFERENT program from the
        # file sitting in the pack under exactly that name.
        _fail(manifest, f"default_binary {value!r} names a file in the toolpack "
                        f"that is not executable")
    return str(resolved)


def _check_slots_are_reachable(manifest: Path, data: dict) -> None:
    """Every `command.inputs` slot must be visible in `supported_input_extensions`.

    Those two lists answer different questions — a slot says what this argument
    accepts, the top-level list says what the workflow layer may hand this tool
    — and nothing used to compare them. A registered Comet declared spectra at
    the top and a `database` slot taking `.fasta/.fa/.fas`; the preflight binds
    by the top-level list, so `workflow.fasta -> database` was refused as
    "comet does not accept workflow.fasta", the agent rebound the database to
    the spectra source instead, preflight passed, and the run died at submit
    with "needs input(s) for ['database']". The declaration was already
    self-contradictory at registration time and nothing said so.

    The test is "at least one", not "subset", and that difference is load
    bearing: a database pack may list only `.fasta` at the top while
    its slot also takes `.fa/.fas`, and says in a comment that it means to —
    a subset rule would reject a pack that ships and works today.
    """
    cmd = data.get("command")
    slots = cmd.get("inputs") if isinstance(cmd, dict) else None
    if not isinstance(slots, list):
        return          # adapter / hooks packs declare their inputs elsewhere
    top = {e.lower() for e in data["supported_input_extensions"] if isinstance(e, str)}
    for slot in slots:
        if not isinstance(slot, dict):
            continue
        exts = {str(e).lower() for e in (slot.get("extensions") or [])}
        if exts and not (exts & top):
            _fail(manifest,
                  f"command.inputs slot {slot.get('role')!r} accepts {sorted(exts)}, "
                  f"none of which appear in supported_input_extensions "
                  f"{sorted(top)}. The workflow layer offers inputs by that "
                  f"list, so this slot could never be filled — add at least one "
                  f"of the slot's extensions to it")


#: `runtime:` values. "" is the default (nothing beyond the program itself).
_RUNTIMES = frozenset({"", "wine"})
_WINE_NAMES = frozenset({"wine", "wine64", "wine-stable", "wine-development",
                         "wineloader", "wine-preloader"})
_PYTHON_NAME = re.compile(r"python[0-9.]*")
_PRODUCT_PYTHON = re.compile(r"python(?:3(?:\.\d+)?)?(?:\.exe)?", re.IGNORECASE)  # never python2
#: Files that only their own runtime starts: handed to another one, they fail.
_RUNTIME_FILES = frozenset({".py", ".jar", ".exe", ".sh", ".pl", ".r", ".rb", ".js", ".dll"})
_SHAPES = (
    "Shapes that work: a jar — `default_binary: java`, steps args "
    "[binary, \"const:-jar\", \"pack:bin/tool.jar\", ...]; a Python script — "
    "`default_binary: python3`, args [binary, \"script:scripts/run.py\", ...]; a Windows "
    "program — `default_binary: wine`, args [binary, \"pack:bin/tool.exe\", ...] (or "
    "`launcher: wine` with `default_binary: <tool>.exe`); a Linux program — name it in "
    "`default_binary` itself.")


def runtime_kind(program: str | None) -> str | None:
    """"java", "python" or "wine" when `program` names that runtime's launcher, else None."""
    if not program:
        return None
    name = os.path.basename(str(program)).lower()
    if name.endswith(".exe"):
        name = name[:-4]            # java.exe / python.exe on Windows
    if name in _WINE_NAMES:
        return "wine"
    if name in ("java", "javaw"):
        return "java"
    if _PYTHON_NAME.fullmatch(name):
        return "python"
    return None


def is_bare_command(prog: str) -> bool:
    """Return True iff ``prog`` is a bare command name with no path separators or drive prefix."""
    return bool(prog) and prog not in (".", "..") and "/" not in prog and "\\" not in prog and ":" not in prog


def resolve_bare_program(prog: str) -> str | None:
    """Resolve a bare command name. Bare Python names bind only to the product interpreter:
    a PATH python lacks the packages pack scripts import."""
    if not is_bare_command(prog):
        return None
    if _PRODUCT_PYTHON.fullmatch(os.path.basename(prog)):
        exe = sys.executable
        return exe if exe and os.path.isfile(exe) else None
    return shutil.which(prog)


def bind_bare_program(prog: str) -> str:
    """Bind bare Python command names to the product interpreter, leaving others unchanged."""
    return (resolve_bare_program(prog) or prog) if _PRODUCT_PYTHON.fullmatch(os.path.basename(prog)) else prog


def _first_args(data: dict) -> list[str] | None:
    """The first step's pieces of an `adapter: {kind: steps}` pack, else None."""
    adapter = data.get("adapter")
    if not isinstance(adapter, dict) or adapter.get("kind") != "steps":
        return None
    steps = adapter.get("steps")
    if not (isinstance(steps, list) and steps and isinstance(steps[0], dict)
            and isinstance(steps[0].get("args"), list)):
        return None
    return [str(p) for p in steps[0]["args"]]


def _format_step_piece(piece: str, binary: str) -> str:
    if piece == "binary":
        return binary
    if piece.startswith("const:"):
        return piece[6:]
    head, sep, rest = piece.partition(":")
    if not sep:
        return piece
    if head == "switch":
        flag, eq, name = rest.partition("=")
        if flag and eq and name:
            return f"[{flag}?{name}]"
    elif head in ("flag", "opt", "present"):
        flag, eq, typed = rest.partition("=")
        typ, colon, name = typed.partition(":")
        if flag and eq and colon and name:
            rendered = f"{flag} <{name}:{typ}>"
            return rendered if head == "flag" else f"[{rendered}]"
    return piece


def _invocation(data: dict, binary: str) -> tuple[str, ...]:
    """How the command line starts: expand binary/const and disambiguate typed pieces."""
    launcher = data.get("launcher")
    head = (str(launcher),) if launcher else ()
    args = _first_args(data)
    if args is None:
        return (*head, binary)
    return (*head, *(_format_step_piece(p, binary) for p in args))


def _declared_input_names(data: dict) -> list[str]:
    """Return declared input slot/group names from adapter or command in order."""
    adapter = data.get("adapter")
    cmd = data.get("command")
    if isinstance(adapter, dict):
        kind = adapter.get("kind")
        raw = adapter.get("inputs")
        if kind == "steps":
            return [str(k) for k in raw] if isinstance(raw, dict) else []
        if kind in ("argv", "config_file"):
            return [s["role"] for s in (raw or []) if isinstance(s, dict) and isinstance(s.get("role"), str)]
        return []
    if isinstance(cmd, dict):
        return [s["role"] for s in (cmd.get("inputs") or [])
                if isinstance(s, dict) and isinstance(s.get("role"), str)]
    return []


def _staged_input_roles(data: dict, declared_inputs: list[str] | None = None) -> set[str]:
    """Return input roles implicitly consumed via staging sidecar directives."""
    if not isinstance(data, dict):
        return set()
    declared = _declared_input_names(data) if declared_inputs is None else declared_inputs
    staging_cfg = data.get("staging") if isinstance(data.get("staging"), dict) else {}
    if (staging_cfg.get("copy_reason") or data.get("copy_reason")) == "writes_beside_inputs":
        return set(declared)
    staged: set[str] = set()
    top_inputs = data.get("inputs")
    if isinstance(top_inputs, list):
        for i, item in enumerate(top_inputs):
            if not isinstance(item, dict) or not item.get("stage_as"):
                continue
            named = [item.get(k) for k in ("role", "name", "from")
                     if isinstance(item.get(k), str) and item.get(k)]
            if named:
                staged.update(named)
            elif len(top_inputs) == len(declared) and i < len(declared):
                staged.add(declared[i])
    for carrier in (data.get("command"), data.get("adapter")):
        if not isinstance(carrier, dict):
            continue
        raw = carrier.get("inputs")
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and item.get("stage_as") and isinstance(item.get("role"), str):
                    staged.add(item["role"])
        elif isinstance(raw, dict):
            for g, conf in raw.items():
                if isinstance(conf, dict) and conf.get("stage_as"):
                    staged.add(str(g))
    idxs = data.get("staged_input_indexes")
    if isinstance(idxs, list):
        for idx in idxs:
            if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(declared):
                staged.add(declared[idx])
    return staged


def dangling_declarations(manifest: Path | str, data: dict) -> tuple[list[str], list[str]]:
    """Return ``(dangling_params, dangling_inputs)`` declared but never referenced."""
    if not isinstance(data, dict):
        return [], []
    declared_params = [
        raw["name"] for raw in (data.get("params") or [])
        if isinstance(raw, dict) and isinstance(raw.get("name"), str) and raw.get("deprecated") is not True
    ]
    adapter = data.get("adapter")
    cmd = data.get("command")
    if isinstance(adapter, dict):
        kind = adapter.get("kind")
        if kind == "steps":
            from .executors import steps as _steps
            used_params, used_inputs = _steps.referenced_declarations(adapter)
            declared_inputs = _declared_input_names(data)
        elif kind in ("argv", "config_file"):
            from .executors import argv as _argv
            used_params, used_inputs = _argv.referenced_declarations(
                adapter, declared_params=declared_params)
            declared_inputs = _declared_input_names(data)
        else:
            return [], []
    elif isinstance(cmd, dict):
        from .executors import argv as _argv
        used_params, used_inputs = _argv.referenced_declarations(
            cmd, declared_params=declared_params)
        declared_inputs = _declared_input_names(data)
    else:
        return [], []
    del manifest
    used_inputs = set(used_inputs) | _staged_input_roles(data, declared_inputs)
    dangling_params = [p for p in declared_params if p not in used_params]
    dangling_inputs = [g for g in declared_inputs if g not in used_inputs]
    return dangling_params, dangling_inputs


def dangling_messages(manifest: Path | str, dangling_params: list[str],
                      dangling_inputs: list[str]) -> tuple[str, str]:
    """Bilingual (zh, en) diagnostics naming dangling params/inputs and how to fix."""
    zh_bits: list[str] = []
    en_bits: list[str] = []
    if dangling_params:
        names = ", ".join(repr(p) for p in dangling_params)
        zh_bits.append(
            f"在 manifest params 中声明了参数 {names}，但在调用/配置映射"
            f"（steps / command.config.fields / command.argv_params）中从未被引用；"
            f"请将该参数绑定到步骤参数/配置字段中，或删除未使用的参数声明")
        en_bits.append(
            f"param(s) {names} declared in `params:` are never referenced in the "
            f"invocation or config (`steps` / `command.config.fields` / `command.argv_params`); "
            f"bind them where the tool consumes them or remove the unused declaration(s)")
    if dangling_inputs:
        names = ", ".join(repr(g) for g in dangling_inputs)
        zh_bits.append(
            f"在 inputs 中声明了输入组/槽位 {names}，但在调用/准备/配置映射"
            f"（steps / prepare / command.config.fields）中从未被引用；"
            f"请通过 `input:{dangling_inputs[0]}`/`inputs:`/`prepare` 绑定，或删除未使用的输入声明")
        en_bits.append(
            f"input(s) {names} declared in `inputs:` are never referenced in "
            f"`steps` / `prepare` / `command.config.fields`; bind them where consumed or remove "
            f"the unused input declaration(s)")
    return "；".join(zh_bits), f"{manifest}: " + "; ".join(en_bits)


def file_kind(path: str | None) -> str | None:
    """'elf' or 'pe' by the first bytes of a regular file; None when unreadable or neither."""
    if not path or not os.path.isabs(path) or not os.path.isfile(path):
        return None     # a pipe or a device would block the open, or hand back no header
    try:
        with open(path, "rb") as fh:
            head = fh.read(4)
    except OSError:
        return None
    if head == b"\x7fELF":
        return "elf"
    return "pe" if head[:2] == b"MZ" else None


def _visible_kind(path: str) -> str | None:
    """`file_kind`, but never for a file in a location the sandbox keeps hidden: the
    answer would tell a pack's author what is there."""
    from .toolsandbox import _protected, _within
    real = os.path.realpath(path)
    if any(_within(real, d) or _within(d, real) for d in _protected()):
        return None
    return file_kind(real)


def _target(kind: str, rest: list[str]) -> tuple[str, str | None] | None:
    """What the runtime is handed to start: ("jar", piece) after `-jar`, ("file", piece),
    ("inline", None) for `python -m/-c`; None when a piece the loader cannot read
    (an input, a param) comes first."""
    i = 0
    while i < len(rest):
        head, _, val = rest[i].partition(":")
        if head not in ("const", "script", "pack"):
            return None
        if head == "const" and val.startswith("-"):
            if kind == "java" and val == "-jar":
                return ("jar", rest[i + 1] if i + 1 < len(rest) else None)
            if kind == "python" and val in ("-m", "-c"):
                return ("inline", None)
            takes_value = ((kind == "java" and val in ("-cp", "-classpath", "--class-path"))
                           or (kind == "python" and val in ("-W", "-X")))
            i += 2 if takes_value else 1
            continue
        return ("file", rest[i])
    return None


def _check_runtime_fits(manifest: Path, data: dict, binary: str) -> None:
    """Refuse a runtime handed a program it cannot start (java given a .py, wine a .py or
    a Linux program), and a Windows program named without wine. Measured in one
    integration round: all three shapes loaded, registered and failed at their first run."""
    launcher = data.get("launcher")
    if launcher:
        program, rest = str(launcher), [f"const:{binary}"]
    else:
        args = _first_args(data)
        if args and args[0] != "binary":
            program, rest = (args[0][6:] if args[0].startswith("const:") else args[0]), args[1:]
        else:
            program, rest = binary, (args[1:] if args else [])
    kind = runtime_kind(program)
    name = os.path.basename(program)

    def where(piece: str) -> str:
        if piece.startswith("script:"):
            return str((manifest.parent / piece[7:]).resolve())
        if piece.startswith("pack:"):
            return str((manifest.parent / piece[5:]).resolve())
        return piece[6:] if piece.startswith("const:") else piece

    def refuse(target: str, why: str) -> None:
        _fail(manifest, f"`{name}` cannot start {os.path.basename(target)}: {why}. {_SHAPES}")

    if kind is None:
        if program.lower().endswith(".exe") and _visible_kind(where(program)) == "pe":
            _fail(manifest, f"{name} is a Windows program: run it through wine "
                            f"(`launcher: wine`, or `default_binary: wine` with the .exe as its "
                            f"first argument). {_SHAPES}")
        return
    got = _target(kind, rest)
    if got is None or got[0] == "inline":
        return
    shape, piece = got
    if piece is None:
        return
    target = where(piece)
    suffix = Path(target).suffix.lower()
    if kind == "java":
        if shape == "jar":
            if piece.partition(":")[0] in ("const", "script", "pack") and suffix != ".jar":
                refuse(target, "the file after -jar must be a .jar")
        elif suffix == ".jar":
            refuse(target, "java starts a jar only with \"const:-jar\" before it")
        elif suffix in _RUNTIME_FILES or "/" in target:
            refuse(target, "java starts a .jar (after -jar) or a class name, not this file")
    elif kind == "python":
        if suffix in _RUNTIME_FILES - {".py"}:
            refuse(target, "python runs a .py script, not this file")
    elif kind == "wine":
        if suffix != ".exe":
            if suffix in _RUNTIME_FILES or piece.startswith("script:"):
                refuse(target, "wine runs a Windows .exe, not this file")
        elif _visible_kind(target) == "elf":
            refuse(target, "it is a Linux program (ELF), not a Windows one — wine starts it "
                           "detached and exits at once, and the sandbox ends with it, so it "
                           "is killed before it reads its input. Name it in `default_binary` "
                           "itself and run it directly")


_PARAM_STYLES_ZH = "openms 写成 `-x v`、gnu 写成 `--x v`、equals 写成 `--x=v`"
_PARAM_STYLES_EN = "openms writes `-x v`, gnu writes `--x v`, equals writes `--x=v`"


def _is_draft_path(
    value: str, inside: str, roots: Sequence[Path], *, windows: bool | None = None,
) -> bool:
    win = (os.name == "nt") if windows is None else windows
    mod = ntpath if win else posixpath
    if not (mod.isabs(value) or value.startswith("/")):
        return False
    norm = mod.normpath(value).replace("\\", "/")
    norm_cmp = (norm + "/").lower() if win else norm + "/"
    inside_cmp = inside.lower() if win else inside
    return any(is_within(r, value) for r in roots) or inside_cmp in norm_cmp


def _draft_roots_and_inside(src_resolved: Path) -> tuple[list[Path], str]:
    roots = [src_resolved]
    parts, draft_len, draft_suite = src_resolved.parts, len(_DRAFT_PARTS), src_resolved.name
    for idx in range(len(parts) - draft_len):
        if parts[idx:idx + draft_len] == _DRAFT_PARTS:
            roots.append(Path(*parts[:idx]))
            if idx + draft_len < len(parts):
                draft_suite = parts[idx + draft_len]
                roots.append(Path(*parts[:idx + draft_len + 1]))
            break
    return roots, f"/{WORKSPACE_SUBDIR}/{draft_suite}/".replace("\\", "/")


def carrier_problems(src: Path, data: dict[str, Any]) -> list[tuple[str, str]]:
    """Shared bilingual (zh, en) static carrier, template and draft-path checks."""
    from . import declarative

    if not isinstance(data, dict):
        return []
    src_resolved = src.resolve()
    out: list[tuple[str, str]] = []
    roots, inside = _draft_roots_and_inside(src_resolved)

    def names_draft(value: str) -> bool:
        return _is_draft_path(value, inside, roots)

    found: list[tuple[str, str]] = []
    adapter = data.get("adapter")
    for st in (adapter.get("steps") or []) if isinstance(adapter, dict) else []:
        for piece in (st.get("args") or []) if isinstance(st, dict) else []:
            if isinstance(piece, str) and piece.startswith("const:") and names_draft(piece[6:]):
                found.append((piece[6:], "steps"))
    cmd = data.get("command")
    cfg = cmd.get("config") if isinstance(cmd, dict) else None
    for f in (cfg.get("fields") or []) if isinstance(cfg, dict) else []:
        raw = str(f.get("from", "")) if isinstance(f, dict) else ""
        if raw.startswith("const:") and names_draft(raw[6:]):
            found.append((raw[6:], "config"))
    for value, where in found:
        out.append((
            f"{where} 里的路径 {value} 指向工作区里的草稿目录：注册会把整个包复制走、"
            f"随后删掉草稿，注册后这条路径就不存在了。包自带的文件写成 `pack:<包内相对路径>`，"
            f"例如 `pack:bin/{Path(value).name}`，它会展开成包当前所在目录里的文件，包搬到哪里都对。",
            f"the path {value} in {where} points into the workspace draft: registration "
            f"copies the pack away and then deletes the draft, so after that this path no "
            f"longer exists. Name a file the pack ships as `pack:<path inside the pack>`, for "
            f"example `pack:bin/{Path(value).name}`; it expands to the file in the directory "
            f"the pack is loaded from, so it follows the pack.",
        ))
    binary = str(data.get("default_binary") or "")
    if names_draft(binary):
        out.append((
            f"default_binary {binary} 指向工作区里的草稿目录，注册后这个目录就被删了。"
            f"程序由包自带时写包内相对路径，如 `bin/{Path(binary).name}`。",
            f"default_binary {binary} points into the workspace draft, which registration "
            f"deletes. A program the pack ships is named relative to the pack, for example "
            f"`bin/{Path(binary).name}`.",
        ))

    if not isinstance(cmd, dict):
        ad = data.get("adapter")
        cmd = ad if isinstance(ad, dict) and ad.get("kind") == "config_file" else None
    if not isinstance(cmd, dict):
        return out
    params = [p for p in (data.get("params") or []) if isinstance(p, dict)]
    sticky = declarative.sticky_param_flags(cmd, params)
    if sticky:
        out.append((
            f"参数 {'、'.join(sticky)} 要求值紧贴开关、中间既无空格也无等号，"
            f"命令声明表达不了：param_style 三种取值没有一种能写出这种形式"
            f"（{_PARAM_STYLES_ZH}），声明哪一种都一样跑不通。"
            f"改用 steps 执行载体，把它写成固定片段（例如 `const:-Xmx8G`）。",
            f"param(s) {', '.join(sticky)} need their value flush against the flag, with "
            f"no space and no equals sign, and a `command:` declaration cannot write that: "
            f"none of the param styles produces it ({_PARAM_STYLES_EN}), so declaring one "
            f"does not help. Declare the tool through the steps carrier instead, with the "
            f"option as a fixed piece (for example `const:-Xmx8G`).",
        ))
    missing_template, missing_keys = declarative.template_problems(cmd, src_resolved)
    cfg = cmd.get("config") or {}
    if missing_template is not None:
        out.append((
            f"配置模板 {missing_template} 不是工具包里的文件",
            f"config template {missing_template!r} is not a file inside the tool pack",
        ))
    if missing_keys and declarative.template_is_xml(cfg, src_resolved, missing_keys):
        out.append((
            "配置模板是 XML；默认模板只匹配 `key = value` 行。请使用 `format: xml` 和声明的占位符。",
            "config template is XML; the default template renderer matches only key = value "
            "lines. Use format: xml with declared placeholders.",
        ))
    elif missing_keys and cfg.get("format") in ("xml", "text"):
        out.append((
            f"配置模板中没有这些已声明的占位符：{'、'.join(missing_keys)}",
            f"config templates have no placeholder for: {', '.join(missing_keys)}",
        ))
    elif missing_keys:
        out.append((
            f"配置模板里没有这些键：{'、'.join(missing_keys)}——"
            f"command.config.fields 里声明的键必须在模板里存在。模板没有的键不会被追加"
            f"（那等于把设置写到工具不读的地方而运行还报成功），这个错原本要到第一次"
            f"真跑才会出现。",
            f"the config template has no line for: {', '.join(missing_keys)}. Every key in "
            f"command.config.fields must exist in the template: a key the template does not "
            f"carry is never appended (that would write the setting where the tool does not "
            f"read it while the run reports success), and this error otherwise waits for the "
            f"first real run.",
        ))
    return out


def legacy_pack_error(path: Path) -> tuple[str, str]:
    from .packs import user_scan
    return user_scan.legacy_pack_error(path)


def _suite_tool_names(suite_dir: Path) -> list[str]:
    from .packs import user_scan
    return user_scan._suite_tool_names(suite_dir)


def resolve_suite_dir(src: Path) -> tuple[Path | None, str | None, str | None]:
    from .packs import user_scan
    return user_scan.resolve_suite_dir(src)


def has_draft_manifest(draft_dir: Path) -> bool:
    from .packs import user_scan
    return user_scan.has_draft_manifest(draft_dir)


def validate_draft_pack(pack_dir: Path, *, origin: str = "workspace") -> tuple[tuple[str, ...], int]:
    from .packs import user_scan
    return user_scan.validate_draft_pack(pack_dir, origin=origin)


def pack_suite_dir(spec: Any) -> Path | None:
    from .packs import user_scan
    return user_scan.pack_suite_dir(spec)


def pack_tool_dir(spec: Any) -> Path | None:
    from .packs import user_scan
    return user_scan.pack_tool_dir(spec)


def find_user_pack_dirs(packs_dir: Path | str, name: str) -> list[Path]:
    from .packs import user_scan
    return user_scan.find_user_pack_dirs(packs_dir, name)


def find_user_pack_dir(packs_dir: Path | str, name: str) -> Path | None:
    from .packs import user_scan
    return user_scan.find_user_pack_dir(packs_dir, name)


def list_pack_tool_names(packs_dir: Path | str, *, limit: int | None = None) -> list[str]:
    from .packs import user_scan
    return user_scan.list_pack_tool_names(packs_dir, limit=limit)


def load_unreviewed_suite(
    suite_dir: Path,
    *,
    root: Path,
    origin: str,
    strict: bool = False,
    allow_user_shadow: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    from .packs import user_scan
    return user_scan.load_unreviewed_suite(
        suite_dir, root=root, origin=origin, strict=strict, allow_user_shadow=allow_user_shadow,
    )


def is_registered_suite_dir(suite_dir: Path, *, origin: str) -> bool:
    from .packs import user_scan
    return user_scan.is_registered_suite_dir(suite_dir, origin=origin)


def scan_packs_root(
    root: Path,
    *,
    origin: str,
    allow_user_shadow: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    from .packs import user_scan
    return user_scan.scan_packs_root(root, origin=origin, allow_user_shadow=allow_user_shadow)


def load_workspace_pack(
    workspace: Path | str,
    name: str,
    *,
    allow_user_shadow: bool = False,
) -> Any | None:
    from .packs import user_scan
    return user_scan.load_workspace_pack(workspace, name, allow_user_shadow=allow_user_shadow)


def load_user_pack(packs_dir: Path | str, name: str) -> Any | None:
    from .packs import user_scan
    return user_scan.load_user_pack(packs_dir, name)


def python_file_violations(d: Path) -> tuple[list[str], list[str]]:
    from .packs import user_scan
    return user_scan.python_file_violations(d)


def smoke_workspace(work_root: Path):
    from .packs import user_scan
    return user_scan.smoke_workspace(work_root)

