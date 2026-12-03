"""Toolpacks a user registered or a workspace drafted (tool.yaml).

The tools that ship with the product are declared under ``service/tooldefs/``
and loaded by :mod:`topdown_agent.service.tooldefs`; this module reads the
packs that are not reviewed: a user pack under the registry's ``toolpacks/`` and a
draft under ``<workspace>/.msryzen/toolpacks/``. Neither may carry hooks.py.

This module is a LEAF, for the same reason as ``hookkit``: it may import
stdlib, ``yaml`` and ``.models`` only. It must NOT import ``.specs`` (which
would be circular) nor anything under ``topdown_agent.runtime`` or the
``topdown_agent.service`` package top level (which would add a
service->runtime edge and re-close the cycle debt-w2 broke; the guard is
``tests/runtime/test_service_import_is_standalone.py``). ``ToolSpec`` is therefore passed
in by the caller rather than imported — dependency inversion.

Every failure is raised at import time (``ToolpackError``) with the offending
manifest's absolute path. A toolpack that silently fails to load would
surface much later and far from its cause: as an orphaned
``schemas/tool-params/<name>.json`` in the cross-stack drift test.
"""
from __future__ import annotations

from . import bounded_walk

from collections.abc import Sequence
import dataclasses
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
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

CALLBACKS = ("build_command", "parse_progress", "validate_inputs")

_MAX_CORE_PARAMS = 25

_PARAM_TYPES = frozenset({"str", "int", "float", "bool", "enum", "str_list"})
_PARAM_EFFECTS = frozenset({"result", "resource", "output_format", ""})
_PARAM_KEYS = frozenset(f.name for f in dataclasses.fields(ParamDef)) | {"primary"}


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
    cls = InputRole if key == "inputs" else OutputDecl
    names = {f.name for f in dataclasses.fields(cls)}
    if not isinstance(raw, list):
        _fail(manifest, f"{key} must be a list, got {type(raw).__name__}")
    out = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            _fail(manifest, f"{key}[{i}] must be a mapping, got {type(item).__name__}")
        kw = {_IO_KEY_ALIASES.get(k, k): v for k, v in item.items()}
        unknown = set(kw) - names
        if unknown:
            _fail(manifest, f"{key}[{i}] has unknown keys: {sorted(unknown)}")
        if cls is InputRole:
            kw["extensions"] = tuple(kw.get("extensions") or ())
            kw["checks"] = tuple(kw.get("checks") or ())
            if kw.get("derive"):
                from .tooldefs.fields import parent_input
                kw["derive"] = parent_input(kw["derive"])
            if kw.get("stage_as") is not None:
                # The runner links the input into the run directory under
                # this name. `{stem:<role>}` is filled at run time and checked there.
                from .declarative import DeclarationError, check_output_name
                try:
                    check_output_name(
                        re.sub(r"\{stem:\w+\}", "stem", str(kw["stage_as"])),
                        f"{key}[{i}].stage_as")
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

    The list of valid ids lives in `schemas/artifact-types.yaml` and is easy for
    an agent to miss (`artifact_types` is not always repeated in skill docs).
    So a pack drafting `type: txt` used to be told only that `txt` is unknown —
    it then tried `text`, was refused again, and finally copied a value from an
    existing declaration. Naming the candidates turns three round trips into one.
    """
    from .artifact_types import load
    table = load()
    named = [(f"inputs[{s.role}]", s.type, getattr(s, "extensions", ()))
             for s in kwargs.get("inputs", ())]
    named += [(f"outputs[{o.pattern}]", o.type, _suffixes_of(o.pattern))
              for o in kwargs.get("outputs", ())]
    # A fact names no file, so there is no extension to narrow by.
    named += [(f"contract.facts.{k}", c.get("output_type"), ())
              for k, c in kwargs.get("facts", {}).items()
              if c.get("kind") != "input_spectra"]      # reads inputs: names no output type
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

    * absolute — a deployment path (`/opt/sage/sage`), used as written. That
      includes a POSIX absolute path read on Windows, where it is not absolute
      (`platform_layer.foreign_absolute`): it names a program for another
      platform, so the pack loads and `pack_check` reports the tool as not
      available here. Resolving it against the pack would instead raise, and
      this runs while `specs` is being imported;
    * written as a path (`./comet`, `bin/comet`) — it says "in this pack", so
      it resolves there and a miss is an error. Falling back to PATH would
      turn a typo into a different program;
    * a bare name — a PATH lookup (`java`, `easypqp`) unless this pack ships a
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
    bearing: `toolpacks/decoy-database` lists only `.fasta` at the top while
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
        if isinstance(raw, dict) and isinstance(raw.get("name"), str)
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


def carrier_problems(src: Path, data: dict[str, Any]) -> list[tuple[str, str]]:
    """Shared bilingual (zh, en) static carrier, template and draft-path checks."""
    from . import declarative

    if not isinstance(data, dict):
        return []
    src_resolved = src.resolve()
    out: list[tuple[str, str]] = []

    roots = [src_resolved]
    if src_resolved.parent.parts[-len(_DRAFT_PARTS):] == _DRAFT_PARTS:
        roots.append(src_resolved.parents[len(_DRAFT_PARTS)])
    inside = f"/{WORKSPACE_SUBDIR}/{src_resolved.name}/"

    def names_draft(value: str) -> bool:
        norm = os.path.normpath(value)
        return (os.path.isabs(value)
                and (any(is_within(r, value) for r in roots) or inside in norm + "/"))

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


def validate_draft_pack(pack_dir: Path, *, origin: str = "workspace") -> tuple[tuple[str, ...], int]:
    """Collect all static structural, declaration, template and carrier errors for a draft pack.

    Shared by ``registry.draft_view`` (via ``validate_workspace_drafts``) and
    ``user_packs.inspect`` so draft discovery and pre-registration checks surface
    the same complete diagnostic set (strictly bounded). The declaration itself is
    checked by ``tooldefs.load(strict=True)``, the loader every origin goes through.
    """
    from . import tooldefs

    src = Path(pack_dir).resolve()
    declaration = src / tooldefs.FILENAME
    if not declaration.is_file():
        return (f"{src}: no {tooldefs.FILENAME}",), 0
    hooks, misplaced = python_file_violations(src)
    if hooks:
        return (_hooks_refusal(src, origin, hooks),), 0

    errors: list[str] = []
    links: list[str] = []
    for dirpath, dirnames, filenames in bounded_walk.walk(src):
        for entry in (Path(dirpath) / n for n in [*dirnames, *filenames]):
            if entry.is_symlink():
                links.append(str(entry.relative_to(src)))
    if links:
        errors.append(
            f"{src}: a tool pack may not contain symbolic links: {', '.join(sorted(links))}"
        )
    if misplaced:
        errors.append(
            f"{src}: Python files in a {origin} toolpack belong under scripts/, "
            f"found {misplaced}. A script there runs only as a subprocess inside "
            f"the sandbox; the registry never imports it."
        )

    overflow = 0
    try:
        tooldefs.load(src, origin=origin, strict=True)   # carrier and dangling checks included
    except ToolpackError as exc:
        overflow += _record_toolpack_error(errors, exc)
    return bound_static_errors(errors, base_overflow=overflow)


def _hooks_refusal(d: Path, origin: str, hooks: list[str]) -> str:
    return (f"{d}: a {origin} toolpack must not contain hooks.py, found {hooks}. "
            f"How it runs is the `run:` section of tool.yaml (see service/tooldefs/schema.py); "
            f"hooks.py would run in the service process before any gate could look at it.")


def workspace_pack_dir(workspace: Path | str, name: str) -> Path:
    return Path(workspace).resolve() / WORKSPACE_SUBDIR / name


def load_workspace_pack(
    workspace: Path | str,
    name: str,
    *,
    allow_user_shadow: bool = False,
) -> Any | None:
    """Load ``<workspace>/.msryzen/toolpacks/<name>/`` as a CANDIDATE-only tool spec.

    This is the writable landing place for an integration in progress. The
    agent's sandbox can write to its thread workspace and nowhere else
    (``agent/tools/bash_ops.py`` sets ``allow_write=[workspace]``), so without
    somewhere here to put a draft, the out-of-tree registry — built precisely
    so that adding a tool needs no service-code change — is unreachable by the
    very agent meant to use it.

    Returns None when there is no such pack. Raises ToolpackError when there is
    one and it is not admissible, because "malformed" must not read as "absent".

    Three rules are enforced HERE rather than left to a later gate, because
    each of them is a property this directory cannot be trusted to have:

    * **No hooks.py, anywhere under the pack; Python only under scripts/.**
      ``_load_hooks`` runs a module body, and ``build_command`` runs in the
      service process on every draft preview. For a directory a customer or an
      agent can write to, that is arbitrary code execution ahead of every gate.
      A repo toolpack may still ship hooks.py — it went through review; this
      one did not. A script under ``scripts/`` is different: the registry never
      imports it, and it only ever runs as a subprocess inside the sandbox
      (design §10.3).
    * **No escaping the workspace.** The name is a single path segment and the
      resolved directory must stay under ``<workspace>/toolpacks``, so neither
      ``../`` nor a symlink reaches the deployment.
    * **No shadowing a registered tool.** Writing a pack called ``toppic``
      would otherwise let a workspace redefine a production tool for its own
      runs, which is a quieter way of getting the same result as editing it.
    """
    return _load_unreviewed_pack(
        Path(workspace).resolve() / WORKSPACE_SUBDIR,
        name,
        origin="workspace",
        allow_user_shadow=allow_user_shadow,
    )


def load_user_pack(packs_dir: Path | str, name: str) -> Any | None:
    """Load ``<packs_dir>/<name>/`` — a pack the user registered from a local folder.

    Global rather than per-thread, but just as unreviewed as a workspace draft,
    so it is admitted by exactly the same rules (see load_workspace_pack).
    """
    root = Path(packs_dir).resolve()
    spec = _load_unreviewed_pack(root, name, origin="user")
    return dataclasses.replace(spec, registry_root=str(root.parent)) if spec is not None else None


def python_file_violations(d: Path) -> tuple[list[str], list[str]]:
    """(hooks.py files, Python files outside scripts/) under an unreviewed pack directory."""
    py_files = sorted(f.relative_to(d) for f in bounded_walk.rglob(d, "*.py", isolated=False))
    hooks = [str(f) for f in py_files if f.name == "hooks.py"]
    misplaced = [str(f) for f in py_files if f.parts[0] != "scripts"]
    return hooks, misplaced


_SMOKE_SHADOW_WORKSPACE: ContextVar[Path | None] = ContextVar(
    "_smoke_shadow_workspace", default=None,
)


@contextmanager
def smoke_workspace(work_root: Path):
    """Allow the isolated staging workspace of ``user_packs.smoke`` to shadow a user pack being replaced."""
    token = _SMOKE_SHADOW_WORKSPACE.set(Path(work_root).resolve())
    try:
        yield
    finally:
        _SMOKE_SHADOW_WORKSPACE.reset(token)


def _load_unreviewed_pack(
    root: Path,
    name: str,
    *,
    origin: str,
    allow_user_shadow: bool = False,
) -> Any | None:
    """The admission rules load_workspace_pack documents, for any pack nobody reviewed."""
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ToolpackError(f"{origin} toolpack name {name!r} must match {_NAME_RE.pattern}")
    d = (root / name).resolve()
    if d != root / name or root not in d.parents:
        raise ToolpackError(f"{origin} toolpack {name!r} resolves outside {root}")
    if not d.is_dir():
        return None

    from .specs import TOOL_SPECS
    from .tool_settings import session_registry_root, user_packs_dir
    workspace = root.parents[len(_DRAFT_PARTS) - 1]
    session = session_registry_root(workspace) if origin == "workspace" else None
    smoke_ws = _SMOKE_SHADOW_WORKSPACE.get()
    in_smoke_ws = smoke_ws is not None and workspace == smoke_ws
    if (origin == "workspace" and not in_smoke_ws and not allow_user_shadow
            and (user_packs_dir(session) / name).is_dir()):
        # The draft a person registered in settings: left in place it would win
        # for its own thread, where switching the tool off would not reach it.
        raise ToolpackError(
            f"workspace toolpack {name!r} would shadow the pack registered in "
            f"settings under the same name; delete the draft, pick another name, "
            f"or trial-run the draft with draft_tools=['{name}'] (edit_workflow / "
            f"run_workflow(action='start', ..., draft_tools=['{name}'], wait=true)) "
            f"and overwrite via register_toolpack(path='{WORKSPACE_SUBDIR}/{name}', replace=True) "
            f"(if the workspace folder is only a partial edit, remove it and call "
            f"register_toolpack(path='{WORKSPACE_SUBDIR}/{name}', action='reopen') to move "
            f"the registered pack back for editing)")
    if name in TOOL_SPECS and TOOL_SPECS[name].origin != "workspace":
        raise ToolpackError(
            f"{origin} toolpack {name!r} would shadow the registered tool of the "
            f"same name; pick another name")

    hooks, misplaced = python_file_violations(d)
    if hooks:
        raise ToolpackError(_hooks_refusal(d, origin, hooks))
    if misplaced:
        raise ToolpackError(
            f"{d}: Python files in a {origin} toolpack belong under scripts/, "
            f"found {misplaced}. A script there runs only as a subprocess inside "
            f"the sandbox; the registry never imports it.")

    from . import tooldefs
    spec = tooldefs.load(d, origin=origin, strict=False)
    return spec

