"""Direct ToolSpec builder from validated pack ``suite.yml`` and ``meta.yml`` mappings."""
from __future__ import annotations

import copy
import dataclasses
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from .. import roots as _roots
from .. import toolpacks as _tp
from ..declarative import DeclarationError, MultiDeclarationError
from ..models import MultiParentPolicy, ParamDef
from ..toolpacks import ToolpackError
from . import fields
from .schema import HATCH_KEYS, INPUT_ROLE_KEYS
from .schema_common import (
    INPUT_CHECKS,
    param_fields,
    projected_input_slots,
    run_kind,
)

Origin = Literal["builtin", "user", "workspace"]
ORIGINS: tuple[str, ...] = ("builtin", "user", "workspace")

#: Param type -> Python types allowed for its default and enum values (bool is excluded from int).
VALUE_TYPES: dict[str, tuple[type, ...]] = {
    "str": (str,),
    "enum": (str, int),
    "int": (int,),
    "float": (int, float),
    "bool": (bool,),
    "str_list": (list,),
    "file": (str, dict),
}

#: Executor error wording -> pack meta.yml field names.
_FIELD_NAMES: tuple[tuple[str, str], ...] = (
    ("`command.contract.facts`", "`facts`"),
    ("`command.contract.checks`", "`exit.checks`"),
    ("`command.config", "`run.config"),
    ("`command.", "`run.argv."),
    ("`command`", "`run.argv`"),
    ("`adapter.", "`run.steps."),
    ("`adapter`", "`run.steps`"),
)

#: Keys disallowed inside run.argv, with the meta.yml location that replaces each.
_ELSEWHERE: dict[str, str] = {
    "contract": "exit.checks and facts",
    "config": "run.config",
    "kind": "run.kind",
}

_TOP_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("label", "label", False), ("summary", "summary", False), ("identity_policy", "identity_policy", False),
    ("family", "family", True), ("suggests_next", "suggests_next", True), ("capabilities", "capabilities", True),
    ("supported_input_extensions", "supported_input_extensions", True),
    ("positional_roles", "positional_roles", True), ("required_groups", "required_groups", True),
)
_SECTION_MAPS: tuple[tuple[str, tuple[tuple[str, str, bool], ...]], ...] = (
    ("binary", (("launcher", "launcher", False), ("runtime", "runtime", False),
                ("java_launched", "java_launched", False), ("shares_program_with", "shares_program_with", False))),
    ("requires", (("network", "network", False), ("license", "license_required", False))),
    ("exit", (("accept_nonzero_if_outputs", "accept_nonzero_exit_if_output_valid", False),
              ("exit_code_is_hash", "exit_code_is_hash", False),
              ("failure_sources", "failure_sources", True), ("log_noise", "log_noise", True))),
)
_STAGING_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("keeps_input_directories", "keeps_input_directories", False),
    ("modifies_inputs", "modifies_inputs", False),
    ("staged_input_indexes", "staged_input_indexes", True),
)
_FANOUT_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("auto_inputs", "auto_fanout_inputs", False),
    ("blocked_by_params", "fanout_blocked_by_params", True),
    ("with_upstream", "fanout_with_upstream", False),
)
_REUSE_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("completed_runs", "reuse_completed_runs", False),
    ("blocked_by_params", "reuse_blocked_by_params", True),
)


def _project_input_slot(slot: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: copy.deepcopy(v) for k, v in slot.items() if k in INPUT_ROLE_KEYS}
    if "as_param" in slot and "as" not in out:
        out["as"] = slot["as_param"]
    if slot.get("optional") is True and "required" not in out:
        out["required"] = False
    if "checks" in out:
        planner_checks = [c for c in out["checks"] if isinstance(c, str) and c in INPUT_CHECKS]
        if planner_checks:
            out["checks"] = planner_checks
        else:
            del out["checks"]
    return out


def _project_output(entry: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: copy.deepcopy(v) for k, v in entry.items() if k != "glob"}
    if "glob" in entry and "pattern" not in out:
        out["pattern"] = entry["glob"]
    return out


def _project_param(raw: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: copy.deepcopy(v) for k, v in raw.items() if k not in ("flag", "default_when", "values")}
    if "values" in raw and "enum_values" not in out:
        out["enum_values"] = copy.deepcopy(raw["values"])
    return out


def _extract_raw_hatches(meta: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], bool]:
    extra = meta.get("extra")
    if not isinstance(extra, Mapping):
        return [], False
    if "hatches" in extra:
        return [h for h in (extra.get("hatches") or ()) if isinstance(h, Mapping)], True
    if "param" in extra:
        return [{k: v for k, v in extra.items() if k in HATCH_KEYS}], False
    return [], False


def _staging_copy_reason(staging: Mapping[str, Any]) -> str | None:
    if "copy_reason" in staging:
        return staging["copy_reason"]
    if staging.get("writes_beside_inputs") is True:
        return "writes_beside_inputs"
    return None


def _executor_binary(binary: Mapping[str, Any]) -> Any:
    if "program" in binary:
        return binary.get("program")
    under = binary.get("under")
    if isinstance(under, Mapping) and "root" in under and "path" in under:
        return _roots.resolve_ref(under["root"], under["path"]) or under["path"]
    return None


def executor_view(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Project a pack ``meta.yml`` mapping into the shape consumed by executors and pack checks."""
    run = meta.get("run") if isinstance(meta.get("run"), Mapping) else {}
    resources = meta.get("resources") if isinstance(meta.get("resources"), Mapping) else {}
    staging = resources.get("staging") if isinstance(resources.get("staging"), Mapping) else {}
    binary = meta.get("binary") if isinstance(meta.get("binary"), Mapping) else {}
    raw_inputs = meta.get("inputs")
    projected_inputs = (
        [_project_input_slot(s) for s in projected_input_slots(meta)]
        if isinstance(raw_inputs, list)
        else raw_inputs
    )
    view: dict[str, Any] = {
        "name": meta.get("id"),
        "default_binary": _executor_binary(binary),
        "launcher": binary.get("launcher"),
        "runtime": binary.get("runtime", ""),
        "supported_input_extensions": meta.get("supported_input_extensions") or [],
        "params": [param_fields(_project_param(p)) for p in meta.get("params") or () if isinstance(p, Mapping)],
        "inputs": projected_inputs,
        "copy_reason": _staging_copy_reason(staging),
        "staged_input_indexes": staging.get("staged_input_indexes"),
    }
    kind = run_kind(run)
    if kind == "argv":
        cmd = dict(run.get("argv") or {}) if isinstance(run.get("argv"), Mapping) else {}
        if "config" in run:
            cmd["config"] = run["config"]
        exit_cfg = meta.get("exit") if isinstance(meta.get("exit"), Mapping) else {}
        contract = {
            k: v
            for k, v in (("checks", exit_cfg.get("checks")), ("facts", meta.get("facts")))
            if v is not None
        }
        if contract:
            cmd["contract"] = contract
        view["command"] = cmd
    elif kind == "steps":
        view["adapter"] = {"kind": "steps", **(run.get("steps") or {})}
    return view


def _meta_field_names(msg: str) -> str:
    for old, new in _FIELD_NAMES:
        msg = msg.replace(old, new)
    return msg


def _checked_facts(facts: Any) -> dict[str, dict[str, Any]]:
    from ..declarative import contract_facts

    try:
        return contract_facts({"contract": {"facts": facts}})
    except DeclarationError as exc:
        raise ToolpackError(f"`facts`: {exc}") from exc


def _check_run_argv(path: Path, run: Mapping[str, Any]) -> None:
    argv = run.get("argv")
    if not isinstance(argv, Mapping):
        return
    for key in sorted(set(argv) & set(_ELSEWHERE)):
        raise ToolpackError(f"{path}: run.argv.{key}: declare it as {_ELSEWHERE[key]}")


def _check_value_types(path: Path, raw: Mapping[str, Any], index: int) -> None:
    """Reject default/enum values whose Python type disagrees with the declared param type."""
    allowed = VALUE_TYPES.get(str(raw.get("type") or ""), ())
    where = f"params.{index} ({raw.get('name')})"
    values = [("default", raw["default"])] if raw.get("default") is not None else []
    values += [(f"enum_values[{i}]", v) for i, v in enumerate(raw.get("enum_values") or ())]
    for key, value in values:
        if (isinstance(value, bool) and bool not in allowed) or not isinstance(value, allowed):
            raise ToolpackError(
                f"{path}: {where}.{key}: {value!r} is not a {raw.get('type')}; "
                f'quote a string such as "off" or "yes"',
            )
    if raw.get("type") == "str_list" and any(not isinstance(v, str) for v in raw.get("default") or ()):
        raise ToolpackError(f"{path}: {where}.default: every item of a str_list is a string")


def _build_param(path: Path, raw: Mapping[str, Any], index: int) -> ParamDef:
    projected = _project_param(raw)
    _check_value_types(path, projected, index)
    normalized = projected
    if projected.get("type") == "file":
        normalized = dict(projected)
        normalized["type"] = "str"
        default = projected.get("default")
        if isinstance(default, Mapping):
            normalized["default"] = _roots.resolve_ref_or_placeholder(default["root"], default["path"])
    param = _tp._build_param(path, param_fields(normalized), index)
    return dataclasses.replace(param, primary=True) if projected.get("core") is True else param


def _core_rules(path: Path, params: Mapping[str, ParamDef]) -> None:
    """Ensure 1..MAX_CORE_PARAMS core params and every required param is core."""
    core = [n for n, p in params.items() if p.primary]
    if not core:
        raise ToolpackError(f"{path}: params: at least one param must be core")
    if len(core) > _tp._MAX_CORE_PARAMS:
        raise ToolpackError(
            f"{path}: params: {len(core)} core params exceed the {_tp._MAX_CORE_PARAMS} the describe surface holds",
        )
    omitted = sorted(n for n, p in params.items() if p.required and not p.primary)
    if omitted:
        raise ToolpackError(f"{path}: params: required params must also be core: {omitted}")


def _programs_run(run: Mapping[str, Any]) -> int | None:
    kind = run_kind(run)
    if kind == "argv":
        return 1
    if kind == "steps":
        return len((run.get("steps") or {}).get("steps") or ())
    return None


def _extra_pieces(run: Mapping[str, Any]) -> list[list[str]]:
    steps_cfg = run.get("steps")
    steps = steps_cfg.get("steps") if isinstance(steps_cfg, Mapping) else ()
    return [
        [str(a)[len("extra:"):] for a in step.get("args") or () if str(a).startswith("extra:")]
        for step in (steps or ())
        if isinstance(step, Mapping)
    ]


def _check_hatch_params(path: Path, params: Mapping[str, ParamDef], hatches: tuple[fields.EscapeHatch, ...]) -> None:
    named = [h.param for h in hatches]
    unknown = sorted(n for n in named if n not in params)
    if unknown:
        raise ToolpackError(f"{path}: escape_hatch: {unknown} are not declared params")
    undeclared = sorted(n for n in params if n.startswith("extra_") and n not in named)
    if undeclared:
        raise ToolpackError(f"{path}: params: escape-hatch params not declared in escape_hatch: {undeclared}")
    core = sorted(n for n in named if params[n].primary)
    if core:
        raise ToolpackError(f"{path}: params: escape-hatch params may not be core: {core}")
    for h in hatches:
        bare = sorted(flag for flag, _ in h.aliases if flag not in h.value_options)
        if h.style == "argv" and bare:
            raise ToolpackError(f"{path}: escape_hatch {h.param}: aliases must be value_options: {bare}")


def _hatch_rules(
    path: Path,
    run: Mapping[str, Any],
    params: Mapping[str, ParamDef],
    hatches: tuple[fields.EscapeHatch, ...],
    listed: bool,
    wrapper_programs: tuple[str, ...] | None = None,
) -> None:
    """Enforce at most one non-core escape hatch per program run."""
    _check_hatch_params(path, params, hatches)
    named = [h.param for h in hatches]
    programs = [h.program for h in hatches]
    if (listed or len(hatches) > 1) and (
        "" in programs or len(set(programs)) != len(programs) or len(set(named)) != len(named)
    ):
        raise ToolpackError(
            f"{path}: escape_hatch: every listed hatch names its own program and "
            f"param, found {list(zip(programs, named, strict=True))}",
        )
    limit = (len(wrapper_programs) or 1) if wrapper_programs is not None else _programs_run(run)
    pieces = _extra_pieces(run)
    per_step = max((len(p) for p in pieces), default=0)
    if (limit is not None and len(hatches) > limit) or per_step > 1:
        raise ToolpackError(
            f"{path}: escape_hatch: at most one escape hatch per program; this "
            f"tool runs {limit} and declares {len(hatches)}, one step appends {per_step}",
        )
    if (err := fields.wrapper_hatch_program_error(hatches, wrapper_programs)) is not None:
        raise ToolpackError(f"{path}: {err}")
    missing = sorted({p for step_pieces in pieces for p in step_pieces} - set(named))
    if missing:
        raise ToolpackError(f"{path}: run.steps: extra:{missing} are not declared in escape_hatch")


def _referenced_params(meta: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Return ``(field, param_name)`` for every param referenced by auxiliary sections."""
    out: list[tuple[str, Any]] = []
    samples = meta.get("samples") or {}
    out += [("samples.param", samples.get("param")), ("samples.when", samples.get("when"))]
    mods = meta.get("modifications") or {}
    out += [("modifications.limit_param", mods.get("limit_param"))]
    out += [("modifications.definitions", d.get("param")) for d in mods.get("definitions") or ()]
    out += [("modifications.tables", t.get("param")) for t in mods.get("tables") or ()]
    out += [("modifications.files", n) for n in mods.get("files") or ()]
    loc = mods.get("localization") or {}
    out += [("modifications.localization", loc.get("when")), ("modifications.localization", loc.get("file"))]
    for p in meta.get("params") or ():
        if isinstance(p, Mapping):
            out += [(f"params.{p.get('name')}.check_params", v) for v in (p.get("check_params") or {}).values()]
    raw_hatches, _ = _extract_raw_hatches(meta)
    for h in raw_hatches:
        out += [("escape_hatch.not_keys", n) for n in h.get("not_keys") or ()]
        out += [("escape_hatch.aliases", n) for n in (h.get("aliases") or {}).values()]
        out += [("escape_hatch.splits", n) for parts in (h.get("splits") or {}).values() for n in parts]
    return [(field, name) for field, name in out if name]


def _reference_problems(meta: Mapping[str, Any], names: set[str]) -> list[str]:
    problems = [
        f"{field}: {name!r} is not a declared param"
        for field, name in _referenced_params(meta)
        if name not in names
    ]
    raw_hatches, _ = _extract_raw_hatches(meta)
    for h in raw_hatches:
        for regex in h.get("conflict_patterns") or ():
            try:
                re.compile(regex)
            except re.error as exc:
                problems.append(f"escape_hatch.conflict_patterns: invalid regular expression {regex!r}: {exc}")
    return problems


def _dotnet_need(meta: Mapping[str, Any]) -> tuple[int, int | None] | None:
    binary = meta.get("binary") if isinstance(meta.get("binary"), Mapping) else {}
    need = (binary.get("runtime_version") or {}).get("dotnet")
    if not need:
        resources = meta.get("resources") if isinstance(meta.get("resources"), Mapping) else {}
        dotnet = resources.get("dotnet") if isinstance(resources.get("dotnet"), Mapping) else {}
        need = dotnet.get("version")
    return (need[0], need[1]) if need else None


def _param_rule(cls: type, raw: Mapping[str, Any]) -> Any:
    when = raw.get("when")
    op = next((k for k in ("equals", "truthy") if when and k in when), None)
    return cls(
        raw["rule"],
        tuple(raw["params"]),
        raw["message"],
        code=str(raw.get("code") or ""),
        when=(when["param"], op, when[op]) if op else None,
        on=raw.get("at", "always"),
        run_input=str(raw.get("run_input") or ""),
        unset=tuple(raw.get("unset") or ("",)),
    )


def _check_builtin_positions(path: Path, kwargs: Mapping[str, Any]) -> None:
    roles = kwargs.get("positional_roles", ())
    if len(set(roles)) != len(roles):
        raise ToolpackError(f"{path}: positional_roles: duplicate roles {list(roles)}")
    slots = kwargs.get("inputs", ())
    for role in roles:
        members = [s for s in slots if s.role == role or s.role == f"{role}_{s.type}"]
        if not members or any(not s.extensions for s in members):
            raise ToolpackError(f"{path}: positional_roles: {role} needs declared extensions")


def _apply_section_fields(
    out: dict[str, Any], section: Any, mapping: tuple[tuple[str, str, bool], ...],
) -> None:
    if not isinstance(section, Mapping):
        return
    for src, dst, as_tuple in mapping:
        if src in section:
            out[dst] = tuple(section[src]) if as_tuple else section[src]


def _apply_resource_fields(out: dict[str, Any], resources: Mapping[str, Any]) -> None:
    staging = resources.get("staging")
    _apply_section_fields(out, staging, _STAGING_FIELDS)
    if isinstance(staging, Mapping) and (copy_reason := _staging_copy_reason(staging)) is not None:
        out["copy_reason"] = copy_reason
    progress = resources.get("progress")
    if isinstance(progress, Mapping) and "tty" in progress:
        out["tty_output"] = progress["tty"]
    if isinstance(resources.get("wine"), Mapping):
        out["wine"] = copy.deepcopy(dict(resources["wine"]))
    dotnet = resources.get("dotnet")
    if isinstance(dotnet, Mapping) and "invariant_globalization" in dotnet:
        out["invariant_globalization"] = dotnet["invariant_globalization"]


def _apply_dag_fields(out: dict[str, Any], dag: Mapping[str, Any]) -> None:
    _apply_section_fields(out, dag.get("fanout"), _FANOUT_FIELDS)
    _apply_section_fields(out, dag.get("reuse"), _REUSE_FIELDS)
    if "multi_parent" in dag:
        out["multi_parent"] = MultiParentPolicy(dag["multi_parent"])


def _direct_fields(suite: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    """Extract scalar, tuple, and section fields mapped directly from suite.yml + meta.yml."""
    out: dict[str, Any] = {"name": str(meta["id"]), "version": str(suite["version"])}
    _apply_section_fields(out, meta, _TOP_FIELDS)
    if "required_any" in meta:
        out["required_any"] = tuple(tuple(group) for group in meta["required_any"])
    if "compare" in meta:
        out["compare"] = copy.deepcopy(dict(meta["compare"]))
    if "facts" in meta:
        out["facts"] = copy.deepcopy(meta["facts"])
    samples = meta.get("samples")
    if "identity_policy" not in out and isinstance(samples, Mapping) and "identity_policy" in samples:
        out["identity_policy"] = samples["identity_policy"]
    for sec, mapping in _SECTION_MAPS:
        _apply_section_fields(out, meta.get(sec), mapping)
    if isinstance(meta.get("resources"), Mapping):
        _apply_resource_fields(out, meta["resources"])
    if isinstance(meta.get("dag"), Mapping):
        _apply_dag_fields(out, meta["dag"])
    return out


def _drop_jvm_heap_refs(dangling: tuple[list[str], list[str]], meta: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    resources = meta.get("resources")
    jvm = resources.get("jvm_heap") if isinstance(resources, Mapping) else None
    if not isinstance(jvm, Mapping):
        return dangling
    used_p = {jvm["param"]} if isinstance(jvm.get("param"), str) else set()
    for bound_key in ("min_gb", "max_gb"):
        bound = jvm.get(bound_key)
        if isinstance(bound, Mapping) and isinstance(bound.get("param"), str):
            used_p.add(bound["param"])
    used_i: set[str] = set()
    for term in jvm.get("terms") or ():
        if isinstance(term, Mapping):
            if isinstance(term.get("param"), str):
                used_p.add(term["param"])
            if isinstance(term.get("role"), str):
                used_i.add(term["role"])
    return ([p for p in dangling[0] if p not in used_p], [i for i in dangling[1] if i not in used_i])


def _drop_preflight_refs(dangling: tuple[list[str], list[str]], meta: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    used_p = fields.preflight_referenced_params(meta)
    return ([p for p in dangling[0] if p not in used_p], dangling[1]) if used_p else dangling


class _PackBuilder:
    """Build a frozen ToolSpec directly from validated ``suite.yml`` + ``meta.yml``."""

    def __init__(self, meta_path: Path, pack: Any, *, origin: Origin, strict: bool) -> None:
        self.path, self.suite, self.meta = meta_path, pack.suite, pack.meta
        self.origin, self.strict, self.pack = origin, strict, pack
        self.errors: list[str] = []
        self.zh: dict[str, str] = {}
        self.overflow = 0
        self.decl = executor_view(pack.meta)
        self._kind = run_kind(pack.meta["run"])

    def _wrapper_programs(self) -> tuple[str, ...] | None:
        if self._kind != "wrapper":
            return None
        raw = self.meta["run"].get("programs")
        return () if raw is None else tuple(str(p) for p in raw)

    def note(self, msg: str, zh: str | None = None) -> None:
        msg = _meta_field_names(msg if msg.startswith(str(self.path.parent)) else f"{self.path}: {msg}")
        if msg in self.errors:
            return
        self.errors.append(msg)
        if zh is not None:
            self.zh[msg] = _meta_field_names(zh)

    def attempt(self, fn: Any) -> Any:
        try:
            return fn()
        except (ToolpackError, DeclarationError) as exc:
            if isinstance(exc, (_tp.MultiToolpackError, MultiDeclarationError)):
                for msg in exc.errors:
                    self.note(msg)
                self.overflow += max(0, int(getattr(exc, "overflow", 0) or 0))
            else:
                self.note(str(exc))
            return None

    def guarded(self, fn: Any) -> Any:
        try:
            return fn()
        except (TypeError, AttributeError, KeyError, ValueError) as exc:
            if not self.errors:
                self.note(f"run: the declaration could not be checked ({type(exc).__name__}: {exc})")
            return None

    def _assign_binary_and_roots(self, kwargs: dict[str, Any]) -> None:
        binary_decl = self.meta["binary"]
        if isinstance(launcher := binary_decl.get("launcher"), str) and ".." in re.split(r"[\\/]", launcher):
            self.note(f"binary.launcher {launcher!r} must not contain '..'")
        if "program" in binary_decl:
            prog = binary_decl["program"]
            binary = self.attempt(lambda: _tp._resolve_binary(self.path, prog))
            kwargs["default_binary"] = binary if binary is not None else prog
            kwargs["binary_program"] = prog
        else:
            under = binary_decl["under"]
            kwargs["binary_under"] = (under["root"], under["path"])
            kwargs["default_binary"] = _roots.resolve_ref(under["root"], under["path"]) or under["path"]
        requires = self.meta.get("requires") or {}
        kwargs["requires_resources"] = tuple(
            (r["root"], r["path"]) for r in requires.get("resources") or ()
        )
        kwargs["resource_params"] = {
            r["name"]: (r["default"]["root"], r["default"]["path"])
            for r in self.meta.get("params") or ()
            if isinstance(r, Mapping) and r.get("type") == "file" and isinstance(r.get("default"), Mapping)
        }

    def _params(self) -> dict[str, ParamDef]:
        built = [
            self.attempt(lambda r=raw, i=i: _build_param(self.path, r, i))
            for i, raw in enumerate(self.meta["params"])
        ]
        names = [p.name for p in built if p is not None]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            self.errors.append(f"{self.path}: duplicate param names: {dupes}")
        return {p.name: p for p in built if p is not None}

    def _sections(self) -> dict[str, Any]:
        from topdown_agent.analysis.registry import ANALYZERS

        analyzers = fields.analyzers(self.meta.get("analysis"))
        for a in analyzers:
            if a.analyzer not in ANALYZERS:
                self.note(f"analysis.analyzers: unknown analyzer {a.analyzer!r} (known: {sorted(ANALYZERS)})")
        names = {p.get("name") for p in self.meta["params"] if isinstance(p, Mapping)}
        for problem in _reference_problems(self.meta, names):
            self.note(problem)
        report_params = tuple(p["name"] for p in self.meta["params"] if isinstance(p, Mapping) and p.get("report"))
        exit_cfg = self.meta.get("exit")
        known_f = fields.known_failures(exit_cfg)
        for regex in [k.pattern for k in known_f] + list((exit_cfg or {}).get("log_noise") or ()):
            try:
                re.compile(regex)
            except re.error as exc:
                self.note(f"exit: invalid regular expression {regex!r}: {exc}")
        return {
            "analyzers": analyzers,
            "report_params": report_params,
            "known_failures": known_f,
            "dotnet_requires": _dotnet_need(self.meta),
            "viewer": fields.viewer(self.meta.get("viewer")),
            "samples": fields.samples(self.meta.get("samples")),
            "modifications": fields.modifications(self.meta.get("modifications")),
            "file_params": fields.file_params(self.meta["params"]),
        }

    def _declared_steps(self, params: Mapping[str, ParamDef]) -> dict[str, Any]:
        from ..checks import ParamRule, pattern_problems, rule_problems

        out: dict[str, Any] = {}
        resources = self.meta.get("resources") if isinstance(self.meta.get("resources"), Mapping) else {}
        progress = resources.get("progress") if isinstance(resources.get("progress"), Mapping) else {}
        raw_patterns = progress.get("patterns")
        if raw_patterns:
            patterns = [e for e in raw_patterns if isinstance(e, Mapping) and "regex" in e]
            for i, entry in enumerate(patterns):
                if (problem := pattern_problems(entry["regex"])) is not None:
                    self.note(f"resources.progress.patterns.{i}.regex: {problem}")
            out["progress_patterns"] = tuple(entry["regex"] for entry in patterns)
        rules = tuple(_param_rule(ParamRule, r) for r in self.meta.get("validate") or ())
        for i, rule in enumerate(rules):
            if (problem := rule_problems(rule, set(params))) is not None:
                self.note(f"validate.{i}: {problem}")
        if rules:
            out["validate_rules"] = rules
        return out

    def _callbacks(self, spec_fn: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self._kind == "wrapper":
            out = self.attempt(lambda: _wrapper_callbacks(self, spec_fn, self.strict)) or {}
        elif self._kind == "steps":
            out = self.attempt(lambda: _steps_callbacks(self, spec_fn, False)) or {}
        elif self._kind == "argv":
            out = self.attempt(lambda: _argv_callbacks(self, spec_fn, False)) or {}
        if "build_command" not in out and not self.errors:
            self.errors.append(f"{self.path}: run.kind {self._kind!r} gives no ['build_command']")
        return {"build_command": out["build_command"]} if "build_command" in out else {}

    def _derived(self, binary: str) -> dict[str, Any]:
        if self._kind == "wrapper" or (self._kind == "steps" and self.origin == "builtin"):
            return {}
        out: dict[str, Any] = {"invocation": _tp._invocation(self.decl, binary)}
        if self._kind == "argv":
            from ..declarative import input_roles

            out["input_roles"] = input_roles(self.decl["command"])
        else:
            from ..executors import input_roles

            out["input_roles"] = input_roles("steps", self.decl["adapter"])
        return out

    def _fill_builtin_defaults(self, kwargs: dict[str, Any]) -> None:
        from .. import artifact_types

        name, outputs = str(self.meta["id"]), kwargs.get("outputs", ())
        for section, lookup, merger in (
            ("facts", artifact_types.facts_of, lambda f, _t, k, v: fields.merge_default_fact(name, f, k, v)),
            ("compare", artifact_types.compare_of, fields.make_compare_merger(name)),
        ):
            merged = self.attempt(
                lambda lu=lookup, m=merger, s=section: fields.fill_type_defaults(outputs, kwargs.get(s), lu, m),
            )
            if merged:
                kwargs[section] = merged

    def _strict_checks(self) -> None:
        if self._kind == "wrapper":
            return
        if self._kind in ("argv", "steps"):
            build = _argv_callbacks if self._kind == "argv" else _steps_callbacks
            self.guarded(lambda: self.attempt(lambda: build(self, None, True)))
        template = any(
            "must be a file inside the toolpack" in e or "cannot read template file" in e
            for e in self.errors
        )
        for zh, en in self.guarded(lambda: _tp.carrier_problems(self.path.parent, self.decl)) or ():
            if not (template and "is not a file inside the tool pack" in en):
                self.note(en, zh)
        dangling = self.guarded(lambda: _tp.dangling_declarations(self.path, self.decl)) or ([], [])
        dangling = _drop_jvm_heap_refs(dangling, self.meta)
        dangling = _drop_preflight_refs(dangling, self.meta)
        if dangling[0] or dangling[1]:
            zh, en = _tp.dangling_messages(self.path, *dangling)
            self.note(en, zh)

    def _build_io_and_hatches(self, kwargs: dict[str, Any]) -> None:
        raw_hatches, listed = _extract_raw_hatches(self.meta)
        kwargs["escape_hatches"] = fields.escape_hatches(raw_hatches)
        self.attempt(lambda: _core_rules(self.path, kwargs["param_defs"]))
        self.attempt(lambda: _hatch_rules(
            self.path, self.meta["run"], kwargs["param_defs"],
            kwargs["escape_hatches"], listed, self._wrapper_programs(),
        ))
        proj_inputs = [_project_input_slot(s) for s in projected_input_slots(self.meta)]
        kwargs["inputs"] = self.attempt(lambda: _tp._build_io(self.path, "inputs", proj_inputs)) or ()
        proj_outputs = [_project_output(o) for o in self.meta["outputs"]]
        kwargs["outputs"] = self.attempt(lambda: _tp._build_io(self.path, "outputs", proj_outputs)) or ()
        kwargs["expected_output_patterns"] = tuple(o.pattern for o in kwargs.get("outputs", ()))

    def build(self, tool_spec_cls: type) -> Any:
        self.attempt(lambda: _check_run_argv(self.path, self.meta["run"]))
        kwargs = _direct_fields(self.suite, self.meta)
        kwargs["param_defs"] = self._params()
        self._build_io_and_hatches(kwargs)
        kwargs.update(self._sections())
        self._assign_binary_and_roots(kwargs)
        if self.origin != "builtin":
            self.attempt(lambda: _tp._check_runtime_fits(self.path, self.decl, kwargs["default_binary"]))
        self.attempt(lambda: _tp._check_slots_are_reachable(self.path, self.decl))
        holder: dict[str, Any] = {}
        kwargs.update(self._callbacks(lambda: holder["spec"]))
        kwargs.update(self._declared_steps(kwargs["param_defs"]))
        if self.origin != "builtin" and "facts" in kwargs:
            facts = self.attempt(lambda: _checked_facts(self.meta["facts"]))
            kwargs.pop("facts") if facts is None else kwargs.update(facts=facts)
        if self.origin == "builtin":
            self._fill_builtin_defaults(kwargs)
        if not self.errors:
            kwargs.update(self._derived(kwargs["default_binary"]))
            if self.origin == "builtin":
                self.attempt(lambda: _check_builtin_positions(self.path, kwargs))
            else:
                self.attempt(lambda: _tp._check_positional_contract(self.path, kwargs))
        typed = {k: v for k, v in kwargs.items() if k != "facts" or self.origin != "builtin"}
        self.attempt(lambda: _tp._check_types(self.path, typed))
        if self.strict:
            self._strict_checks()
        try:
            _tp._raise_collected_toolpack_errors(self.errors, base_overflow=self.overflow)
        except ToolpackError as exc:
            exc.zh = self.zh
            raise
        kwargs["pack"] = self.pack
        holder["spec"] = tool_spec_cls(origin=self.origin, **kwargs)
        return holder["spec"]


def _wrapper_callbacks(b: _PackBuilder, spec_fn: Any, validate: bool) -> dict[str, Any]:
    from .. import executors

    return executors.build_callbacks(
        "wrapper", b.pack.suite_dir, str(b.meta["id"]),
        {"tool_dir": b.pack.tool_dir, "run": b.pack.meta["run"]}, spec_fn, validate=validate,
    )


def _steps_callbacks(b: _PackBuilder, spec_fn: Any, validate: bool) -> dict[str, Any]:
    from ..executors import steps

    staged = _tp._staged_input_roles(b.decl) if validate else frozenset()
    return steps.build_callbacks(
        b.path.parent, str(b.meta["id"]), b.decl["adapter"], spec_fn, validate=validate, staged_roles=staged,
    )


def _argv_callbacks(b: _PackBuilder, spec_fn: Any, validate: bool) -> dict[str, Any]:
    from ..declarative import build_callbacks

    del spec_fn
    staged = _tp._staged_input_roles(b.decl) if validate else frozenset()
    try:
        return build_callbacks(
            b.path, str(b.meta["id"]), b.decl["command"], validate=validate, staged_roles=staged,
        )
    except MultiDeclarationError as exc:
        raise _tp.MultiToolpackError(exc.errors) from exc


def build_tool_spec(meta_path: Path, pack: Any, *, origin: Origin, strict: bool) -> Any:
    """Build a frozen ToolSpec directly from validated pack declarations."""
    from ..specs import ToolSpec

    return _PackBuilder(meta_path, pack, origin=origin, strict=strict).build(ToolSpec)
