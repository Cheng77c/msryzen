"""Computing-tool definitions: one directory per tool, one loader for every origin.

    tooldefs/<name>/tool.yaml     the declaration (schema_version 2; fields in schema.py)
    tooldefs/<name>/hooks.py      optional, builtin only: the functions `hooks:` names
    tooldefs/<name>/resources/    optional: templates and scripts the hooks read

A pack the user registered (origin "user") and a workspace draft (origin "workspace") have
the same layout without hooks.py. The origin is the caller's word, never the file's: a
declaration that could name its own origin could name itself trusted.

This module imports ``..specs`` only inside functions: ``specs`` builds ``TOOL_SPECS`` by
calling :func:`load_builtin` at import, and the hooks modules it imports read the shared
helpers ``specs`` defines above that call. When ``TOOL_SPECS`` imports, ``file``-typed
parameter defaults referencing ``{root, path}`` resolve ``[roots]`` against the single
process-wide configuration settled once via ``limits.discover_config_path()`` (consistent
with one resolved config per process). Loading declarations never probes ``PATH``: bare
program names stay unexpanded until runtime resolution in ``tool_supply``.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import yaml

from topdown_agent import yaml_fast

from .. import roots as _roots
from .. import toolpacks as _tp
from ..declarative import DeclarationError, MultiDeclarationError
from ..models import MultiParentPolicy, ParamDef
from ..toolpacks import ToolpackError
from . import fields, schema

Origin = Literal["builtin", "user", "workspace"]
ORIGINS: tuple[str, ...] = ("builtin", "user", "workspace")
BUILTIN_DIR = Path(__file__).resolve().parent
FILENAME = "tool.yaml"
SCHEMA = schema.json_schema()

#: The hooks a builtin tool may implement, and the ToolSpec field each one fills.
HOOK_FIELDS = schema.HOOKS


def hooks_module(name: str) -> ModuleType:
    """The imported hooks.py of builtin tool ``name`` (loaded once, then cached)."""
    from .. import specs  # importing specs loads every builtin tool, hooks first
    del specs
    mod_name = _module_name(name)
    module = sys.modules.get(mod_name)
    if module is None:
        module = _import_hooks(BUILTIN_DIR / name / "hooks.py", name)
    return module


def load_builtin() -> dict[str, Any]:
    """Every tool under this package, strictly: a malformed builtin declaration fails startup."""
    out: dict[str, Any] = {}
    for d in sorted(p for p in BUILTIN_DIR.iterdir()
                    if p.is_dir() and not p.name.startswith(("_", ".")) and (p / FILENAME).is_file()):
        spec = load(d, origin="builtin", strict=True)
        out[spec.name] = spec
    return out


def load(directory: Path, *, origin: Origin, strict: bool) -> Any:
    """Load ``directory/tool.yaml`` as a ToolSpec. Raises ToolpackError naming file and field.

    ``strict`` adds the executor's binding checks a draft needs before registration;
    declarations nothing references are the caller's to report (``toolpacks.dangling_declarations``).
    """
    from ..specs import ToolSpec

    if origin not in ORIGINS:
        raise ValueError(f"origin must be one of {ORIGINS}, got {origin!r}")
    directory = Path(directory)
    path = directory / FILENAME
    data = _read(path)
    errors = [f"{path}: {msg}" for msg in schema.problems_for_origin(data, origin=origin)]
    if errors:
        _tp._raise_collected_toolpack_errors(errors)
    if data["name"] != directory.name:
        raise ToolpackError(f"{path}: name {data['name']!r} does not match directory name "
                            f"{directory.name!r}")
    hooks = _hooks_for(directory, data, origin)
    return _Builder(path, data, origin, strict, hooks, ToolSpec).build()


# ── reading ──────────────────────────────────────────────────────────────────

def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ToolpackError(f"{path.parent}: no {FILENAME}")
    try:
        data = yaml_fast.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ToolpackError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ToolpackError(f"{path}: {FILENAME} must be a mapping, got {type(data).__name__}")
    return data


def _module_name(name: str) -> str:
    return f"topdown_agent.service.tooldefs.{name.replace('-', '_')}.hooks"


def _import_hooks(path: Path, name: str) -> ModuleType:
    mod_name = _module_name(name)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ToolpackError(f"{path}: cannot create module spec")
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: dataclasses and tracebacks need the module findable while
    # its body runs.
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(mod_name, None)
        raise ToolpackError(f"{path}: {exc}") from exc
    return module


def _hooks_for(directory: Path, data: dict[str, Any], origin: str) -> ModuleType | None:
    """The hooks module a declaration may use: builtin only, and only from this package."""
    path = directory / "hooks.py"
    declared = list(data.get("hooks") or ())
    if origin != "builtin":
        if path.exists() or path.is_symlink():
            raise ToolpackError(
                f"{directory}: a {origin} tool must not contain hooks.py: it would run in the "
                f"service process before any gate could look at it; declare `run:` instead")
        if declared:
            raise ToolpackError(f"{directory / FILENAME}: hooks: only a builtin tool has hooks")
        return None
    if not path.exists():
        if declared:
            raise ToolpackError(f"{directory / FILENAME}: hooks: {declared} declared, no hooks.py")
        return None
    real = path.resolve()
    if path.is_symlink() or real.parent != BUILTIN_DIR / data["name"]:
        raise ToolpackError(f"{path}: hooks are imported only from {BUILTIN_DIR}/<name>/hooks.py")
    module = hooks_module(data["name"])
    implemented = sorted(h for h in HOOK_FIELDS if callable(getattr(module, h, None)))
    if sorted(declared) != implemented:
        raise ToolpackError(f"{directory / FILENAME}: hooks: lists {sorted(declared)}, "
                            f"hooks.py implements {implemented}")
    return module


# ── building the ToolSpec ────────────────────────────────────────────────────

class _Builder:
    """tool.yaml (validated by schema.problems) -> ToolSpec, collecting every error."""

    def __init__(self, path: Path, data: dict[str, Any], origin: str, strict: bool,
                 hooks: ModuleType | None, tool_spec_cls: type) -> None:
        self.path, self.data, self.origin, self.strict = path, data, origin, strict
        self.hooks, self.cls = hooks, tool_spec_cls
        self.errors: list[str] = []
        self.zh: dict[str, str] = {}   # en -> zh, for the checks that say both
        self.overflow = 0
        self.decl = executor_view(data)

    def note(self, msg: str, zh: str | None = None) -> None:
        msg = _tool_yaml_names(msg if msg.startswith(str(self.path.parent)) else f"{self.path}: {msg}")
        if msg in self.errors:
            return
        self.errors.append(msg)
        if zh is not None:
            self.zh[msg] = _tool_yaml_names(zh)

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
        """A check that reads the declaration's inner shapes: after a shape error it may
        not be able to run at all, and that error has already been reported."""
        try:
            return fn()
        except (TypeError, AttributeError, KeyError, ValueError) as exc:
            if not self.errors:
                self.note(f"run: the declaration could not be checked ({type(exc).__name__}: {exc})")
            return None

    def _assign_binary_and_roots(self, kwargs: dict[str, Any]) -> None:
        binary_decl = self.data["binary"]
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
        requires = self.data.get("requires") or {}
        kwargs["requires_resources"] = tuple(
            (r["root"], r["path"]) for r in requires.get("resources") or ()
        )
        kwargs["resource_params"] = {
            r["name"]: (r["default"]["root"], r["default"]["path"])
            for r in self.data.get("params") or ()
            if isinstance(r, dict) and r.get("type") == "file" and isinstance(r.get("default"), dict)
        }

    def build(self) -> Any:
        self.attempt(lambda: _check_run_argv(self.path, self.data["run"]))
        kwargs = _fields(self.data)
        kwargs["param_defs"] = self.params()
        kwargs["escape_hatches"] = fields.escape_hatches(self.data.get("escape_hatch"))
        self.attempt(lambda: _core_rules(self.path, kwargs["param_defs"]))
        self.attempt(lambda: _hatch_rules(self.path, self.data["run"], kwargs["param_defs"],
                                          kwargs["escape_hatches"],
                                          isinstance(self.data.get("escape_hatch"), list)))
        if "inputs" in self.data:
            kwargs["inputs"] = self.attempt(lambda: _tp._build_io(self.path, "inputs", self.data["inputs"])) or ()
        if "outputs" in self.data:
            kwargs["outputs"] = self.attempt(lambda: _tp._build_io(self.path, "outputs", self.data["outputs"])) or ()
        kwargs["expected_output_patterns"] = tuple(o.pattern for o in kwargs.get("outputs", ()))
        kwargs.update(self.sections())
        self._assign_binary_and_roots(kwargs)
        if self.origin != "builtin":
            self.attempt(lambda: _tp._check_runtime_fits(self.path, self.decl, kwargs["default_binary"]))
        self.attempt(lambda: _tp._check_slots_are_reachable(self.path, self.decl))
        holder: dict[str, Any] = {}
        kwargs.update(self.callbacks(lambda: holder["spec"]))
        kwargs.update(self.declared_steps(kwargs["param_defs"]))
        if self.origin != "builtin" and "facts" in kwargs:
            facts = self.attempt(lambda: _checked_facts(self.data["facts"]))
            kwargs.pop("facts") if facts is None else kwargs.update(facts=facts)
        shaped = not self.errors   # derived and the positional checks read the shapes vouched for above
        if shaped:
            kwargs.update(self.derived(kwargs["default_binary"]))
            self.positional_checks(kwargs)
        # Builtin facts use extractor kinds a declared pack cannot name yet; their
        # output types are checked by the facts tests instead.
        typed = {k: v for k, v in kwargs.items() if k != "facts" or self.origin != "builtin"}
        self.attempt(lambda: _tp._check_types(self.path, typed))
        if self.strict:
            self.strict_checks()
        try:
            _tp._raise_collected_toolpack_errors(self.errors, base_overflow=self.overflow)
        except ToolpackError as exc:
            exc.zh = self.zh
            raise
        holder["spec"] = self.cls(origin=self.origin, **kwargs)
        return holder["spec"]

    def sections(self) -> dict[str, Any]:
        """The declarative sections the generic modules read (fields.py)."""
        analyzers = fields.analyzers(self.data.get("analysis"))
        from topdown_agent.analysis.registry import ANALYZERS
        for a in analyzers:
            if a.analyzer not in ANALYZERS:
                self.note(f"analysis.analyzers: unknown analyzer {a.analyzer!r} "
                          f"(known: {sorted(ANALYZERS)})")
        names = {p.get("name") for p in self.data["params"] if isinstance(p, dict)}
        for problem in _reference_problems(self.data, names):
            self.note(problem)
        report_params = tuple(p["name"] for p in self.data["params"]
                              if isinstance(p, dict) and p.get("report"))
        success = self.data.get("success")
        for regex in [k.pattern for k in fields.known_failures(success)] + list((success or {}).get("log_noise") or ()):
            try:
                re.compile(regex)
            except re.error as exc:
                self.note(f"success: invalid regular expression {regex!r}: {exc}")
        return {"analyzers": analyzers, "report_params": report_params,
                "known_failures": fields.known_failures(success),
                "dotnet_requires": _dotnet_need(self.data["binary"]),
                "viewer": fields.viewer(self.data.get("viewer")),
                "samples": fields.samples(self.data.get("samples")),
                "modifications": fields.modifications(self.data.get("modifications")),
                "file_params": fields.file_params(self.data["params"])}

    def positional_checks(self, kwargs: dict[str, Any]) -> None:
        if self.origin == "builtin":
            self.attempt(lambda: _check_builtin_positions(self.path, kwargs))
        elif "inputs" in kwargs:
            self.attempt(lambda: _tp._check_positional_contract(self.path, kwargs))

    def strict_checks(self) -> None:
        """What a draft must pass before registration, whatever asks (P5): the executor's
        template binding, the carrier checks, and declarations nothing references. A
        declared pack's facts are checked on every load (build)."""
        kind = self.data["run"]["kind"]
        if kind in ("argv", "steps"):
            build = _argv_callbacks if kind == "argv" else _steps_callbacks
            self.guarded(lambda: self.attempt(lambda: build(self, None, True)))
        template = any("must be a file inside the toolpack" in e or "cannot read template file" in e
                       for e in self.errors)
        for zh, en in self.guarded(lambda: _tp.carrier_problems(self.path.parent, self.decl)) or ():
            if not (template and "is not a file inside the tool pack" in en):
                self.note(en, zh)
        dangling = self.guarded(lambda: _tp.dangling_declarations(self.path, self.decl)) or ([], [])
        if dangling[0] or dangling[1]:
            zh, en = _tp.dangling_messages(self.path, *dangling)
            self.note(en, zh)

    def params(self) -> dict[str, ParamDef]:
        built = [self.attempt(lambda r=raw, i=i: _param(self.path, r, i))
                 for i, raw in enumerate(self.data["params"])]
        names = [p.name for p in built if p is not None]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            self.errors.append(f"{self.path}: duplicate param names: {dupes}")
        return {p.name: p for p in built if p is not None}

    def callbacks(self, spec_fn: Any) -> dict[str, Any]:
        run = self.data["run"]
        kind = run["kind"]
        out: dict[str, Any] = {}
        if kind == "hooks" and self.hooks is None:
            self.errors.append(f"{self.path}: run.kind hooks needs hooks.py (builtin only)")
        elif kind == "steps":
            out = self.attempt(lambda: _steps_callbacks(self, spec_fn, False)) or {}
        elif kind == "argv":
            out = self.attempt(lambda: _argv_callbacks(self, spec_fn, False)) or {}
        for hook in HOOK_FIELDS:
            fn = getattr(self.hooks, hook, None)
            if callable(fn):
                out[hook] = fn
        patterns = "patterns" in (self.data.get("progress") or {})
        if patterns and callable(getattr(self.hooks, "parse_progress", None)):
            self.errors.append(f"{self.path}: progress.patterns and a parse_progress hook: "
                               f"declare one of them")
        if patterns:
            out.pop("parse_progress", None)
        wanted = ("build_command", "validate_inputs") + (() if patterns else ("parse_progress",))
        missing = [f for f in wanted if f not in out]
        if missing and not self.errors:
            self.errors.append(f"{self.path}: run.kind {kind!r} with hooks "
                               f"{sorted(self.data.get('hooks') or ())} gives no {missing}")
        engine = {name: out.pop(name) for name, field in HOOK_FIELDS.items()
                  if field == "hooks" and name in out}
        return {**out, "hooks": engine}

    def declared_steps(self, params: dict[str, ParamDef]) -> dict[str, Any]:
        """The progress patterns and parameter rules, checked: the steps checks.py runs."""
        from ..checks import ParamRule, pattern_problems, rule_problems
        out: dict[str, Any] = {}
        raw = (self.data.get("progress") or {}).get("patterns")
        if raw:
            for i, entry in enumerate(raw):
                problem = pattern_problems(entry["regex"])
                if problem:
                    self.note(f"progress.patterns.{i}.regex: {problem}")
            out["progress_patterns"] = tuple(entry["regex"] for entry in raw)
        rules = tuple(_param_rule(ParamRule, r) for r in self.data.get("validate") or ())
        for i, rule in enumerate(rules):
            problem = rule_problems(rule, set(params))
            if problem:
                self.note(f"validate.{i}: {problem}")
        if rules:
            out["validate_rules"] = rules
        return out

    def derived(self, binary: str) -> dict[str, Any]:
        """What the loader works out from the run declaration, never read from the file."""
        kind = self.data["run"]["kind"]
        if kind == "hooks" or (kind == "steps" and self.origin == "builtin"):
            # A builtin tool's DAG roots bind by its extensions and its describe shows no
            # command line, as before its declaration moved here.
            return {}
        out: dict[str, Any] = {"invocation": _tp._invocation(self.decl, binary)}
        if kind == "argv":
            from ..declarative import input_roles
            out["input_roles"] = input_roles(self.decl["command"])
        else:
            from ..executors import input_roles
            out["input_roles"] = input_roles("steps", self.decl["adapter"])
        return out

def _param_rule(cls: type, raw: dict[str, Any]) -> Any:
    """A validate[] entry as a checks.ParamRule."""
    when = raw.get("when")
    op = next((k for k in ("equals", "truthy") if when and k in when), None)
    return cls(raw["rule"], tuple(raw["params"]), raw["message"], code=str(raw.get("code") or ""),
               when=(when["param"], op, when[op]) if op else None, on=raw.get("at", "always"),
               run_input=str(raw.get("run_input") or ""), unset=tuple(raw.get("unset") or ("",)))


def _referenced_params(data: dict[str, Any]) -> list[tuple[str, str]]:
    """(field, param name) for every param a section names, so a typo fails the load (K2)."""
    out: list[tuple[str, str]] = []
    samples = data.get("samples") or {}
    out += [("samples.param", samples.get("param")), ("samples.when", samples.get("when"))]
    mods = data.get("modifications") or {}
    out += [("modifications.limit_param", mods.get("limit_param"))]
    out += [("modifications.definitions", d.get("param")) for d in mods.get("definitions") or ()]
    out += [("modifications.tables", t.get("param")) for t in mods.get("tables") or ()]
    out += [("modifications.files", n) for n in mods.get("files") or ()]
    loc = mods.get("localization") or {}
    out += [("modifications.localization", loc.get("when")), ("modifications.localization", loc.get("file"))]
    for p in data.get("params") or ():
        if isinstance(p, dict):
            out += [(f"params.{p.get('name')}.check_params", v) for v in (p.get("check_params") or {}).values()]
    hatches = data.get("escape_hatch")
    for h in [hatches] if isinstance(hatches, dict) else list(hatches or ()):
        out += [("escape_hatch.not_keys", n) for n in h.get("not_keys") or ()]
        out += [("escape_hatch.aliases", n) for n in (h.get("aliases") or {}).values()]
        out += [("escape_hatch.splits", n) for parts in (h.get("splits") or {}).values() for n in parts]
    return [(field, name) for field, name in out if name]


def _reference_problems(data: dict[str, Any], names: set[str]) -> list[str]:
    problems = [f"{field}: {name!r} is not a declared param"
                for field, name in _referenced_params(data) if name not in names]
    hatches = data.get("escape_hatch")
    for h in [hatches] if isinstance(hatches, dict) else list(hatches or ()):
        for regex in h.get("conflict_patterns") or ():
            try:
                re.compile(regex)
            except re.error as exc:
                problems.append(f"escape_hatch.conflict_patterns: invalid regular expression {regex!r}: {exc}")
    return problems


def _dotnet_need(binary: dict[str, Any]) -> tuple[int, int | None] | None:
    need = (binary.get("runtime_version") or {}).get("dotnet")
    return (need[0], need[1]) if need else None

#: param type -> the Python types its default and enum values may have (bool is not an int here).
_VALUE_TYPES: dict[str, tuple[type, ...]] = {
    "str": (str,), "enum": (str, int), "int": (int,), "float": (int, float), "bool": (bool,),
    "str_list": (list,), "file": (str, dict),
}


def _param(path: Path, raw: dict[str, Any], index: int) -> ParamDef:
    _check_value_types(path, raw, index)
    normalized = raw
    if raw.get("type") == "file":
        normalized = dict(raw)
        normalized["type"] = "str"
        default = raw.get("default")
        if isinstance(default, dict):
            normalized["default"] = _roots.resolve_ref_or_placeholder(default["root"], default["path"])
    param = _tp._build_param(path, schema.param_fields(normalized), index)
    return dataclasses.replace(param, primary=True) if raw.get("core") is True else param


def _check_value_types(path: Path, raw: dict[str, Any], index: int) -> None:
    """A default or enum value must have the declared type: YAML 1.1 reads `off` as False."""
    allowed = _VALUE_TYPES.get(raw.get("type"), ())
    where = f"params.{index} ({raw.get('name')})"
    values = [("default", raw["default"])] if raw.get("default") is not None else []
    values += [(f"enum_values[{i}]", v) for i, v in enumerate(raw.get("enum_values") or ())]
    for key, value in values:
        if (isinstance(value, bool) and bool not in allowed) or not isinstance(value, allowed):
            raise ToolpackError(f"{path}: {where}.{key}: {value!r} is not a {raw.get('type')}; "
                                f"quote a string such as \"off\" or \"yes\"")
    if raw.get("type") == "str_list" and any(not isinstance(v, str) for v in raw.get("default") or ()):
        raise ToolpackError(f"{path}: {where}.default: every item of a str_list is a string")


def _core_rules(path: Path, params: dict[str, ParamDef]) -> None:
    """The core set every tool shows by default: 1..25 params, every required one."""
    core = [n for n, p in params.items() if p.primary]
    if not core:
        raise ToolpackError(f"{path}: params: at least one param must be core")
    if len(core) > _tp._MAX_CORE_PARAMS:
        raise ToolpackError(f"{path}: params: {len(core)} core params exceed the "
                            f"{_tp._MAX_CORE_PARAMS} the describe surface holds")
    omitted = sorted(n for n, p in params.items() if p.required and not p.primary)
    if omitted:
        raise ToolpackError(f"{path}: params: required params must also be core: {omitted}")


def _hatch_rules(path: Path, run: dict[str, Any], params: dict[str, ParamDef],
                 hatches: tuple[fields.EscapeHatch, ...], listed: bool) -> None:
    """At most one escape hatch per program the tool runs, each a declared, non-core param,
    and no `extra_*` param outside the section (decision L2b-Q-HATCH). A list names the
    program of every item."""
    named = [h.param for h in hatches]
    unknown = sorted(n for n in named if n not in params)
    if unknown:
        raise ToolpackError(f"{path}: escape_hatch: {unknown} are not declared params")
    undeclared = sorted(n for n in params if n.startswith("extra_") and n not in named)
    if undeclared:
        raise ToolpackError(f"{path}: params: escape-hatch params not declared in escape_hatch: "
                            f"{undeclared}")
    core = sorted(n for n in named if params[n].primary)
    if core:
        raise ToolpackError(f"{path}: params: escape-hatch params may not be core: {core}")
    programs = [h.program for h in hatches]
    if listed and ("" in programs or len(set(programs)) != len(programs) or len(set(named)) != len(named)):
        raise ToolpackError(f"{path}: escape_hatch: every listed hatch names its own program and "
                            f"param, found {list(zip(programs, named, strict=True))}")
    limit = _programs_run(run)
    per_step = max((len(p) for p in _extra_pieces(run)), default=0)
    if (limit is not None and len(hatches) > limit) or per_step > 1:
        raise ToolpackError(f"{path}: escape_hatch: at most one escape hatch per program; this "
                            f"tool runs {limit} and declares {len(hatches)}, one step appends {per_step}")
    missing = sorted({p for pieces in _extra_pieces(run) for p in pieces} - set(named))
    if missing:
        raise ToolpackError(f"{path}: run.steps: extra:{missing} are not declared in escape_hatch")


def _programs_run(run: dict[str, Any]) -> int | None:
    """How many programs the run declaration starts (None: a hooks tool says so in code)."""
    if run.get("kind") == "argv":
        return 1
    if run.get("kind") == "steps":
        return len((run.get("steps") or {}).get("steps") or ())
    return None


def _extra_pieces(run: dict[str, Any]) -> list[list[str]]:
    """Per step of a steps declaration, the params it appends with `extra:<param>`."""
    steps = (run.get("steps") or {}).get("steps") or ()
    return [[str(a)[len("extra:"):] for a in step.get("args") or () if str(a).startswith("extra:")]
            for step in steps if isinstance(step, dict)]


#: Executor wording -> the tool.yaml field it means, so an error names what was written.
_FIELD_NAMES = (("`command.contract.facts`", "`facts`"), ("`command.contract.checks`", "`success.checks`"),
                ("`command.config", "`run.config"), ("`command.", "`run.argv."), ("`command`", "`run.argv`"),
                ("`adapter.", "`run.steps."), ("`adapter`", "`run.steps`"))


def _tool_yaml_names(msg: str) -> str:
    for old, new in _FIELD_NAMES:
        msg = msg.replace(old, new)
    return msg


def _checked_facts(facts: Any) -> dict[str, dict]:
    from ..declarative import contract_facts
    try:
        return contract_facts({"contract": {"facts": facts}})
    except DeclarationError as exc:
        raise ToolpackError(f"`facts`: {exc}") from exc


#: What run.argv may not say, and where it is said instead.
_ELSEWHERE = {"contract": "success.checks and facts", "config": "run.config", "kind": "run.kind"}


def _check_run_argv(path: Path, run: dict[str, Any]) -> None:
    for key in sorted(set(run.get("argv") or {}) & set(_ELSEWHERE)):
        raise ToolpackError(f"{path}: run.argv.{key}: declare it as {_ELSEWHERE[key]}")


def _check_builtin_positions(path: Path, kwargs: dict[str, Any]) -> None:
    """Every positional role of a builtin tool has slots with extensions. A role that accepts
    several formats is one optional slot per type (`spectra`, `spectra_<type>`)."""
    roles = kwargs.get("positional_roles", ())
    if len(set(roles)) != len(roles):
        raise ToolpackError(f"{path}: positional_roles: duplicate roles {list(roles)}")
    slots = kwargs.get("inputs", ())
    for role in roles:
        members = [s for s in slots if s.role == role or s.role == f"{role}_{s.type}"]
        if not members or any(not s.extensions for s in members):
            raise ToolpackError(f"{path}: positional_roles: {role} needs declared extensions")


def _steps_callbacks(b: _Builder, spec_fn: Any, validate: bool) -> dict[str, Any]:
    from ..executors import steps
    staged = _tp._staged_input_roles(b.decl) if validate else frozenset()
    return steps.build_callbacks(b.path.parent, b.data["name"], b.decl["adapter"], spec_fn,
                                 validate=validate, staged_roles=staged)


def _argv_callbacks(b: _Builder, spec_fn: Any, validate: bool) -> dict[str, Any]:
    from ..declarative import build_callbacks
    del spec_fn  # the argv executor needs no handle on the spec
    staged = _tp._staged_input_roles(b.decl) if validate else frozenset()
    try:
        return build_callbacks(b.path, b.data["name"], b.decl["command"],
                               validate=validate, staged_roles=staged)
    except MultiDeclarationError as exc:
        raise _tp.MultiToolpackError(exc.errors) from exc


def _executor_binary(binary: dict[str, Any]) -> Any:
    if "program" in binary:
        return binary.get("program")
    under = binary.get("under")
    if isinstance(under, dict) and "root" in under and "path" in under:
        return _roots.resolve_ref(under["root"], under["path"]) or under["path"]
    return None


def executor_view(data: dict[str, Any]) -> dict[str, Any]:
    """The shape the executors and the shared pack checks read: ToolSpec field names, the
    raw params, and the run declaration as `command:` (argv) or `adapter:` (steps)."""
    run = data.get("run") or {}
    staging = data.get("staging") or {}
    view: dict[str, Any] = {
        "name": data.get("name"),
        "default_binary": _executor_binary(data.get("binary") or {}),
        "launcher": (data.get("binary") or {}).get("launcher"),
        "runtime": (data.get("binary") or {}).get("runtime", ""),
        "supported_input_extensions": data.get("supported_input_extensions") or [],
        "params": [schema.param_fields(p) for p in data.get("params") or () if isinstance(p, dict)],
        "inputs": data.get("inputs"),
        "copy_reason": staging.get("copy_reason"),
        "staged_input_indexes": staging.get("staged_input_indexes"),
    }
    if run.get("kind") == "argv":
        cmd = dict(run.get("argv") or {})
        if "config" in run:
            cmd["config"] = run["config"]
        contract = {k: v for k, v in (("checks", (data.get("success") or {}).get("checks")),
                                      ("facts", data.get("facts"))) if v is not None}
        if contract:
            cmd["contract"] = contract
        view["command"] = cmd
    elif run.get("kind") == "steps":
        view["adapter"] = {"kind": "steps", **(run.get("steps") or {})}
    return view


def _fields(data: dict[str, Any]) -> dict[str, Any]:
    """The ToolSpec data fields a declaration states, by the mapping in schema.FIELD_MAP."""
    out: dict[str, Any] = {}
    for (section, key), field in schema.FIELD_MAP.items():
        holder = data if section is None else data.get(section) or {}
        if key not in holder:
            continue
        value = holder[key]
        if field == "compare":
            value = dict(value)
        elif field == "multi_parent":
            value = MultiParentPolicy(value)
        elif field == "required_any":
            value = tuple(tuple(group) for group in value)
        elif isinstance(value, list):
            value = tuple(value)
        out[field] = value
    if "facts" in data:
        out["facts"] = data["facts"]
    return out


__all__ = ["BUILTIN_DIR", "FILENAME", "ORIGINS", "SCHEMA", "hooks_module", "load", "load_builtin"]
