"""Cross-step semantic validation for saved and submitted DAGs."""
from __future__ import annotations

from pathlib import Path

import os
import posixpath
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable

from pathlib import PurePath, PureWindowsPath

from topdown_agent.platform_layer import IS_WINDOWS
from topdown_agent.runtime.dag_plan import compile_execution_plan, edge_warnings
from topdown_agent.runtime.samples import MAP_OVER_SAMPLES
from topdown_agent.runtime.sharding import shard_key_clashes
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.workspace.names import name_key

from .models import Template, TemplateValidationError
from .policy import TEMPLATE_DATA_REQUIREMENTS


_RAW_EXTS = (".raw", ".mzml", ".mzxml", ".mgf", ".d", ".wiff")
_FASTA_EXTS = (".fasta", ".fa", ".fas")
_UNCHECKED_ROLE_REASONS = frozenset({
    "input slots are not declared", "positional roles do not match declared slots",
})


def input_roles_unchecked(plan: Mapping[str, Any]) -> bool:
    """Whether the plan lacks the role information needed to check its inputs."""
    return any(item.get("reason") in _UNCHECKED_ROLE_REASONS
               for item in plan.get("unchecked_inputs", ()))


def input_name_clashes(paths: Iterable[str]) -> list[str]:
    """Different input files with one file name, as readable lines.

    Inputs are staged into one node directory by portable name key (NFC
    case-folded), so `/a/A.mzML` and `/b/a.mzML` or NFC/NFD variants collide.
    """
    seen: dict[str, str] = {}
    clashes: list[str] = []
    for path in dict.fromkeys(paths):
        name = PurePath(path.replace("\\", "/")).name
        key = name_key(name)
        if key in seen:
            clashes.append(f"{seen[key]} and {path} are both named {name}")
        else:
            seen[key] = path
    return clashes


def _role_extensions(spec: Any, role: str) -> tuple[str, ...] | None:
    """What one named input accepts, or None when the spec never says.

    `supported_input_extensions` mixes every role together. Positional
    adapters use their typed slots; other specs can declare `input_roles`.
    None means the spec cannot answer, not that the role accepts nothing.
    """
    if getattr(spec, "positional_roles", ()):
        from topdown_agent.service.binding import _group_of

        slots = tuple(getattr(spec, "inputs", ()) or ())
        groups = _group_of(slots)
        members = [slot for slot in slots if groups[slot.role] in spec.positional_roles
                   and (slot.role == role or groups[slot.role] == role)]
        if members:
            return tuple(dict.fromkeys(str(ext).lower() for slot in members for ext in slot.extensions))
    for declared in getattr(spec, "input_roles", ()) or ():
        if declared.role == role:
            return tuple(ext.lower() for ext in declared.extensions)
    return None


def _role_data_matters(spec: Any) -> bool:
    """Whether falling back to the tool-level list could actually mislead.

    It only can when that list mixes the two source kinds: a tool whose list
    is all spectra, or all FASTA, gives the same answer either way. Only a
    couple of built-ins mix both input kinds without per-role extensions,
    so warning on every roleless spec would bury the ones that matter.
    """
    supported = tuple(ext.lower() for ext in spec.supported_input_extensions)
    return (any(e in _RAW_EXTS for e in supported)
            and any(e in _FASTA_EXTS for e in supported))
_ISOBARIC_LABELS = ("tmt", "itraq")

#: The builtin steps a graph may fan out over (capability spectra_producer); the rules here
#: ask each step's own spec, this name is for callers that list them.
SPECTRA_PRODUCERS = frozenset(n for n, s in TOOL_SPECS.items() if "spectra_producer" in s.capabilities)


def _capable(specs: Mapping[str, Any], tool: str, capability: str) -> bool:
    """Whether ``tool`` declares ``capability`` (L2b §5.2): a rule asks this, never the name.
    Only a format_converter makes a conversion redundant: a DIA deconvoluter in the same place
    produces different data."""
    return capability in getattr(specs.get(tool), "capabilities", ())

@dataclass(frozen=True, slots=True)
class SemanticIssue:
    severity: str
    code: str
    field: str
    message: str

    def as_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "field": self.field,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class DagPreflightReport:
    errors: tuple[SemanticIssue, ...]
    warnings: tuple[SemanticIssue, ...]
    execution_plan: dict[str, Any]

    @property
    def valid(self) -> bool:
        return not self.errors and not input_roles_unchecked(self.execution_plan)

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": [issue.as_dict() for issue in self.errors],
            "warnings": [issue.as_dict() for issue in self.warnings],
            "execution_plan": self.execution_plan,
        }

    def raise_for_errors(self) -> None:
        if not self.errors:
            return
        detail = "; ".join(
            f"{issue.field}: [{issue.code}] {issue.message}" for issue in self.errors)
        exc = TemplateValidationError(f"DAG semantic preflight failed: {detail}")
        exc.codes = [issue.code for issue in self.errors]  # type: ignore[attr-defined]
        raise exc


def _ends_with_any(path: str, suffixes: Iterable[str]) -> bool:
    low = path.lower()
    return any(low.endswith(suffix.lower()) for suffix in suffixes)


def _accepts_spectra(spec: Any) -> bool:
    """A root step needs RAW/mzML only if its tool can read spectra at all.

    Replaces a hardcoded tool-name exclusion: a tool that takes only a FASTA
    (such as a decoy database generator, built-in or user-supplied) is left
    out by what it declares, not by being listed here.
    """
    exts = getattr(spec, "supported_input_extensions", ()) or ()
    return any(str(e).lower() in _RAW_EXTS for e in exts)


def _filled_at_run_time(spec: Any, param: str, *, fasta: bool, annotation: bool) -> bool:
    """Whether a typed input slot writes `param` at run time from a run-level file.

    A slot declared `as: param:<name>` is how the runner turns the dataset's
    FASTA or annotation into that parameter. Only a file the run actually
    carries counts: with none, nothing can fill the parameter and it really is
    missing.
    """
    for slot in getattr(spec, "inputs", ()) or ():
        if (slot.as_ or "") != f"param:{param}":
            continue
        if slot.type == "fasta":
            return fasta
        if slot.type == "annotation_tsv":
            return annotation
    return False


def _names_typed_slot(spec: Any, binding: Any) -> bool:
    """Whether `binding.name` is a typed input slot of the spec (or the base of a group).

    Such a binding is judged by the slot's own type (`_slot_refuses_source`), not by
    the extension list of the whole tool, which mixes every role together."""
    from topdown_agent.service.binding import _group_of

    slots = tuple(getattr(spec, "inputs", ()) or ())
    if not slots:
        return False
    group_of = _group_of(slots)
    return any(s.role == binding.name or group_of[s.role] == binding.name for s in slots)


def _slot_refuses_source(spec: Any, binding: Any, raw_paths: Iterable[str]) -> str | None:
    """Why the typed slot named `binding.name` cannot take `binding.source`, or None.

    Only the run-level sources (`workflow.raw`, `workflow.fasta`) and only a slot
    the binding names by role; a binding that names no slot is matched by type at
    run time and judged elsewhere. Spectra are judged by the types the run's
    files really have when it names any, else by every spectra type.
    """
    from topdown_agent.service.binding import _RAW_TYPES, _group_of, raw_type_of
    from topdown_agent.service.artifact_types import satisfies

    if binding.source not in ("workflow.raw", "workflow.fasta"):
        return None
    slots = tuple(getattr(spec, "inputs", ()) or ())
    # The name may be a slot's role or the base of a group of them (`spectra`
    # for spectra / spectra_raw / spectra_bruker_d …: one binding, any format).
    group_of = _group_of(slots)
    named = [s for s in slots if s.role == binding.name or group_of[s.role] == binding.name]
    if not named:
        return None
    if binding.source == "workflow.fasta":
        have = ["fasta"]
    else:
        raw_paths = tuple(str(p) for p in raw_paths)
        # The run-level source also carries files for non-spectra slots.
        # A slot's own extensions can identify them without inventing a type.
        for slot in named:
            exts = tuple(str(e).lower() for e in getattr(slot, "extensions", ()) or ()
                         if str(e).lower() not in _FASTA_EXTS)
            if exts and (not raw_paths or any(p.lower().endswith(exts) for p in raw_paths)):
                return None
        have = list(dict.fromkeys(
            raw_type_of(str(p)) for p in raw_paths if _ends_with_any(str(p), _RAW_EXTS)
        )) or list(_RAW_TYPES.values())
    if any(satisfies(h, s.type) for h in have for s in named):
        return None
    return (f"{binding.source} gives {have}, but the {binding.name} slot of "
            f"{getattr(spec, 'name', 'this tool')} takes {sorted({s.type for s in named})}")


def _param_value_errors(
    tool: str, params: dict[str, Any], specs: Mapping[str, Any] | None = None,
) -> list[tuple[str, str]]:
    errors: list[tuple[str, str]] = []
    definitions = (TOOL_SPECS if specs is None else specs)[tool].param_defs
    for name, definition in definitions.items():
        if definition.required and name not in params:
            errors.append((name, "required parameter is missing"))
    for name, value in params.items():
        if name == "binary_path":
            continue
        definition = definitions[name]
        valid_type = {
            "str": lambda item: isinstance(item, str),
            "int": lambda item: (
                (isinstance(item, int) and not isinstance(item, bool))
                or (
                    isinstance(item, float)
                    and item.is_integer()
                )
            ),
            "float": lambda item: (
                isinstance(item, (int, float)) and not isinstance(item, bool)
            ),
            "bool": lambda item: isinstance(item, bool),
            "enum": lambda item: isinstance(item, str),
            "str_list": lambda item: (
                isinstance(item, list)
                and all(isinstance(entry, str) for entry in item)
            ),
        }[definition.type](value)
        if not valid_type:
            errors.append((name, f"expected {definition.type}, got {type(value).__name__}"))
            continue
        # Every declared choice list, whatever the type: execution already
        # refuses a str outside it (`ToolService._coerce_param`), so preflight
        # that let one through passed a run that would be refused at submit.
        if definition.enum_values:
            items = value if definition.type == "str_list" else [value]
            if any(item not in definition.enum_values for item in items):
                errors.append((name, f"must be one of {definition.enum_values}"))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if definition.min_value is not None:
                invalid_min = (
                    value <= definition.min_value
                    if definition.exclusive_min
                    else value < definition.min_value
                )
                if invalid_min:
                    operator = ">" if definition.exclusive_min else ">="
                    errors.append(
                        (name, f"must be {operator} {definition.min_value}")
                    )
            if definition.max_value is not None and value > definition.max_value:
                errors.append((name, f"must be <= {definition.max_value}"))
    return errors


def _shards_inputs(template: Template, known_specs: Mapping[str, Any],
                   reused: Collection[str]) -> bool:
    """Whether the graph splits its runs into shards (map_over, or a root step
    that runs once per input), the case where the shard key must tell runs apart."""
    from topdown_agent.runtime.dag_runner import fans_out_inputs

    targets = {edge.dst for edge in template.edges}
    return any(
        step.step_id not in reused and (
            step.map_over
            or (step.step_id not in targets
                and fans_out_inputs(known_specs.get(step.tool), step.params or {})))
        for step in template.steps
    )


def _reads_all_spectra(template: Template, known_specs: Mapping[str, Any],
                       reused: Collection[str]) -> bool:
    """Whether a root step takes every spectra file in one run (not sharded by sample), the
    only case where two files with one name cannot be told apart (they are staged by name)."""
    from topdown_agent.runtime.dag_runner import fans_out_inputs

    targets = {edge.dst for edge in template.edges}
    return any(
        step.step_id not in reused and step.step_id not in targets
        and _accepts_spectra(known_specs.get(step.tool))
        and step.map_over != MAP_OVER_SAMPLES
        and not fans_out_inputs(known_specs.get(step.tool), step.params or {})
        for step in template.steps
    )


def redundant_conversion_steps(
    template: Template, raw_paths: Iterable[str] = (), *,
    specs: Mapping[str, Any] | None = None, reused: Collection[str] = (),
) -> tuple[str, ...]:
    """Report only conversions whose actual input and output formats are known to match."""
    paths = [str(p) for p in raw_paths]
    if not paths:
        return ()
    known = TOOL_SPECS if specs is None else specs
    result: list[str] = []
    for step in template.steps:
        if not _capable(known, step.tool, "format_converter") or step.step_id in reused:
            continue
        # With no explicit binding, only a root reads the run's raw inputs.
        bindings = tuple(step.inputs or ())
        if bindings:
            if any(b.source != "workflow.raw" for b in bindings):
                continue
        elif any(edge.dst == step.step_id for edge in template.edges):
            continue
        spec = known.get(step.tool)
        definitions = getattr(spec, "param_defs", {}) or {}
        fmt_def = definitions.get("output_format")
        if fmt_def is None:
            continue
        params = dict(step.params or {})
        fmt = params.get("output_format", fmt_def.default)
        choices = tuple(fmt_def.enum_values or ())
        if not isinstance(fmt, str) or not choices or fmt not in choices:
            continue
        ext = "." + fmt.lower().lstrip(".")
        if not any(str(o.pattern).lower() == "*" + ext for o in getattr(spec, "outputs", ()) or ()):
            continue
        if not all(PurePath(p).suffix.lower() == ext for p in paths):
            continue
        extra_filters = False
        for key in ("filters", "chromatogram_filters"):
            value = params.get(key)
            default = getattr(definitions.get(key), "default", None)
            if value and (not isinstance(value, (list, tuple))
                          or not isinstance(default, (list, tuple))
                          or tuple(value) != tuple(default)):
                extra_filters = True
                break
        if extra_filters:
            continue
        harmless = {"output_format", "filters", "chromatogram_filters", "verbose",
                    "single_threaded", "continue_on_error"}
        if any(key not in harmless and value is not None
               and (key not in definitions or value != definitions[key].default)
               for key, value in params.items()):
            continue
        result.append(step.step_id)
    return tuple(result)


def fasta_database_steps(
    template: Template, overrides: Mapping[str, Mapping[str, Any]] | None = None,
    specs: Mapping[str, Any] | None = None,
) -> list[tuple[str, str]]:
    """(step_id, database_path) of every step that names a FASTA in `database_path`,
    in template order, without the database step itself. The parameters are the ones
    the run will use: the caller's `overrides` over the step's own. The single
    definition of "the FASTA the canvas names"."""
    known = TOOL_SPECS if specs is None else specs
    db_step_id = next(
        (s.step_id for s in template.steps if _capable(known, s.tool, "decoy_database_producer")),
        None)
    out: list[tuple[str, str]] = []
    for s in template.steps:
        dbp = {**(s.params or {}), **((overrides or {}).get(s.step_id) or {})}.get("database_path")
        if s.step_id != db_step_id and isinstance(dbp, str) \
                and dbp.lower().endswith((".fas", ".fasta", ".fa")):
            out.append((s.step_id, dbp))
    return out


def uses_database(spec: Any) -> bool:
    """Whether a tool reads a protein library at all (a `database_path` parameter or a
    database / FASTA input slot)."""
    if spec is None:
        return False
    if "database_path" in (getattr(spec, "param_defs", None) or {}):
        return True
    if any(getattr(r, "role", "") == "database" or getattr(r, "type", "") == "fasta"
           for r in getattr(spec, "inputs", ()) or ()):
        return True
    return any(any(str(e).lower().lstrip(".") in ("fasta", "fas", "fa")
                   for e in (getattr(r, "extensions", ()) or ()))
               for r in getattr(spec, "input_roles", ()) or ())


def nearest_databases(
    template: Template, specs: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, list[str]]:
    """For every step, the library(ies) it reads when the run names none: its own
    `database_path` if it has one, else those of the steps upstream (one list per
    parent, de-duplicated, in edge order). With `specs`, a step that reads a library
    and has none of its own or upstream falls back to the first the canvas names (the
    run's fallback), and that fallback travels downstream like any other. More than
    one entry means the graph does not say which library the step uses. The single
    definition of the per-step library: dag_runner and the approval freeze read from
    it, and preflight refuses the ambiguous steps."""
    named = fasta_database_steps(template, overrides, specs)
    own = dict(named)
    first = named[0][1] if named else None
    tool_of = {s.step_id: s.tool for s in template.steps}
    parents: dict[str, list[str]] = {}
    for e in template.edges:
        parents.setdefault(e.dst, []).append(e.src)
    memo: dict[str, list[str]] = {}

    def _near(step_id: str, seen: frozenset[str]) -> list[str]:
        if step_id in own:
            return [own[step_id]]
        if step_id in memo:
            return memo[step_id]
        found: list[str] = []
        for parent in parents.get(step_id, []):
            if parent in seen:          # a cycle is not this rule's to report
                continue
            for db in _near(parent, seen | {step_id}):
                if db not in found:
                    found.append(db)
        if not found and first and specs is not None \
                and uses_database(specs.get(tool_of.get(step_id))):
            found = [first]
        memo[step_id] = found
        return found

    return {s.step_id: _near(s.step_id, frozenset()) for s in template.steps}


def _canonical_db(db: str, workspace: str | os.PathLike[str] | None) -> str | None:
    """One name for a library however it is spelled, or None when it cannot be told.

    A relative path is the workspace's; with no workspace it names nothing (the
    process's own directory is not where the files are), so no conclusion is drawn
    from it. `..` and links are resolved; Windows folds case."""
    path = db.strip().replace("\\", "/")
    if PureWindowsPath(path).drive and not os.path.isabs(path):
        real = posixpath.normpath(path)               # a drive path read on another OS
    else:
        if not os.path.isabs(path):
            if not workspace:
                return None
            path = os.path.join(str(workspace), path)
        real = os.path.realpath(path)
    return real.casefold() if IS_WINDOWS else real


def _typed_extensions(spec: Any) -> tuple[str, ...]:
    """The extensions of the artifact types of the slots that list none of their own."""
    untyped = [slot.type for slot in getattr(spec, "inputs", ()) if not slot.extensions]
    if not untyped:
        return ()
    table = _artifact_table()
    return tuple(ext for t in untyped if t in table for ext in table[t].extensions)


@lru_cache(maxsize=1)
def _artifact_table() -> dict[str, Any]:
    from topdown_agent.service import artifact_types
    return artifact_types.load()


def _rule_issues(template: Template, specs: Mapping[str, Any], params_of: Any,
                 reused: Collection[str], **run: Any) -> list[SemanticIssue]:
    """The steps' own requires/conflicts rules (meta.yml validate[], service/checks.py)."""
    from topdown_agent.service.checks import PREFLIGHT_RULES, rule_message
    from topdown_agent.service.packs.fields import effective_values

    out = []
    for st in (st for st in template.steps if st.step_id not in reused):
        spec = specs.get(st.tool)
        rules = [r for r in getattr(spec, "validate_rules", ()) if r.rule in PREFLIGHT_RULES]
        if not rules:
            continue
        values = effective_values(spec, params_of(st))
        for rule in rules:
            message = rule_message(rule, values, step=st.step_id, **run)
            if message is not None:
                out.append(SemanticIssue("error", rule.code, f"steps.{st.step_id}.params.{rule.params[0]}",
                                         message))
    return out


def _derivation_target(specs: Mapping[str, Any], tool: str) -> Any:
    """What sample_derive.derive reads: the run's own spec of ``tool``; a builtin one is named
    (derive looks the name up in the builtins, and callers that watch derive see the name)."""
    spec = specs.get(tool)
    return tool if spec is TOOL_SPECS.get(tool) else spec


def _resolved_params(spec: Any, params: dict[str, Any]) -> Mapping[str, Any]:
    from topdown_agent.service.packs.fields import effective_values

    if spec is not None and getattr(spec, "param_defs", None):
        return effective_values(spec, params)
    return params


def _output_types(spec: Any) -> tuple[str, ...]:
    return tuple(o.type for o in getattr(spec, "outputs", ()) if getattr(o, "type", None))


def _step_preflight_issues(spec: Any, step_view: Any, graph: Any) -> list[Any]:
    """Collect issues from declarative pack graph rules."""
    from topdown_agent.service.graph_rules import evaluate_step

    return list(evaluate_step(spec, step_view, graph))


def _graph_view(template: Template, specs: Mapping[str, Any], params_of: Any,
                reused: Collection[str], **run: Any) -> Any:
    """The graph as a tool's ``preflight`` hook sees it: capabilities, parameters and edges."""
    from topdown_agent.service.packs.graph import Binding, GraphView, StepView

    steps = {st.step_id: StepView(
        step_id=st.step_id, params=dict(st.params or {}), effective=params_of(st),
        capabilities=tuple(getattr(specs.get(st.tool), "capabilities", ())),
        inputs=tuple(Binding(b.name, b.source, b.step_source) for b in st.inputs),
        reused=st.step_id in reused,
        fanout_blocked_by=tuple(getattr(specs.get(st.tool), "fanout_blocked_by_params", ())),
        resolved_params=_resolved_params(specs.get(st.tool), params_of(st)),
        output_types=_output_types(specs.get(st.tool)))
        for st in template.steps}
    raw_paths = tuple(run.pop("raw_paths"))
    return GraphView(steps=steps, edges=tuple((e.src, e.dst) for e in template.edges),
                     raw_paths=raw_paths,
                     spectra=tuple(p for p in raw_paths if _ends_with_any(str(p), _RAW_EXTS)), **run)


def preflight_template(
    template: Template,
    *,
    raw_paths: Iterable[str] = (),
    fasta_path: str | None = None,
    annotation_path: str | None = None,
    dataset_context: dict[str, Any] | None = None,
    submitting: bool = False,
    specs: Mapping[str, Any] | None = None,
    reused: Collection[str] = (),
    unavailable: Mapping[str, Any] | None = None,
    requirements_id: str | None = None,
    workspace: str | os.PathLike[str] | None = None,
    has_samples: bool = False,
    samples: Any = None,
) -> DagPreflightReport:
    """Validate semantics that adjacency/cycle checks cannot express.

    ``reused`` names steps the run takes as already done (dag_plan.plan_scope):
    they read no input, so nothing is reported missing for them.

    ``unavailable`` ({tool: ToolStatus}, from `tool_status`) names the tools
    that cannot run here (missing or switched off). It is off by default so a
    template can still be saved on a machine that lacks one of its tools. A
    step on such a tool is a warning while drafting and an error when
    ``submitting`` (DEC-028 §3).

    ``has_samples``: the run carries a sample manifest (P3-A2). Its samples are keyed by
    ``sample_key`` instead of the file name up to the first dot, so SHARD_KEY_CLASH does not
    apply, and INPUT_NAME_CLASH only to a spectra step that reads every file at once.

    ``samples``: the run's ``SampleSet`` (P3-A3). The checks read each step's parameters with what
    the manifest derives for it added (``sample_derive.derive``, the call the run makes), so a
    manifest's annotation satisfies MISSING_ANNOTATION and its derived experiments meet
    EXPERIMENTS_NEED_PER_RUN_PSMS.

    ``requirements_id`` is the template this graph came from, when it did: a
    one-shot DAG is named `oneshot-<hash>`, so without it the template's data
    requirements (TEMPLATE_DATA_REQUIREMENTS) never matched anything (PF-6).
    """
    known_specs = TOOL_SPECS if specs is None else specs
    # Materialise once: two rules below read it (MISSING_RAW_INPUT and
    # REDUNDANT_CONVERSION), and a generator would arrive empty at the second.
    raw_paths = tuple(raw_paths)
    errors: list[SemanticIssue] = []
    warnings: list[SemanticIssue] = []
    context = dataset_context or {}
    requirements_name = requirements_id or template.id
    template_requirements = TEMPLATE_DATA_REQUIREMENTS.get(requirements_name, {})
    step_by_id = {step.step_id: step for step in template.steps}
    has_database_step = any(
        _capable(known_specs, step.tool, "decoy_database_producer") for step in template.steps
    )

    # What the manifest adds to each step: the run's derivation, so the checks and the run agree.
    derived: dict[str, dict[str, Any]] = {}
    from topdown_agent.runtime import sample_derive
    lfq_reports = sample_derive.lfq_report_steps(
        ((st.step_id, st.tool, st.params or {}) for st in template.steps),
        ((e.src, e.dst) for e in template.edges), known_specs)
    if samples is not None or lfq_reports:
        custom = sample_derive.custom_report_groups(
            ((st.tool, st.params or {}) for st in template.steps), known_specs)
        for st in template.steps:
            try:
                derived[st.step_id] = sample_derive.derive(
                    _derivation_target(known_specs, st.tool), st.params or {}, samples,
                    Path("<derived>"), custom_groups=custom,
                    per_run=st.step_id in lfq_reports).params
            except sample_derive.DeriveError as exc:
                errors.append(SemanticIssue("error", str(exc).split(":", 1)[0],
                                            f"steps.{st.step_id}", str(exc)))

    def params_of(st: Any) -> dict[str, Any]:
        return {**(st.params or {}), **derived.get(st.step_id, {})}

    graph = _graph_view(template, known_specs, params_of, reused, raw_paths=raw_paths,
                        annotation_path=annotation_path, context=context, submitting=submitting)
    late: list[SemanticIssue] = []          # tool checks reported after the per-step ones

    # Before everything else, so the first thing a refusal says is the tool.
    for step in template.steps:
        if getattr(step, "kind", "tool") == "verify":
            continue
        stopped = (unavailable or {}).get(step.tool)
        if stopped is None or step.step_id in reused:
            continue
        issue = SemanticIssue(
            "error" if submitting else "warning", "TOOL_UNAVAILABLE",
            f"steps.{step.step_id}.tool",
            (stopped.reason_with_code() if hasattr(stopped, "reason_with_code") else stopped.reason)
            or f"{step.tool} is not available on this machine")
        (errors if submitting else warnings).append(issue)

    edge_pairs: set[tuple[str, str]] = set()
    for edge in template.edges:
        pair = (edge.src, edge.dst)
        if pair in edge_pairs:
            errors.append(SemanticIssue(
                "error", "DUPLICATE_EDGE", "edges",
                f"duplicate edge {edge.src} → {edge.dst}",
            ))
        edge_pairs.add(pair)

    explicit_dbs: dict[str, list[str]] = {}
    for step_id, db in fasta_database_steps(template, specs=known_specs):
        key = _canonical_db(db, workspace)
        if key is not None:
            explicit_dbs.setdefault(key, []).append(f"{step_id}: {db}")
    if len(explicit_dbs) > 1 and fasta_path:
        # A run-level FASTA is the one library of the whole run and wins over each
        # step's own `database_path` (dag_runner step_params), so the others would be
        # silently replaced (PD-5, A tier).
        errors.append(SemanticIssue(
            "error", "MULTIPLE_DATABASES", "steps",
            "这次运行指定了统一的蛋白库，会覆盖各步骤自己指定的不同蛋白库；请去掉统一蛋白库，或把这些步骤拆成多个流程。这些步骤各自指定了不同的蛋白库："
            + "；".join(v[0] for v in explicit_dbs.values())))
    elif len(explicit_dbs) > 1 and has_database_step:
        # One decoy database step makes ONE decoy library, and the whole-graph scan
        # (service/binding.py) hands it to every search that has no edge of its own, so
        # each search's own `database_path` would be replaced by it.
        errors.append(SemanticIssue(
            "error", "MULTIPLE_DATABASES", "steps",
            "流程里的蛋白库处理步骤只产生一份带诱饵的库，会替换各搜库步骤自己指定的不同蛋白库；"
            "请去掉该步骤并为各搜库步骤使用已带诱饵的库，或拆成多个流程。这些步骤各自指定了不同的蛋白库："
            + "；".join(v[0] for v in explicit_dbs.values())))
    elif len(explicit_dbs) > 1:
        # Without one, every chain reads the nearest library upstream of it (PD-5, B
        # tier). Only a step whose upstream names two different libraries cannot be
        # settled.
        for step_id, dbs in nearest_databases(template, known_specs).items():
            if not uses_database(known_specs.get(step_by_id[step_id].tool)):
                continue
            if len({k for k in (_canonical_db(d, workspace) for d in dbs) if k is not None}
                   | {d for d in dbs if _canonical_db(d, workspace) is None}) > 1:
                errors.append(SemanticIssue(
                    "error", "MULTIPLE_DATABASES", f"steps.{step_id}",
                    f"步骤 {step_id} 的上游指定了不同的蛋白库，无法确定它该用哪一个："
                    + "；".join(dbs) + "。请在该步骤上直接指定蛋白库，或拆成多个流程。"))

    for step in template.steps:
        if getattr(step, "kind", "tool") == "verify":
            continue
        for field, message in _param_value_errors(step.tool, params_of(step), known_specs):
            if (
                field not in params_of(step)
                and message == "required parameter is missing"
                and _filled_at_run_time(
                    known_specs.get(step.tool), field,
                    fasta=bool(has_database_step or fasta_path or any(
                        _ends_with_any(str(p), _FASTA_EXTS) for p in raw_paths)
                        or any(b.source == "workflow.fasta"
                               for st in template.steps for b in st.inputs)),
                    annotation=bool(annotation_path))
            ):
                # Nothing on the canvas sets this param, but something will
                # fill it before the tool runs: a database step's decoy output,
                # or the run-level FASTA / annotation (binding.py
                # puts them in the workflow candidate pool and the slot's
                # `as: param:` writes the file back into params). Rejecting
                # here made every workbench canvas run fail — the workbench
                # keeps its FASTA on the tab, never in a step.
                continue
            errors.append(SemanticIssue(
                "error",
                "INVALID_PARAM_VALUE",
                f"steps.{step.step_id}.params.{field}",
                message,
            ))

        spec = known_specs[step.tool]
        from topdown_agent.service.modification_contract import modification_hints, modification_file_hints
        if step.step_id not in reused:
            for hint in (modification_hints(spec, params_of(step))
                         + modification_file_hints(spec, params_of(step), workspace)):
                warnings.append(SemanticIssue(
                    "warning", hint["code"],
                    f"steps.{step.step_id}.params.{hint['field']}", hint["message"]))
        if (step.step_id not in reused
                and any(fp.format == "diann_library" for fp in getattr(spec, "file_params", ()))):
            from topdown_agent.service.input_formats import diann_library_paths, validate_diann_library_format
            try:
                libraries = diann_library_paths(params_of(step))
            except ValueError as exc:
                errors.append(SemanticIssue(
                    "error", "INVALID_PARAM_VALUE",
                    f"steps.{step.step_id}.params.extra_cmdline", str(exc)))
                libraries = []
            for library in libraries:
                if not library.is_absolute() and workspace:
                    library = Path(workspace) / library
                note = validate_diann_library_format(library, spec.version, workspace_root=workspace)
                if note:
                    warnings.append(SemanticIssue(
                        "warning", "INPUT_FORMAT_HINT",
                        f"steps.{step.step_id}.params.library_path", note))
        supported = tuple(ext.lower() for ext in spec.supported_input_extensions)
        compatible_extensions = (
            *supported,
            *_typed_extensions(spec),
        )
        for binding in step.inputs:
            if not binding.name.strip():
                errors.append(SemanticIssue(
                    "error", "EMPTY_INPUT_ROLE",
                    f"steps.{step.step_id}.inputs",
                    "input role must not be empty",
                ))
            # Judge the ROLE this binding fills, not the tool as a whole. The
            # tool-level list mixes every role together, so both directions
            # came out wrong for a search engine: `workflow.fasta -> database`
            # was refused because the top-level list holds only spectra, and
            # `workflow.raw -> database` was accepted because the tool takes
            # spectra *somewhere*. Measured on a registered Comet: the FASTA
            # was refused, the agent rebound the database to the spectra
            # source, preflight passed, and the run died at submit with
            # "needs input(s) for ['database']".
            #
            # Only 2 of 32 built-in specs carry `input_roles`, so the
            # tool-level list stays the fallback — but say so, or "no role
            # data" quietly becomes "checked and fine".
            role_exts = _role_extensions(spec, binding.name)
            judged = role_exts if role_exts is not None else supported
            source_unknown = (
                (binding.source == "workflow.raw" and not raw_paths)
                or (binding.source == "workflow.fasta" and not fasta_path
                    and not any(_ends_with_any(str(p), _FASTA_EXTS) for p in raw_paths))
            )
            if role_exts is not None and getattr(spec, "positional_roles", ()) and source_unknown:
                warnings.append(SemanticIssue(
                    "warning", "ROLE_EXTENSIONS_UNKNOWN",
                    f"steps.{step.step_id}.inputs.{binding.name}",
                    f"{step.tool}'s {binding.name} accepts {role_exts}; "
                    "the run's input format is not known yet",
                ))
            if role_exts is None and _role_data_matters(spec):
                warnings.append(SemanticIssue(
                    "warning", "ROLE_EXTENSIONS_UNKNOWN",
                    f"steps.{step.step_id}.inputs.{binding.name}",
                    f"{step.tool} declares no per-role extensions; "
                    f"{binding.name} was judged against the tool's whole "
                    f"input list {supported}",
                ))
            refused_by_extension = False
            for source, wanted, label in (
                ("workflow.raw", _RAW_EXTS, "workflow.raw spectra"),
                ("workflow.fasta", _FASTA_EXTS, "workflow.fasta"),
            ):
                accepts = (any(ext not in _FASTA_EXTS for ext in judged)
                           if source == "workflow.raw" and role_exts is not None
                           else any(ext in wanted for ext in judged))
                if binding.source != source or accepts:
                    continue
                if role_exts is None and _names_typed_slot(spec, binding):
                    # No per-role list, only the whole tool's: the typed slot says what
                    # it takes and `_slot_refuses_source` below
                    # judges it. Judging here as well refused `workflow.fasta ->
                    # database` while the binding plan injected it (PD-3).
                    continue
                if role_exts is None:
                    message = f"{step.tool} does not accept {label}"
                else:
                    message = (f"{step.tool}'s {binding.name} takes "
                               f"{list(judged)}, not {label}")
                    if source == "workflow.raw" and any(ext in _FASTA_EXTS for ext in judged):
                        message += "; bind this input to workflow.fasta"
                    if any(ext in wanted for ext in supported):
                        # This exact binding passed until role-aware judging
                        # existed, because the tool takes that source in some
                        # OTHER role. A saved workflow can be carrying it, and
                        # turning red with no explanation is its own defect —
                        # say why it used to pass and what to do about it.
                        message += (
                            f" (this was accepted until now because {step.tool} "
                            f"takes {label} in another input; rebind "
                            f"{binding.name} or bind it to a step's output)")
                refused_by_extension = True
                errors.append(SemanticIssue(
                    "error", "INCOMPATIBLE_WORKFLOW_SOURCE",
                    f"steps.{step.step_id}.inputs.{binding.name}", message,
                ))
            # The extension lists above are per tool, or per role for the few
            # specs that carry them; a typed slot says what its role takes even
            # when the tool as a whole takes both kinds of file (e.g. raw
            # bound to a database slot, or a FASTA bound to a spectra slot).
            if not refused_by_extension:
                slot_problem = _slot_refuses_source(spec, binding, raw_paths)
                if slot_problem:
                    errors.append(SemanticIssue(
                        "error", "INCOMPATIBLE_WORKFLOW_SOURCE",
                        f"steps.{step.step_id}.inputs.{binding.name}", slot_problem,
                    ))
            if binding.suffix and compatible_extensions and not any(
                binding.suffix.lower().endswith(ext)
                or ext.endswith(binding.suffix.lower())
                for ext in compatible_extensions
            ):
                errors.append(SemanticIssue(
                    "error", "INCOMPATIBLE_ARTIFACT",
                    f"steps.{step.step_id}.inputs.{binding.name}",
                    f"artifact filter {binding.suffix} is incompatible with "
                    f"{step.tool} inputs {compatible_extensions}",
                ))

        for issue in _step_preflight_issues(spec, graph.steps[step.step_id], graph):
            found = SemanticIssue(issue.severity, issue.code, issue.field, issue.message)
            (late if issue.late else errors if issue.severity == "error" else warnings).append(found)

        if step.map_over == MAP_OVER_SAMPLES:
            if not has_samples:
                (errors if submitting else warnings).append(SemanticIssue(
                    "error" if submitting else "warning", "SAMPLES_REQUIRED",
                    f"steps.{step.step_id}.map_over",
                    f"步骤 {step.step_id} 按样本清单分片（map_over: samples），"
                    "但这个流程没有引用样本清单；请先建立样本清单并在流程里选用"))
        elif (
            step.map_over
            and not _capable(known_specs, step_by_id[step.map_over].tool, "spectra_producer")
        ):
            errors.append(SemanticIssue(
                "error", "INVALID_FANOUT_AXIS",
                f"steps.{step.step_id}.map_over",
                "map_over must name the upstream spectra producer so shards "
                "represent LC-MS runs rather than rank artifacts",
            ))

    late += _rule_issues(template, known_specs, params_of, reused, context=context, submitting=submitting,
                         run_inputs={"annotation": annotation_path, "fasta": fasta_path})
    errors.extend(i for i in late if i.severity == "error")
    warnings.extend(i for i in late if i.severity != "error")
    tmt_steps = [st for st in template.steps if _capable(known_specs, st.tool, "isobaric_integration")]

    # A decoy library is recognised by its prefix: what a decoy-string writer writes
    # and what the steps reading it look for must be the same string. Each reader is
    # compared only with the decoy-writer step its database actually binds to.
    dd_steps = [st for st in template.steps
                if _capable(known_specs, st.tool, "decoy_string_writer") and st.step_id not in reused]
    if dd_steps:
        from topdown_agent.runtime.dag_plan import _simulated_products, _simulated_workflow_inputs
        from topdown_agent.service.binding import SampleSelectionError, resolve as _resolve_binding

        products = _simulated_products(template, known_specs)
        workflow = _simulated_workflow_inputs(template, raw_paths)
        if samples is not None:
            workflow["raw"] = list(samples.files.values())
        dd_ids = {st.step_id for st in dd_steps}
        readers_of: dict[str, list[tuple[str, str, str]]] = {sid: [] for sid in dd_ids}
        for st in template.steps:
            spec_ = known_specs.get(st.tool)
            pdef = getattr(spec_, "param_defs", {}).get("decoy_prefix")
            if pdef is None or st.step_id in reused or not getattr(spec_, "inputs", ()):
                continue
            if str(params_of(st).get("database_path") or "").strip():
                continue          # reads a library of its own
            want = str(params_of(st).get("decoy_prefix") or pdef.default or "")
            try:
                bindings = _resolve_binding(template, st, products, workflow, known_specs,
                                            samples=samples).bindings
            except SampleSelectionError:
                # The compiled plan below reports the selection refusal once.
                continue
            for rec in bindings:
                if rec.get("source_step") in dd_ids:
                    readers_of[rec["source_step"]].append((st.step_id, st.tool, want))
        for dd in dd_steps:
            readers = readers_of[dd.step_id]
            dd_params = params_of(dd)
            dd_defs = getattr(known_specs.get(dd.tool), "param_defs", {})
            tag = str(dd_params.get("decoy_string") or getattr(dd_defs.get("decoy_string"), "default", "") or "")
            pos = str(dd_params.get("decoy_string_position")
                      or getattr(dd_defs.get("decoy_string_position"), "default", "prefix"))
            if pos != "prefix":
                # Decoy-prefix readers identify decoys by prefix only; for the other readers
                # suffix support was not verified, so they only get a warning.
                hard = [sid for sid, tool, _ in readers if _capable(known_specs, tool, "decoy_prefix_reader")]
                soft = [sid for sid, tool, _ in readers if not _capable(known_specs, tool, "decoy_prefix_reader")]
                if hard:
                    errors.append(SemanticIssue(
                        "error", "DECOY_PREFIX_MISMATCH", f"steps.{dd.step_id}.params.decoy_string_position",
                        f"步骤 {dd.step_id}（{dd.tool}）把 {tag} 加在蛋白名后面（{pos}），"
                        f"步骤 {'、'.join(hard)} 只按前缀识别反向序列，会判定数据库没有诱饵。"
                        "请把 decoy_string_position 改为 prefix。"))
                elif soft:
                    warnings.append(SemanticIssue(
                        "warning", "DECOY_SUFFIX_UNVERIFIED", f"steps.{dd.step_id}.params.decoy_string_position",
                        f"步骤 {dd.step_id}（{dd.tool}）把 {tag} 加在蛋白名后面（{pos}）；"
                        f"步骤 {'、'.join(soft)} 是否按后缀识别反向序列未经验证，建议改为 prefix。"))
                continue
            bad = [(sid, want) for sid, _, want in readers if want and want != tag]
            if bad:
                errors.append(SemanticIssue(
                    "error", "DECOY_PREFIX_MISMATCH", f"steps.{dd.step_id}.params.decoy_string",
                    f"步骤 {dd.step_id}（{dd.tool}）生成的反向序列前缀是 {tag}（decoy_string），"
                    f"但 {'、'.join(f'步骤 {sid} 的 decoy_prefix 是 {want}' for sid, want in bad)}；"
                    "两边前缀不一致时，下游识别不到反向序列，MSFragger 会判定数据库没有诱饵并拒绝提交。"
                    f"请把 {dd.step_id} 的 decoy_string 改为 {bad[0][1]}，或把这些步骤的 decoy_prefix 改为 {tag}。"))

    labeling = str(context.get("labeling", "") or "").lower()
    if tmt_steps and labeling and not labeling.startswith(_ISOBARIC_LABELS):
        errors.append(SemanticIssue(
            "error", "LABELING_MISMATCH", "dataset_context.labeling",
            f"{tmt_steps[0].tool} requires TMT/iTRAQ data, got {labeling!r}",
        ))
    if tmt_steps and not labeling:
        warnings.append(SemanticIssue(
            "warning", "LABELING_UNVERIFIED", "dataset_context.labeling",
            "isobaric labeling metadata was not supplied; confirm TMT/iTRAQ data",
        ))

    required_label_prefixes = tuple(
        str(value).lower()
        for value in (
            template_requirements.get("labeling_prefixes")
            or context.get("requires_labeling_prefixes")
            or []
        )
    )
    if submitting and required_label_prefixes:
        if not labeling:
            errors.append(SemanticIssue(
                "error", "DATASET_CONTEXT_REQUIRED",
                "dataset_context.labeling",
                f"{requirements_name} requires labeling metadata matching "
                f"{required_label_prefixes}",
            ))
        elif not labeling.startswith(required_label_prefixes):
            errors.append(SemanticIssue(
                "error", "LABELING_MISMATCH",
                "dataset_context.labeling",
                f"{requirements_name} requires {required_label_prefixes}, got {labeling!r}",
            ))

    requires_high_res = bool(
        template_requirements.get("high_resolution_ms2")
        or context.get("requires_high_resolution_ms2")
    )
    high_res = context.get("high_resolution_ms2")
    if submitting and requires_high_res and high_res is not True:
        errors.append(SemanticIssue(
            "error", "MS2_RESOLUTION_MISMATCH",
            "dataset_context.high_resolution_ms2",
            "this workflow requires high-resolution MS2 data",
        ))

    required_analyzer = str(
        template_requirements.get("ms2_analyzer")
        or context.get("requires_ms2_analyzer")
        or ""
    ).lower()
    actual_analyzer = str(context.get("ms2_analyzer", "") or "").lower()
    if (
        submitting
        and required_analyzer
        and required_analyzer not in actual_analyzer
    ):
        errors.append(SemanticIssue(
            "error", "MS2_ANALYZER_MISMATCH",
            "dataset_context.ms2_analyzer",
            f"{requirements_name} requires {required_analyzer} MS2 data",
        ))

    if submitting:
        raw_list = [str(path) for path in raw_paths]
        consumes_raw = any(
            step.step_id not in reused
            and not any(edge.dst == step.step_id for edge in template.edges)
            and _accepts_spectra(known_specs.get(step.tool))
            for step in template.steps
        )
        if consumes_raw and not any(_ends_with_any(path, _RAW_EXTS) for path in raw_list):
            errors.append(SemanticIssue(
                "error", "MISSING_RAW_INPUT", "raw_paths",
                "the DAG has a spectra root but no supported RAW/mzML input",
            ))
        for clash in (input_name_clashes(raw_list)
                      if not has_samples or _reads_all_spectra(template, known_specs, reused) else ()):
            errors.append(SemanticIssue(
                "error", "INPUT_NAME_CLASH", "raw_paths",
                f"{clash}; inputs are staged by file name, so one would replace the other. "
                "Rename or copy one of them.",
            ))
        # With a manifest the first-dot rule is only off for `map_over: samples` (keyed by
        # sample_key). A `map_over: <step id>` still shards by the first dot of a name.
        by_sample_key = has_samples and all(
            not step.map_over or step.map_over == "samples" for step in template.steps)
        if not by_sample_key and _shards_inputs(template, known_specs, reused):
            spectra = [path for path in raw_list if _ends_with_any(path, _RAW_EXTS)]
            for clash in shard_key_clashes(spectra):
                errors.append(SemanticIssue(
                    "error", "SHARD_KEY_CLASH", "raw_paths",
                    f"{clash}; the run is split by the file name up to its first dot, so "
                    "these runs would be merged into one. Rename the runs so each differs "
                    "before the first dot (HeLa_rep1, HeLa_rep2).",
                ))
        producer = next((st for st in template.steps
                         if _capable(known_specs, st.tool, "decoy_database_producer")), None)
        if producer is not None:
            candidate = fasta_path or next(
                (path for path in raw_list if _ends_with_any(path, _FASTA_EXTS)),
                None,
            )
            if not candidate:
                errors.append(SemanticIssue(
                    "error", "MISSING_FASTA", "fasta_path",
                    f"{producer.tool} requires a target FASTA: put the .fasta "
                    "(or .fa/.fas) file in the run's datasets next to the spectra — "
                    "binding workflow.fasta in the graph only names that input, "
                    "it does not supply the file",
                ))

    for step_id in redundant_conversion_steps(template, raw_paths, specs=known_specs, reused=reused):
        step = step_by_id[step_id]
        format_def = known_specs[step.tool].param_defs["output_format"]
        output_format = (step.params or {}).get("output_format", format_def.default)
        warnings.append(SemanticIssue(
            "warning", "REDUNDANT_CONVERSION", f"steps.{step_id}",
            f"every input to {step_id} is already in its selected output format ({output_format}) "
            "and no non-default filtering or processing is configured. "
            "Consider whether the conversion step is needed, "
            "including for its place in the workflow and its output encoding.",
        ))

    warnings.extend(SemanticIssue(**w) for w in edge_warnings(
        template.steps, template.edges, known_specs, raw_paths=raw_paths, samples=samples))
    # A submission with no FASTA among its datasets cannot bind one; a preflight of a graph
    # still being drawn does not know yet.
    candidate_fasta = fasta_path or next(
        (str(p) for p in raw_paths if _ends_with_any(str(p), _FASTA_EXTS)), None)
    fasta_given = bool(candidate_fasta) if submitting else (True if candidate_fasta else None)
    compiled = compile_execution_plan(template, specs=known_specs, reused=reused,
                                      raw_paths=raw_paths, samples=samples,
                                      fasta_given=fasta_given, fasta_path=candidate_fasta,
                                      use_actual_fasta=True)
    for gap in compiled.missing_inputs:
        errors.append(SemanticIssue(
            "error", gap["code"],
            f"steps.{gap['step_id']}.inputs.{gap['role']}", gap["reason"],
        ))
    plan = compiled.as_dict()
    for item in plan.get("unchecked_inputs", ()):
        if item.get("reason") in _UNCHECKED_ROLE_REASONS:
            warnings.append(SemanticIssue(
                "warning", "INPUT_ROLES_UNDECLARED", f"steps.{item['step_id']}.inputs",
                f"{item['reason']}; input order and formats could not be checked",
            ))
    for dependency in plan["implicit_dependencies"]:
        warnings.append(SemanticIssue(
            "warning", "IMPLICIT_RUNTIME_WIRING", "execution_plan",
            f"{dependency['from']} → {dependency['to']}: {dependency['reason']}",
        ))

    return DagPreflightReport(tuple(errors), tuple(warnings), plan)
