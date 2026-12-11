"""Typed input binding, read-only.

`resolve` computes which files each typed input slot of a step
(`ToolSpec.inputs`) would be bound to. It is what `dag_runner` binds through
and what `dag_plan` compiles its execution plan from. It replaced earlier
by-name binding rules so graph wiring depends purely on declared slot types
and scopes. Pure: no IO, no content sniffing.

Rules:
1. Explicit template bindings (`templates.models.InputBinding`) come first. A
   binding fills the slot with its role when its files fit that slot's type,
   else the first open slot they fit, else the slot with its role anyway.
2. Every other slot draws candidates from its `from_` scope:
     parent   — the direct upstream steps (for a root step: the workflow inputs)
     nearest  — ancestors, nearest first, then the workflow inputs
     workflow — the workflow inputs only
   A candidate's type must satisfy the slot's (`artifact_types.satisfies`).
   A produced file is typed by its producer's `outputs` (fnmatch on the file
   name, `file` when nothing matches); workflow raw files by extension, the
   workflow FASTA as `fasta`, the annotation as `annotation_tsv`.
3. A single slot prefers a later upstream product to its ancestors and to
   workflow inputs. Unrelated candidates require an explicit choice; a
   `multiple` slot takes every candidate at the nearest distance.
4. Each choice is a binding record `{role, files, source_step, wiring, reason}`
   (one per source step), wiring edge | ancestor | workflow | workflow_scan |
   param_injection. Taking from a step that is not a direct parent adds a
   synthetic edge. A slot declared `as_="param:X"` whose step already sets X to
   something else records an override `{param, requested, effective, reason}`:
   the binding is injected at run time and wins.
5. A required slot nothing fills is `MISSING_INPUT`. An `as_` slot that
   resolves to nothing while its parameter is already set is satisfied.

The sequence database is the one exception to "candidates come from `from_`"
(rule 2). A library is a workflow-wide resource, not something that flows along
an edge: migrated templates often draw no database->search edge at
all, so `nearest` cannot reach the decoy library across the branch and the slot
would fall back to the user's plain target FASTA — which makes MSFragger emit 0
decoys and silently invalidates every FDR downstream. So a slot that a
`fasta.target_decoy` would satisfy, and that nothing inside the graph fills,
scans the WHOLE graph for a step declaring that output type: exactly one is
taken (`wiring="workflow_scan"`, plus a synthetic ordering edge and, for an
`as_` slot, an override record); more than one is a conflict the template author
must settle explicitly; none leaves the workflow FASTA fallback standing.
Nothing but the library gets this cross-branch scan.

"Any one of" groups: a tool that takes one input in several formats declares
`<role>` plus `<role>_<type>` alternatives, all required=False. A slot whose
role is `<base>_<its own type>`, with `<base>` another slot's role, joins that
slot's group. A group binds only the member with the best candidate (rule 3) —
downstream feature finder after binary conversion gets the .pbf, not the workflow .raw as well. When no
member resolves, the meta.yml's `required_groups` says whether validation
rejects the step.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from pathlib import PurePath
from typing import Any, NamedTuple

from ..data_kinds import data_kinds, spectra_types
from . import input_rules_checks
from .artifact_types import satisfies

MISSING_INPUT = "MISSING_INPUT"
WORKFLOW_SCAN = "workflow_scan"
DECOY_DB = "fasta.target_decoy"

_RAW_TYPES = spectra_types()   # from schemas/data-kinds.json
_FASTA_EXTS = tuple(e.lower() for k in data_kinds() if k.role == "fasta" for e in k.extensions)
_WORKFLOW = float("inf")   # distance of the workflow inputs: past every ancestor
#: Every type a workflow input can have (see `_workflow_candidates`).
_WORKFLOW_TYPES = (*_RAW_TYPES.values(), "file", "fasta", "annotation_tsv")


def raw_type_of(path: str) -> str:
    """The artifact type a workflow spectra file has, by extension."""
    return _RAW_TYPES.get(PurePath(path).suffix.lower(), "file")


def declared_input_slots(spec: Any) -> tuple[Any, ...]:
    """Return the typed slots, or the per-role declarations when types are absent."""
    return tuple(getattr(spec, "inputs", ()) or getattr(spec, "input_roles", ()) or ())


def _slot_accepts_type(have: str, slot: Any) -> bool:
    if not satisfies(have, slot.type):
        return False
    return not any(satisfies(have, bad) for bad in (getattr(slot, "reject_types", ()) or ()))


def can_connect(from_spec: Any, to_spec: Any) -> bool:
    """Allow when either side has no concrete types; else match via ``_slot_accepts_type``."""
    if from_spec is None or to_spec is None:
        return False
    outs = getattr(from_spec, "outputs", ()) or ()
    ins = getattr(to_spec, "inputs", ()) or ()
    concrete_out = any(getattr(o, "type", "file") != "file" for o in outs)
    concrete_in = any(getattr(i, "type", "file") != "file" for i in ins)
    if not concrete_out or not concrete_in:
        return True
    return any(_slot_accepts_type(o.type, i) for o in outs for i in ins)


class SampleSelectionError(ValueError):
    code = "INVALID_SAMPLE_SELECTION"
    codes = [code]


class AmbiguousInputError(ValueError):
    """A single input role has more than one equally valid source."""

    def __init__(self, role: str, message: str):
        super().__init__(message)
        self.role = role


class EmptyInputBindingError(SampleSelectionError):
    code = "EMPTY_INPUT_BINDING"
    codes = [code]

    def __init__(self, message: str, *, role: str):
        super().__init__(message)
        self.role = role


def selected_raw_files(binding: Any, raw_files: Sequence[str], samples: Any) -> list[str]:
    """Resolve enabled manifest keys, then intersect a shard's inputs. No path input."""
    keys = getattr(binding, "sample_keys", None)
    if keys is None:
        return list(raw_files)
    if samples is None:
        raise SampleSelectionError("sample_keys requires this tab's confirmed sample manifest version")
    unknown = [k for k in keys if k not in samples.keys]
    if unknown:
        raise SampleSelectionError(
            f"sample_keys contains nonexistent or disabled samples in manifest "
            f"{samples.manifest_id} v{samples.version}: {', '.join(unknown)}")
    from topdown_agent.path_bounds import path_key

    wanted = {path_key(samples.files[k]) for k in keys}
    return [p for p in raw_files if path_key(p) in wanted]


def step_sample_keys(step: Any, samples: Any, spec: Any) -> set[str] | None:
    """Validate selections and return their union for the samples fan-out axis."""
    selected: set[str] | None = None
    for b in getattr(step, "inputs", ()) or ():
        if getattr(b, "sample_keys", None) is None:
            continue
        files = selected_raw_files(b, list(samples.files.values()) if samples else [], samples)
        slot = next((s for s in declared_input_slots(spec) if s.role == b.name), None)
        typed = bool(getattr(spec, "inputs", ()) or ())
        if typed:
            matches = slot is not None and all(satisfies(raw_type_of(p), slot.type) for p in files)
        else:
            exts = tuple(str(e).lower() for e in getattr(slot, "extensions", ()) or ())
            matches = bool(exts) and all(str(p).lower().endswith(exts) for p in files)
        if not matches:
            raise SampleSelectionError(
                f"sample_keys for {step.step_id}.{b.name} does not match the declared input slot type")
        if selected is None:
            selected = set()
        selected.update(b.sample_keys)
    return selected


def selection_record(bindings: Sequence[Any], samples: Any) -> dict[str, Any]:
    """The resolved selection a scoped rerun must compare with its saved run."""
    return {b.name: {"sample_keys": sorted(b.sample_keys),
                     "files": selected_raw_files(b, list(samples.files.values()) if samples else [], samples)}
            for b in bindings if getattr(b, "sample_keys", None) is not None}


def binding_record(bindings: Sequence[Any]) -> dict[str, dict]:
    """The explicit input bindings of a step, as the template evidence compares them with the canvas."""
    return {b.name: b.as_dict() for b in bindings}


def workflow_fillable(types: Sequence[str], raw_types: Sequence[str] | None = None,
                      fasta: bool = True) -> bool:
    """Whether a workflow input could fill a slot of any of these types.

    A slot that only a step's product can fill is decided by the graph alone,
    so a gap there is certain before anything runs; one a workflow input could
    fill depends on what the run is given. `raw_types` is what it was actually
    given: without it, any spectra format is assumed possible. `fasta=False`:
    the run was given no FASTA, so none can fill a slot.
    """
    have_types = (_WORKFLOW_TYPES if raw_types is None
                  else (*raw_types, "file", "fasta", "annotation_tsv"))
    if not fasta:
        have_types = tuple(t for t in have_types if t != "fasta")
    return any(satisfies(have, want) for have in have_types for want in types)


class _Candidate(NamedTuple):
    path: str
    type: str
    source: str | None      # producing step; None for a workflow input
    distance: float


@dataclass(frozen=True)
class Resolution:
    bindings: list[dict[str, Any]] = field(default_factory=list)
    synthetic_edges: list[tuple[str, str]] = field(default_factory=list)
    overrides: list[dict[str, Any]] = field(default_factory=list)
    missing: list[dict[str, Any]] = field(default_factory=list)
    unchecked: list[dict[str, Any]] = field(default_factory=list)
    positional_input_files: tuple[str, ...] | None = None

    @property
    def input_files(self) -> list[str]:
        """Files handed to the tool as inputs (param-injected slots excluded)."""
        if self.positional_input_files is not None:
            return list(self.positional_input_files)
        files: list[str] = []
        for b in self.bindings:
            if not b.get("param"):
                files.extend(f for f in b["files"] if f not in files)
        return files

    @property
    def param_values(self) -> dict[str, str]:
        """Parameters the bindings set (`as_="param:X"` slots)."""
        return {b["param"]: b["files"][0] for b in self.bindings if b.get("param")}


def resolve_role_inputs(
    template: Any, step: Any, produced: Mapping[str, Sequence[str]],
    workflow_inputs: Mapping[str, Sequence[str]], specs: Mapping[str, Any], *,
    samples: Any = None, fasta_given: bool | None = None, raw_known: bool = False,
    fasta_format_known: bool = False, input_paths: Sequence[str] | None = None,
) -> Resolution:
    """Preview untyped per-role inputs using the runner's input collection.

    Only per-role extensions can establish a match. Unknown source products or
    undeclared extensions are carried as unchecked rather than as missing.
    """
    from topdown_agent.runtime.dag_runner import _collect_input_paths

    spec = specs[step.tool]
    slots = declared_input_slots(spec)
    result = Resolution()
    declared = {s.role for s in slots}
    for binding in getattr(step, "inputs", ()) or ():
        if binding.name not in declared:
            result.missing.append({"role": binding.name, "code": "INVALID_INPUT_SLOT",
                                   "reason": f"{step.tool} declares input slots: {', '.join(sorted(declared))}"})
    raw = list(workflow_inputs.get("raw", ()))
    fasta = list(workflow_inputs.get("fasta", ()))
    if input_paths is None:
        try:
            paths = _collect_input_paths(step, list(template.edges), dict(produced), raw,
                                         fasta[0] if fasta else None, spec, samples=samples,
                                         steps=template.steps)
        except SampleSelectionError:
            raise
        except AmbiguousInputError as exc:
            result.unchecked.append({"role": exc.role, "reason": "multiple possible inputs; "
                                     "the actual upstream outputs will be checked before submission"})
            return result
        except ValueError as exc:
            result.unchecked.append({"role": "inputs", "reason": str(exc)})
            return result
    else:
        paths = list(input_paths)
    bindings = tuple(getattr(step, "inputs", ()) or ())
    sources = {b.step_source for b in bindings if b.step_source}
    if not bindings:
        sources.update(e.src for e in template.edges if e.dst == step.step_id)
    unknown_products = any(not getattr(specs.get(next((s.tool for s in template.steps
                                                       if s.step_id == sid), "")), "outputs", ())
                           for sid in sources)
    unused = list(paths)
    for slot in slots:
        exts = tuple(str(e).lower() for e in getattr(slot, "extensions", ()) or ())
        if not exts:
            result.unchecked.append({"role": slot.role, "reason": "slot extensions are not declared"})
            continue
        raw_possible = any(e in _RAW_TYPES for e in exts)
        fasta_possible = any(e in _FASTA_EXTS for e in exts)
        uncertain = ((raw_possible and not raw_known)
                     or (fasta_possible and fasta_given is not False
                         and (fasta_given is None or not fasta_format_known)))
        matches = [p for p in unused if str(p).lower().endswith(exts)]
        if not getattr(slot, "multiple", False):
            matches = matches[:1]
        for path in matches:
            unused.remove(path)
        if uncertain or (not matches and unknown_products):
            result.unchecked.append({"role": slot.role, "reason": "input files or source products are not known"})
        if not matches:
            if getattr(slot, "required", True) and not uncertain and not unknown_products:
                fasta_note = "; no FASTA was supplied" if fasta_possible and fasta_given is False else ""
                result.missing.append({"role": slot.role, "code": MISSING_INPUT,
                                       "reason": (f"required input {slot.role} is missing; accepts "
                                                  f"{', '.join(exts)}{fasta_note}")})
            continue
        by_source: dict[str | None, list[str]] = {}
        for path in matches:
            source = next((sid for sid, outs in produced.items() if path in outs), None)
            by_source.setdefault(source, []).append(path)
        for source, files in by_source.items():
            record: dict[str, Any] = {"role": slot.role, "files": files, "source_step": source,
                                      "wiring": "edge" if source else "workflow",
                                      "reason": f"input for {slot.role} accepted by its extensions"}
            selection = next((b for b in bindings if b.name == slot.role
                              and getattr(b, "sample_keys", None) is not None), None)
            if selection is not None and samples is not None:
                record.update(sample_keys=[k for k in samples.keys if samples.files[k] in files],
                              manifest_id=samples.manifest_id, manifest_version=samples.version)
            result.bindings.append(record)
    return result


def artifact_type(path: str, outputs: Sequence[Any]) -> str:
    """The type a producer's `outputs` give this file; `file` when none match.

    A pattern with `/` in it (`combined/txt/*.txt`) is matched against as many
    trailing path components.
    """
    # PurePath: this platform's separators, so a Windows path splits too.
    parts = PurePath(path.lower()).parts
    for out in outputs:
        pattern = out.pattern.lower()
        if fnmatchcase("/".join(parts[-(pattern.count("/") + 1):]), pattern):
            return out.type
    return "file"


def _workflow_candidates(workflow_inputs: Mapping[str, Sequence[str]]) -> list[_Candidate]:
    out = [_Candidate(p, raw_type_of(p), None, _WORKFLOW)
           for p in workflow_inputs.get("raw", ())]
    out += [_Candidate(p, "fasta", None, _WORKFLOW) for p in workflow_inputs.get("fasta", ())]
    out += [_Candidate(p, "annotation_tsv", None, _WORKFLOW)
            for p in workflow_inputs.get("annotation", ())]
    return out


def _ancestors(template: Any, step_id: str) -> dict[str, int]:
    """step_id → distance, nearest first; edge order within one distance."""
    return _edge_ancestors(template.edges, step_id)


def _edge_ancestors(edges: Sequence[Any], step_id: str, steps: Sequence[Any] = ()) -> dict[str, int]:
    parents: dict[str, list[str]] = {}
    for e in edges:
        parents.setdefault(e.dst, []).append(e.src)
    for step in steps:
        for binding in getattr(step, "inputs", ()) or ():
            source = getattr(binding, "step_source", None)
            if source and source != step.step_id:
                parents.setdefault(step.step_id, []).append(source)
    seen: dict[str, int] = {}
    ring, distance = [step_id], 0
    while ring:
        distance += 1
        nxt: list[str] = []
        for sid in ring:
            for p in parents.get(sid, ()):
                if p not in seen and p != step_id:
                    seen[p] = distance
                    nxt.append(p)
        ring = nxt
    return seen


def _preferred_candidates(candidates: Sequence[_Candidate], edges: Sequence[Any],
                          steps: Sequence[Any] = ()) -> list[_Candidate]:
    """Discard workflow files and older products when a later product exists."""
    upstream = [c for c in candidates if c.source is not None]
    pool = upstream or list(candidates)
    later = {source: _edge_ancestors(edges, source, steps) for source in {c.source for c in upstream}}
    pool = [c for c in pool if not any(
        c.source != other.source and c.source in later.get(other.source, {}) for other in upstream)]
    unique: dict[str, _Candidate] = {}
    for candidate in pool:
        unique.setdefault(candidate.path, candidate)
    return list(unique.values())


def _ambiguity(role: str, candidates: Sequence[_Candidate], *, pairing: bool = False) -> str:
    choices = ", ".join(f"{c.path} (source: {c.source or 'workflow'})" for c in candidates)
    code = "PAIRING_MULTIPLE" if pairing else "AMBIGUOUS_INPUT"
    return (f"[{code}] input role '{role}' has multiple candidates: {choices}. "
            f"Use bind_input for role '{role}' to choose one source and a unique output suffix, "
            "or remove conflicting bindings (recreate the step if needed), or adjust upstream "
            "outputs or exposed files so only the intended candidate remains.")


def _group_of(slots: Sequence[Any]) -> dict[str, str]:
    roles = {s.role for s in slots}
    group: dict[str, str] = {}
    for s in slots:
        suffix = "_" + s.type
        base = s.role[: -len(suffix)] if s.role.endswith(suffix) else None
        group[s.role] = base if base in roles else s.role
    return group


def _candidate_fits_slot(candidate: _Candidate, slot: Any) -> bool:
    """Use a declared extension to classify an otherwise untyped workflow file."""
    exts = tuple(str(e).lower() for e in getattr(slot, "extensions", ()) or ())
    if candidate.type == "file" and slot.type == "file" and exts and not candidate.path.lower().endswith(exts):
        return False
    if candidate.source is None and candidate.distance == _WORKFLOW and exts:
        if not candidate.path.lower().endswith(exts):
            return False
        if candidate.type == "file" and "." not in slot.type:
            return True
    return _slot_accepts_type(candidate.type, slot)


def _explicit_candidate_fits(candidate: _Candidate, slot: Any) -> bool:
    """Recognize an explicitly named role even when its producer has no type."""
    exts = tuple(str(e).lower() for e in getattr(slot, "extensions", ()) or ())
    return (_candidate_fits_slot(candidate, slot)
            or (candidate.source is None and _slot_accepts_type(candidate.type, slot))
            or (candidate.type == "file" and bool(exts) and candidate.path.lower().endswith(exts)))


def _candidate_fits_position(candidate: _Candidate, slot: Any) -> bool:
    """A positional slot must accept both the role's format and its type."""
    exts = tuple(str(e).lower() for e in getattr(slot, "extensions", ()) or ())
    return (bool(exts) and candidate.path.lower().endswith(exts)
            and (_candidate_fits_slot(candidate, slot) or candidate.type == "file"))


def _pick(slot: Any, pool: list[_Candidate], refined_only: bool = False,
          strict_single: bool = False,
          ambiguous: dict[str, tuple[str, list[_Candidate]]] | None = None,
          positional: bool = False, edges: Sequence[Any] = (),
          steps: Sequence[Any] = (), defer_workflow: bool = False) -> list[_Candidate]:
    fit = [c for c in pool if (_candidate_fits_position(c, slot) if positional
                               else _candidate_fits_slot(c, slot))
           and not (refined_only and c.type in (slot.type, "file"))]
    if not fit:
        return []
    near = min(c.distance for c in fit)
    ring = [c for c in fit if c.distance == near]
    if slot.multiple:
        return ring
    preferred = _preferred_candidates(fit, edges, steps)
    depth = max(c.type.count(".") for c in preferred)
    best = [c for c in preferred if c.type.count(".") == depth]
    if (ambiguous is not None and len(preferred) > 1
            and (strict_single or not defer_workflow or any(c.source is not None for c in preferred))):
        # A competing format may win the group; only the selected slot can reject.
        ambiguous[slot.role] = (_ambiguity(slot.role, preferred, pairing=strict_single), preferred)
    return [best[0]]


def _rank(picked: list[_Candidate]) -> tuple[float, int]:
    return (picked[0].distance, -max(c.type.count(".") for c in picked))


def _wiring(slot: Any, distance: float) -> str:
    if slot is not None and (slot.as_ or "").startswith("param:"):
        return "param_injection"
    if distance == _WORKFLOW:
        return "workflow"
    return "edge" if distance == 1 else "ancestor"


def _reason(slot: Any, c: _Candidate) -> str:
    where = ("workflow input" if c.source is None
             else f"direct upstream {c.source}" if c.distance == 1
             else f"ancestor {c.source} (distance {int(c.distance)})")
    text = (f"{c.type} from {where} satisfies slot type {slot.type}"
            if satisfies(c.type, slot.type) else
            f"{PurePath(c.path).name} from {where} matches the declared extensions for {slot.role}")
    if (slot.as_ or "").startswith("param:"):
        text = f"passed as param {slot.as_[6:]}; {text}"
    return text


def _extension_hint(members: Sequence[Any], pool: Sequence[_Candidate]) -> str:
    """Name the files whose extension the slot accepts but whose type it refuses.

    The slot is filled by type alone, so a file that reads as the right format
    yet is typed otherwise (a producer that declared `*.pep.xml` as `file`)
    leaves a bare "no candidate" that points nowhere.
    """
    exts = tuple(dict.fromkeys(e for s in members for e in (s.extensions or ())))
    seen = [c for c in pool if exts and c.path.lower().endswith(tuple(e.lower() for e in exts))
            and not any(satisfies(c.type, s.type) for s in members)]
    if not seen:
        return ""
    made = "; ".join(f"{PurePath(c.path).name} (type {c.type}, from "
                     f"{c.source or 'the workflow'})" for c in seen[:3])
    return (f"; upstream produced {made}, whose extension the slot accepts "
            f"({', '.join(exts)}) but whose type is not {members[0].type}")


def resolve(
    template: Any,
    step: Any,
    produced: Mapping[str, Sequence[str]],
    workflow_inputs: Mapping[str, Sequence[str]],
    specs: Mapping[str, Any],
    strict_single: bool = False,
    samples: Any = None,
    sample_key: str | None = None,
    defer_workflow: bool | None = None,
) -> Resolution:
    """Bind `step`'s typed input slots. See the module docstring for the rules.

    ``strict_single`` identifies a sample-manifest run, where the files have
    already been paired and a multiple-candidate error names that context."""
    spec = specs[step.tool]
    slots = tuple(spec.inputs)
    positional_roles = tuple(getattr(spec, "positional_roles", ()) or ())
    defer = (getattr(spec, "auto_fanout_inputs", False) if defer_workflow is None else defer_workflow)
    step_sample_keys(step, samples, specs[step.tool])
    params = dict(getattr(step, "params", None) or {})
    tool_of = {s.step_id: s.tool for s in template.steps}
    ancestors = _ancestors(template, step.step_id)
    workflow = _workflow_candidates(workflow_inputs)

    def typed(sid: str, path: str) -> str:
        spec = specs.get(tool_of.get(sid, ""))
        return artifact_type(path, spec.outputs if spec is not None else ())

    upstream = [_Candidate(p, typed(sid, p), sid, d)
                for sid, d in ancestors.items() for p in produced.get(sid, ())]
    group_of = _group_of(slots)
    res = Resolution()
    if positional_roles:
        members = {role: [s for s in slots if group_of[s.role] == role]
                   for role in positional_roles}
        if (any(not group or any(not s.extensions for s in group) for group in members.values())
                or any(group_of[s.role] not in positional_roles for s in slots
                       if not (s.as_ or "").startswith("param:"))):
            res.unchecked.append({"role": "inputs",
                                  "reason": "positional roles do not match declared slots"})
            positional_roles = ()
    filled: set[str] = set()   # group bases already bound

    def strict(slot: Any) -> bool:
        return bool(getattr(slot, "refined_only", ""))

    def bind(slot: Any, role: str, picked: list[_Candidate], reason: str | None = None,
             wiring: str | None = None) -> None:
        by_source: dict[str | None, list[_Candidate]] = {}
        for c in picked:
            by_source.setdefault(c.source, []).append(c)
        for source, cands in by_source.items():
            record: dict[str, Any] = {
                "role": role,
                "files": [c.path for c in cands],
                "source_step": source,
                "wiring": wiring or _wiring(slot, cands[0].distance),
                "reason": reason or _reason(slot, cands[0]),
            }
            if slot is not None and (slot.as_ or "").startswith("param:"):
                record["param"] = slot.as_[6:]
            res.bindings.append(record)
            if source is not None and (cands[0].distance > 1 or wiring == WORKFLOW_SCAN):
                edge = (source, step.step_id)
                if edge not in res.synthetic_edges:
                    res.synthetic_edges.append(edge)
        if slot is not None and record.get("param"):
            requested = params.get(record["param"])
            effective = picked[0].path
            # A scan crossing branches always says so, even when the step left
            # the parameter empty, rather than injecting silently.
            if (requested or wiring == WORKFLOW_SCAN) and requested != effective:
                res.overrides.append({
                    "param": record["param"], "requested": requested,
                    "effective": effective,
                    "reason": ("runtime injection: the decoy library found by scanning "
                               "the whole graph is injected into this parameter at run time"
                               if wiring == WORKFLOW_SCAN
                               else "runtime injection: the bound file is injected into this "
                               "parameter at run time"),
                })

    # 1. Explicit bindings.
    for b in tuple(getattr(step, "inputs", ()) or ()):
        declared = next((s for s in slots if s.role == b.name), None)
        named = [s for s in slots if s.role == b.name or group_of[s.role] == b.name]
        if positional_roles and not named:
            res.missing.append({"role": b.name, "code": "INVALID_INPUT_SLOT",
                                "reason": f"{step.tool} does not declare input role {b.name}"})
            continue
        positional_binding = any(group_of[s.role] in positional_roles for s in named)
        if (sample_key is not None and getattr(b, "sample_keys", None) is not None
                and sample_key not in b.sample_keys and declared is not None and not declared.required):
            # Selection was validated against the full manifest above. This optional format
            # belongs to other samples; it contributes no input to the current one.
            continue
        if b.source == "workflow.raw":
            files = selected_raw_files(b, workflow_inputs.get("raw", ()), samples)
            picked = [c for c in workflow if c.path in files]
            source_available = bool(picked)
            if named and not positional_binding:
                picked = [c for c in picked if any(_candidate_fits_slot(c, s) for s in named)]
        elif b.source == "workflow.fasta":
            picked = [c for c in workflow if c.path in workflow_inputs.get("fasta", ())]
            source_available = bool(picked)
        else:
            sid = b.step_source or ""
            outs = produced.get(sid, ())
            if b.suffix:
                outs = [p for p in outs if p.lower().endswith(b.suffix.lower())]
            picked = [_Candidate(p, typed(sid, p), sid, ancestors.get(sid, 1)) for p in outs]
            source_available = bool(picked)
        if positional_binding:
            picked = [c for c in picked if any(_candidate_fits_position(c, s) for s in named)]
            if source_available and not picked:
                res.missing.append({"role": b.name, "code": "INCOMPATIBLE_INPUT_SLOT",
                                    "reason": f"{b.source} does not match the declared formats for {b.name}"})
                continue
        if not picked:
            if getattr(b, "sample_keys", None) is not None:
                raise SampleSelectionError(
                    f"sample_keys for {step.step_id}.{b.name} resolves to no input files"
                    + (f" for sample {sample_key}" if sample_key is not None else "")
                    + "; check the selected sample's format; split steps by format with "
                    "bind_input sample_keys and map_over: samples")
            if declared is not None and declared.type in _RAW_TYPES.values() and b.step_source:
                raise EmptyInputBindingError(
                    f"[EMPTY_INPUT_BINDING] {step.step_id}.{b.name}: source {b.source} "
                    f"matches no {declared.type} inputs; the source has no files matching "
                    "the selected suffix. Bind a matching output, or split steps by format "
                    "using workflow.raw, bind_input sample_keys and map_over: samples",
                    role=b.name)
            continue
        open_slots = [s for s in slots if group_of[s.role] not in filled
                      and (not positional_binding or s in named)]
        if positional_binding and not open_slots:
            open_slots = named
        fits = [s for s in open_slots
                if all((_candidate_fits_position(c, s) if positional_binding
                        else _candidate_fits_slot(c, s))
                       and not (strict(s) and c.type in (s.type, "file")) for c in picked)]
        same = [s for s in open_slots if s.role == b.name]
        slot = next((s for s in fits if s.role == b.name), None) or \
            (fits[0] if fits else None) or (same[0] if same else None)
        if slot is None and not positional_binding:
            # A legacy alias can refer to a slot already filled by another
            # binding. Keep both under the same role until sources are compared.
            matching = [s for s in slots if all(_explicit_candidate_fits(c, s) for c in picked)]
            slot = next((s for s in matching if s.role == b.name), None) or (matching[0] if matching else None)
        if slot is not None:
            filled.add(group_of[slot.role])
            if strict(slot) and any(c.type in (slot.type, "file") for c in picked):
                res.missing.append({
                    "role": slot.role, "code": MISSING_INPUT, "types": [slot.type],
                    "reason": f"{slot.refined_only} (explicit binding "
                              f"{b.name} ← {b.source} gives an unvalidated {slot.type})",
                })
                continue
        bind(slot, slot.role if slot else b.name, picked, f"explicit binding {b.name} ← {b.source}")
        if getattr(b, "sample_keys", None) is not None:
            res.bindings[-1].update(
                sample_keys=[k for k in samples.keys if samples.files[k] in files],
                manifest_id=samples.manifest_id, manifest_version=samples.version)

    # Multiple explicit names can describe the same single-valued role. Keep
    # the latest upstream product; independent candidates require a choice.
    for base in dict.fromkeys(group_of[s.role] for s in slots):
        members = [s for s in slots if group_of[s.role] == base]
        multiple = any(s.multiple for s in members)
        occurrences: list[tuple[dict[str, Any], _Candidate]] = []
        for record in res.bindings:
            if group_of.get(record["role"], record["role"]) != base:
                continue
            source = record["source_step"]
            for path in record["files"]:
                candidate = next((c for c in workflow if c.path == path), None) if source is None else \
                    _Candidate(path, typed(source, path), source, ancestors.get(source, 1))
                if candidate is not None and any(
                    (_candidate_fits_position(candidate, s) if base in positional_roles
                     else _explicit_candidate_fits(candidate, s)) for s in members
                ):
                    occurrences.append((record, candidate))
        preferred = _preferred_candidates([c for _, c in occurrences], template.edges, template.steps)
        defer_group = (not strict_single and (defer
                                             or (defer_workflow is None and samples is not None
                                                 and sample_key is None
                                                 and getattr(step, "map_over", None) == "samples"))
                       and all(c.source is None for c in preferred))
        if len(preferred) > 1 and not defer_group and not multiple:
            reason = _ambiguity(base, preferred, pairing=strict_single)
            if strict_single:
                raise AmbiguousInputError(base, reason)
            res.missing.append({"role": base, "code": MISSING_INPUT, "reason": reason})
            for record, candidate in occurrences:
                record["files"].remove(candidate.path)
            continue
        if preferred and (multiple or not defer_group or base in positional_roles):
            selected = {c.path for c in (preferred if multiple else preferred[:1])}
            kept: set[str] = set()
            for record, candidate in occurrences:
                if candidate.path in selected and candidate.path not in kept:
                    kept.add(candidate.path)
                else:
                    record["files"].remove(candidate.path)
    res.bindings[:] = [record for record in res.bindings if record["files"]]
    retained = {record["source_step"] for record in res.bindings}
    res.synthetic_edges[:] = [edge for edge in res.synthetic_edges if edge[0] in retained]
    effective = {(record.get("param"), record["files"][0]) for record in res.bindings}
    res.overrides[:] = [override for override in res.overrides
                        if (override["param"], override["effective"]) in effective]

    # 2–5. Every other slot, one group at a time.
    has_parents = any(d == 1 for d in ancestors.values())
    for base in dict.fromkeys(group_of[s.role] for s in slots):
        if base in filled:
            continue
        members = [s for s in slots if group_of[s.role] == base]
        best: tuple[Any, list[_Candidate]] | None = None
        ambiguous: dict[str, tuple[str, list[_Candidate]]] = {}
        for slot in members:
            if slot.from_ == "workflow":
                pool = workflow
            elif slot.from_ == "parent":
                pool = [c for c in upstream if c.distance == 1] if has_parents else workflow
            else:
                pool = upstream + workflow
            picked = _pick(slot, pool, strict(slot), strict_single, ambiguous,
                           positional=group_of[slot.role] in positional_roles, edges=template.edges,
                           steps=template.steps,
                           defer_workflow=defer)
            if picked and (best is None or _rank(picked) < _rank(best[1])):
                best = (slot, picked)
        # The library opening (see the module docstring): nothing inside the
        # graph filled a slot a decoy library would satisfy.
        # A step that itself makes a decoy library is never fed one by the scan:
        # two such steps would otherwise each take the other's and form a cycle.
        makes_decoy = any(o.type == DECOY_DB
                          for o in getattr(specs.get(step.tool), "outputs", ()) or ())
        if (any(_slot_accepts_type(DECOY_DB, s) for s in members) and not makes_decoy
                and (best is None or best[1][0].distance == _WORKFLOW)):
            makers = [s.step_id for s in template.steps
                      if s.step_id != step.step_id
                      and any(o.type == DECOY_DB
                              for o in getattr(specs.get(s.tool), "outputs", ()) or ())]
            available = [_Candidate(p, typed(sid, p), sid, 1.0)
                         for sid in makers for p in produced.get(sid, ())
                         if satisfies(typed(sid, p), DECOY_DB)]
            preferred = _preferred_candidates(available, template.edges, template.steps)
            if len(preferred) > 1:
                res.missing.append({"role": base, "code": MISSING_INPUT,
                                    "reason": _ambiguity(base, preferred, pairing=strict_single)})
                continue
            if len(makers) > 1 and not preferred:
                res.missing.append({
                    "role": base, "code": MISSING_INPUT,
                    "reason": f"several steps produce {DECOY_DB} ({', '.join(makers)}), "
                              f"so which one to use is ambiguous; bind {base} explicitly "
                              "in the template",
                })
                continue
            if preferred:
                sid = preferred[0].source
                slot = next(s for s in members if _slot_accepts_type(DECOY_DB, s))
                picked = _pick(slot, preferred, positional=group_of[slot.role] in positional_roles)
                if picked:
                    bind(slot, slot.role, picked,
                         reason=f"whole-graph scan: {sid} produces {DECOY_DB} (the library "
                                f"is a workflow-level resource; the template has no edge "
                                f"{sid} → {step.step_id})",
                         wiring=WORKFLOW_SCAN)
                    continue
        if best is not None:
            if best[0].role in ambiguous:
                reason, candidates = ambiguous[best[0].role]
                if strict_single:
                    raise AmbiguousInputError(best[0].role, reason)
                res.missing.append({"role": base, "code": MISSING_INPUT, "reason": reason})
                # Preserve possible dependencies in previews; runtime refuses
                # the unresolved role before any of these files is submitted.
                bind(best[0], best[0].role, candidates, reason="possible sources; selection is unresolved")
                continue
            bind(best[0], best[0].role, best[1])
            continue
        if len(members) > 1:
            required = base in input_rules_checks.declared_required_groups(spec)
        else:
            slot = members[0]
            param = slot.as_[6:] if (slot.as_ or "").startswith("param:") else None
            required = slot.required and not (param and params.get(param))
        if required:
            refused = [s for s in members if strict(s)
                       and any(c.type == s.type for c in upstream + workflow)]
            res.missing.append({
                "role": base, "code": MISSING_INPUT,
                "types": [s.type for s in members],
                "reason": refused[0].refined_only if refused else
                f"no candidate satisfies {members[0].type} (scope {members[0].from_})"
                + ("; any format in the group will do" if len(members) > 1 else "")
                + _extension_hint(members, upstream + workflow),
            })
    if positional_roles:
        order = {role: index for index, role in enumerate(positional_roles)}
        res.bindings.sort(key=lambda b: order.get(group_of.get(b["role"], b["role"]), len(order)))
        positional_files: list[str] = []
        if not any(gap.get("code") != MISSING_INPUT for gap in res.missing):
            for role in positional_roles:
                # A later optional input must not move into a missing required position.
                if any(gap.get("role") == role for gap in res.missing):
                    break
                for record in res.bindings:
                    if group_of.get(record["role"], record["role"]) == role and not record.get("param"):
                        positional_files.extend(record["files"])
        return replace(res, positional_input_files=tuple(positional_files))
    return res


__all__ = ["DECOY_DB", "MISSING_INPUT", "WORKFLOW_SCAN",
           "Resolution", "artifact_type", "can_connect", "resolve", "workflow_fillable"]
