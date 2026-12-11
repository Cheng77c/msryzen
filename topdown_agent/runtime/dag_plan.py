"""Compile implicit runtime dependencies into a user-visible DAG plan."""
from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import PurePath
from types import SimpleNamespace
from typing import Any

from topdown_agent.service.specs import TOOL_SPECS


@dataclass(frozen=True, slots=True)
class PlannedDependency:
    src: str
    dst: str
    wiring: str
    reason: str

    def as_dict(self) -> dict[str, str]:
        return {
            "from": self.src,
            "to": self.dst,
            "wiring": self.wiring,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class DagExecutionPlan:
    implicit_dependencies: tuple[PlannedDependency, ...] = ()
    #: Required slots that only a step's product could fill and none does
    #: (`{step_id, role, code, types, reason}`). The graph alone decides these,
    #: so preflight reports them as errors; not part of `as_dict`.
    missing_inputs: tuple[dict[str, Any], ...] = ()
    sample_bindings: tuple[dict[str, Any], ...] = ()
    sample_overrides: tuple[dict[str, Any], ...] = ()
    unchecked_inputs: tuple[dict[str, Any], ...] = ()
    ordered_inputs: tuple[dict[str, Any], ...] = ()

    @property
    def synthetic_edges(self) -> tuple[tuple[str, str], ...]:
        return tuple(dict.fromkeys((d.src, d.dst) for d in self.implicit_dependencies))

    def as_dict(self) -> dict[str, Any]:
        return {
            "requires_confirmation": bool(self.implicit_dependencies),
            "implicit_dependencies": [
                dependency.as_dict() for dependency in self.implicit_dependencies
            ],
            **({"sample_bindings": list(self.sample_bindings)} if self.sample_bindings else {}),
            **({"sample_overrides": list(self.sample_overrides)} if self.sample_overrides else {}),
            **({"unchecked_inputs": list(self.unchecked_inputs)} if self.unchecked_inputs else {}),
            **({"ordered_inputs": list(self.ordered_inputs)} if self.ordered_inputs else {}),
        }


# A binding that reached outside the step's direct parents becomes a visible
# dependency. The labels are the ones the by-name rules used, so the preflight
# card and the Agent approval card keep their vocabulary.
_TYPED_LABELS = {
    "workflow_scan": ("database_injection",
                      "the target+decoy FASTA {src} produces is injected at run time"),
    "ancestor": ("artifact_injection", "{role} from {src} is supplied at run time"),
}


def _selects_output_by_format(spec: Any) -> bool:
    """True when the tool's `output_format` parameter selects a single declared output."""
    return "format_converter" in (getattr(spec, "capabilities", ()) or ())


def _declared_outputs(step: Any, specs: Any) -> list[Any]:
    """The output declarations a step would actually write.

    A `format_converter` writes the one format `output_format` asks for, not
    every pattern the tool declares. Simulating all of them let a downstream
    slot be filled by a format the step never writes. The parameter's default
    stands in when the step does not set it; a value that matches no declared
    pattern leaves them all, since nothing says better. Restricted to
    `format_converter`: other tools' `output_format` may name a combination of
    files rather than one pattern.
    """
    spec = specs.get(step.tool)
    decls = list(getattr(spec, "outputs", ()) or ())
    if not _selects_output_by_format(spec):
        return decls
    definition = (getattr(spec, "param_defs", None) or {}).get("output_format")
    fmt = (step.params or {}).get("output_format") if getattr(step, "params", None) else None
    if fmt is None and definition is not None:
        fmt = getattr(definition, "default", None)
    if not isinstance(fmt, str) or not fmt:
        return decls
    chosen = [d for d in decls if d.pattern.lower() == f"*.{fmt.lower()}"]
    return chosen or decls


def _simulated_products(template: Any, specs: Any) -> dict[str, list[str]]:
    """What each step would write: one file per declared output pattern.

    A plan is compiled before anything has run, and only the artifact *types*
    matter here, so a name per pattern is enough. Every step is simulated up
    front rather than in topological order — the whole-graph library scan must
    see a database step even when it sorts after the step that needs it.
    """
    return {
        step.step_id: [
            f"/{step.step_id}/{decl.pattern.replace('*', step.step_id)}"
            for decl in _declared_outputs(step, specs)
        ]
        for step in template.steps
    }


def _spectra_exts(raw_paths: Iterable[str]) -> tuple[str, ...]:
    """The distinct spectra extensions among the inputs a run was actually given."""
    from topdown_agent.service.binding import _RAW_TYPES
    return tuple(dict.fromkeys(
        ext for ext in (PurePath(str(p)).suffix.lower() for p in raw_paths)
        if ext in _RAW_TYPES))


def _simulated_workflow_inputs(template: Any, raw_paths: Iterable[str] = (),
                               fasta_given: bool | None = None,
                               fasta_path: str | None = None) -> dict[str, list[str]]:
    """Use submitted paths when known; otherwise simulate the run-level inputs."""
    raw_paths = tuple(str(p) for p in raw_paths)
    given = _spectra_exts(raw_paths)
    meta = getattr(template, "metadata", None)
    exts = given or ((getattr(meta, "raw_types", None) or (".mzML",))[0],)
    fasta_ext = PurePath(fasta_path).suffix if fasta_path else ".fasta"
    return {"raw": list(raw_paths) if raw_paths else [f"/workflow/run{ext}" for ext in exts],
            "fasta": [f"/workflow/target{fasta_ext}"] if fasta_given is not False else [],
            "annotation": ["/workflow/annotation.tsv"]}


def _record_step_injections(
    step: Any, step_ids: set[str], real_edges: set[tuple[str, str]],
    seen: set[tuple[str, str, str]], planned: list[PlannedDependency],
) -> None:
    for binding in getattr(step, "inputs", ()) or ():
        src = getattr(binding, "step_source", None)
        key = (src, step.step_id, "artifact_injection")
        if src in step_ids and src != step.step_id and (src, step.step_id) not in real_edges and key not in seen:
            seen.add(key)
            planned.append(PlannedDependency(
                src, step.step_id, "artifact_injection", f"{binding.name} from {src} is supplied at run time",
            ))


def compile_execution_plan(
    template: Any, *, specs: Any = None, reused: Collection[str] = (),
    raw_paths: Iterable[str] = (),
    samples: Any = None,
    fasta_given: bool | None = None,
    fasta_path: str | None = None,
    use_actual_fasta: bool = False,
) -> DagExecutionPlan:
    """Return every dependency the runner will add beyond declared edges.

    This deliberately mirrors only actual runtime behaviour: it asks
    ``binding.resolve`` the same question the runner will ask it, so the plan
    shown in /dag/preflight and on the Agent approval card cannot drift from
    the ordering execution actually uses. Callers surface the result before
    execution; the runner consumes the same synthetic edge list for ordering.

    ``fasta_given``: False when the run is known to have no FASTA among its datasets; a required
    slot only a FASTA could fill is then a missing input. None: not known, one is assumed.

    ``reused`` names steps the run takes as already done (see `plan_scope`):
    they bind nothing, so they add no dependency and no missing input.
    """
    from topdown_agent.service.binding import (
        AmbiguousInputError, SampleSelectionError, declared_input_slots, raw_type_of, resolve, resolve_role_inputs,
        step_sample_keys, workflow_fillable,
    )
    from topdown_agent.runtime.dag_runner import (
        fans_out_inputs, root_fanout_axes, shard_raw_files, step_input_paths,
    )

    known = TOOL_SPECS if specs is None else specs
    raw_paths = tuple(raw_paths)
    products = _simulated_products(template, known)
    given = _spectra_exts(raw_paths)
    workflow = _simulated_workflow_inputs(template, raw_paths, fasta_given, fasta_path)
    if use_actual_fasta and fasta_path and fasta_given is not False:
        workflow["fasta"] = [fasta_path]
    if samples is not None:
        workflow["raw"] = list(dict.fromkeys([*samples.files.values(), *raw_paths]))
    # Only what the run was really given can fill a slot at run time (A12).
    given_types = tuple(dict.fromkeys(raw_type_of(f"x{e}") for e in given)) if given else None
    real_edges = {(edge.src, edge.dst) for edge in template.edges}
    planned: list[PlannedDependency] = []
    missing: list[dict[str, Any]] = []
    sample_bindings: list[dict[str, Any]] = []
    sample_overrides: list[dict[str, Any]] = []
    unchecked: list[dict[str, Any]] = []
    ordered_inputs: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    step_ids = {step.step_id for step in template.steps}
    declared_exts = tuple(str(ext).lower() for step in template.steps
                          for slot in declared_input_slots(known.get(step.tool))
                          for ext in getattr(slot, "extensions", ()) or ())
    if template.steps:
        unchecked.extend({"step_id": template.steps[0].step_id, "role": "inputs",
                          "reason": f"submitted file {PurePath(str(path)).name} does not match "
                                    "any declared input slot extension"}
                         for path in raw_paths
                         if not declared_exts or not str(path).lower().endswith(declared_exts))
    for step in template.steps:
        try:
            selected = step_sample_keys(step, samples, known.get(step.tool))
        except SampleSelectionError as exc:
            missing.append({"step_id": step.step_id, "role": "sample_keys",
                            "code": exc.code, "reason": str(exc)})
            continue
        if step.step_id in reused:
            continue
        _record_step_injections(step, step_ids, real_edges, seen, planned)
        if getattr(step, "kind", "tool") == "verify":
            continue
        spec = known.get(step.tool)
        slots = declared_input_slots(spec)
        if not slots:
            unchecked.append({"step_id": step.step_id, "role": "inputs",
                              "reason": "input slots are not declared"})
            continue
        typed = bool(getattr(spec, "inputs", ()) or ())
        bindings = tuple(getattr(step, "inputs", ()) or ())
        sources = {binding.step_source for binding in bindings if binding.step_source}
        if not bindings:
            sources.update(edge.src for edge in template.edges if edge.dst == step.step_id)
        unknown_products = any(not getattr(known.get(next((source.tool for source in template.steps
                                                           if source.step_id == source_id), "")), "outputs", ())
                               for source_id in sources)

        def known_file_gap(gap: dict[str, Any]) -> bool:
            """A generic file slot with declared extensions was checked against real inputs."""
            for slot in slots:
                if (slot.role not in (gap.get("role"), f"{gap.get('role')}_{slot.type}")
                        or slot.type != "file" or not slot.extensions):
                    continue
                exts = tuple(str(ext).lower() for ext in slot.extensions)
                if fasta_given is None and not fasta_path and any(
                        ext in (".fasta", ".fa", ".fas") for ext in exts):
                    continue
                if unknown_products:
                    unchecked.append({"step_id": step.step_id, "role": slot.role,
                                      "reason": "input files or source products are not known"})
                    return False
                return bool(raw_paths)
            return False

        def resolve_step(step_workflow: Any, *, sample_key: str | None = None,
                         input_paths: list[str] | None = None) -> Any:
            if typed:
                return resolve(template, step, products, step_workflow, known,
                               samples=samples, sample_key=sample_key)
            return resolve_role_inputs(template, step, products, step_workflow, known,
                                       samples=samples, fasta_given=fasta_given,
                                       fasta_format_known=bool(fasta_path),
                                       raw_known=bool(raw_paths) or samples is not None,
                                       input_paths=input_paths)

        try:
            resolution = resolve_step(workflow)
            unchecked.extend({"step_id": step.step_id, **item} for item in resolution.unchecked)
            unchecked.extend({"step_id": step.step_id, "role": gap["role"],
                              "reason": "multiple possible inputs; the actual upstream outputs "
                                        "will be checked before submission"}
                             for gap in resolution.missing
                             if gap["reason"].startswith(("[AMBIGUOUS_INPUT]", "[PAIRING_MULTIPLE]")))
            map_over = getattr(step, "map_over", None)
            is_root = not any(dst == step.step_id for _, dst in real_edges)
            root_fanout = (not map_over and is_root
                           and fans_out_inputs(known[step.tool], getattr(step, "params", None) or {}))
            shard_keys: list[str] = []
            shard_raws = list(workflow["raw"])
            if samples is not None and map_over == "samples":
                shard_keys = [key for key in samples.keys if selected is None or key in selected]
            elif root_fanout:
                if samples is None and raw_paths:
                    shard_raws = list(raw_paths)
                axes = root_fanout_axes(
                    template, step, known[step.tool], products, shard_raws,
                    next(iter(workflow["fasta"]), None), next(iter(workflow["annotation"]), None), known,
                    samples=samples, selected_keys=selected)
                shard_keys = list(axes)
            if not shard_keys and resolution.positional_input_files is not None:
                ordered_inputs.append({"step_id": step.step_id, "files": list(resolution.input_files)})
            if len(shard_keys) > 1:
                if samples is not None:
                    from topdown_agent.runtime import samples as sample_mod

                    extras = [path for path in raw_paths if samples.key_of_file(path) is None]
                    unpaired = [path for path in extras
                                if sample_mod.attribute(PurePath(str(path)).name,
                                                        samples.input_name_stems)[0] != sample_mod.OWNED]
                else:
                    unpaired = [path for path in raw_paths
                                if not any(shard_raw_files([path], key, shard_keys)
                                           for key in shard_keys)]
                unchecked.extend({"step_id": step.step_id, "role": "inputs",
                                  "reason": f"submitted file {PurePath(str(path)).name} "
                                            "could not be assigned to a sample"}
                                 for path in unpaired)
            for key in shard_keys:
                try:
                    shard, shard_paths = step_input_paths(
                        template, step, known[step.tool], products, shard_raws,
                        next(iter(workflow["fasta"]), None), next(iter(workflow["annotation"]), None),
                        known, strict_single=samples is not None, samples=samples,
                        sample_key=key if samples is not None else None,
                        shard_id=key if is_root else None, shard_ids=shard_keys)
                except (SampleSelectionError, AmbiguousInputError):
                    raise
                except ValueError as exc:
                    missing.append({"step_id": step.step_id, "role": "sample_keys",
                                    "code": "INVALID_SHARD_INPUT", "reason": str(exc)})
                    continue
                if not typed:
                    shard = resolve_step(workflow, sample_key=key, input_paths=shard_paths)
                if shard is not None:
                    if shard.positional_input_files is not None:
                        ordered_inputs.append({"step_id": step.step_id,
                                               "sample_key" if samples is not None else "shard_key": key,
                                               "files": list(shard.input_files)})
                    shard_types = ((raw_type_of(samples.files[key]),) if samples is not None else
                                   tuple(dict.fromkeys(raw_type_of(path) for path in
                                         shard_raw_files(shard_raws, key, shard_keys))))
                    advice = ("split steps by format with bind_input sample_keys and map_over: samples"
                              if samples is not None else "split the inputs by format")
                    missing.extend({"step_id": step.step_id, **gap,
                                    "reason": f"sample {key} ({', '.join(shard_types) or 'file'}): "
                                              f"{gap['reason']}; {advice}"}
                                   for gap in shard.missing
                                   if not typed or known_file_gap(gap)
                                   or not workflow_fillable(gap.get("types") or (),
                                                                         shard_types))
                    unchecked.extend({"step_id": step.step_id, **item} for item in shard.unchecked)
        except AmbiguousInputError as exc:
            # Product names here are simulated from output patterns. Decide
            # with actual files when the step is about to be submitted.
            unchecked.append({"step_id": step.step_id, "role": exc.role,
                              "reason": "multiple possible inputs; the actual upstream outputs "
                                        "will be checked before submission"})
            continue
        except SampleSelectionError as exc:
            missing.append({"step_id": step.step_id, "role": getattr(exc, "role", "sample_keys"),
                            "code": exc.code, "reason": str(exc)})
            continue
        if selected is not None:
            sample_bindings.extend(
                {"step_id": step.step_id, "file_count": len(b["files"]),
                 **{k: v for k, v in b.items() if k != "files"}}
                for b in resolution.bindings)
            # The same resolution supplies the editor's injection preview. Its
            # product paths are simulated, so expose the injection without a path.
            sample_overrides.extend(
                {"step_id": step.step_id, **o, "effective": "<injected at run time>"}
                for o in resolution.overrides)
        missing.extend(
            {"step_id": step.step_id, **gap,
             **({"reason": f"{gap['reason']}; the run's datasets hold no FASTA: add the "
                           ".fasta/.fa/.fas file to datasets"}
                if fasta_given is False and "fasta" in (gap.get("types") or ()) else {})}
            for gap in resolution.missing
            if not gap["reason"].startswith(("[AMBIGUOUS_INPUT]", "[PAIRING_MULTIPLE]"))
            and (not typed or known_file_gap(gap)
                 or not workflow_fillable(gap.get("types") or (), given_types, fasta_given is not False))
        )
        synthetic = set(resolution.synthetic_edges)
        for record in resolution.bindings:
            src = record["source_step"]
            if src is None or (src, step.step_id) not in synthetic:
                continue
            label, reason = _TYPED_LABELS.get(
                record["wiring"], ("artifact_injection", "{role} from {src} is supplied at run time"))
            key = (src, step.step_id, label)
            if (src, step.step_id) in real_edges or key in seen:
                continue
            seen.add(key)
            planned.append(PlannedDependency(
                src, step.step_id, label,
                reason.format(src=src, role=record["role"])))
    unchecked = list({(item["step_id"], item["role"], item["reason"]): item
                      for item in unchecked}.values())
    return DagExecutionPlan(tuple(planned), tuple(missing), tuple(sample_bindings),
                            tuple(sample_overrides), tuple(unchecked), tuple(ordered_inputs))


# ── which steps a run executes, and which it takes as done ───────────────────

SCOPES = ("single", "forward", "to_target")


@dataclass(frozen=True, slots=True)
class ScopePlan:
    """What a run does with each step of a tab.

    ``run`` executes. ``reused`` does not run: its products — a pinned run, or
    the latest completed run of a step outside a scoped run — stand in for it,
    and it stays in the submitted graph so the steps that do run bind against
    it exactly as if it had just finished. ``skipped`` is neither.
    """
    run: tuple[str, ...]
    reused: dict[str, str] = field(default_factory=dict)   # step_id → pinned | latest
    skipped: tuple[str, ...] = ()


def plan_scope(
    step_ids: Sequence[str],
    dependencies: Iterable[tuple[str, str]],
    *,
    scope: str | None,
    target: str | None = None,
    pinned: Collection[str] = (),
    completed: Collection[str] = (),
    broken_pins: Collection[str] = (),
) -> ScopePlan:
    """Decide which steps run, which are reused and which are left out.

    ``dependencies`` are ``(upstream, downstream)`` pairs: the drawn edges, the
    runner's synthetic ones and every explicit ``<step>`` binding. ``pinned``
    names steps whose pinned run is a completed run, ``broken_pins`` those whose
    pin is not; ``completed`` the steps whose latest run completed.

    * whole graph (``scope=None``): a pinned step is reused — pinning a run is
      asking for its products, not for a recomputation (P15: the pinned search
      ran again for 15 min). A step whose every consumer is reused or itself
      left out would only produce files nobody reads, so it is left out too.
    * ``to_target``: the target and its ancestors run for real; nothing reused.
    * ``single`` / ``forward``: the target (and its descendants) run, and every
      ancestor they reach is reused — pinned run first, else the latest
      completed one. Pruning those ancestors away instead (P14) cut the edges
      and explicit bindings that told the running steps where their inputs
      were, so a resumed step bound nothing or named a step that no longer
      existed. A direct upstream with nothing to reuse is refused: the step
      would run on inputs that do not exist.
    """
    parents: dict[str, list[str]] = {sid: [] for sid in step_ids}
    children: dict[str, list[str]] = {sid: [] for sid in step_ids}
    for src, dst in dependencies:
        if src in parents and dst in parents and src != dst and src not in parents[dst]:
            parents[dst].append(src)
            children[src].append(dst)

    def closure(start: set[str], links: dict[str, list[str]]) -> set[str]:
        seen, stack = set(start), list(start)
        while stack:
            for nxt in links[stack.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    def ordered(ids: Collection[str]) -> tuple[str, ...]:
        return tuple(s for s in step_ids if s in ids)

    def refuse_broken(ids: Collection[str]) -> None:
        broken = ordered(set(ids) & set(broken_pins))
        if broken:
            raise ValueError(
                f"the pinned run of step {', '.join(broken)} does not exist or did not "
                "complete; pin_run a completed run, or unpin it (node_id '')"
            )

    if scope is None:
        refuse_broken(step_ids)
        reused = {s: "pinned" for s in step_ids if s in pinned}
        idle: set[str] = set()
        grew = True
        while grew:
            grew = False
            for s in step_ids:
                if s in reused or s in idle or not children[s]:
                    continue
                if all(c in reused or c in idle for c in children[s]):
                    idle.add(s)
                    grew = True
        run = ordered(set(step_ids) - set(reused) - idle)
        if not run:
            raise ValueError(
                "every step is pinned or only feeds pinned steps, so nothing would run; "
                "unpin first (pin_run with node_id '') to rerun, or use scope=from / single"
            )
        return ScopePlan(run, reused, ordered(idle))

    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    if scope == "to_target":
        keep = closure({target}, parents)
        return ScopePlan(ordered(keep), {}, ordered(set(step_ids) - keep))
    keep = {target} if scope == "single" else closure({target}, children)
    reused = {}
    for s in ordered(closure(keep, parents) - keep):
        consumer = next((k for k in step_ids if k in keep and s in parents[k]), None)
        if s in pinned:
            reused[s] = "pinned"
        elif s in broken_pins:
            refuse_broken([s])
        elif s in completed:
            reused[s] = "latest"
        elif consumer is not None:
            raise ValueError(
                f"step {consumer}: upstream {s} has no completed products to reuse, so "
                "the run cannot resume; run the upstream first or run the whole graph"
            )
    return ScopePlan(ordered(keep), reused, ordered(set(step_ids) - keep - set(reused)))


# ── connect-time type check (P3-B2, DEC-093 P12): warnings only, never a refusal ──

CONNECT_TYPE_MISMATCH = "CONNECT_TYPE_MISMATCH"
CONNECT_MULTI_TO_SINGLE = "CONNECT_MULTI_TO_SINGLE"
EDGE_SHADOWED_BY_BINDING = "EDGE_SHADOWED_BY_BINDING"


def _field(step: Any, key: str) -> Any:
    return step.get(key) if isinstance(step, dict) else getattr(step, key, None)


def _fans_out_itself(spec: Any) -> bool:
    """The runner runs this tool once per shard, so each run sees one file."""
    return bool(getattr(spec, "fanout_with_upstream", False) or getattr(spec, "auto_fanout_inputs", False))


_SPECTRA_TYPES = frozenset({"raw", "mzml", "mzxml", "mgf", "wiff", "bruker_d"})
_digits = re.compile(r"\d+")


def _many_files(spec: Any, fits: Sequence[Any]) -> str | None:
    """Why the source yields several files of the accepted types, from its declaration
    (not from a `*` anywhere in a pattern: nearly every pattern has one); None when not.

    * "split": one input becomes several files of one type: a `?`/`[` pattern, or a
      `required_any` group holding several patterns of that type that differ only in a
      number (e.g. pseudo-DDA `*_Q1/2/3.mzML`; multi-table `*_spec1..4.tsv` are four
      different tables and are not in a `required_any` group).
    * "per_run": the tool takes several spectra files at once (a `multiple` slot of a
      spectra type) and names a product after each run: a file name that STARTS with `*`
      (MSFragger's `*.pin`, `*.pepXML`). `report.*.tsv` and `*/psm.tsv` do not.
    """
    if any("?" in o.pattern or "[" in o.pattern for o in fits):
        return "split"
    pats = {o.pattern for o in fits}
    for group in getattr(spec, "required_any", ()) or ():
        norm = [_digits.sub("#", g) for g in group if g in pats]
        if len(norm) > 1 and len(set(norm)) < len(norm):
            return "split"
    takes_runs = any(sl.multiple and sl.type.split(".")[0] in _SPECTRA_TYPES
                     for sl in getattr(spec, "inputs", ()) or ())
    if takes_runs and any(o.pattern.rsplit("/", 1)[-1].startswith("*") and "/" not in o.pattern
                          for o in fits):
        return "per_run"
    return None


def _type_connect_warnings(src_step: Any, dst_step: Any, specs: Any,
                     upstream: Sequence[Any] = ()) -> list[dict[str, Any]]:
    """The two warnings one edge `src -> dst` earns. The one function the `connect` op,
    `/dag/preflight` and `plan_run` share, so they cannot judge it differently.

    CONNECT_TYPE_MISMATCH: the target has typed slots and none accepts any type the
    source declares it produces (the `binding.resolve` question, `satisfies`).
    CONNECT_MULTI_TO_SINGLE: the source yields several files of a type the target takes
    one at a time (`_many_files`), the target is not mapped over and is not fanned out by
    the runner: a single-valued slot keeps one candidate (`binding._pick`), so the other
    N-1 files are never used. `upstream` (the source's ancestor steps) only lets the
    message name the step that splits the files. Both stay silent when a tool declares
    nothing: a miss is cheap here, a false alarm is not.
    """
    from topdown_agent.service.artifact_types import satisfies

    src_id, dst_id = str(_field(src_step, "step_id")), str(_field(dst_step, "step_id"))
    s_tool, d_tool = _field(src_step, "tool"), _field(dst_step, "tool")
    src, dst = specs.get(s_tool), specs.get(d_tool)
    outs = tuple(getattr(src, "outputs", ()) or ())
    slots = tuple(getattr(dst, "inputs", ()) or ())
    if not outs or not slots or any(s.type == "file" for s in slots):
        return []
    out_types = {o.type for o in outs}
    accepting = [s for s in slots if any(satisfies(t, s.type) for t in out_types)]
    if not accepting:
        if out_types == {"file"}:
            return []
        return [{
            "severity": "warning", "code": CONNECT_TYPE_MISMATCH, "field": f"edges.{src_id}>{dst_id}",
            "message": (f"{src_id}（{s_tool}）产出 {', '.join(sorted(out_types - {'file'}))}，"
                        f"而 {dst_id}（{d_tool}）的输入只接受 "
                        f"{', '.join(dict.fromkeys(s.type for s in slots))}：这条连线很可能接错了")}]
    if (any(s.multiple for s in accepting) or _field(dst_step, "map_over") or _fans_out_itself(dst)):
        return []
    fits = [o for o in outs if any(satisfies(o.type, s.type) for s in accepting)]
    why = _many_files(src, fits)
    # The source STEP can multiply its own products too: a map_over runs it once per shard,
    # and the runner fans a single-file tool out per input; each run writes its own product.
    # A bare `tsv`/`file` match says nothing about which table it is (e.g. a generic `*.tsv`
    # against a rescorer's `pin_tsv` slot), so it does not count.
    if why is None and (_field(src_step, "map_over") or _fans_out_itself(src)) and any(
            o.pattern.rsplit("/", 1)[-1].startswith("*") and "/" not in o.pattern
            and o.type not in ("tsv", "file") for o in fits):
        why = "per_run"
    if why is None:
        return []
    origin = next((u for u in upstream
                   if _many_files(specs.get(_field(u, "tool")),
                                  [o for o in getattr(specs.get(_field(u, "tool")), "outputs", ()) or ()
                                   if o.type == "mzml"]) == "split"), src_step if why == "split" else None)
    where = (f"（{_field(origin, 'step_id')} 把每个运行拆成多个文件）"
             if origin is not None and origin is not src_step else "")
    return [{
        "severity": "warning", "code": CONNECT_MULTI_TO_SINGLE, "field": f"edges.{src_id}>{dst_id}",
        "message": (f"{src_id}（{s_tool}）会产出多个文件{where}，而 {dst_id}（{d_tool}）的对应输入"
                    "一次只取一个：N 个文件只有第一个会被用。需要逐个处理时，用 set_map_over "
                    f"给 {dst_id} 设置 map_over")}]


def _explicit_bindings(step: Any) -> list[tuple[str, str]]:
    """(role, source) of the step's explicit `inputs` bindings, from a tab dict or a template step."""
    raw = _field(step, "inputs") or ()
    if isinstance(raw, dict):  # an invalid draft may hold anything here: judge only well-formed bindings
        return [(str(r), str(b.get("from") or "")) for r, b in raw.items() if isinstance(b, dict)]
    if not isinstance(raw, (list, tuple)):
        return []
    return [(str(b.name), str(b.source)) for b in raw
            if isinstance(getattr(b, "name", None), str) and isinstance(getattr(b, "source", None), str)]


def _can_fill(role: str, src: Any, dst: Any, outputs: Sequence[Any] | None = None) -> bool:
    """Whether the source's products fit the target's slot `role`: the same `satisfies` question
    `binding.resolve` asks, else the slot's declared extensions. False when undecidable."""
    from topdown_agent.service.artifact_types import satisfies
    from topdown_agent.service.binding import declared_input_slots

    outs = tuple(outputs if outputs is not None else (getattr(src, "outputs", ()) or ()))
    slot = next((sl for sl in declared_input_slots(dst) if sl.role == role), None)
    if slot is None:
        return False
    if getattr(dst, "inputs", ()) and slot.type and slot.type != "file":
        return any(o.type != "file" and satisfies(o.type, slot.type) for o in outs)
    exts = tuple(slot.extensions or ())
    for o in outs:
        tail = o.pattern.rsplit("/", 1)[-1]
        if any(e and tail.lower().endswith(e.lower()) for e in exts):
            return True
    return False


def shadowed_edge_warnings(src_step: Any, dst_step: Any, specs: Any) -> list[dict[str, Any]]:
    """EDGE_SHADOWED_BY_BINDING: the edge `src -> dst` runs src first, but dst has an explicit
    binding on a slot src's products would fit, and a binding wins over an edge, so the slot
    keeps reading its bound source. Shared by `connect` (edge added after the binding) and
    `bind_input` (binding added after the edge). Silent when the slot cannot be judged."""
    src_id, dst_id = str(_field(src_step, "step_id")), str(_field(dst_step, "step_id"))
    src_tool = _field(src_step, "tool")
    src, dst = specs.get(src_tool), specs.get(_field(dst_step, "tool"))
    params = _field(src_step, "params") or {}
    outputs = _declared_outputs(SimpleNamespace(tool=src_tool, params=params), specs)
    fmt_def = (getattr(src, "param_defs", {}) or {}).get("output_format")
    choices = getattr(fmt_def, "enum_values", ()) or ()
    if _selects_output_by_format(src) and choices and (params.get("output_format", fmt_def.default) not in choices or len(outputs) != 1):
        outputs = []
    found: list[dict[str, Any]] = []
    for role, source in _explicit_bindings(dst_step):
        if not source or source.split(".", 1)[0] == src_id or not _can_fill(role, src, dst, outputs):
            continue
        found.append({
            "severity": "warning", "code": EDGE_SHADOWED_BY_BINDING,
            "field": f"steps.{dst_id}.inputs.{role}",
            "message": (f"{dst_id} 的输入槽 {role} 已显式绑定到 {source}，显式绑定优先于连线："
                        f"连线 {src_id} → {dst_id} 只决定先后顺序，不会改变该槽的输入。"
                        f"要让该槽使用 {src_id} 的产物，就用 bind_input 把它改绑为 {src_id}，或移除该绑定")})
    return found


def connect_warnings(src_step: Any, dst_step: Any, specs: Any,
                     upstream: Sequence[Any] = (), *, steps: Iterable[Any] | None = None,
                     edges: Iterable[Any] | None = None, samples: Any = None) -> list[dict[str, Any]]:
    """Coarse edge checks plus semantic hints on the graph after the edit."""
    from topdown_agent.runtime.semantic_warnings import semantic_warnings

    graph_steps = list(steps) if steps is not None else [*upstream, src_step, dst_step]
    graph_edges = list(edges) if edges is not None else [
        {"from": _field(src_step, "step_id"), "to": _field(dst_step, "step_id")}]
    semantic = semantic_warnings(graph_steps, graph_edges, specs, samples=samples)
    if edges is not None:
        added = (_field(src_step, "step_id"), _field(dst_step, "step_id"))
        previous = semantic_warnings(graph_steps, [e for e in graph_edges if (
            _field(e, "from") or _field(e, "src"),
            _field(e, "to") or _field(e, "dst")) != added], specs, samples=samples)
        semantic = [w for w in semantic if w not in previous]
    return (_type_connect_warnings(src_step, dst_step, specs, upstream) + semantic
            + shadowed_edge_warnings(src_step, dst_step, specs))


def edge_warnings(steps: Iterable[Any], edges: Iterable[Any], specs: Any,
                  *, raw_paths: Iterable[str] = (), samples: Any = None) -> list[dict[str, Any]]:
    """`connect_warnings` for every edge of a graph (steps and edges as dicts or objects)."""
    from topdown_agent.runtime.semantic_warnings import semantic_warnings

    steps, edges = list(steps), list(edges)
    by_id = {str(_field(s, "step_id")): s for s in steps}
    pairs = []
    for e in edges:
        a, b = _field(e, "from") or _field(e, "src"), _field(e, "to") or _field(e, "dst")
        if a in by_id and b in by_id:
            pairs.append((str(a), str(b)))
    found: list[dict[str, Any]] = []
    for a, b in pairs:
        found += _type_connect_warnings(by_id[a], by_id[b], specs, ancestors_of(a, pairs, by_id))
    return found + semantic_warnings(steps, edges, specs, raw_paths=raw_paths, samples=samples)


def ancestors_of(step_id: str, pairs: Sequence[tuple[str, str]], by_id: dict[str, Any]) -> list[Any]:
    """The steps upstream of `step_id` along `pairs` (src, dst), nearest first."""
    seen: list[str] = []
    todo = [step_id]
    while todo:
        cur = todo.pop(0)
        for a, b in pairs:
            if b == cur and a not in seen and a != step_id:
                seen.append(a)
                todo.append(a)
    return [by_id[x] for x in seen if x in by_id]   # a dangling edge names no step: skip it
