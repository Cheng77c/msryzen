"""YAML template loader. Scans ``templates/official/**/*.yaml``; bad files
become LoadWarning rather than aborting the index. User templates are presets
(``runtime/presets``) and enter through :func:`template_from_preset`.

Spec: docs/design/template-system-design.md §2.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import yaml

from topdown_agent.path_bounds import PathBoundsError, check_ident
from topdown_agent.runtime.samples import MAP_OVER_SAMPLES
from topdown_agent.service.models import ToolName
from topdown_agent.service.specs import TOOL_SPECS

from .models import (
    WORKFLOW_SOURCES,
    InputBinding,
    LoadWarning,
    Template,
    TemplateEdge,
    TemplateMetadata,
    TemplateStep,
    TemplateValidationError,
)


def _parse_edges(raw_edges: Any, seen_ids: set[str]) -> list[TemplateEdge]:
    if not isinstance(raw_edges, list):
        raise TemplateValidationError("edges must be a list (may be empty)")
    edges: list[TemplateEdge] = []
    for raw in raw_edges:
        if not isinstance(raw, dict):
            raise TemplateValidationError("edge entry must be a mapping")
        src, dst = raw.get("from"), raw.get("to")
        if not src or not dst:
            raise TemplateValidationError(f"edge missing from/to: {raw}")
        if src not in seen_ids:
            raise TemplateValidationError(f"edge.from references unknown step: {src}")
        if dst not in seen_ids:
            raise TemplateValidationError(f"edge.to references unknown step: {dst}")
        edges.append(TemplateEdge(src=str(src), dst=str(dst)))
    return edges


def _parse_metadata(raw_meta: Any) -> TemplateMetadata:
    if not isinstance(raw_meta, dict):
        raise TemplateValidationError("metadata must be a mapping")
    return TemplateMetadata(
        author=_opt_str(raw_meta.get("author")),
        source=_opt_str(raw_meta.get("source")),
        created_at=_opt_str(raw_meta.get("created_at")),
        raw_types=tuple(str(x) for x in (raw_meta.get("raw_types") or ())),
    )


def validate(data: dict[str, Any], *, origin: str = "official",
             specs: Mapping[str, Any] | None = None) -> Template:
    """Convert a raw YAML dict into a Template, raising on any violation.

    `specs` is the registry view to check tools against (default: the global
    registry). Pass a thread's view so its workspace packs resolve.
    """
    known_specs = TOOL_SPECS if specs is None else specs
    if not isinstance(data, dict):
        raise TemplateValidationError("top-level YAML must be a mapping")

    for key in ("id", "label", "description", "steps", "edges"):
        if key not in data:
            raise TemplateValidationError(f"missing required key: {key}")

    raw_steps = data["steps"]
    if not isinstance(raw_steps, list) or not raw_steps:
        raise TemplateValidationError("steps must be a non-empty list")

    seen_ids: set[str] = set()
    steps: list[TemplateStep] = []
    from topdown_agent.runtime import verify_step

    for raw in raw_steps:
        if not isinstance(raw, dict):
            raise TemplateValidationError(f"step entry must be a mapping, got {type(raw).__name__}")
        if "step_id" not in raw:
            raise TemplateValidationError("step missing required key: step_id")
        step_id = str(raw["step_id"])
        try:
            check_ident(step_id, "step_id")
        except PathBoundsError as exc:
            raise TemplateValidationError(str(exc)) from None
        if step_id == MAP_OVER_SAMPLES:
            raise TemplateValidationError(
                f"[RESERVED_STEP_ID] '{MAP_OVER_SAMPLES}' is reserved (map_over: {MAP_OVER_SAMPLES}); "
                "rename the step")
        if step_id in seen_ids:
            raise TemplateValidationError(f"duplicate step_id: {step_id}")
        seen_ids.add(step_id)
        kind = str(raw.get("kind", "tool"))
        if kind not in ("tool", "verify"):
            raise TemplateValidationError(f"step '{step_id}': unknown kind '{kind}'")
        map_over = str(raw["map_over"]) if raw.get("map_over") else None
        if kind == "verify":
            tool, checks, severity = verify_step.validate_verify_step(raw, step_id=step_id)
            bindings = verify_step.parse_verify_inputs(step_id, raw.get("inputs"))
            steps.append(TemplateStep(
                step_id=step_id, tool=cast(ToolName, tool), params={}, inputs=bindings,
                map_over=map_over, kind="verify", checks=checks, severity=severity,
            ))
            continue
        if "checks" in raw and raw["checks"]:
            raise TemplateValidationError(f"step '{step_id}': checks only valid when kind='verify'")
        if "tool" not in raw:
            raise TemplateValidationError("step missing required key: tool")
        tool = str(raw["tool"])
        if tool not in known_specs:
            raise TemplateValidationError(f"step '{step_id}': unknown tool '{tool}'")
        params = raw.get("params", {}) or {}
        if not isinstance(params, dict):
            raise TemplateValidationError(f"step '{step_id}': params must be a mapping")
        # Key-presence check only — value types are validated at instantiation.
        known = set(known_specs[tool].param_defs.keys())  # type: ignore[arg-type]
        for k in params:
            if k not in known and k not in {"binary_path"}:
                raise TemplateValidationError(
                    f"step '{step_id}': unknown param '{k}' for tool '{tool}'"
                )
        steps.append(TemplateStep(  # type: ignore[arg-type]
            step_id=step_id, tool=tool, params=dict(params),
            inputs=_parse_input_bindings(step_id, raw.get("inputs")),
            map_over=map_over,
        ))

    edges = _parse_edges(data["edges"], seen_ids)

    _check_acyclic([s.step_id for s in steps], edges)
    _check_edge_types(steps, edges, known_specs)
    _check_input_bindings(steps, edges, seen_ids)
    _check_map_over(steps, edges, seen_ids)
    verify_step.validate_verify_selectors(steps, edges)

    meta = _parse_metadata(data.get("metadata") or {})

    return Template(
        id=str(data["id"]),
        label=str(data["label"]),
        description=str(data["description"]),
        steps=tuple(steps),
        edges=tuple(edges),
        metadata=meta,
        schema_version=int(data.get("schema_version", 1)),
        origin=origin,
    )


def _parse_input_bindings(step_id: str, raw: Any) -> tuple[InputBinding, ...]:
    """`inputs: {role: {from: source}}` → InputBinding tuple (order preserved)."""
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise TemplateValidationError(f"step '{step_id}': inputs must be a mapping")
    bindings: list[InputBinding] = []
    for role, spec in raw.items():
        if not isinstance(spec, dict) or "from" not in spec:
            raise TemplateValidationError(
                f"step '{step_id}': input '{role}' must be a mapping with a 'from' key"
            )
        if "sample_keys" in spec and spec["sample_keys"] is None:
            raise TemplateValidationError(f"step '{step_id}': input '{role}': sample_keys cannot be null")
        bindings.append(InputBinding(name=str(role), source=str(spec["from"]),
                                     sample_keys=spec.get("sample_keys")))
    return tuple(bindings)


def _check_input_bindings(
    steps: list[TemplateStep], edges: list[TemplateEdge], step_ids: set[str]
) -> None:
    """Bindings refine the DAG; they must never contradict it.

    A step-sourced binding needs the matching edge to exist, so ordering stays
    readable from `edges` alone. Workflow-level sources need no edge — being
    able to reach past the DAG for the original inputs is the point.
    """
    edge_pairs = {(e.src, e.dst) for e in edges}
    for step in steps:
        for b in step.inputs:
            if b.source.startswith("workflow."):
                if b.source not in WORKFLOW_SOURCES:
                    raise TemplateValidationError(
                        f"step '{step.step_id}': input '{b.name}' has unknown "
                        f"workflow source '{b.source}' (expected one of "
                        f"{', '.join(WORKFLOW_SOURCES)})"
                    )
                continue
            src = b.step_source
            if src not in step_ids:
                raise TemplateValidationError(
                    f"step '{step.step_id}': input '{b.name}' references "
                    f"unknown step '{src}'"
                )
            if (src, step.step_id) not in edge_pairs:
                raise TemplateValidationError(
                    f"step '{step.step_id}': input '{b.name}' takes from "
                    f"'{src}' but there is no edge {src} → {step.step_id}"
                )


def _check_map_over(
    steps: list[TemplateStep], edges: list[TemplateEdge], step_ids: set[str]
) -> None:
    """`map_over` must name an ancestor — the step whose outputs define the runs.

    Not necessarily a direct parent: shards follow the spectrum run, and the run
    originates at the converter. A rescorer's parent is the search, but the
    search writes one .pin per run *and* five _rank*.pepXML for a DIA run —
    keying shards on the parent invents shards that aren't runs.
    """
    children: dict[str, set[str]] = {}
    for e in edges:
        children.setdefault(e.src, set()).add(e.dst)
    for step in steps:
        if step.map_over is None or step.map_over == MAP_OVER_SAMPLES:
            continue        # `samples`: one shard per row of the run's sample manifest (P3-A2)
        if step.map_over not in step_ids:
            raise TemplateValidationError(
                f"step '{step.step_id}': map_over references unknown step "
                f"'{step.map_over}'"
            )
        seen: set[str] = set()
        stack = [step.map_over]
        while stack:
            cur = stack.pop()
            for nxt in children.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if step.step_id not in seen:
            raise TemplateValidationError(
                f"step '{step.step_id}': map_over '{step.map_over}' is not "
                f"upstream — no path {step.map_over} → … → {step.step_id}"
            )


def _opt_str(v: Any) -> str | None:
    return None if v is None else str(v)


def _check_acyclic(step_ids: list[str], edges: list[TemplateEdge]) -> None:
    """Kahn's algorithm — raises TemplateValidationError if a cycle exists."""
    indeg: dict[str, int] = {sid: 0 for sid in step_ids}
    adj: dict[str, list[str]] = {sid: [] for sid in step_ids}
    for e in edges:
        adj[e.src].append(e.dst)
        indeg[e.dst] += 1
    q: deque[str] = deque(sid for sid, d in indeg.items() if d == 0)
    visited = 0
    while q:
        cur = q.popleft()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    if visited != len(step_ids):
        raise TemplateValidationError("template DAG contains a cycle")


def _check_edge_types(
    steps: list[TemplateStep],
    edges: list[TemplateEdge],
    specs: Mapping[str, Any],
) -> None:
    """Reject edges whose upstream outputs cannot satisfy any downstream input slot."""
    from topdown_agent.service.binding import can_connect

    step_of = {s.step_id: s for s in steps}
    for e in edges:
        src = step_of.get(e.src)
        dst = step_of.get(e.dst)
        if src is None or dst is None or src.kind == "verify" or dst.kind == "verify":
            continue
        from_spec = specs.get(src.tool)
        to_spec = specs.get(dst.tool)
        if from_spec is None or to_spec is None:
            continue
        if not can_connect(from_spec, to_spec):
            out_types = ", ".join(sorted({o.type for o in (getattr(from_spec, "outputs", ()) or ())}))
            in_types = ", ".join(sorted({
                f"{i.type} (excluding {', '.join(i.reject_types)})"
                if getattr(i, "reject_types", ()) else i.type
                for i in (getattr(to_spec, "inputs", ()) or ())
            }))
            raise TemplateValidationError(
                f"edge {e.src}({src.tool}) → {e.dst}({dst.tool}) has incompatible artifact types: "
                f"'{src.tool}' produces [{out_types}] but '{dst.tool}' accepts [{in_types}]"
            )


def template_from_preset(doc: Mapping[str, Any], *, specs: Mapping[str, Any] | None = None) -> Template:
    """A user-origin Template from a stored workflow-template preset document."""
    return validate({
        "schema_version": 1, "id": doc["id"], "label": doc.get("label") or doc["id"],
        "description": doc.get("description") or "",
        "metadata": {"raw_types": list(doc.get("raw_types") or ())},
        "steps": [dict(step) for step in doc.get("steps") or ()],
        "edges": [dict(edge) for edge in doc.get("edges") or ()],
    }, origin="user", specs=specs)


def load_all(root: Path) -> tuple[dict[str, Template], tuple[LoadWarning, ...]]:
    """Scan ``root/official/**/*.yaml``; return index + warning list.

    A file_stem mismatch with the YAML's `id` field is a warning, not a hard
    fail — but for the affected file the YAML-declared id wins (N4 healthy
    degradation).
    """
    index: dict[str, Template] = {}
    warnings: list[LoadWarning] = []
    sub = root / "official"
    if not sub.is_dir():
        return index, ()
    # Recursive glob so curated subdirectories (e.g. `migrated/` for
    # FragPipe templates) coexist with top-level templates.
    for path in sorted(sub.rglob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            tpl = validate(data, origin="official")
        except (TemplateValidationError, yaml.YAMLError) as exc:
            warnings.append(LoadWarning(file=str(path), message=str(exc)))
            continue
        if path.stem != tpl.id:
            warnings.append(LoadWarning(
                file=str(path),
                message=f"filename stem '{path.stem}' != declared id '{tpl.id}'",
            ))
        if tpl.id in index:
            warnings.append(LoadWarning(
                file=str(path),
                message=f"duplicate template id '{tpl.id}' (first wins)",
            ))
            continue
        index[tpl.id] = tpl
    return index, tuple(warnings)
