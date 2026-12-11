"""Parameter record (P2-Q4): the three layers of a step's parameters and who wrote them.

Layers, per step and per key:
  L0 template  what the template (or, failing that, the tool's default) says
  L1 graph     what the graph requests: the values stored on the step, plus the run's overrides
  L2 effective what the runner uses: defaults filled, bindings injected, resources capped

Two differences are recorded: template -> graph (made at planning, shown in the preflight) and
graph -> effective (the overrides, each with a reason). Every value written to the graph carries
a label in the step's ``param_by``: ``user`` | ``agent`` | ``template``; ``system`` labels the
overrides the runtime makes itself.

This module is the only place that decides the effective parameters: the step identity (M2)
takes its parameters from ``identity_params(effective(...))``, never from a second computation.
Every write to a step's ``params`` from a user or the agent goes through ``tag_write``.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Mapping

from topdown_agent.runtime import extra_keys, resource_gate

#: Names tools use for a thread count, the one list (the resource gate's). They are resources, not
#: science: capped to the host (PF-33) and left out of a step's identity.
RESOURCE_PARAMS: tuple[str, ...] = resource_gate._THREAD_PARAMS
#: Not part of what a run was asked to do.
NOT_IDENTITY: tuple[str, ...] = ("binary_path", "launcher_path", "run_id")

BY_USER, BY_AGENT, BY_TEMPLATE, BY_SYSTEM = "user", "agent", "template", "system"
GRAPH_LABELS = (BY_USER, BY_AGENT, BY_TEMPLATE)

BOUND_INPUT = "BOUND_INPUT"        # a binding injected the value
RESOURCE_CAP = "RESOURCE_CAP"      # a resource parameter was capped to the host (PF-33)
TOOL_ADJUSTED = "TOOL_ADJUSTED"    # the tool's command builder changed it while building
EXTRA_PARAMS = "EXTRA_PARAMS"      # the tool's `extra_params` escape hatch set a declared parameter
REASONS = (BOUND_INPUT, RESOURCE_CAP, TOOL_ADJUSTED, EXTRA_PARAMS)

_MISSING = object()


def same(a: Any, b: Any) -> bool:
    """Equal values; ``True`` is not ``1``."""
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def spec_defaults(spec: Any) -> dict[str, Any]:
    return {n: pd.default for n, pd in (getattr(spec, "param_defs", None) or {}).items()
            if pd.default is not None}


# ── effective parameters (L2) ───────────────────────────────────────────────

@dataclass
class EffectiveParams:
    #: every parameter with its value, defaults filled in
    values: dict[str, Any]
    #: what the runner is handed: the merged parameters, plus any capped value
    run_params: dict[str, Any]
    #: ``{k, from, to, reason, by, detail?}`` per override made on the way from graph to effective
    trace: list[dict[str, Any]] = field(default_factory=list)

    def record(self) -> dict[str, Any]:
        return {"effective": dict(self.values), "overrides": list(self.trace)}


def as_count(value: Any) -> int | None:
    """``value`` as a whole number of threads, whatever it was written as (``16``, ``16.0``,
    ``"16"``); ``None`` when it is not one (a bool, text, a fraction)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _coerce(defs: Mapping[str, Any], name: str, value: Any) -> Any:
    """``value`` as the tool service will hand it to the tool (its own coercion; the raw value
    when the service would refuse it, which it reports on its own)."""
    pdef = defs.get(name)
    if pdef is None or value is None:
        return value
    from topdown_agent.service.service import ToolService
    try:
        return ToolService._coerce_param(name, pdef, value)
    except Exception:  # noqa: BLE001 - refused later, with a field error, by the service
        return value


_TRUE, _FALSE = ("true", "yes", "on", "1"), ("false", "no", "off", "0")


def _coerce_text(defs: Mapping[str, Any], name: str, text: str) -> Any:
    """The value of an ``extra_params`` entry as the declared parameter ``name`` holds it: the
    tool's file spells a yes/no as ``true``/``false`` or ``1``/``0``, the parameter holds a bool."""
    pdef = defs.get(name)
    if pdef is not None and pdef.type == "bool":
        word = text.strip().lower()
        if word in _TRUE:
            return True
        if word in _FALSE:
            return False
    return _coerce(defs, name, text)


def cap_resources(spec: Any, params: Mapping[str, Any], total: int) -> tuple[dict[str, Any], list[dict]]:
    """The resource parameters of ``spec`` that ask for more than ``total`` cores, capped.

    ``(changed values, trace)``. The value is read as a number first (``"16"`` and ``16.0``
    count); 0 or less ("all cores" to the tool), a bool, text that is not a number and a missing
    value with no default are left alone. The tool's default counts when the step does not set
    the parameter."""
    defs = getattr(spec, "param_defs", None) or {}
    changed: dict[str, Any] = {}
    trace: list[dict] = []
    for name in RESOURCE_PARAMS:
        if name not in defs:
            continue
        value = params[name] if name in params else defs[name].default
        n = as_count(value)
        if n is None or n <= total:
            continue
        changed[name] = total
        trace.append({"k": name, "from": n, "to": total, "reason": RESOURCE_CAP, "by": BY_SYSTEM,
                      "detail": f"本机可用 {total} 核"})
    return changed, trace


def _rewrite_extra(text: str, values: Mapping[str, Any]) -> str:
    """``extra_params`` text with the entries for ``values`` set to them."""
    for k, v in values.items():
        text = re.sub(rf"(?m)((?:^|[;\n])[ \t]*{re.escape(k)}[ \t]*=[ \t]*)[^;\n]*",
                      lambda m, v=v: f"{m.group(1)}{v}", text)
    return text


def _apply_derived_params(
    spec: Any,
    values: dict[str, Any],
    trace: list[dict[str, Any]],
    *,
    explicit: Mapping[str, Any] | None = None,
) -> None:
    """Apply parameter defaults that follow from other parameters on the tool."""
    from topdown_agent.service import checks

    derived: dict[str, Any] = {}
    pack_res = checks.apply_default_when(spec, values if explicit is None else explicit)
    if pack_res.applied:
        derived.update(pack_res.applied)
    builder = getattr(spec, "build_command", None)
    mod = sys.modules.get(getattr(builder, "__module__", "")) if builder is not None else None
    derive = getattr(mod, "effective_cutoffs", None)
    if callable(derive):
        derived.update(derive({**values, **derived}))
    for k, v in derived.items():
        if not same(values.get(k, _MISSING), v):
            trace.append({
                "k": k, "from": values.get(k), "to": v, "reason": TOOL_ADJUSTED,
                "by": BY_SYSTEM, "detail": "follows from the step's other parameters",
            })
            values[k] = v


def _build_run_params(
    params: Mapping[str, Any], values: dict[str, Any],
    changed: dict[str, Any], forced: Mapping[str, tuple[str, Any]],
) -> dict[str, Any]:
    """Assemble runner parameters with resource caps and extra_params rewrites."""
    run_params = {**params, **changed}
    values.update(changed)
    in_extra = {entry: changed[k] for k, (entry, _v) in forced.items() if k in changed}
    if in_extra:
        run_params["extra_params"] = values["extra_params"] = _rewrite_extra(
            str(params.get("extra_params")), in_extra)
    return run_params


def _reason_counts(trace: list[dict[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
    return (
        sum(o["reason"] == RESOURCE_CAP for o in trace),
        [o for o in trace if o["reason"] == TOOL_ADJUSTED],
    )


def apply_runtime_params(
    spec: Any,
    eff: EffectiveParams,
    *,
    graph: Mapping[str, Any],
    params: Mapping[str, Any],
    total: int,
) -> EffectiveParams | None:
    """Recompute effective parameters when runtime config alters caps or derived defaults."""
    bound = {o["k"]: o["to"] for o in eff.trace if o.get("reason") == BOUND_INPUT}
    eff_cfg = effective(spec, graph=graph, params=params, bound=bound or None, total=total)
    caps_before, adj_before = _reason_counts(eff.trace)
    caps_after, adj_after = _reason_counts(eff_cfg.trace)
    if caps_after > caps_before or adj_after != adj_before:
        return eff_cfg
    return None


def effective(spec: Any, *, graph: Mapping[str, Any], params: Mapping[str, Any],
              bound: Mapping[str, Any] | None = None, total: int) -> EffectiveParams:
    """The effective parameters of one step: what the tool is handed.

    ``graph`` is the step's parameters as stored; ``params`` what the run merged from them (the
    caller's overrides, the bindings); ``bound`` the values the bindings injected. ``values`` is
    the normalised view (the service's own coercion, defaults filled, ``extra_params`` entries
    that name a declared parameter (or its alias) applied the way the tool's file applies them, resources
    capped); ``run_params`` is what goes to the runner: the merged parameters as given, plus the
    capped values, ``extra_params`` rewritten where it carried a value that was capped."""
    defs = getattr(spec, "param_defs", None) or {}
    trace: list[dict] = []
    for k, v in (bound or {}).items():
        if not same(graph.get(k, _MISSING), v):
            trace.append({"k": k, "from": graph.get(k), "to": v, "reason": BOUND_INPUT, "by": BY_SYSTEM})
    values = {k: _coerce(defs, k, v) for k, v in {**spec_defaults(spec), **params}.items()}
    # an `extra_params` entry sets the declared parameter it stands for: the one of the same name,
    # or the one the tool's file spells differently (`extra_keys.EXTRA_ALIASES`)
    forced: dict[str, tuple[str, Any]] = {}
    file_keys: dict[str, str] = {}
    if "extra_params" in defs:
        for entry, raw in extra_keys.entries(params.get("extra_params")).items():
            declared = extra_keys.target(spec, entry)
            if declared is not None:
                forced[declared] = (entry, _coerce_text(defs, declared, raw))
                continue
            parts = extra_keys.split(spec, entry, raw)
            if parts is not None:
                for name, text in parts.items():
                    forced[name] = (entry, _coerce_text(defs, name, text))
            elif extra_keys.is_conflict(spec, entry):
                # no declared parameter stands for it: the file's own key, as written
                file_keys[entry] = raw.strip()
    for k, (_entry, v) in forced.items():
        if not same(values.get(k, _MISSING), v):
            trace.append({"k": k, "from": values.get(k), "to": v, "reason": EXTRA_PARAMS, "by": BY_USER})
        values[k] = v
    for k, v in file_keys.items():
        trace.append({"k": k, "from": None, "to": v, "reason": EXTRA_PARAMS, "by": BY_USER})
        values[k] = v
    explicit = {k: _coerce(defs, k, v) for k, v in params.items()}
    explicit.update({k: v for k, (_entry, v) in forced.items()})
    _apply_derived_params(spec, values, trace, explicit=explicit)
    changed, cap = cap_resources(spec, values, total)
    run_params = _build_run_params(params, values, changed, forced)
    return EffectiveParams(values, run_params, trace + cap)


#: parameters added after results were cached: an empty value is not part of the identity, so those
#: results stay reusable (``annotation_by_group``, P3-A3)
IDENTITY_WHEN_SET = frozenset({"annotation_by_group"})


def identity_params(eff: EffectiveParams) -> dict[str, Any]:
    """The effective parameters a step's identity is made of: not the resources (threads, memory
    limits: ``identity.RESOURCE_PARAMS``, the one list), not what is not a request (the binary's
    and launcher's path, the run's id)."""
    from topdown_agent.runtime.identity import RESOURCE_PARAMS as _RESOURCES
    return {k: v for k, v in eff.values.items() if k not in NOT_IDENTITY and k not in _RESOURCES
            and not (k in IDENTITY_WHEN_SET and not v)}


def tool_adjustments(effective_values: Mapping[str, Any], used: Mapping[str, Any] | None,
                     declared: Any = (), overrides: Any = (), heap: Any = ()) -> list[dict]:
    """What the tool's own command builder changed: keys whose value in ``params_effective`` is
    not the one the run was started with (the record's defaults-filled ``effective``). A key the
    record has no value for (a default of none, a parameter left out) counts as ``None``. Only
    the step's parameters count (``declared`` and the record's keys), not what the runtime adds.

    ``params_used`` is the dict the builder was given, so a parameter that ``extra_params`` set
    still shows the value the step asked for: where the value reported is the one the record says
    ``extra_params`` replaced, the tool left it alone (``overrides`` is the record's list).

    ``heap`` is the run's per-start heap record (``execution.heap``): a JVM tool that starts more
    than once may start each time with another ``-Xmx``. When any start was
    not the planned heap, ``ram_gb`` is a system adjustment that lists every start in ``rounds``,
    even where the last start equals the value asked for."""
    rounds = [h.get("started_gb") for h in heap or () if isinstance(h, Mapping)]
    squeezed = any(isinstance(h, Mapping) and h.get("started_gb") != h.get("planned_gb") for h in heap or ())
    replaced = {o["k"]: o["from"] for o in overrides or () if o.get("reason") == EXTRA_PARAMS}
    out = []
    for k, v in (used or {}).items():
        if k in NOT_IDENTITY or (k not in effective_values and k not in declared):
            continue
        if k in replaced and same(replaced[k], v):
            continue
        before = effective_values.get(k)
        if k == "ram_gb" and squeezed:
            out.append({"k": k, "from": before, "to": v, "reason": TOOL_ADJUSTED, "by": BY_SYSTEM,
                        "rounds": rounds})
        elif not same(before, v):
            out.append({"k": k, "from": before, "to": v, "reason": TOOL_ADJUSTED, "by": BY_SYSTEM})
    return out


# ── writing to the graph (labels) ───────────────────────────────────────────

def tag_write(step: dict, changes: Mapping[str, Any], by: str,
              template_params: Mapping[str, Any] | None = None) -> None:
    """Write ``changes`` into ``step['params']`` and label each key in ``step['param_by']``.

    A value of ``None`` removes the explicit value: back to the template's when the step has one
    for the key (labelled ``template``), else the key is dropped and the tool's default applies."""
    params = dict(step.get("params") or {})
    labels = {k: v for k, v in (step.get("param_by") or {}).items() if k in params}
    for k, v in changes.items():
        if v is None:
            if template_params is not None and k in template_params:
                params[k], labels[k] = template_params[k], BY_TEMPLATE
            else:
                params.pop(k, None)
                labels.pop(k, None)
        else:
            params[k], labels[k] = v, by
    step["params"] = params
    if labels:
        step["param_by"] = labels
    else:
        step.pop("param_by", None)


def tag_user_doc(prev: dict | None, doc: dict, templates: Mapping[str, Any] | None = None,
                 edited: Any = None) -> None:
    """A whole graph document came in from the browser: label what changed ``user``.

    The stored document is the authority on labels (what the client sent is ignored). A key whose
    value is the stored one is untouched and keeps its stored label: a document carries no
    intent, so writing the same value again cannot be told from sending the page back. A key
    that is new or whose value differs is ``user``, the template's value included, except for a
    step that is new in a tab taken from a template, which is the template being loaded.
    A key the template has and the document no longer has was deleted: back to the template's
    value, labelled ``template`` (what the agent's ``null`` does).

    ``edited`` is the browser's own account of what it edited (``{tab_id: {step_id: [key]}}``): a
    listed key that the client's document has (a key given back from the template does not count) is ``user`` whatever its value, the same value included. Anything
    in it that is not that shape, or names no key of the step, is ignored."""
    stored: dict[tuple[str, str], dict] = {}
    for tab in (prev or {}).get("tabs") or []:
        for s in tab.get("steps") or []:
            if isinstance(s, dict):
                stored[(str(tab.get("tab_id")), str(s.get("step_id")))] = s
    for tab in doc.get("tabs") or []:
        tpl = (templates or {}).get(tab.get("source_template_id") or "")
        tpl_steps = {s.step_id: s.params for s in getattr(tpl, "steps", ())}
        for s in tab.get("steps") or []:
            if not isinstance(s, dict) or not isinstance(s.get("params"), dict):
                continue
            old = stored.get((str(tab.get("tab_id")), str(s.get("step_id"))))
            old_params = old.get("params") if old and isinstance(old.get("params"), dict) else {}
            old_by = old.get("param_by") if old and isinstance(old.get("param_by"), dict) else {}
            tp = tpl_steps.get(s.get("step_id")) or {}
            sent = set(s["params"])                     # what the client had, before the template gives keys back
            labels: dict[str, str] = {}
            for k, v in s["params"].items():
                if k in old_params and same(old_params[k], v):
                    if k in old_by:
                        labels[k] = old_by[k]
                elif old is None and k in tp and same(tp[k], v):
                    labels[k] = BY_TEMPLATE
                else:
                    labels[k] = BY_USER
            for k, v in tp.items():
                if old is not None and k in old_params and k not in s["params"]:
                    s["params"][k], labels[k] = v, BY_TEMPLATE
            if labels:
                s["param_by"] = labels
            else:
                s.pop("param_by", None)
            keys = _edited_of(edited, tab.get("tab_id"), s.get("step_id"))
            if keys:
                tag_write(s, {k: s["params"][k] for k in keys if k in sent and s["params"].get(k) is not None}, BY_USER)


def _edited_of(edited: Any, tab_id: Any, step_id: Any) -> list[str]:
    tab = edited.get(str(tab_id)) if isinstance(edited, dict) else None
    keys = tab.get(str(step_id)) if isinstance(tab, dict) else None
    return [k for k in keys if isinstance(k, str)] if isinstance(keys, list) else []


# ── the plan's record (L0, L1, planned L2, the template -> graph difference) ─

def classify_graph_params(step: Mapping[str, Any], tpl_params: Mapping[str, Any] | None,
                          defaults: Mapping[str, Any]
                          ) -> tuple[dict[str, Any], dict[str, str], bool, set[str]]:
    """``(L1, labels, inferred, materialized)`` for the stored parameters of one step.

    A key with a label takes it. A key without one (a graph written before labels) is judged in
    order: the template's value → ``template``; the template's key with another value → ``user``;
    the tool's default value (the template does not set the key) → a materialized default, not a
    request (left out of L1); anything else → ``user``. Every judged key, a materialized default
    included, makes ``inferred`` true.
    Nothing is written back."""
    params = step.get("params")
    if not isinstance(params, dict):
        return {}, {}, False, set()
    given = step.get("param_by") if isinstance(step.get("param_by"), dict) else {}
    tp = tpl_params or {}
    l1: dict[str, Any] = {}
    labels: dict[str, str] = {}
    materialized: set[str] = set()
    inferred = False
    for k, v in params.items():
        if given.get(k) in GRAPH_LABELS:
            l1[k], labels[k] = v, given[k]
            continue
        if k in tp:
            if same(tp[k], v):
                l1[k], labels[k] = v, BY_TEMPLATE
            else:
                l1[k], labels[k], inferred = v, BY_USER, True
        elif k in defaults and same(defaults[k], v):
            materialized.add(k)
            inferred = True
        else:
            l1[k], labels[k], inferred = v, BY_USER, True
    return l1, labels, inferred, materialized


def plan_params(steps: list[dict], *, overrides: Mapping[str, Mapping[str, Any]],
                templates: Mapping[str, Any] | None, template_id: str | None,
                specs: Mapping[str, Any], total: int) -> dict[str, Any]:
    """``plan_json['params']``: the record of a plan, step by step."""
    tpl = (templates or {}).get(template_id or "") if template_id else None
    tpl_by_id = {s.step_id: s for s in getattr(tpl, "steps", ())}
    out_steps: dict[str, Any] = {}
    inferred_any = False
    for step in steps:
        sid = str(step.get("step_id"))
        spec = specs.get(step.get("tool"))
        defaults = spec_defaults(spec) if spec is not None else {}
        ts = tpl_by_id.get(sid)
        tpl_params = dict(ts.params) if ts is not None else {}
        template_layer = {**defaults, **tpl_params}
        source = {k: (BY_TEMPLATE if k in tpl_params else "default") for k in template_layer}
        try:
            l1, by, inferred, _mat = classify_graph_params(step, tpl_params, defaults)
        except Exception:  # noqa: BLE001 - one damaged step must not stop a submission
            l1, by, inferred = {}, {}, False
        inferred_any = inferred_any or inferred
        ov = dict(overrides.get(sid) or {})
        for k, v in ov.items():
            l1[k], by[k] = v, BY_USER
        diff = [{"k": k, "template": template_layer.get(k), "graph": v, "by": by.get(k),
                 "source": source.get(k, "default")}
                for k, v in l1.items() if not same(template_layer.get(k, _MISSING), v)]
        # a template's key the graph no longer has: the tool's default will apply
        diff += [{"k": k, "template": v, "graph": None, "absent": True, "by": None, "source": BY_TEMPLATE}
                 for k, v in tpl_params.items()
                 if k not in l1 and not same(defaults.get(k, _MISSING), v)
                 and not (isinstance(step.get("params"), dict) and k in step["params"])]
        planned = None
        trace: list[dict] = []
        if spec is not None:
            raw = step.get("params") if isinstance(step.get("params"), dict) else {}
            merged = {**raw, **ov}
            eff = effective(spec, graph=raw, params=merged, total=total)
            planned, trace = eff.values, eff.trace
        out_steps[sid] = {
            "tool": step.get("tool"), "template": template_layer, "graph": l1, "planned": planned,
            "source": source, "by": by, "diff_tg": diff, "planned_overrides": trace,
        }
    # `plan_hash` covers the graph and the overrides, not the tool defaults and the host's cores
    # they are completed with; this hash is of the effective parameters themselves.
    effective_hash = hashlib.sha256(json.dumps(
        {sid: e["planned"] for sid, e in out_steps.items()}, sort_keys=True, default=str).encode()
    ).hexdigest()
    return {"schema": 1, "tags_inferred": inferred_any, "effective_hash": effective_hash,
            "steps": out_steps}


# ── what the agent reads ────────────────────────────────────────────────────

def effective_view(spec: Any, step: Mapping[str, Any], total: int) -> dict[str, dict[str, Any]]:
    """Read-only, per parameter of a stored step: the value the tool will really be handed and
    where it comes from. ``by`` is ``user`` | ``agent`` | ``template`` (the graph's label),
    ``default`` (the graph does not set it: the tool's default applies) or ``system`` (capped to
    this host; ``asked`` is what the graph says). A key set through ``extra_params`` carries
    ``via``."""
    raw = step.get("params") if isinstance(step.get("params"), dict) else {}
    eff = effective(spec, graph=raw, params=raw, total=total) if spec is not None else EffectiveParams(
        dict(raw), dict(raw))
    _l1, labels, _inferred, _mat = classify_graph_params(step, None, spec_defaults(spec) if spec is not None else {})
    view = {k: {"value": v, "by": labels.get(k, "default")} for k, v in eff.values.items()}
    for o in eff.trace:
        if o["reason"] == RESOURCE_CAP:
            view[o["k"]] = {"value": o["to"], "by": BY_SYSTEM, "asked": o["from"]}
        elif o["reason"] == EXTRA_PARAMS:
            view[o["k"]] = {**view[o["k"]], "by": BY_USER, "via": "extra_params"}
        elif o["reason"] == TOOL_ADJUSTED:
            view[o["k"]] = {"value": o["to"], "by": BY_SYSTEM}
    return view


# ── a run's record, read back ───────────────────────────────────────────────

def split_step_label(label: str, step_ids: Any) -> tuple[str, str | None]:
    """``(step_id, shard)`` of a node's ``workflow_step_id``: ``step`` or ``step[shard]``."""
    if label in step_ids:
        return label, None
    if label.endswith("]"):
        for i, ch in enumerate(label):
            if ch == "[" and label[:i] in step_ids:
                return label[:i], label[i + 1:-1]
    return label, None


def assemble_run_view(plan_steps: Mapping[str, Any], entries: list[dict]) -> dict[str, Any]:
    """The per-step, per-key rows of ``GET /dag/runs/{id}/params``.

    ``entries`` are the run's nodes: ``{node_id, step, shard, reused, source_node_id, recorded,
    effective, overrides}``; for a reused node ``effective`` and ``overrides`` are those of the
    node it reuses, ``recorded`` false when that one has none (or is gone). A key's ``effective``
    is what every recorded node agrees on; where the shards differ it is ``None`` and
    ``effective_by_node`` says each one's. A step with no recorded node has no effective value:
    the plan's ``planned`` stays a separate field, never stands in for it."""
    by_step: dict[str, list[dict]] = {}
    for e in entries:
        by_step.setdefault(e["step"], []).append(e)
    steps: dict[str, Any] = {}
    for sid, entry in plan_steps.items():
        nodes = by_step.get(sid, [])
        recorded = [n for n in nodes if n["recorded"]]
        template, graph = entry.get("template") or {}, entry.get("graph") or {}
        planned, by = entry.get("planned") or {}, entry.get("by") or {}
        why = {o["k"]: o for o in (recorded[0]["overrides"] if recorded else entry.get("planned_overrides") or [])}
        keys = sorted(set(template) | set(graph) | set(planned) | {k for n in recorded for k in n["effective"]})
        rows = []
        for k in keys:
            seen = {n["node_id"]: n["effective"].get(k) for n in recorded}
            distinct: list[Any] = []
            for v in seen.values():
                if not any(same(v, w) for w in distinct):
                    distinct.append(v)
            row = {"k": k, "template": template.get(k), "graph": graph.get(k), "planned": planned.get(k),
                   "effective": distinct[0] if len(distinct) == 1 else None, "by": by.get(k),
                   "reason": (why.get(k) or {}).get("reason"), "override_by": (why.get(k) or {}).get("by"),
                   "consistent": len(distinct) <= 1}
            if len(distinct) > 1:
                row["effective_by_node"] = seen
            rows.append(row)
        steps[sid] = {
            "tool": entry.get("tool"), "nodes": [n["node_id"] for n in nodes], "recorded": bool(recorded),
            "reused": any(n["reused"] for n in nodes),
            "node_records": [{k: n[k] for k in ("node_id", "shard", "reused", "source_node_id", "recorded",
                                                "effective", "overrides")} for n in nodes],
            "keys": rows}
    return steps
