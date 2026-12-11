"""Generic declarative JVM heap formula evaluation and host budget sizing.

Evaluates closed-structure ``resources.jvm_heap`` declarations (base MiB plus
additive linear terms over input file sizes, thread counts, or numeric params)
without any string expression evaluator. Shared by declarative packs and legacy
memory planners.
"""
from __future__ import annotations

import logging
import math
import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

GIB = 1024**3
MIB = 1024**2
DEFAULT_JVM_HEAP_ENV = "MSRYZEN_HEAP_MB"
DEFAULT_JVM_HEAP_GB_ENV = "MSRYZEN_HEAP_GB"
DEFAULT_JVM_HEAP_MAX_ENV = "MSRYZEN_HEAP_MAX_MB"
DEFAULT_JVM_HEAP_MAX_GB_ENV = "MSRYZEN_HEAP_MAX_GB"
JVM_HEAP_ENV_RE = re.compile(r"^MSRYZEN_[A-Z0-9_]+$")

_DEFER_HEAP_TOKEN_SUBST: ContextVar[bool] = ContextVar("_defer_heap_token_subst", default=False)
_HEAP_TLS = threading.local()


def note_heap_env(env: Mapping[str, str] | None) -> None:
    """Record the last preview/golden JVM heap env emitted by a command builder on this thread."""
    _HEAP_TLS.env = dict(env) if env else None


def take_heap_env() -> dict[str, str] | None:
    """Consume the thread-local JVM heap env recorded by ``note_heap_env``."""
    env = getattr(_HEAP_TLS, "env", None)
    _HEAP_TLS.env = None
    return env


def note_deferred_heap_configs(templates: Sequence[tuple[str, str]]) -> None:
    """Record ``(rel_path, template_text)`` pairs awaiting live per-step heap substitution."""
    _HEAP_TLS.deferred_configs = tuple((rel, text) for rel, text in templates)


def take_deferred_heap_configs() -> tuple[tuple[str, str], ...]:
    """Consume rendered config templates awaiting live per-step JVM heap token substitution."""
    templates = getattr(_HEAP_TLS, "deferred_configs", ())
    _HEAP_TLS.deferred_configs = ()
    return templates


def pack_jvm_heap_decl(spec: Any) -> Mapping[str, Any] | None:
    """Return the declared ``resources.jvm_heap`` mapping for ``spec``, or ``None``."""
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None) if pack is not None else None
    resources = meta.get("resources") if isinstance(meta, Mapping) else None
    decl = resources.get("jvm_heap") if isinstance(resources, Mapping) else None
    return decl if isinstance(decl, Mapping) else None


def heap_env_values(
    env_var: str,
    heap_mb: int,
    *,
    max_heap_mb: int | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(recorded_env, proc_env)`` for a leased or planned MiB heap budget."""
    valid_env = validate_heap_env_var(env_var)
    valid_mb = validate_heap_mb(heap_mb)
    gb_value = str(heap_mb_to_gb(valid_mb))
    if valid_env == DEFAULT_JVM_HEAP_GB_ENV:
        recorded = {valid_env: gb_value}
        proc = dict(recorded)
    else:
        recorded = {valid_env: str(valid_mb)}
        proc = {**recorded, DEFAULT_JVM_HEAP_GB_ENV: gb_value}
    if max_heap_mb is not None:
        valid_max_mb = validate_heap_mb(max_heap_mb)
        recorded[DEFAULT_JVM_HEAP_MAX_ENV] = str(valid_max_mb)
        proc[DEFAULT_JVM_HEAP_MAX_ENV] = str(valid_max_mb)
        proc[DEFAULT_JVM_HEAP_MAX_GB_ENV] = str(heap_mb_to_gb(valid_max_mb))
    return recorded, proc


def heap_plan_envs(plan: JvmHeapPlan | None) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(recorded_env, proc_env)`` for an optional ``JvmHeapPlan``."""
    if plan is None:
        return {}, {}
    return heap_env_values(plan.env_var, plan.planned_mb, max_heap_mb=plan.max_planned_mb)


def plan_to_heap_decision(plan: JvmHeapPlan) -> Any:
    """Convert ``JvmHeapPlan`` into the runner/golden ``limits.HeapDecision`` shape."""
    from topdown_agent.service import limits as _limits

    return _limits.HeapDecision(
        tool=plan.tool,
        heap_gb=heap_mb_to_gb(plan.planned_mb),
        min_gb=heap_mb_to_gb(plan.min_mb),
        requested_gb=heap_mb_to_gb(plan.requested_mb) if plan.requested_mb is not None else None,
        wanted_gb=heap_mb_to_gb(plan.wanted_mb) if plan.clamped_to_host else None,
    )


def evaluate_spec_jvm_heap(
    spec: Any,
    params: Mapping[str, Any],
    inputs: tuple[Path, ...],
    *,
    total_mem_bytes: int | None = None,
) -> JvmHeapPlan | None:
    """Evaluate ``spec``'s ``resources.jvm_heap`` declaration, or return ``None`` when absent."""
    decl = pack_jvm_heap_decl(spec)
    if decl is None:
        return None
    return evaluate_jvm_heap(
        decl,
        JvmHeapInputs(
            tool=spec.name,
            params=params,
            inputs=inputs,
            input_roles=inputs_by_role(spec, inputs),
            total_mem_bytes=total_mem_bytes,
        ),
    )


def record_heap_plan(plan: JvmHeapPlan | None) -> tuple[dict[str, str], dict[str, str]]:
    """Record ``HeapDecision`` and ``recorded_env`` for non-preview builds and return env dicts.

    Callers that only need the env mappings without recording thread-local state (such as
    out-of-process wrapper dry-run) call ``heap_plan_envs(plan)`` directly.
    """
    recorded_env, proc_env = heap_plan_envs(plan)
    if plan is not None:
        from topdown_agent.service import hookkit
        from topdown_agent.service import limits as _limits

        if not hookkit.previewing():
            _limits.note_decision(plan_to_heap_decision(plan))
            note_heap_env(recorded_env)
    return recorded_env, proc_env


@contextmanager
def defer_heap_token_substitution() -> Iterator[None]:
    """Defer ``{MSRYZEN_HEAP_*}`` substitution in builders so execution leases supply the live heap."""
    token = _DEFER_HEAP_TOKEN_SUBST.set(True)
    try:
        yield
    finally:
        _DEFER_HEAP_TOKEN_SUBST.reset(token)


def is_heap_token_substitution_deferred() -> bool:
    """True while running inside ``execution/build.py`` where live heap leasing substitutes tokens."""
    return _DEFER_HEAP_TOKEN_SUBST.get()


def has_heap_tokens(tokens: Sequence[str], env_var: str = DEFAULT_JVM_HEAP_ENV) -> bool:
    """True when any token contains a MiB or GiB JVM heap placeholder."""
    phs = (
        f"{{{DEFAULT_JVM_HEAP_GB_ENV}}}",
        f"{{{DEFAULT_JVM_HEAP_ENV}}}",
        f"{{{DEFAULT_JVM_HEAP_MAX_GB_ENV}}}",
        f"{{{DEFAULT_JVM_HEAP_MAX_ENV}}}",
        f"{{{env_var}}}",
    )
    return any(ph in tok for tok in tokens for ph in phs)


def validate_heap_mb(heap_mb: Any) -> int:
    """Require an explicit positive integer MiB value (rejecting booleans and <=0)."""
    if type(heap_mb) is not int or heap_mb < 1:
        raise ValueError(f"heap_mb must be an integer >= 1, got {heap_mb!r}")
    return heap_mb


def validate_heap_env_var(env_var: Any) -> str:
    """Require an approved ``MSRYZEN_*`` environment variable name."""
    if not isinstance(env_var, str) or not JVM_HEAP_ENV_RE.match(env_var):
        raise ValueError(f"heap env_var must match ^MSRYZEN_[A-Z0-9_]+$, got {env_var!r}")
    return env_var


def heap_mb_to_gb(heap_mb: int) -> int:
    """Convert leased MiB heap budget into whole GiB without exceeding the lease."""
    return max(1, validate_heap_mb(heap_mb) // 1024)


def substitute_heap_tokens(
    tokens: list[str],
    env_var: str,
    heap_mb: int,
    *,
    max_heap_mb: int | None = None,
) -> list[str]:
    """Replace MiB and GiB JVM heap placeholders in ``tokens`` using leased bounds."""
    valid_env = validate_heap_env_var(env_var)
    valid_mb = validate_heap_mb(heap_mb)
    valid_max_mb = validate_heap_mb(max_heap_mb) if max_heap_mb is not None else valid_mb
    replacements = {
        f"{{{valid_env}}}": str(valid_mb),
        f"{{{DEFAULT_JVM_HEAP_ENV}}}": str(valid_mb),
        f"{{{DEFAULT_JVM_HEAP_GB_ENV}}}": str(heap_mb_to_gb(valid_mb)),
        f"{{{DEFAULT_JVM_HEAP_MAX_ENV}}}": str(valid_max_mb),
        f"{{{DEFAULT_JVM_HEAP_MAX_GB_ENV}}}": str(heap_mb_to_gb(valid_max_mb)),
    }
    out: list[str] = []
    for tok in tokens:
        updated = tok
        for ph, val in replacements.items():
            if ph in updated:
                updated = updated.replace(ph, val)
        out.append(updated)
    return out

#: Room the JVM needs outside -Xmx (metaspace, thread stacks, direct buffers,
#: GC structures): the larger of this much and OVERHEAD_FRACTION of the budget.
OVERHEAD_MIN_GIB = 3.0
OVERHEAD_FRACTION = 0.10
DEFAULT_RSS_PERCENT = 80.0

_DEFAULT_THREAD_PARAMS: tuple[str, ...] = ("threads", "num_threads", "maxthreads")


def job_budget_bytes(tool: str, *, total_mem_bytes: int | None = None) -> int:
    """Memory budget the runner allows one job of ``tool`` before the watchdog kills it."""
    from topdown_agent.service import limits as _limits

    total = int(total_mem_bytes) if total_mem_bytes else int(_limits.safe_usable_mem_bytes())
    default: dict[str, Any] = {"rss_percent": DEFAULT_RSS_PERCENT}
    per_tool: dict[str, dict[str, Any]] = {}
    path = _limits.discover_config_path()
    if path is not None:
        with suppress(OSError, ValueError):
            import tomllib

            data = tomllib.loads(path.read_text(encoding="utf-8"))
            proc = data.get("process") if isinstance(data.get("process"), dict) else {}
            if isinstance(proc.get("limits"), dict):
                default = dict(proc["limits"])
            tools = data.get("tools") if isinstance(data.get("tools"), dict) else {}
            section = tools.get(tool) if isinstance(tools.get(tool), dict) else {}
            if isinstance(section.get("limits"), dict):
                per_tool[tool] = dict(section["limits"])
    try:
        rss = _limits.resolve_limits(tool, default, per_tool, total_mem_bytes=total).rss_bytes
    except (TypeError, ValueError):
        rss = None
    return int(rss) if rss else total


def heap_ceiling_gb(budget_bytes: int) -> int:
    """Largest -Xmx (GB) that still leaves the JVM its off-heap room under the budget."""
    budget_gib = budget_bytes / GIB
    overhead = max(OVERHEAD_MIN_GIB, OVERHEAD_FRACTION * budget_gib)
    return max(1, int(math.floor(budget_gib - overhead)))


def linear_heap_gib(
    base_gib: float,
    weighted_bytes: float,
    *,
    safety_factor: float = 1.0,
) -> float:
    """Compute a linear JVM heap estimate in GiB from a fixed base and weighted byte load."""
    return base_gib + (weighted_bytes / GIB) * safety_factor


def inputs_by_role(spec: Any, inputs: tuple[Path, ...]) -> dict[str, tuple[Path, ...]]:
    """Group ``inputs`` by declared ``spec.inputs`` role name using declared extensions."""
    grouped: dict[str, list[Path]] = {}
    for slot in getattr(spec, "inputs", ()):
        role = getattr(slot, "role", None)
        if not role:
            continue
        exts = tuple(e.lower() for e in getattr(slot, "extensions", ()))
        bucket = grouped.setdefault(role, [])
        for path in inputs:
            if ((not exts) or path.name.lower().endswith(exts)) and path not in bucket:
                bucket.append(path)
    return {role: tuple(paths) for role, paths in grouped.items()}


@dataclass(frozen=True, slots=True)
class JvmHeapInputs:
    """Runtime inputs supplied to closed-structure ``resources.jvm_heap`` evaluation."""

    tool: str
    params: Mapping[str, Any]
    inputs: tuple[Path, ...]
    input_roles: Mapping[str, tuple[Path, ...]] = field(default_factory=dict)
    budget_bytes: int | None = None
    total_mem_bytes: int | None = None
    threads: int | None = None


@dataclass(frozen=True, slots=True)
class JvmHeapPlan:
    """Evaluated JVM heap plan (in MiB) ready for host pre-lease."""

    tool: str
    wanted_mb: int
    planned_mb: int
    min_mb: int
    ceiling_mb: int
    env_var: str
    clamped_to_host: bool
    requested_mb: int | None = None
    note: str = ""
    max_planned_mb: int | None = None


def _input_size_mb(paths: tuple[Path, ...]) -> float:
    total_bytes = 0
    for path in paths:
        with suppress(OSError):
            if path.is_file():
                total_bytes += path.stat().st_size
    return total_bytes / MIB


def _positive_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed >= 0 else None


def _resolve_threads(term: Mapping[str, Any], ctx: JvmHeapInputs) -> float:
    param_name = term.get("param")
    candidates = (str(param_name),) if param_name else _DEFAULT_THREAD_PARAMS
    for name in candidates:
        parsed = _positive_number(ctx.params.get(name))
        if parsed is not None and parsed > 0:
            return parsed
    if ctx.threads is not None and ctx.threads > 0:
        return float(ctx.threads)
    return 1.0


def _term_load_mb(term: Mapping[str, Any], ctx: JvmHeapInputs) -> float:
    source = term.get("source")
    if source == "input_mb":
        role = term.get("role")
        paths = tuple(ctx.input_roles.get(str(role), ())) if role else ctx.inputs
        units = _input_size_mb(paths)
    elif source == "threads":
        units = _resolve_threads(term, ctx)
    elif source == "param":
        units = _positive_number(ctx.params.get(str(term.get("param", "")))) or 0.0
    else:
        raise ValueError(f"unsupported jvm_heap term source: {source!r}")
    if "per_unit_mb" in term:
        return units * float(term["per_unit_mb"])
    if "per_unit_bytes" in term:
        return (units * float(term["per_unit_bytes"])) / MIB
    raise ValueError(f"jvm_heap term missing per_unit_mb/per_unit_bytes: {term!r}")


def _resolve_floor_mb(decl: Mapping[str, Any], ctx: JvmHeapInputs) -> float:
    floor_mb = float(decl.get("floor_mb", 0.0))
    if not decl.get("scale_with_host") or floor_mb <= 0:
        return floor_mb
    from topdown_agent.service import limits as _limits

    declared_gb = max(1, int(math.ceil(floor_mb / 1024.0)))
    total = ctx.total_mem_bytes if ctx.total_mem_bytes is not None else _limits.safe_usable_mem_bytes()
    scaled_gb = _limits.default_ram_gb(declared_gb, tool=ctx.tool, total_mem_bytes=total)
    return float(scaled_gb * 1024)


def _resolve_requested_mb(decl: Mapping[str, Any], params: Mapping[str, Any]) -> int | None:
    param_name = decl.get("param")
    if not param_name:
        return None
    parsed = _positive_number(params.get(str(param_name)))
    if parsed is None or parsed <= 0:
        return None
    scale = 1024.0 if decl.get("param_unit", "gb") == "gb" else 1.0
    return max(1, int(round(parsed * scale)))


def _round_mb(value_mb: float, *, round_to_gb: bool) -> int:
    if round_to_gb:
        return max(1, int(math.ceil(value_mb / 1024.0))) * 1024
    return max(1, int(math.ceil(value_mb)))


def _resolve_min_mb(
    decl: Mapping[str, Any],
    raw_need_mb: float,
    var_mb: float,
    floor_mb: float,
    ceiling_mb: int,
) -> int:
    if decl.get("min_mb") is not None:
        return max(1, int(math.ceil(float(decl["min_mb"]))))
    round_to_gb = bool(decl.get("round_to_gb", False))
    safety = float(decl.get("safety_factor", 1.0))
    if var_mb > 0:
        raw_min = _round_mb(raw_need_mb / safety, round_to_gb=round_to_gb)
        return min(raw_min, ceiling_mb)
    ref_mb = floor_mb if floor_mb > 0 else float(decl.get("base_mb", 0.0))
    raw_min = _round_mb(ref_mb * 0.5, round_to_gb=round_to_gb) if ref_mb > 0 else 1024
    return min(raw_min, ceiling_mb)


def _resolve_gb_bound_mb(raw: Any, params: Mapping[str, Any]) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        pname = raw.get("param")
        if not pname:
            return None
        parsed = _positive_number(params.get(str(pname)))
    else:
        parsed = _positive_number(raw)
    if parsed is None or parsed <= 0:
        return None
    return max(1, int(round(parsed * 1024.0)))


def _evaluate_elastic_bounds(
    decl: Mapping[str, Any],
    params: Mapping[str, Any],
    ceiling_mb: int,
    floor_mb: float,
    need_mb: int,
) -> tuple[int, int, int, bool, int | None]:
    round_to_gb = bool(decl.get("round_to_gb", False))
    min_unit = 1024 if round_to_gb else 1
    req_min_mb = _resolve_gb_bound_mb(decl.get("min_gb"), params)
    req_max_mb = _resolve_gb_bound_mb(decl.get("max_gb"), params)
    upper_mb = req_max_mb if req_max_mb is not None else ceiling_mb
    if decl.get("max_mb") is not None:
        upper_mb = min(upper_mb, int(decl["max_mb"]))
    max_planned_mb = max(min_unit, min(upper_mb, ceiling_mb))
    baseline = float(req_min_mb) if req_min_mb is not None else floor_mb
    wanted_mb = max(int(math.ceil(baseline)), need_mb, 1)
    if req_max_mb is not None:
        wanted_mb = min(wanted_mb, req_max_mb)
    if decl.get("max_mb") is not None:
        wanted_mb = min(wanted_mb, int(decl["max_mb"]))
    planned_mb = max(min_unit, min(wanted_mb, max_planned_mb))
    clamped = (wanted_mb > ceiling_mb) or (req_max_mb is not None and req_max_mb > ceiling_mb)
    return wanted_mb, planned_mb, max_planned_mb, clamped, req_min_mb


def evaluate_jvm_heap(decl: Mapping[str, Any], ctx: JvmHeapInputs) -> JvmHeapPlan:
    """Evaluate a schema-validated ``resources.jvm_heap`` declaration into MiB bounds."""
    budget = (
        ctx.budget_bytes
        if ctx.budget_bytes is not None
        else job_budget_bytes(ctx.tool, total_mem_bytes=ctx.total_mem_bytes)
    )
    ceiling_gb = heap_ceiling_gb(budget)
    ceiling_mb = ceiling_gb * 1024
    base_mb = float(decl.get("base_mb", 0.0))
    safety = float(decl.get("safety_factor", 1.0))
    round_to_gb = bool(decl.get("round_to_gb", False))
    var_mb = sum(_term_load_mb(t, ctx) for t in (decl.get("terms") or ()))
    raw_need_mb = linear_heap_gib(base_mb / 1024.0, var_mb * MIB, safety_factor=safety) * 1024.0
    need_mb = _round_mb(raw_need_mb, round_to_gb=round_to_gb) if raw_need_mb > 0 else 0
    floor_mb = _resolve_floor_mb(decl, ctx)
    max_planned_mb: int | None = None
    if "min_gb" in decl or "max_gb" in decl:
        wanted_mb, planned_mb, max_planned_mb, clamped, requested_mb = _evaluate_elastic_bounds(
            decl, ctx.params, ceiling_mb, floor_mb, need_mb,
        )
    else:
        requested_mb = _resolve_requested_mb(decl, ctx.params)
        baseline_mb = float(requested_mb) if requested_mb is not None else floor_mb
        wanted_mb = max(int(math.ceil(baseline_mb)), need_mb, 1)
        if decl.get("max_mb") is not None:
            wanted_mb = min(wanted_mb, int(decl["max_mb"]))
        clamped = wanted_mb > ceiling_mb
        planned_mb = max(1024 if round_to_gb else 1, min(wanted_mb, ceiling_mb))
    min_mb = _resolve_min_mb(decl, raw_need_mb, var_mb, floor_mb, ceiling_mb)
    note = (
        f"heap truncated from {wanted_mb} MiB to host ceiling {ceiling_mb} MiB ({ceiling_gb} GiB)"
        if clamped
        else ""
    )
    env_var = str(decl.get("env") or DEFAULT_JVM_HEAP_ENV)
    return JvmHeapPlan(
        tool=ctx.tool,
        wanted_mb=wanted_mb,
        planned_mb=planned_mb,
        min_mb=min_mb,
        ceiling_mb=ceiling_mb,
        env_var=env_var,
        clamped_to_host=clamped,
        requested_mb=requested_mb,
        note=note,
        max_planned_mb=max_planned_mb,
    )
