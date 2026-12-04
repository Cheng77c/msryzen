"""Declarative ToolSpec input-slot binding for multi-step pipelines."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .contracts import PipelineStepSpec

OutputResolver = Callable[..., tuple[Path, str]]


def _role_group_map(roles: tuple[Any, ...]) -> dict[str, str]:
    names = {role.role for role in roles}
    groups: dict[str, str] = {}
    for role in roles:
        rtype = getattr(role, "type", "") or ""
        suffix = f"_{rtype}"
        base = role.role[: -len(suffix)] if rtype and role.role.endswith(suffix) else None
        groups[role.role] = base if base in names else role.role
    return groups


def _is_external_role(role: Any) -> bool:
    derive = getattr(role, "derive", None)
    return (
        getattr(derive, "source", "") == "external"
        or getattr(derive, "from_", "") == "external"
        or getattr(role, "from_", "") == "external"
    )


def _match_derive_in_pool(derive: Any, pool: tuple[str, ...], used: set[str], allow_many: bool) -> list[str]:
    avail = [p for p in pool if p not in used]
    for group in getattr(derive, "match", ()):
        hits = [p for p in avail if derive.matches(p, group)]
        if hits:
            return hits if allow_many else [hits[0]]
    return []


def _match_extensions_in_pool(role: Any, pool: tuple[str, ...], used: set[str], allow_many: bool) -> list[str]:
    exts = tuple(str(ext).lower() for ext in (getattr(role, "extensions", ()) or ()))
    if not exts:
        return []
    hits = [p for p in pool if p not in used and p.lower().endswith(exts)]
    return hits if allow_many else hits[:1]


def _match_role_across_pools(
    role: Any,
    sources: tuple[tuple[str, ...], ...],
    used: set[str],
) -> list[str]:
    derive = getattr(role, "derive", None)
    allow_many = bool(getattr(role, "multiple", False) or getattr(derive, "every", False))
    match_groups = getattr(derive, "match", ()) if derive is not None else ()
    if match_groups:
        # Pass 1: exact derive.match across all pools before any fallback.
        for pool in sources:
            hits = _match_derive_in_pool(derive, pool, used, allow_many)
            if hits:
                return hits
        # Pass 2: only fall back to role.extensions when every derive.match pattern is a pure extension.
        if not all(str(pat).startswith(".") for grp in match_groups for pat in grp):
            return []
    for pool in sources:
        hits = _match_extensions_in_pool(role, pool, used, allow_many)
        if hits:
            return hits
    return []


def _bind_declared_roles(
    file_roles: tuple[Any, ...],
    spec: Any,
    upstream_files: tuple[str, ...],
    external_files: tuple[str, ...],
) -> tuple[str, ...]:
    group_of = _role_group_map(file_roles)
    filled_groups: set[str] = set()
    used_paths: set[str] = set()
    bound: list[tuple[str, str]] = []
    for role in file_roles:
        base = group_of[role.role]
        if base in filled_groups and not getattr(role, "multiple", False):
            continue
        sources = (external_files,) if _is_external_role(role) else (
            (upstream_files, external_files) if upstream_files else (external_files,)
        )
        hits = _match_role_across_pools(role, sources, used_paths)
        if not hits:
            continue
        for path in hits:
            used_paths.add(path)
            bound.append((base, path))
        filled_groups.add(base)
    positional = tuple(getattr(spec, "positional_roles", ()) or ())
    if positional:
        order = {name: idx for idx, name in enumerate(positional)}
        bound.sort(key=lambda pair: order.get(pair[0], len(order)))
    return tuple(path for _base, path in bound)


def _collect_upstream_files(
    step: PipelineStepSpec,
    step_outputs: Mapping[str, tuple[Path, tuple[str, ...]]],
    resolve_output: OutputResolver,
    anchor: str | Path | None,
) -> tuple[str, ...] | None:
    resolved: list[str] = []
    for upstream in step.input_from:
        entry = step_outputs.get(upstream)
        if entry is None or not entry[1]:
            return None
        src_dir, files = entry
        for raw_file in files:
            safe_path, _rel = resolve_output(src_dir, raw_file, anchor=anchor)
            resolved.append(str(safe_path))
    return tuple(resolved)


def resolve_step_inputs(
    step: PipelineStepSpec,
    spec: Any,
    initial_inputs: tuple[str, ...],
    step_outputs: Mapping[str, tuple[Path, tuple[str, ...]]],
    *,
    resolve_output: OutputResolver,
    anchor: str | Path | None = None,
) -> tuple[str, ...] | None:
    """Bind step inputs declaratively from upstream outputs, static_inputs, and initial_inputs."""
    upstream_files: tuple[str, ...] = ()
    if step.input_from:
        collected = _collect_upstream_files(step, step_outputs, resolve_output, anchor)
        if not collected:
            return None
        upstream_files = collected
    external_files = tuple(dict.fromkeys((*step.static_inputs, *initial_inputs)))
    raw_roles = tuple(getattr(spec, "inputs", ()) or getattr(spec, "input_roles", ()) or ())
    file_roles = tuple(
        role for role in raw_roles
        if not (isinstance(getattr(role, "as_", None), str) and role.as_.startswith("param:"))
    )
    if file_roles:
        bound = _bind_declared_roles(file_roles, spec, upstream_files, external_files)
        if bound:
            return bound
    pool = tuple(dict.fromkeys((*upstream_files, *step.static_inputs))) if step.input_from else external_files
    supported = tuple(str(ext).lower() for ext in (getattr(spec, "supported_input_extensions", ()) or ()))
    if supported:
        matched = tuple(p for p in pool if p.lower().endswith(supported))
        if matched:
            return matched
    return pool if pool else None
