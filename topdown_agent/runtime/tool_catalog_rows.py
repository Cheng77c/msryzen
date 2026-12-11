"""Catalog scenario diff, module host-satisfaction, and restricted candidate dedup helpers."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent import yaml_fast
from topdown_agent.launcher import installer
from topdown_agent.launcher.generations import InstalledModule
from topdown_agent.launcher.manifest import (
    VENDOR_LICENSE_NOTICES,
    ModuleSpec,
    RestrictedToolSpec,
)
from topdown_agent.launcher.paths import LauncherPaths
from topdown_agent.service import tool_supply
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.packs import schema_probe

RUNTIME_IDS: tuple[str, ...] = ("java21", "dotnet8", "stats-r", "wine")
_RUNTIME_ID_SET = frozenset(RUNTIME_IDS)


@dataclass(frozen=True)
class ScenarioSpec:
    """Declarative setup scenario defined by required tools and candidate provider modules."""

    id: str
    required_tools: tuple[str, ...]
    candidate_modules: tuple[str, ...]
    restricted: tuple[str, ...] = ()


def load_setup_scenarios(packs_dir: Path | None = None) -> tuple[ScenarioSpec, ...]:
    """Load and validate setup scenarios from ``packs/_setup/scenarios.yml``."""
    path = (Path(packs_dir) if packs_dir is not None else pack_loader.PACKS_DIR) / "_setup" / "scenarios.yml"
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing setup scenarios declaration: {path}")
    data = yaml_fast.safe_load(path.read_text(encoding="utf-8"))
    problems = schema_probe.scenarios_problems(data)
    if problems:
        raise ValueError(f"invalid setup scenarios {path}: {'; '.join(problems)}")
    return tuple(
        ScenarioSpec(
            id=str(item["id"]),
            required_tools=tuple(str(t) for t in item["required_tools"]),
            candidate_modules=tuple(str(m) for m in item["candidate_modules"]),
            restricted=tuple(str(r) for r in item.get("restricted") or ()),
        )
        for item in data["scenarios"]
    )


def suppress_matched_tool_mismatches(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop unverified candidates for any tool that already has a SHA-256 matched candidate."""
    matched_tools = {row["tool"] for row in rows if row.get("sha256_matched")}
    return [row for row in rows if row.get("sha256_matched") or row["tool"] not in matched_tools]


def module_host_satisfaction(
    spec: ModuleSpec,
    host_ready_ids: AbstractSet[str],
) -> tuple[bool, list[str], list[str]]:
    """Return ``(satisfied_by_host, host_tools_found, missing_tools)`` for a manifest module."""
    if spec.name in _RUNTIME_ID_SET:
        provided = [spec.name]
    elif spec.tools:
        provided = [t.name for t in spec.tools]
    else:
        return False, [], []
    found = [tool_id for tool_id in provided if tool_id in host_ready_ids]
    missing = [tool_id for tool_id in provided if tool_id not in host_ready_ids]
    return len(missing) == 0, found, missing


def _missing_module_closure(
    modules: Mapping[str, ModuleSpec],
    present_mods: Sequence[str],
    module_states: Mapping[str, tuple[bool, bool]],
) -> list[str]:
    ordered: list[str] = []
    visited: set[str] = set()

    def visit(name: str) -> None:
        if name in visited or name not in modules:
            return
        visited.add(name)
        installed, satisfied = module_states.get(name, (False, False))
        if installed or satisfied:
            return
        for dep in modules[name].depends:
            visit(dep)
        ordered.append(name)

    for mod_name in present_mods:
        visit(mod_name)
    return ordered


def _module_provides_any(spec: ModuleSpec, missing_set: AbstractSet[str]) -> bool:
    if spec.name in missing_set:
        return True
    if spec.tools:
        for tool in spec.tools:
            if tool.name in missing_set:
                return True
            kid = tool_supply.known_id(tool.name)
            if kid and kid in missing_set:
                return True
        return False
    return spec.name not in _RUNTIME_ID_SET


def build_scenario_rows(
    scenarios: Sequence[ScenarioSpec],
    modules: Mapping[str, ModuleSpec],
    restricted: Mapping[str, RestrictedToolSpec],
    module_states: Mapping[str, tuple[bool, bool]],
    all_ready_ids: AbstractSet[str],
) -> list[dict[str, Any]]:
    """Serialize scenarios with tool-level diffs and download estimates for missing modules only."""
    rows: list[dict[str, Any]] = []
    for scen in scenarios:
        present_mods = [m for m in scen.candidate_modules if not modules or m in modules]
        present_res = [r for r in scen.restricted if not restricted or r in restricted]
        required = list(scen.required_tools)
        satisfied = [t for t in required if t in all_ready_ids]
        missing = [t for t in required if t not in all_ready_ids]
        missing_set = set(missing)
        needed_mods = [
            m for m in present_mods if m in modules and _module_provides_any(modules[m], missing_set)
        ] if (modules and missing_set) else []
        missing_mods = _missing_module_closure(modules, needed_mods, module_states) if needed_mods else []
        est_bytes = sum(modules[m].payload.size for m in missing_mods if m in modules)
        rows.append({
            "id": scen.id,
            "modules": present_mods,
            "restricted": present_res,
            "estimated_bytes": est_bytes,
            "required_tools": required,
            "satisfied_tools": satisfied,
            "missing_tools": missing,
            "missing_modules": missing_mods,
        })
    return rows


def vendor_notices(vendor_licenses: Sequence[str]) -> dict[str, dict[str, str]]:
    """Expand vendor license IDs into summary/copyright display notices."""
    notices: dict[str, dict[str, str]] = {}
    for vendor_id in vendor_licenses:
        entry = VENDOR_LICENSE_NOTICES.get(vendor_id.lower())
        if entry is not None:
            notices[vendor_id] = {"summary": entry[0], "copyright": entry[1]}
        else:
            notices[vendor_id] = {
                "summary": f"{vendor_id} proprietary vendor reader library (see license text)",
                "copyright": f"{vendor_id} vendor reader library. All rights reserved.",
            }
    return notices


def serialize_module(
    paths: LauncherPaths,
    spec: ModuleSpec,
    installed: Mapping[str, InstalledModule],
    host_ready_ids: frozenset[str],
) -> tuple[dict[str, Any], bool, bool]:
    """Serialize one manifest module with host-satisfaction metadata."""
    is_installed = installer.installed_module_dir_exists(paths.data_dir, spec, installed)
    satisfied, host_found, missing_tools = module_host_satisfaction(spec, host_ready_ids)
    row = {
        "name": spec.name,
        "version": spec.version,
        "digest": spec.digest,
        "size_bytes": spec.payload.size,
        "depends": list(spec.depends),
        "default": spec.default,
        "installed": is_installed,
        "satisfied_by_host": satisfied,
        "host_tools_found": host_found,
        "missing_tools": missing_tools,
        "vendor_licenses": list(spec.vendor_licenses),
        "vendor_license_notices": vendor_notices(spec.vendor_licenses),
        "tools": [{"name": t.name, "version": t.version, "license": t.license} for t in spec.tools],
    }
    return row, is_installed, satisfied
