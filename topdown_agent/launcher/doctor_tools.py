"""Launcher doctor hook for installed tool modules and wine-prefix readiness."""
from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from topdown_agent import wine_display

if TYPE_CHECKING:
    from topdown_agent.launcher.doctor import DoctorCheck, DoctorContext
    from topdown_agent.tools_doctor import Probe


def _is_wine_launched_tool(probe: Probe) -> bool:
    return bool(probe.command) and probe.command[0] != "{artifact}" and wine_display.is_wine(probe.command[0])


def _is_wine_prefix_pending(probes: Sequence[Probe], config_env: Mapping[str, str]) -> bool:
    from topdown_agent import tools_doctor

    prefix_probe = next((p for p in probes if p.artifact == "$WINEPREFIX"), None)
    if prefix_probe is None:
        return False
    prefix_path = tools_doctor._artifact_path(prefix_probe, Path("/"), config_env)
    return prefix_path is not None and not prefix_path.exists() and not prefix_path.is_symlink()


def _extra_runtime_probes(inventory_modules: Mapping[str, Any], seen_names: set[str]) -> list[Probe]:
    from topdown_agent.tools_doctor import _PROBE_TEMPLATES, Probe

    extras: list[Probe] = []
    for mod in inventory_modules.values():
        for rt_name, rt in mod.runtimes:
            probe_name = "dotnet8" if rt_name == "dotnet" else rt_name
            if probe_name in seen_names:
                continue
            tmpl = _PROBE_TEMPLATES.get(probe_name)
            if tmpl is None:
                continue
            extras.append(
                Probe(
                    name=probe_name,
                    artifact=str(rt.binary),
                    command=("{artifact}", *tmpl.args),
                    expected_output=tmpl.expected_output,
                    expected_version=rt.version or "",
                    executable=tmpl.executable,
                    dynamic=tmpl.dynamic,
                )
            )
            seen_names.add(probe_name)
            if rt_name == "wine" and "wine-prefix" not in seen_names:
                extras.append(Probe("wine-prefix", "$WINEPREFIX", directory=True))
                seen_names.add("wine-prefix")
    return extras


def _evaluate_launcher_probe(
    probe: Probe,
    *,
    wine_prefix_pending: bool,
    timeout: float,
    execute: bool,
    config_env: Mapping[str, str],
) -> DoctorCheck:
    from topdown_agent import tools_doctor
    from topdown_agent.launcher.doctor import CheckStatus, DoctorCheck

    if wine_prefix_pending and probe.artifact == "$WINEPREFIX":
        return DoctorCheck(f"tool:{probe.name}", CheckStatus.SKIP, "pending (created on first start)")
    skip_exec = wine_prefix_pending and _is_wine_launched_tool(probe)
    outcome = tools_doctor._check_probe(
        probe,
        root=Path("/"),
        timeout=timeout,
        execute=execute and not skip_exec,
        config_env=config_env,
        legacy_ld_path=False,
    )
    if outcome["status"] != "pass":
        return DoctorCheck(f"tool:{probe.name}", CheckStatus.FAIL, outcome.get("reason", "failed"))
    if skip_exec:
        return DoctorCheck(f"tool:{probe.name}", CheckStatus.SKIP, "pending (wine prefix created on first start)")
    ver = outcome.get("expected_version")
    return DoctorCheck(f"tool:{probe.name}", CheckStatus.PASS, f"ok ({ver})" if ver else "ok")


def check_launcher_tools(ctx: DoctorContext, *, timeout: float = 30.0, execute: bool = True) -> list[DoctorCheck]:
    """Launcher doctor hook evaluating installed modules and reporting uninstalled modules cleanly."""
    from topdown_agent.launcher.config_gen import (
        discover_installed_modules,
        render_tool_service_toml,
        unavailable_module_tools,
    )
    from topdown_agent.launcher.doctor import CheckStatus, DoctorCheck
    from topdown_agent.tools_doctor import KNOWN_MODULE_TOOLS, derive_probes_from_toml

    inventory = discover_installed_modules(ctx.paths.data_dir)
    results: list[DoctorCheck] = [
        DoctorCheck(f"module:{problem.module}", CheckStatus.FAIL, problem.reason)
        for problem in inventory.problems
    ]
    failed_modules = {problem.module for problem in inventory.problems}
    rendered = render_tool_service_toml(inventory, ctx.paths)
    derived = derive_probes_from_toml(tomllib.loads(rendered))

    probes = list(derived.probes)
    seen = {probe.name for probe in probes}
    probes.extend(_extra_runtime_probes(inventory.modules, seen))
    wine_prefix_pending = _is_wine_prefix_pending(probes, derived.env)
    for probe in probes:
        results.append(
            _evaluate_launcher_probe(
                probe,
                wine_prefix_pending=wine_prefix_pending,
                timeout=timeout,
                execute=execute,
                config_env=derived.env,
            )
        )

    for tool_name, reason in sorted(unavailable_module_tools(inventory).items()):
        results.append(DoctorCheck(f"tool:{tool_name}", CheckStatus.WARN, f"unavailable ({reason})"))

    for mod_name, mod_tools in KNOWN_MODULE_TOOLS:
        if mod_name not in inventory.modules and mod_name not in failed_modules:
            results.append(
                DoctorCheck(f"module:{mod_name}", CheckStatus.SKIP, f"not installed ({', '.join(mod_tools)})")
            )
    return results
