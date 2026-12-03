"""Release-gate and launcher tool checks for MSRyzen.

When an effective ``tool_service.toml`` (via ``TOOL_SERVICE_CONFIG`` or explicit
``config_path``) is present, probes are derived solely from its configured tool
and runtime paths; tools belonging to uninstalled modules are reported as
``not_installed`` rather than failures.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tomllib
from typing import Any

from topdown_agent import wine_display, wine_prefix
from topdown_agent.config import settings
from topdown_agent.platform_layer import IS_WINDOWS, proc
from topdown_agent.service.openms_env import DEFAULT_OPENMS_DATA_PATH, OPENMS_DATA_ENV


@dataclass(frozen=True, slots=True)
class Probe:
    """One required artifact and, optionally, its bounded smoke command."""

    name: str
    artifact: str
    command: tuple[str, ...] = ()
    expected_output: str = ""
    expected_version: str = ""
    version_output: str = ""
    directory: bool = False
    executable: bool = False
    dynamic: bool = False


@dataclass(frozen=True, slots=True)
class _ProbeTemplate:
    args: tuple[str, ...]
    expected_output: str = ""
    version_pattern: str = ""
    executable: bool = False
    dynamic: bool = False


@dataclass(frozen=True, slots=True)
class DerivedProbes:
    """Probes and environment derived from an effective ``tool_service.toml``."""

    probes: tuple[Probe, ...]
    not_installed: tuple[str, ...]
    env: dict[str, str]


KNOWN_MODULE_TOOLS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("wine", ("wine",)),
    ("topdown", ("msconvert", "topfd", "toppic", "flashdeconv", "decoy-database")),
    ("informed-proteomics", ("pbfgen", "promex", "mspathfindert")),
    (
        "bottomup-open",
        (
            "sage",
            "percolator",
            "easypqp",
            "philosopher-database",
            "philosopher-report",
            "peptideprophet",
            "proteinprophet",
            "iprophet",
            "abacus",
            "freequant",
            "labelquant",
        ),
    ),
    ("stats-r", ("rscript",)),
    ("java21", ("java",)),
    ("dotnet8", ("dotnet8",)),
)

_PHILOSOPHER_TEMPLATE = _ProbeTemplate(("version",), r"philosopher|5\.1\.0", r"{version}\b", executable=True)

_PROBE_TEMPLATES: dict[str, _ProbeTemplate] = {
    "wine": _ProbeTemplate(("--version",), r"wine-", executable=True, dynamic=True),
    "msconvert": _ProbeTemplate(("--help",), r"Usage: msconvert", r"ProteoWizard release:\s*{version}\b"),
    "topfd": _ProbeTemplate(("--help",), r"1\.8\.1|version|options|skip-html", r"{version}\b", True, True),
    "toppic": _ProbeTemplate(("--help",), r"1\.8\.1|version|options|decoy", r"{version}\b", True, True),
    "flashdeconv": _ProbeTemplate(("--help",), r"FLASHDeconv|version|options", r"{version}\b", True, True),
    "decoy-database": _ProbeTemplate(("--help",), r"DecoyDatabase|version|options", r"{version}\b", True, True),
    "pbfgen": _ProbeTemplate((), r"usage|example|PbfGen\.exe"),
    "promex": _ProbeTemplate((), r"usage|example|ProMex\.exe"),
    "mspathfindert": _ProbeTemplate((), r"usage|example|MSPathFinderT\.exe"),
    "sage": _ProbeTemplate(("--version",), r"sage|0\.14", r"{version}\b", True, True),
    "percolator": _ProbeTemplate(("--version",), r"percolator|3\.08", r"{version}", True, True),
    "easypqp": _ProbeTemplate(("--help",), r"easypqp|usage", "", True, False),
    "philosopher": _PHILOSOPHER_TEMPLATE,
    "philosopher-database": _PHILOSOPHER_TEMPLATE,
    "philosopher-report": _PHILOSOPHER_TEMPLATE,
    "peptideprophet": _PHILOSOPHER_TEMPLATE,
    "proteinprophet": _PHILOSOPHER_TEMPLATE,
    "iprophet": _PHILOSOPHER_TEMPLATE,
    "abacus": _PHILOSOPHER_TEMPLATE,
    "freequant": _PHILOSOPHER_TEMPLATE,
    "labelquant": _PHILOSOPHER_TEMPLATE,
    "rscript": _ProbeTemplate(("--version",), r"Rscript|R scripting", "", True, True),
    "java": _ProbeTemplate(("-version",), r"version|openjdk", "", True, False),
    "dotnet8": _ProbeTemplate(("--info",), r"\.NET|8\.0", r"8\.0\.", True, True),
    "msfragger-closed": _ProbeTemplate((), r"MSFragger|usage|version"),
    "ionquant": _ProbeTemplate((), r"IonQuant|usage|version"),
    "diann": _ProbeTemplate(("--help",), r"DIA-NN|usage", "", True, True),
    "maxquant": _ProbeTemplate(("--help",), r"MaxQuant|usage"),
    "msbooster": _ProbeTemplate(("--help",), r"MSBooster|usage"),
    "ptmshepherd": _ProbeTemplate(("--help",), r"PTM-Shepherd|PTMShepherd|usage"),
    "tmtintegrator": _ProbeTemplate(("--help",), r"TMT-Integrator|TMTIntegrator|usage"),
    "diaumpire": _ProbeTemplate((), r"DIA-Umpire|DIA_Umpire|usage"),
    "diatracer": _ProbeTemplate(("--help",), r"diaTracer|usage"),
    "crystalc": _ProbeTemplate(("--help",), r"Crystal-C|CrystalC|usage"),
    "ptmprophet": _ProbeTemplate((), r"PTMProphet|usage|version", "", True, True),
    "opair": _ProbeTemplate(("--help",), r"O-Pair|OPair|usage"),
}

# Legacy full-image release gate probes used when no TOOL_SERVICE_CONFIG is active.
REQUIRED_PROBES: tuple[Probe, ...] = (
    Probe("wine", "wine", ("{artifact}", "--version"), r"wine-", executable=True, dynamic=True),
    Probe("msconvert", "/opt/ProteoWizard_Win/msconvert.exe", ("wine", "{artifact}", "--help"),
          r"Usage: msconvert", "3.0.26058", r"ProteoWizard release:\s*3\.0\.26058\b"),
    Probe("topfd", "/opt/toppic-suite/bin/topfd", ("{artifact}", "--help"),
          r"1\.8\.1|version|options|skip-html", "1.8.1", r"1\.8\.1\b", executable=True, dynamic=True),
    Probe("toppic", "/opt/toppic-suite/bin/toppic", ("{artifact}", "--help"),
          r"1\.8\.1|version|options|decoy", "1.8.1", r"1\.8\.1\b", executable=True, dynamic=True),
    Probe("flashdeconv", "/usr/bin/FLASHDeconv", ("{artifact}", "--help"),
          r"FLASHDeconv|3\.5\.0|version|options", "3.5.0", r"3\.5\.0\b", executable=True, dynamic=True),
    Probe("pbfgen", "/opt/InformedProteomics/PbfGen.exe", ("wine", "{artifact}"),
          r"usage|example|PbfGen\.exe", "1.1.7867"),
    Probe("promex", "/opt/InformedProteomics/ProMex.exe", ("wine", "{artifact}"),
          r"usage|example|ProMex\.exe", "1.1.7867"),
    Probe("mspathfindert", "/opt/InformedProteomics/MSPathFinderT.exe", ("wine", "{artifact}"),
          r"usage|example|MSPathFinderT\.exe", "1.1.7867"),
    Probe("java", "java", ("{artifact}", "-version"), r"version|openjdk", executable=True),
    Probe("fragpipe", "/opt/fragpipe-tools/fragpipe-24.0/lib/fragpipe-24.0.jar",
          ("java", "-jar", "{artifact}", "--help"), r"fragpipe|headless|usage", "24.0"),
    Probe("msfragger", "/opt/fragpipe-tools/msfragger/MSFragger-4.4.jar",
          ("java", "-jar", "{artifact}"), r"MSFragger|usage|version", "4.4"),
    Probe("ionquant", "/opt/fragpipe-tools/ionquant/IonQuant-1.11.20.jar",
          ("java", "-jar", "{artifact}"), r"IonQuant|usage|version", "1.11.20"),
    Probe("diann", "/opt/fragpipe-tools/diann/diann-1.8.1.8", ("{artifact}", "--help"),
          r"DIA-NN|usage|1\.8\.1", "1.8.1.8", executable=True, dynamic=True),
    Probe("percolator", "/opt/fragpipe-tools/percolator/percolator", ("{artifact}", "--version"),
          r"percolator|3\.08", "3.08.0", r"3\.08\.0\b", executable=True, dynamic=True),
    Probe("philosopher", "/opt/fragpipe-tools/philosopher/philosopher", ("{artifact}", "version"),
          r"philosopher|5\.1\.0", "5.1.0", r"5\.1\.0\b", executable=True),
    Probe("msbooster", "/opt/fragpipe-tools/fragpipe-24.0/tools/MSBooster-1.4.14.jar",
          ("java", "-jar", "{artifact}", "--help"), r"MSBooster|usage|1\.4\.14", "1.4.14"),
    Probe("ptmshepherd", "/opt/fragpipe-tools/fragpipe-24.0/tools/ptmshepherd-3.0.11.jar",
          ("java", "-jar", "{artifact}", "--help"), r"PTM-Shepherd|PTMShepherd|usage|3\.0\.11", "3.0.11"),
    Probe("tmtintegrator", "/opt/fragpipe-tools/tmt-integrator/TMT-Integrator-6.2.1.jar",
          ("java", "-jar", "{artifact}", "--help"), r"TMT-Integrator|TMTIntegrator|usage|6\.2\.1", "6.2.1"),
    Probe("diaumpire", "/opt/fragpipe-tools/dia-umpire/DIA_Umpire_SE-2.3.4.jar",
          ("java", "-jar", "{artifact}"), r"DIA-Umpire|DIA_Umpire|usage|2\.3\.4", "2.3.4"),
    Probe("diatracer", "/opt/fragpipe-tools/diatracer/diaTracer-2.2.1.jar",
          ("java", "-jar", "{artifact}", "--help"), r"diaTracer|usage|2\.2\.1", "2.2.1"),
    Probe("crystalc", "/opt/fragpipe-tools/fragpipe-24.0/tools/original-crystalc-1.5.10.jar",
          ("java", "-jar", "{artifact}", "--help"), r"Crystal-C|CrystalC|usage|1\.5\.10", "1.5.10"),
    Probe("ptmprophet", "/opt/fragpipe-tools/ptmprophet/PTMProphetParser", ("{artifact}",),
          r"PTMProphet|usage|version", executable=True, dynamic=True),
    Probe("easypqp", "easypqp", ("{artifact}", "--help"), r"easypqp|usage", executable=True),
    Probe("dotnet8", "/opt/dotnet8/dotnet", ("{artifact}", "--info"),
          r"\.NET|8\.0", "8.0", r"8\.0\.", executable=True, dynamic=True),
    Probe("maxquant", "/opt/maxquant/MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll",
          ("/opt/dotnet8/dotnet", "{artifact}", "--help"), r"MaxQuant|2\.8\.1\.0|usage", "2.8.1.0"),
    Probe("opair", "/opt/fragpipe-tools/opair/CMD.dll",
          ("/opt/dotnet8/dotnet", "{artifact}", "--help"), r"O-Pair|OPair|usage"),
    Probe("wine-prefix", "$WINEPREFIX", directory=True),
    Probe("openms-data", DEFAULT_OPENMS_DATA_PATH, directory=True),
    Probe("toppic-libraries", "/opt/toppic-suite/lib/toppic", directory=True),
    Probe("fragpipe-workflows", "/opt/fragpipe-tools/fragpipe-24.0/workflows", directory=True),
)


def _wine_prefix(config_env: Mapping[str, str] | None = None) -> str:
    if config_env and config_env.get("WINEPREFIX"):
        return str(config_env["WINEPREFIX"])
    configured = os.environ.get("WINEPREFIX")
    if configured:
        return configured
    try:
        return str(Path.home() / ".wine")
    except RuntimeError:
        return ""


def _rooted(root: Path, value: str) -> Path:
    path = Path(value)
    if root == Path("/"):
        return path
    return root / path.relative_to("/")


def _artifact_path(probe: Probe, root: Path, config_env: Mapping[str, str] | None = None) -> Path | None:
    if probe.artifact == "$WINEPREFIX":
        raw_prefix = _wine_prefix(config_env)
        if not raw_prefix:
            return None
        prefix = Path(raw_prefix)
        return _rooted(root, str(prefix)) if prefix.is_absolute() else root / prefix
    if probe.artifact.startswith("/"):
        return _rooted(root, probe.artifact)
    found = shutil.which(probe.artifact)
    return Path(found) if found else None


def _command_argv(probe: Probe, artifact: Path, root: Path) -> list[str]:
    argv: list[str] = []
    for item in probe.command:
        if item == "{artifact}":
            argv.append(str(artifact))
        elif item.startswith("/"):
            argv.append(str(_rooted(root, item)))
        else:
            argv.append(item)
    return argv


def _is_wine_probe(probe: Probe) -> bool:
    if not probe.command:
        return False
    program = probe.artifact if probe.command[0] == "{artifact}" else probe.command[0]
    return wine_display.is_wine(program)


def _result(
    probe: Probe,
    status: str,
    reason: str = "",
    *,
    config_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "name": probe.name,
        "status": status,
        "artifact": _wine_prefix(config_env) if probe.artifact == "$WINEPREFIX" else probe.artifact,
    }
    if probe.expected_version:
        value["expected_version"] = probe.expected_version
    if reason:
        value["reason"] = reason
    if _is_wine_probe(probe):
        value["display_environment"] = wine_display.environment(os.environ)[0]
    return value


def _missing_libraries(
    output: str,
    *,
    bundled_dirs: Sequence[Path] = (),
) -> list[str]:
    bundled: set[str] = set()
    for directory in bundled_dirs:
        if directory.is_dir():
            bundled.update(entry.name for entry in directory.iterdir() if entry.is_file())
    missing: set[str] = set()
    for line in output.splitlines():
        if "not found" not in line:
            continue
        library = line.strip().split("=>", 1)[0].strip()
        name = library or line.strip()
        if name not in bundled:
            missing.add(name)
    return sorted(missing)


def _is_elf_file(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(4) == b"\x7fELF"
    except OSError:
        return False


def _wine_dynamic_targets(wine_binary: Path) -> tuple[list[Path], list[Path]]:
    """Return required ELF binaries and bundled unix lib dirs for a Wine binary.

    Portable WoW64 Wine builds ship optional GUI/audio/hardware unix plugins
    whose host libraries are absent on headless Linux; only the core loader,
    wineserver, and ntdll.so are required. System Wine wrappers may be shell
    scripts and are skipped when non-ELF.
    """
    targets: list[Path] = []
    if _is_elf_file(wine_binary):
        targets.append(wine_binary)
    wineserver = wine_binary.parent / "wineserver"
    if _is_elf_file(wineserver):
        targets.append(wineserver)
    resolved = wine_binary.resolve()
    unix_dir = resolved.parent.parent / "lib" / "wine" / "x86_64-unix"
    bundled_dirs: list[Path] = []
    if unix_dir.is_dir():
        bundled_dirs.append(unix_dir)
        ntdll = unix_dir / "ntdll.so"
        if _is_elf_file(ntdll):
            targets.append(ntdll)
    return targets, bundled_dirs


def _prepare_command_env(
    probe: Probe,
    *,
    config_env: Mapping[str, str] | None = None,
    legacy_ld_path: bool = True,
) -> dict[str, str]:
    command_env = os.environ.copy()
    if config_env:
        command_env.update({str(k): str(v) for k, v in config_env.items()})
    prefix = _wine_prefix(config_env)
    if prefix:
        command_env["WINEPREFIX"] = prefix
    command_env.setdefault("WINEDEBUG", "-all")
    if _is_wine_probe(probe):
        command_env.setdefault("WINEDLLOVERRIDES", "mshtml=d")
        # Omit DISPLAY for headless CLI wine probes so a dead X11 display cannot stall them.
        command_env.pop("DISPLAY", None)
        if not command_env.get("HOME") and prefix:
            command_env["HOME"] = str(Path(prefix).parent)
    command_env.setdefault(OPENMS_DATA_ENV, DEFAULT_OPENMS_DATA_PATH)
    if legacy_ld_path:
        library_path = "/opt/openms3/lib:/opt/toppic-suite/lib/toppic"
        if current := command_env.get("LD_LIBRARY_PATH"):
            library_path = f"{library_path}:{current}"
        command_env["LD_LIBRARY_PATH"] = library_path
    return command_env


def _ldd_target(target: Path, *, timeout: float, env: dict[str, str]) -> tuple[int, str] | None:
    try:
        return _run(["ldd", str(target)], timeout=timeout, env=env)
    except OSError:
        return None


def _check_dynamic_dependencies(
    probe: Probe,
    artifact: Path,
    *,
    timeout: float,
    command_env: dict[str, str],
    config_env: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    if wine_display.is_wine(artifact.name):
        targets, bundled_dirs = _wine_dynamic_targets(artifact)
    else:
        targets, bundled_dirs = [artifact], []
    ldd_env = command_env
    if bundled_dirs:
        ldd_env = dict(command_env)
        extra = os.pathsep.join(str(directory) for directory in bundled_dirs)
        current = ldd_env.get("LD_LIBRARY_PATH", "")
        ldd_env["LD_LIBRARY_PATH"] = f"{extra}{os.pathsep}{current}" if current else extra
    missing: set[str] = set()
    for target in targets:
        linked = _ldd_target(target, timeout=timeout, env=ldd_env)
        if linked is None:
            return _result(probe, "fail", "dynamic dependency inspection failed", config_env=config_env)
        target_missing = _missing_libraries(linked[1], bundled_dirs=bundled_dirs)
        missing.update(target_missing)
        if linked[0] != 0 and not target_missing:
            return _result(probe, "fail", "dynamic dependency inspection failed", config_env=config_env)
    if missing:
        result = _result(probe, "fail", "unresolved dynamic libraries", config_env=config_env)
        result["missing_libraries"] = sorted(missing)
        return result
    return None


def _validate_artifact(
    probe: Probe,
    artifact: Path | None,
    *,
    execute: bool,
    config_env: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    if artifact is None or not artifact.exists():
        return _result(probe, "fail", "artifact is missing", config_env=config_env)
    if probe.directory and not artifact.is_dir():
        return _result(probe, "fail", "artifact is not a directory", config_env=config_env)
    if not probe.directory and not artifact.is_file():
        return _result(probe, "fail", "artifact is not a file", config_env=config_env)
    if probe.executable and not os.access(artifact, os.X_OK):
        return _result(probe, "fail", "artifact is not executable", config_env=config_env)
    if execute and probe.artifact == "$WINEPREFIX" and not wine_prefix.is_prefix_ready(artifact):
        return _result(probe, "fail", "wine prefix is incomplete or not initialized", config_env=config_env)
    return None


def _check_smoke_output(
    probe: Probe,
    returncode: int,
    output: str,
    config_env: Mapping[str, str] | None,
) -> dict[str, Any] | None:
    if probe.expected_output and re.search(probe.expected_output, output, re.IGNORECASE) is None:
        return _result(probe, "fail", "expected version or usage output is missing", config_env=config_env)
    if not probe.expected_output and returncode != 0:
        return _result(probe, "fail", "smoke command failed", config_env=config_env)
    if probe.version_output and re.search(probe.version_output, output, re.IGNORECASE) is None:
        return _result(probe, "fail", "expected version output is missing", config_env=config_env)
    return None


def _check_probe(
    probe: Probe,
    *,
    root: Path,
    timeout: float,
    execute: bool,
    config_env: Mapping[str, str] | None = None,
    legacy_ld_path: bool = True,
) -> dict[str, Any]:
    artifact = _artifact_path(probe, root, config_env)
    if failure := _validate_artifact(probe, artifact, execute=execute, config_env=config_env):
        return failure
    assert artifact is not None
    if not execute or not probe.command:
        return _result(probe, "pass", config_env=config_env)

    argv = _command_argv(probe, artifact, root)
    launcher = argv[0]
    if not os.path.isabs(launcher) and shutil.which(launcher) is None:
        return _result(probe, "fail", f"launcher is missing: {launcher}", config_env=config_env)

    command_env = _prepare_command_env(probe, config_env=config_env, legacy_ld_path=legacy_ld_path)
    try:
        completed = _run(argv, timeout=timeout, env=command_env)
    except OSError as exc:
        return _result(probe, "fail", f"smoke command could not start: {exc}", config_env=config_env)
    if completed is None:
        return _result(probe, "fail", "smoke command timed out", config_env=config_env)
    if out_fail := _check_smoke_output(probe, completed[0], completed[1], config_env):
        return out_fail

    # ldd reads ELF objects; Windows has no counterpart here, so skip on Windows.
    if probe.dynamic and not IS_WINDOWS:
        dep_fail = _check_dynamic_dependencies(
            probe, artifact, timeout=timeout, command_env=command_env, config_env=config_env
        )
        if dep_fail is not None:
            return dep_fail
    return _result(probe, "pass", config_env=config_env)


def build_wine_probes(
    *,
    wine_bin: str | Path = "wine",
    proteowizard_dir: str | Path | None = None,
    informed_proteomics_dir: str | Path | None = None,
) -> tuple[Probe, ...]:
    """Build doctor probes for a bundled Wine module, prefix, and CLI tools."""
    wine_str = str(wine_bin)
    probes: list[Probe] = [
        Probe("wine", wine_str, ("{artifact}", "--version"), r"wine-", executable=True, dynamic=True),
        Probe("wine-prefix", "$WINEPREFIX", directory=True),
    ]
    if proteowizard_dir is not None:
        pwiz = Path(proteowizard_dir)
        probes.append(
            Probe(
                "msconvert",
                str(pwiz / "msconvert.exe"),
                (wine_str, "{artifact}", "--help"),
                r"Usage: msconvert",
                "3.0.26058",
                r"ProteoWizard release:\s*3\.0\.26058\b",
            )
        )
    if informed_proteomics_dir is not None:
        ip_dir = Path(informed_proteomics_dir)
        for name, exe in (
            ("pbfgen", "PbfGen.exe"),
            ("promex", "ProMex.exe"),
            ("mspathfindert", "MSPathFinderT.exe"),
        ):
            probes.append(
                Probe(
                    name,
                    str(ip_dir / exe),
                    (wine_str, "{artifact}"),
                    rf"usage|example|{re.escape(exe)}",
                    "1.1.7867",
                )
            )
    return tuple(probes)


def _probe_from_tool_section(name: str, section: Mapping[str, Any]) -> Probe | None:
    binary = str(section.get("binary") or "").strip()
    if not binary:
        return None
    launcher = str(section.get("launcher") or "").strip()
    version = str(section.get("version") or "").strip()
    tmpl = _PROBE_TEMPLATES.get(name)
    if tmpl is None:
        cmd: tuple[str, ...] = (launcher, "{artifact}", "--help") if launcher else ("{artifact}", "--help")
        return Probe(name=name, artifact=binary, command=cmd, expected_version=version, executable=not launcher)
    if launcher:
        if Path(launcher).name == "java" and binary.endswith(".jar"):
            cmd = (launcher, "-jar", "{artifact}", *tmpl.args)
        else:
            cmd = (launcher, "{artifact}", *tmpl.args)
    else:
        cmd = ("{artifact}", *tmpl.args)
    version_out = tmpl.version_pattern.format(version=re.escape(version)) if version and tmpl.version_pattern else ""
    return Probe(
        name=name,
        artifact=binary,
        command=cmd,
        expected_output=tmpl.expected_output,
        expected_version=version,
        version_output=version_out,
        executable=tmpl.executable and not launcher,
        dynamic=tmpl.dynamic and not launcher,
    )


def _collect_runtime_probes(
    tools_table: Mapping[str, Any],
    supply_table: Mapping[str, Any],
    env_table: Mapping[str, str],
) -> tuple[list[Probe], set[str]]:
    probes: list[Probe] = []
    present: set[str] = set()
    wine_launcher: str | None = None
    for section in tools_table.values():
        if isinstance(section, Mapping):
            launcher = str(section.get("launcher") or "").strip()
            if launcher and wine_display.is_wine(launcher):
                wine_launcher = launcher
                break
    if wine_launcher:
        probes.append(
            Probe("wine", wine_launcher, ("{artifact}", "--version"), r"wine-", executable=True, dynamic=True)
        )
        probes.append(Probe("wine-prefix", "$WINEPREFIX", directory=True))
        present.add("wine")
    if java_bin := str(supply_table.get("java") or "").strip():
        probes.append(Probe("java", java_bin, ("{artifact}", "-version"), r"version|openjdk", executable=True))
        present.add("java")
    if dotnet_bin := str(supply_table.get("dotnet") or "").strip():
        probes.append(
            Probe(
                "dotnet8",
                dotnet_bin,
                ("{artifact}", "--info"),
                r"\.NET|8\.0",
                "8.0",
                r"8\.0\.",
                executable=True,
                dynamic=True,
            )
        )
        present.add("dotnet8")
    if openms_data := env_table.get(OPENMS_DATA_ENV, "").strip():
        probes.append(Probe("openms-data", openms_data, directory=True))
    return probes, present


def derive_probes_from_toml(data: Mapping[str, Any]) -> DerivedProbes:
    """Derive doctor probes and uninstalled-tool list strictly from parsed ``tool_service.toml`` data."""
    tools_table = data.get("tools") if isinstance(data.get("tools"), Mapping) else {}
    supply_table = data.get("supply") if isinstance(data.get("supply"), Mapping) else {}
    raw_env = data.get("env") if isinstance(data.get("env"), Mapping) else {}
    env_table = {str(k): str(v) for k, v in raw_env.items()}

    probes, present = _collect_runtime_probes(tools_table, supply_table, env_table)
    for name in sorted(tools_table):
        section = tools_table[name]
        if not isinstance(section, Mapping):
            continue
        probe = _probe_from_tool_section(str(name), section)
        if probe is not None:
            probes.append(probe)
            present.add(str(name))

    known_all = [tool for _, tools in KNOWN_MODULE_TOOLS for tool in tools]
    not_installed = tuple(tool for tool in known_all if tool not in present)
    return DerivedProbes(probes=tuple(probes), not_installed=not_installed, env=env_table)


def derive_probes_from_config(config_path: Path) -> DerivedProbes:
    """Load ``config_path`` and derive doctor probes solely from its entries."""
    data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    return derive_probes_from_toml(data)


def _run(argv: list[str], *, timeout: float, env: dict[str, str]) -> tuple[int, str] | None:
    """(exit code, stdout + "\\n" + stderr) of a one-off TASK; None on timeout.

    Through ``platform_layer.proc``: the timeout is the launcher's wall clock,
    which ends the whole tree. A start that fails raises OSError.
    """
    from topdown_agent.service.limits import ResourceLimits

    outcome, out, err = proc.run_sync(
        argv, env=env, cwd=os.getcwd(), limits=ResourceLimits(wall_seconds=timeout)
    )
    if outcome.limit == "WALL":
        return None
    if outcome.reason != proc.EXITED:
        raise OSError(outcome.error or outcome.reason)
    text = out.decode("utf-8", errors="replace") + "\n" + err.decode("utf-8", errors="replace")
    return outcome.exit_code, text


def run_doctor(
    *,
    probes: Sequence[Probe] | None = None,
    root: Path = Path("/"),
    timeout: float = 30.0,
    execute: bool = True,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Run probes and return a stable, secret-safe JSON report."""
    resolved_root = root.resolve()
    derived: DerivedProbes | None = None
    active_probes: Sequence[Probe]
    if probes is not None:
        active_probes = probes
    else:
        effective = config_path or settings.tool_service_config_path()
        if effective is not None and effective.is_file():
            derived = derive_probes_from_config(effective)
            active_probes = derived.probes
        else:
            active_probes = REQUIRED_PROBES

    config_env = derived.env if derived is not None else None
    legacy_ld = derived is None
    checks = [
        _check_probe(
            probe,
            root=resolved_root,
            timeout=timeout,
            execute=execute,
            config_env=config_env,
            legacy_ld_path=legacy_ld,
        )
        for probe in active_probes
    ]
    if derived is not None:
        for missing_tool in derived.not_installed:
            checks.append({"name": missing_tool, "status": "not_installed", "reason": "module not installed"})

    failed = sum(check["status"] == "fail" for check in checks)
    not_inst = sum(check["status"] == "not_installed" for check in checks)
    passed = len(checks) - failed - not_inst
    summary: dict[str, int] = {"passed": passed, "failed": failed, "total": len(checks)}
    if derived is not None:
        summary["not_installed"] = not_inst
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ok": failed == 0,
        "summary": summary,
        "checks": checks,
    }



def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/"))
    parser.add_argument("--config", type=Path, default=None, help="Explicit tool_service.toml path")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--no-exec",
        action="store_true",
        help="check files and launchers only; not sufficient for a release gate",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 when all installed tool probes pass."""
    args = _parser().parse_args(argv)
    report = run_doctor(
        root=args.root,
        timeout=args.timeout,
        execute=not args.no_exec,
        config_path=args.config,
    )
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
