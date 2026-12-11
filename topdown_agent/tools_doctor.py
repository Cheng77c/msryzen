"""Release-gate and launcher diagnostics driven by the tool-pack registry and runtime probes."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import regex

from topdown_agent import path_bounds, platform_layer, wine_display, wine_prefix
from topdown_agent.config import settings
from topdown_agent.launcher import offline_packs, tools_root
from topdown_agent.platform_layer import IS_WINDOWS, proc

_MAX_REGEX_LENGTH = 1024
_BACKREF_RE = regex.compile(r"(?<!\\)(?:\\\\)*(\\[1-9]|\(\?P=|\\g<)")
_REGEX_TIMEOUT_S = 1.0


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
    kind: str = "suite"  # "runtime" | "suite"


@dataclass(frozen=True, slots=True)
class RuntimeProbeSpec:
    """Tool-agnostic probe template for a generic language/compatibility runtime."""

    name: str
    supply_key: str
    args: tuple[str, ...]
    expected_output: str
    expected_version: str = ""
    version_output: str = ""
    executable: bool = True
    dynamic: bool = False


@dataclass(frozen=True, slots=True)
class DerivedProbes:
    """Runtime and registry-derived suite probes alongside uninstalled suite IDs."""

    probes: tuple[Probe, ...]
    not_installed: tuple[str, ...]
    env: dict[str, str]


RUNTIME_PROBES: tuple[RuntimeProbeSpec, ...] = (
    RuntimeProbeSpec("wine", "wine", ("--version",), r"wine-", executable=True, dynamic=True),
    RuntimeProbeSpec("java", "java", ("-version",), r"version|openjdk", executable=True, dynamic=False),
    RuntimeProbeSpec("dotnet8", "dotnet", ("--info",), r"\.NET|8\.0", "8.0", r"8\.0\.", executable=True, dynamic=True),
    RuntimeProbeSpec("rscript", "rscript", ("--version",), r"Rscript|R scripting", executable=True, dynamic=True),
)
_RUNTIME_BY_KEY: dict[str, RuntimeProbeSpec] = {spec.supply_key: spec for spec in RUNTIME_PROBES}


def runtime_probe_for(supply_key: str, binary: str, *, version: str = "") -> Probe | None:
    """Construct a runtime ``Probe`` for a generic runtime key (wine/java/dotnet/rscript)."""
    spec = _RUNTIME_BY_KEY.get(supply_key)
    if spec is None:
        return None
    return Probe(
        name=spec.name,
        artifact=binary,
        command=("{artifact}", *spec.args),
        expected_output=spec.expected_output,
        expected_version=version or spec.expected_version,
        version_output=spec.version_output,
        executable=spec.executable,
        dynamic=spec.dynamic,
        kind="runtime",
    )


def build_wine_probes(*, wine_bin: str | Path = "wine") -> tuple[Probe, ...]:
    """Build tool-agnostic doctor probes for a Wine binary and its prefix directory."""
    wine_probe = runtime_probe_for("wine", str(wine_bin))
    assert wine_probe is not None
    return (
        wine_probe,
        Probe("wine-prefix", "$WINEPREFIX", directory=True, kind="runtime"),
    )


def _safe_regex_search(pattern: str, text: str) -> tuple[bool, str | None]:
    if not pattern or len(pattern) > _MAX_REGEX_LENGTH:
        return False, "smoke regex exceeds safe length bounds"
    if _BACKREF_RE.search(pattern):
        return False, "smoke regex contains forbidden backreference"
    try:
        compiled = regex.compile(pattern, regex.IGNORECASE)
    except regex.error as exc:
        return False, f"invalid smoke regex: {exc}"
    try:
        return compiled.search(text, timeout=_REGEX_TIMEOUT_S) is not None, None
    except TimeoutError:
        return False, "smoke regex evaluation timed out"


def _wine_prefix(config_env: Mapping[str, str] | None = None) -> str:
    if config_env and config_env.get("WINEPREFIX"):
        return str(config_env["WINEPREFIX"])
    configured = settings.env_var("WINEPREFIX")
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
        display_env = {
            "DISPLAY": settings.env_var("DISPLAY") or "",
            "PATH": settings.env_var("PATH") or os.defpath,
        }
        value["display_environment"] = wine_display.environment(display_env)[0]
    return value


def _missing_libraries(output: str, *, bundled_dirs: Sequence[Path] = ()) -> list[str]:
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
    """Return required ELF binaries and bundled unix lib dirs for a Wine binary."""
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
    return platform_layer.with_windows_runtime_path(command_env)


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
        targets, bundled_dirs = ([artifact] if _is_elf_file(artifact) else []), []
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
    if probe.expected_output:
        matched, err = _safe_regex_search(probe.expected_output, output)
        if err is not None:
            return _result(probe, "fail", err, config_env=config_env)
        if not matched:
            return _result(probe, "fail", "expected version or usage output is missing", config_env=config_env)
    elif returncode != 0:
        return _result(probe, "fail", "smoke command failed", config_env=config_env)
    if probe.version_output:
        matched, err = _safe_regex_search(probe.version_output, output)
        if err is not None:
            return _result(probe, "fail", err, config_env=config_env)
        if not matched:
            return _result(probe, "fail", "expected version output is missing", config_env=config_env)
    return None


_SYSTEM_PREFIXES = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/opt")
_WINE_SANDBOX_ENV_KEYS = ("WINEPREFIX", "WINEDEBUG", "WINEDLLOVERRIDES", "HOME")


def _is_under_system_or_opt(path: Path) -> bool:
    s = str(path)
    return any(path_bounds.str_within(p, s, windows=False) for p in _SYSTEM_PREFIXES)


def _common_ancestor_path(a: Path, b: Path) -> Path | None:
    a_parts = Path(os.path.normpath(a)).parts
    b_parts = Path(os.path.normpath(b)).parts
    shared: list[str] = []
    for left, right in zip(a_parts, b_parts, strict=False):
        if left != right:
            break
        shared.append(left)
    return Path(*shared) if shared else None


def _suite_sandbox_pack_root(artifact: Path, launcher_arg: str | None) -> Path | None:
    cand = artifact.parent.parent if artifact.parent.name == "bin" else artifact.parent
    if launcher_arg and os.path.isabs(launcher_arg):
        lpath = Path(launcher_arg)
        if not _is_under_system_or_opt(lpath):
            lroot = lpath.parent.parent if lpath.parent.name == "bin" else lpath.parent
            common = _common_ancestor_path(cand, lroot)
            if common is not None and len(common.parts) >= 3:
                cand = common
    if _is_under_system_or_opt(cand) or len(cand.parts) <= 2 or cand.is_symlink():
        return None
    return cand


def _run_suite_probe_sandboxed(
    probe: Probe,
    artifact: Path,
    argv: list[str],
    *,
    timeout: float,
    command_env: dict[str, str],
    config_env: Mapping[str, str] | None,
) -> tuple[tuple[int, str] | None, dict[str, Any] | None]:
    from topdown_agent.service import sandbox, toolsandbox

    ok, reason = toolsandbox.script_sandbox_status()
    if not ok:
        return None, _result(
            probe, "unverified", f"tool sandbox unavailable ({reason}); smoke check skipped", config_env=config_env,
        )
    launcher_arg = argv[0] if argv and argv[0] != str(artifact) else None
    pack_root = _suite_sandbox_pack_root(artifact, launcher_arg)
    is_wine = _is_wine_probe(probe)
    scope = toolsandbox.picked_pack_scope(pack_root) if pack_root is not None else nullcontext()
    with tempfile.TemporaryDirectory(prefix="msryzen-doctor-") as scratch_str:
        try:
            with scope:
                wrapped = toolsandbox.build_argv(
                    argv,
                    output_root=Path(scratch_str),
                    binary=str(artifact),
                    launcher=launcher_arg,
                    pack_root=pack_root,
                    allow_network=False,
                    wine=is_wine,
                )
        except toolsandbox.SandboxUnavailable as exc:
            return None, _result(
                probe, "unverified", f"tool sandbox unavailable ({exc}); smoke check skipped", config_env=config_env,
            )
        except (toolsandbox.ProgramLocationRefused, sandbox.SandboxConfigError) as exc:
            return None, _result(
                probe, "unverified", f"tool sandbox refused path ({exc}); smoke check skipped", config_env=config_env,
            )
        if is_wine:
            extra_env = {k: command_env[k] for k in _WINE_SANDBOX_ENV_KEYS if k in command_env}
            wrapped = toolsandbox.inject_bwrap_env(wrapped, extra_env)
        try:
            completed = _run(wrapped, timeout=timeout, env=command_env)
        except OSError as exc:
            return None, _result(probe, "fail", f"smoke command could not start: {exc}", config_env=config_env)
        return completed, None


def _execute_probe_command(
    probe: Probe,
    artifact: Path,
    argv: list[str],
    *,
    timeout: float,
    command_env: dict[str, str],
    config_env: Mapping[str, str] | None,
) -> tuple[tuple[int, str] | None, dict[str, Any] | None]:
    if probe.kind == "suite":
        return _run_suite_probe_sandboxed(
            probe, artifact, argv, timeout=timeout, command_env=command_env, config_env=config_env,
        )
    try:
        return _run(argv, timeout=timeout, env=command_env), None
    except OSError as exc:
        return None, _result(probe, "fail", f"smoke command could not start: {exc}", config_env=config_env)


def _check_probe(
    probe: Probe,
    *,
    root: Path,
    timeout: float,
    execute: bool,
    config_env: Mapping[str, str] | None = None,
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

    command_env = _prepare_command_env(probe, config_env=config_env)
    completed, early = _execute_probe_command(
        probe, artifact, argv, timeout=timeout, command_env=command_env, config_env=config_env,
    )
    if early is not None:
        return early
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


def _collect_runtime_probes(supply_table: Mapping[str, Any]) -> list[Probe]:
    probes: list[Probe] = []
    for spec in RUNTIME_PROBES:
        raw_bin = str(supply_table.get(spec.supply_key) or "").strip()
        if not raw_bin:
            continue
        probe = runtime_probe_for(spec.supply_key, raw_bin)
        if probe is not None:
            probes.append(probe)
        if spec.supply_key == "wine":
            probes.append(Probe("wine-prefix", "$WINEPREFIX", directory=True, kind="runtime"))
    return probes


def _suite_candidate_filenames(suite_meta: Mapping[str, Any], specs: Sequence[Any]) -> tuple[str, ...]:
    names: list[str] = []
    probe_cfg = suite_meta.get("probe")
    if isinstance(probe_cfg, Mapping):
        for fname in probe_cfg.get("files") or ():
            if isinstance(fname, str) and fname and fname not in names:
                names.append(fname)
    for sp in specs:
        base = getattr(sp, "binary_program", None) or (
            os.path.basename(sp.binary_under[1])
            if getattr(sp, "binary_under", None)
            else os.path.basename(getattr(sp, "default_binary", ""))
        )
        if base and base not in names:
            names.append(base)
    return tuple(names)


def _locate_suite_binary(
    suite_id: str,
    version: str,
    suite_meta: Mapping[str, Any],
    specs: Sequence[Any],
    *,
    tools_roots: tuple[Path, ...],
    runtimes: Mapping[str, str],
) -> tuple[Path, str | None] | None:
    from topdown_agent.service import tool_supply

    names = _suite_candidate_filenames(suite_meta, specs)
    found = offline_packs.find_installed_pack_binary(suite_id, version, names, tools_roots=tools_roots)
    if found is not None:
        launcher = getattr(specs[0], "launcher", None)
        return found, runtimes.get(launcher, launcher) if launcher else None
    for sp in specs:
        sup = tool_supply.resolve(sp, bundled_tools=frozenset(), runtimes=runtimes)
        if sup.state in (tool_supply.CONFIGURED, tool_supply.INSTALLED, tool_supply.BUNDLED):
            candidate = Path(sup.binary)
            if candidate.is_file():
                return candidate, sup.launcher
    return None


def _build_suite_probe(
    suite_id: str,
    version: str,
    suite_meta: Mapping[str, Any],
    binary: Path,
    launcher: str | None,
) -> Probe:
    probe_cfg = suite_meta.get("probe")
    smoke = probe_cfg.get("smoke") if isinstance(probe_cfg, Mapping) else None
    command: tuple[str, ...] = ()
    expect_regex = ""
    if isinstance(smoke, Mapping):
        args = tuple(str(a) for a in (smoke.get("args") or ()))
        expect_regex = str(smoke.get("expect_regex") or "")
        if launcher:
            if Path(launcher).name == "java" and binary.suffix.lower() == ".jar":
                command = (launcher, "-jar", "{artifact}", *args)
            else:
                command = (launcher, "{artifact}", *args)
        else:
            command = ("{artifact}", *args)
    native = not launcher
    return Probe(
        name=suite_id,
        artifact=str(binary),
        command=command,
        expected_output=expect_regex,
        expected_version=version,
        executable=native,
        dynamic=native and _is_elf_file(binary),
        kind="suite",
    )


def derive_suite_probes(
    *,
    tools_roots: Sequence[Path] | None = None,
    runtimes: Mapping[str, str] | None = None,
    workspace: str | Path | None = None,
) -> tuple[tuple[Probe, ...], tuple[str, ...]]:
    """Derive per-suite doctor probes and uninstalled suite IDs from the pack registry."""
    from topdown_agent.service import registry

    view = registry.view(workspace)
    grouped: dict[str, list[Any]] = {}
    for spec in view.tools.values():
        pack = getattr(spec, "pack", None)
        if pack is None:
            continue
        grouped.setdefault(pack.suite_id, []).append(spec)

    roots = tuple(tools_roots) if tools_roots is not None else tools_root.candidate_tools_roots()
    rt_map = dict(runtimes or {})
    probes: list[Probe] = []
    not_installed: list[str] = []
    for suite_id in sorted(grouped):
        specs = sorted(grouped[suite_id], key=lambda s: s.name)
        pack = specs[0].pack
        located = _locate_suite_binary(
            suite_id,
            pack.suite_version,
            pack.suite,
            specs,
            tools_roots=roots,
            runtimes=rt_map,
        )
        if located is None:
            not_installed.append(suite_id)
            continue
        probes.append(_build_suite_probe(suite_id, pack.suite_version, pack.suite, located[0], located[1]))
    return tuple(probes), tuple(not_installed)


def derive_probes_from_toml(
    data: Mapping[str, Any],
    *,
    tools_roots: Sequence[Path] | None = None,
) -> DerivedProbes:
    """Derive runtime probes and registry suite probes from deployment ``tool_service.toml``."""
    supply_table = data.get("supply") if isinstance(data.get("supply"), Mapping) else {}
    raw_env = data.get("env") if isinstance(data.get("env"), Mapping) else {}
    env_table = {str(k): str(v) for k, v in raw_env.items()}

    rt_probes = _collect_runtime_probes(supply_table)
    rt_map = {
        spec.supply_key: str(supply_table[spec.supply_key]).strip()
        for spec in RUNTIME_PROBES
        if str(supply_table.get(spec.supply_key) or "").strip()
    }
    extra_roots: list[Path] = list(tools_roots or ())
    if raw_root := str(supply_table.get("tools_root") or "").strip():
        extra_roots.append(Path(raw_root))
    resolved_roots = tools_root.candidate_tools_roots(extra_roots)
    suite_probes, not_installed = derive_suite_probes(tools_roots=resolved_roots, runtimes=rt_map)
    return DerivedProbes(
        probes=(*rt_probes, *suite_probes),
        not_installed=not_installed,
        env=env_table,
    )


def derive_probes_from_config(config_path: Path) -> DerivedProbes:
    """Load ``config_path`` and derive runtime and registry-based suite probes."""
    data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    return derive_probes_from_toml(data)


def _run(argv: list[str], *, timeout: float, env: dict[str, str]) -> tuple[int, str] | None:
    """(exit code, stdout + "\\n" + stderr) of a one-off probe; None on timeout."""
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
        else:
            derived = derive_probes_from_toml({})
        active_probes = derived.probes

    config_env = derived.env if derived is not None else None
    checks = [
        _check_probe(
            probe,
            root=resolved_root,
            timeout=timeout,
            execute=execute,
            config_env=config_env,
        )
        for probe in active_probes
    ]
    if derived is not None:
        for missing_suite in derived.not_installed:
            checks.append({"name": missing_suite, "status": "not_installed", "reason": "suite not installed"})

    failed = sum(check["status"] == "fail" for check in checks)
    not_inst = sum(check["status"] == "not_installed" for check in checks)
    unverified = sum(check["status"] == "unverified" for check in checks)
    passed = len(checks) - failed - not_inst - unverified
    summary: dict[str, int] = {"passed": passed, "failed": failed, "total": len(checks)}
    if derived is not None:
        summary["not_installed"] = not_inst
    if unverified:
        summary["unverified"] = unverified
    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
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
    """CLI entrypoint returning 0 when all installed probes pass."""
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
