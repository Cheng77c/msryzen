"""Service command, clean environment, langgraph, and tool_service.toml builders."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import secrets
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from topdown_agent.common.atomic import commit_atomic, write_json_atomic, write_text_atomic
from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.config.settings import PROXY_ENV_NAMES, secret_env
from topdown_agent.launcher.paths import LauncherError, LauncherPaths, RuntimeLayout
from topdown_agent.launcher.ports import PortSet
from topdown_agent.path_bounds import is_within
from topdown_agent.platform_layer import launcher_posix

logger = logging.getLogger(__name__)

ToolConfigBuilder = Callable[[RuntimeLayout, LauncherPaths], Path]
EnvReader = Callable[[str], str | None]

REQUIRED_SANDBOX_PROFILE = "desktop"
FORBIDDEN_FRONTEND_ENV = "NEXT_PUBLIC_API_URL"
_AGENT_PYTHON_NAMES: tuple[str, ...] = ("python", "python3")
_ACTIVE_PROXY_ENV_NAMES = frozenset({
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
})
_LOCAL_NO_PROXY_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost")
INSTALLED_MODULES_FILE = "installed.json"
MODULE_MANIFEST_FILE = "manifest.json"
GENERATED_TOOL_SERVICE_TOML = "tool_service.toml"

_HEX12_RE = re.compile(r"^[0-9a-f]{12}$")
_MODULE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_SAFE_REL_RE = re.compile(r"^[^\x00-\x1f\\]+$")
_BARE_TOML_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_RUNTIME_LAUNCHERS = frozenset({"wine", "java", "dotnet"})
MANAGED_RUNTIME_MODULES: dict[str, str] = {"java": "java21", "dotnet": "dotnet8"}

_PROCESS_DEFAULTS: tuple[tuple[str, Any], ...] = (
    ("heartbeat_interval", 5.0),
    ("kill_grace_seconds", 10.0),
    ("log_encoding", "utf-8"),
    ("log_decode_errors", "replace"),
    ("default_threads", 4),
)
_PROCESS_LIMIT_DEFAULTS: tuple[tuple[str, int], ...] = (
    ("rss_percent", 80),
    ("cpu_seconds", 28800),
    ("fsize_gb", 200),
    ("wall_seconds", 28800),
    ("stall_seconds", 1800),
)


@dataclass(frozen=True)
class ServiceSpec:
    """Invocation specification for one supervised service process."""

    name: str
    argv: tuple[str, ...]
    env: dict[str, str]
    cwd: Path
    log_path: Path
    port: int | None
    cmdline_marker: str


@dataclass(frozen=True)
class ModuleProblem:
    """One validation or integrity error found while loading installed modules."""

    module: str
    reason: str


@dataclass(frozen=True)
class InstalledToolSpec:
    """One registered tool entry declared by an installed module manifest."""

    name: str
    binary: Path
    launcher: str | None
    version: str | None
    limits: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class InstalledRuntimeSpec:
    """One runtime binary (wine, java, dotnet, rscript) declared by an installed module."""

    name: str
    binary: Path
    version: str | None


@dataclass(frozen=True)
class InstalledModule:
    """Validated on-disk tool module loaded from ``installed.json`` and its ``manifest.json``."""

    name: str
    version: str
    digest: str
    root: Path
    roots: tuple[tuple[str, Path], ...]
    env: tuple[tuple[str, str], ...]
    runtimes: tuple[tuple[str, InstalledRuntimeSpec], ...]
    tools: tuple[tuple[str, InstalledToolSpec], ...]


@dataclass(frozen=True)
class ModuleInventory:
    """Validated installed modules alongside any integrity problems encountered."""

    modules: dict[str, InstalledModule]
    problems: tuple[ModuleProblem, ...]


def _is_safe_relpath(rel: object) -> bool:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or not _SAFE_REL_RE.match(rel):
        return False
    return all(seg not in ("", ".", "..") for seg in rel.split("/"))


def _resolve_module_relpath(mod_root: Path, rel: object, label: str) -> Path:
    if not _is_safe_relpath(rel):
        raise ValueError(f"invalid relative path for {label}: {rel!r}")
    assert isinstance(rel, str)
    candidate = (mod_root / rel).resolve()
    if not is_within(mod_root.resolve(), candidate):
        raise ValueError(f"path escapes module directory for {label}: {rel!r}")
    return candidate


def _parse_tool_specs(mod_root: Path, raw_tools: object) -> tuple[tuple[str, InstalledToolSpec], ...]:
    if raw_tools is None:
        return ()
    if not isinstance(raw_tools, Mapping):
        raise ValueError("manifest 'tools' must be an object")
    parsed: list[tuple[str, InstalledToolSpec]] = []
    for name in sorted(raw_tools):
        entry = raw_tools[name]
        if not isinstance(entry, Mapping):
            raise ValueError(f"manifest tools.{name} must be an object")
        binary = _resolve_module_relpath(mod_root, entry.get("binary"), f"tools.{name}.binary")
        launcher_raw = entry.get("launcher")
        launcher = str(launcher_raw).strip() if isinstance(launcher_raw, str) and launcher_raw.strip() else None
        version_raw = entry.get("version")
        version = str(version_raw).strip() if isinstance(version_raw, str) and version_raw.strip() else None
        limits_raw = entry.get("limits")
        limits = (
            tuple((str(k), v) for k, v in sorted(limits_raw.items()))
            if isinstance(limits_raw, Mapping)
            else ()
        )
        parsed.append((str(name), InstalledToolSpec(str(name), binary, launcher, version, limits)))
    return tuple(parsed)


def _parse_runtime_specs(mod_root: Path, raw_runtimes: object) -> tuple[tuple[str, InstalledRuntimeSpec], ...]:
    if raw_runtimes is None:
        return ()
    if not isinstance(raw_runtimes, Mapping):
        raise ValueError("manifest 'runtimes' must be an object")
    parsed: list[tuple[str, InstalledRuntimeSpec]] = []
    for name in sorted(raw_runtimes):
        entry = raw_runtimes[name]
        if not isinstance(entry, Mapping):
            raise ValueError(f"manifest runtimes.{name} must be an object")
        binary = _resolve_module_relpath(mod_root, entry.get("binary"), f"runtimes.{name}.binary")
        version_raw = entry.get("version")
        version = str(version_raw).strip() if isinstance(version_raw, str) and version_raw.strip() else None
        parsed.append((str(name), InstalledRuntimeSpec(str(name), binary, version)))
    return tuple(parsed)


def _parse_module_env(mod_root: Path, manifest: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    env_map: dict[str, str] = {}
    raw_env = manifest.get("env")
    if isinstance(raw_env, Mapping):
        for key, val in raw_env.items():
            env_map[str(key)] = str(val)
    raw_paths = manifest.get("env_paths")
    if isinstance(raw_paths, Mapping):
        for key, rel in raw_paths.items():
            env_map[str(key)] = str(_resolve_module_relpath(mod_root, rel, f"env_paths.{key}"))
    return tuple(sorted(env_map.items()))


def _parse_module_roots(mod_root: Path, raw_roots: object) -> tuple[tuple[str, Path], ...]:
    if raw_roots is None:
        return ()
    if not isinstance(raw_roots, Mapping):
        raise ValueError("manifest 'roots' must be an object")
    return tuple(
        (str(key), _resolve_module_relpath(mod_root, rel, f"roots.{key}"))
        for key, rel in sorted(raw_roots.items())
    )


def _load_one_module(
    modules_dir: Path,
    mod_name: str,
    record: object,
) -> tuple[InstalledModule | None, ModuleProblem | None]:
    if not _MODULE_NAME_RE.fullmatch(mod_name):
        return None, ModuleProblem(mod_name, f"invalid module name: {mod_name!r}")
    if not isinstance(record, Mapping):
        return None, ModuleProblem(mod_name, "installed.json entry must be an object")
    digest = record.get("digest")
    if not isinstance(digest, str) or not _HEX12_RE.fullmatch(digest):
        return None, ModuleProblem(mod_name, f"invalid digest in installed.json: {digest!r}")
    expected_dir_name = f"{mod_name}-{digest}"
    recorded_dir = record.get("dir")
    if recorded_dir is not None and recorded_dir != expected_dir_name:
        return None, ModuleProblem(mod_name, f"dir {recorded_dir!r} does not match {expected_dir_name!r}")
    mod_root = modules_dir / expected_dir_name
    if mod_root.is_symlink() or not mod_root.is_dir():
        return None, ModuleProblem(mod_name, f"module directory missing: {mod_root}")
    return _read_module_manifest(mod_root, mod_name, digest)


def _read_module_manifest(
    mod_root: Path,
    mod_name: str,
    expected_digest: str,
) -> tuple[InstalledModule | None, ModuleProblem | None]:
    manifest_path = mod_root / MODULE_MANIFEST_FILE
    try:
        manifest = read_json(manifest_path, expected_type=dict, base_dir=mod_root)
    except FileNotFoundError:
        return None, ModuleProblem(mod_name, f"missing manifest.json in {mod_root.name}")
    except StateFileCorrupt as exc:
        return None, ModuleProblem(mod_name, f"corrupt manifest.json: {exc.detail}")
    if manifest.get("schema") != 1:
        return None, ModuleProblem(mod_name, f"unsupported manifest schema: {manifest.get('schema')!r}")
    if manifest.get("name") != mod_name:
        return None, ModuleProblem(
            mod_name,
            f"manifest name {manifest.get('name')!r} does not match directory {mod_root.name!r}",
        )
    if manifest.get("digest") != expected_digest:
        return None, ModuleProblem(
            mod_name,
            f"manifest digest {manifest.get('digest')!r} does not match directory {mod_root.name!r}",
        )
    try:
        module = InstalledModule(
            name=mod_name,
            version=str(manifest.get("version") or ""),
            digest=expected_digest,
            root=mod_root.resolve(),
            roots=_parse_module_roots(mod_root, manifest.get("roots")),
            env=_parse_module_env(mod_root, manifest),
            runtimes=_parse_runtime_specs(mod_root, manifest.get("runtimes")),
            tools=_parse_tool_specs(mod_root, manifest.get("tools")),
        )
    except ValueError as exc:
        return None, ModuleProblem(mod_name, str(exc))
    return module, None


def discover_installed_modules(data_dir: Path) -> ModuleInventory:
    """Read ``<data_dir>/installed.json`` and validate each recorded module directory."""
    index_path = data_dir / INSTALLED_MODULES_FILE
    try:
        payload = read_json(index_path, expected_type=dict, base_dir=data_dir)
    except FileNotFoundError:
        return ModuleInventory(modules={}, problems=())
    except StateFileCorrupt as exc:
        return ModuleInventory(modules={}, problems=(ModuleProblem(INSTALLED_MODULES_FILE, exc.detail),))
    if payload.get("schema") != 1 or not isinstance(payload.get("modules"), Mapping):
        return ModuleInventory(
            modules={},
            problems=(ModuleProblem(INSTALLED_MODULES_FILE, "expected schema=1 and 'modules' object"),),
        )
    modules_dir = data_dir / "modules"
    valid: dict[str, InstalledModule] = {}
    problems: list[ModuleProblem] = []
    for mod_name in sorted(payload["modules"]):
        mod, problem = _load_one_module(modules_dir, str(mod_name), payload["modules"][mod_name])
        if problem is not None:
            problems.append(problem)
        elif mod is not None:
            valid[mod.name] = mod
    return ModuleInventory(modules=valid, problems=tuple(problems))


def installed_wine_bin_dir(data_dir: Path) -> Path | None:
    """Return the installed ``wine`` module's binary directory, or ``None`` if not installed."""
    inventory = discover_installed_modules(data_dir)
    wine_mod = inventory.modules.get("wine")
    if wine_mod is None:
        return None
    for rt_name, rt in wine_mod.runtimes:
        if rt_name == "wine":
            return rt.binary.parent
    return None


def _collect_runtime_binaries(modules: Mapping[str, InstalledModule]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for mod in modules.values():
        for rt_name, rt in mod.runtimes:
            found[rt_name] = rt.binary
    return found


def _toml_key(key: str) -> str:
    return key if _BARE_TOML_KEY_RE.fullmatch(key) else json.dumps(key, ensure_ascii=False)


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in val) + "]"
    return json.dumps(str(val), ensure_ascii=False)


def _resolve_tool_launcher(
    tool: InstalledToolSpec,
    runtimes: Mapping[str, Path],
) -> tuple[str | None, str | None]:
    if tool.launcher not in _RUNTIME_LAUNCHERS:
        return tool.launcher, None
    rt_bin = runtimes.get(tool.launcher)
    if rt_bin is None:
        return None, f"requires {tool.launcher} module"
    return str(rt_bin), None


def _resolve_emitted_tools(
    inventory: ModuleInventory,
    runtimes: Mapping[str, Path],
) -> tuple[dict[str, tuple[InstalledToolSpec, str | None]], dict[str, str]]:
    emitted: dict[str, tuple[InstalledToolSpec, str | None]] = {}
    unavailable: dict[str, str] = {}
    for mod in inventory.modules.values():
        for _, tool in mod.tools:
            launcher, missing_reason = _resolve_tool_launcher(tool, runtimes)
            if missing_reason is not None:
                unavailable[tool.name] = missing_reason
                logger.warning("omitting tool %s: %s", tool.name, missing_reason)
                continue
            emitted[tool.name] = (tool, launcher)
    return emitted, unavailable


def _collect_effective_roots(
    inventory: ModuleInventory,
    emitted: Mapping[str, tuple[InstalledToolSpec, str | None]],
) -> dict[str, Path]:
    emitted_bins = [tool.binary for tool, _ in emitted.values()]
    roots: dict[str, Path] = {}
    for mod in inventory.modules.values():
        for root_name, root_path in mod.roots:
            if any(is_within(root_path, bin_path) for bin_path in emitted_bins):
                roots[root_name] = root_path
    return roots


def _append_toml_table(lines: list[str], header: str, entries: Mapping[str, Any]) -> None:
    if not entries:
        return
    lines.append(f"[{header}]")
    for key in sorted(entries):
        lines.append(f"{_toml_key(key)} = {_toml_value(entries[key])}")
    lines.append("")


def render_tool_service_toml(inventory: ModuleInventory, paths: LauncherPaths) -> str:
    """Render deterministic ``tool_service.toml`` text from validated installed modules."""
    runtimes = _collect_runtime_binaries(inventory.modules)
    emitted, _ = _resolve_emitted_tools(inventory, runtimes)
    roots = _collect_effective_roots(inventory, emitted)
    lines = ["# Generated by topdown_agent.launcher.config_gen; do not edit.", ""]
    _append_toml_table(lines, "roots", {k: str(v) for k, v in roots.items()})

    supply_entries: dict[str, Any] = {"bundled": sorted(emitted)}
    for rt_name in ("java", "dotnet"):
        if rt_name in runtimes:
            supply_entries[rt_name] = str(runtimes[rt_name])
    _append_toml_table(lines, "supply", supply_entries)
    _append_toml_table(lines, "supply.runtime_modules", MANAGED_RUNTIME_MODULES)

    for tool_name in sorted(emitted):
        tool, launcher = emitted[tool_name]
        lines.append(f"[tools.{_toml_key(tool_name)}]")
        if launcher is not None:
            lines.append(f"launcher = {_toml_value(launcher)}")
        lines.append(f"binary = {_toml_value(str(tool.binary))}")
        if tool.version:
            lines.append(f"version = {_toml_value(tool.version)}")
        lines.append("")
        if tool.limits:
            _append_toml_table(lines, f"tools.{_toml_key(tool_name)}.limits", dict(tool.limits))

    _append_toml_table(lines, "process", dict(_PROCESS_DEFAULTS))
    _append_toml_table(lines, "process.limits", dict(_PROCESS_LIMIT_DEFAULTS))

    env_entries: dict[str, str] = {}
    for mod in inventory.modules.values():
        for key, val in mod.env:
            env_entries[key] = val
    if "wine" in runtimes:
        env_entries["WINEPREFIX"] = str(paths.wine_prefix_dir)
        env_entries["WINEDEBUG"] = "-all"
        env_entries["WINEDLLOVERRIDES"] = "mshtml=d"
    _append_toml_table(lines, "env", env_entries)
    return "\n".join(lines).rstrip() + "\n"


def unavailable_module_tools(inventory: ModuleInventory) -> dict[str, str]:
    """Return tools from installed modules omitted because a required runtime module is missing."""
    runtimes = _collect_runtime_binaries(inventory.modules)
    _, unavailable = _resolve_emitted_tools(inventory, runtimes)
    return unavailable


def generate_tool_service_config(_runtime: RuntimeLayout, paths: LauncherPaths) -> Path:
    """Generate ``<run_dir>/tool_service.toml`` atomically from installed modules (no repo-root fallback)."""
    inventory = discover_installed_modules(paths.data_dir)
    for problem in inventory.problems:
        if problem.module == INSTALLED_MODULES_FILE:
            raise LauncherError(f"invalid {INSTALLED_MODULES_FILE}: {problem.reason}")
        logger.error("skipping invalid module %s: %s", problem.module, problem.reason)
    rendered = render_tool_service_toml(inventory, paths)
    output_path = paths.run_dir / GENERATED_TOOL_SERVICE_TOML
    write_text_atomic(output_path, rendered)
    return output_path


def _is_relative_ref(value: str) -> bool:
    return not os.path.isabs(value) and (value.startswith(".") or "/" in value)


def _abs_path(app_dir: Path, value: str) -> str:
    if not _is_relative_ref(value):
        return value
    return str((app_dir / value).resolve())


def _abs_module_ref(app_dir: Path, ref: str) -> str:
    sep = ref.rfind(":")
    if sep <= 0 or not _is_relative_ref(ref[:sep]):
        return ref
    return f"{(app_dir / ref[:sep]).resolve()}:{ref[sep + 1 :]}"


def _rewrite_section_paths(app_dir: Path, cfg: dict[str, Any]) -> None:
    for key in ("http", "checkpointer", "store"):
        section = cfg.get(key)
        if not isinstance(section, dict):
            continue
        for field in ("app", "path"):
            if isinstance(section.get(field), str):
                section[field] = _abs_module_ref(app_dir, section[field])


def generate_langgraph_config(app_dir: Path, output_path: Path) -> dict[str, Any]:
    """Rewrite ``<app_dir>/langgraph.json`` to absolute paths with no ``env`` key and write atomically."""
    resolved_app = app_dir.resolve()
    source = resolved_app / "langgraph.json"
    try:
        cfg = read_json(source, expected_type=dict, base_dir=resolved_app)
    except FileNotFoundError as exc:
        raise LauncherError(f"missing langgraph config: {source}") from exc
    except StateFileCorrupt as exc:
        raise LauncherError(f"corrupt langgraph config {source}: {exc.detail}") from exc

    if isinstance(cfg.get("dependencies"), list):
        cfg["dependencies"] = [
            _abs_path(resolved_app, dep) if isinstance(dep, str) else dep for dep in cfg["dependencies"]
        ]
    if isinstance(cfg.get("graphs"), dict):
        cfg["graphs"] = {
            name: _abs_module_ref(resolved_app, target) if isinstance(target, str) else target
            for name, target in cfg["graphs"].items()
        }
    cfg.pop("env", None)
    _rewrite_section_paths(resolved_app, cfg)
    write_json_atomic(output_path, cfg)
    return cfg


def build_base_env(bin_dir: Path, *, home: Path, username: str) -> dict[str, str]:
    """Construct the minimal ``env -i`` baseline environment for a child service."""
    return {
        "HOME": str(home),
        "USER": username,
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }


def build_postgres_env(runtime: RuntimeLayout, *, home: Path, username: str) -> dict[str, str]:
    """Build the clean environment for PostgreSQL tooling (initdb, pg_ctl, pg_isready, psql)."""
    return build_base_env(runtime.core_bin, home=home, username=username)


def _ensure_local_no_proxy(raw: str | None) -> str:
    entries = [part.strip() for part in (raw or "").split(",") if part.strip()]
    present = {item.lower() for item in entries}
    for host in _LOCAL_NO_PROXY_HOSTS:
        if host not in present:
            entries.append(host)
    return ",".join(entries)


def collect_forwarded_backend_env(
    state_dir: Path,
    *,
    env_getter: EnvReader = secret_env,
) -> dict[str, str]:
    """Collect proxy variables and model-referenced ``env:<NAME>`` values from the start environment."""
    forwarded: dict[str, str] = {}
    for name in PROXY_ENV_NAMES:
        val = env_getter(name)
        if val is not None and val.strip():
            forwarded[name] = val
    for no_proxy_name in ("NO_PROXY", "no_proxy"):
        if no_proxy_name in forwarded:
            forwarded[no_proxy_name] = _ensure_local_no_proxy(forwarded[no_proxy_name])
    has_active_proxy = any(name in forwarded for name in _ACTIVE_PROXY_ENV_NAMES)
    if has_active_proxy and "NO_PROXY" not in forwarded and "no_proxy" not in forwarded:
        local_bypass = ",".join(_LOCAL_NO_PROXY_HOSTS)
        forwarded["NO_PROXY"] = local_bypass
        forwarded["no_proxy"] = local_bypass

    # Local import keeps non-start launcher commands free of model SDK import overhead.
    from topdown_agent.models.config import referenced_env_vars

    for var_name in referenced_env_vars(state_dir):
        if var_name == FORBIDDEN_FRONTEND_ENV:
            continue
        val = env_getter(var_name)
        if val:
            forwarded[var_name] = val
    return forwarded


@dataclass(frozen=True)
class LaunchContext:
    """Immutable inputs shared when constructing all service launch specifications."""

    runtime: RuntimeLayout
    paths: LauncherPaths
    ports: PortSet
    workspace: Path
    token: str
    home: Path
    username: str
    tool_config_builder: ToolConfigBuilder = generate_tool_service_config
    env_getter: EnvReader = secret_env


def build_viewer_env(ctx: LaunchContext) -> dict[str, str]:
    """Build the clean environment for the proteo-viewer ASGI service."""
    encoded_user = quote(ctx.username, safe="")
    encoded_sock = quote(str(ctx.paths.pg_sock_dir), safe="")
    return {
        **build_base_env(ctx.runtime.viewer_bin, home=ctx.home, username=ctx.username),
        "PYTHONPATH": str(ctx.runtime.viewer_back_dir),
        "DATABASE_URL": f"postgresql+psycopg://{encoded_user}@/viewer?host={encoded_sock}",
        "DATA_ROOT": str(ctx.workspace),
        "VIEWER_TD_FRONTEND_DIST": str(ctx.runtime.viewer_front_dist),
        "API_CORS_ORIGINS": f"http://127.0.0.1:{ctx.ports.frontend}",
        "STUDIO_DESKTOP_TOKEN": ctx.token,
        "IMPORT_PATH_MUST_BE_UNDER_DATA_ROOT": "true",
        "IMPORT_NATIVE_FOLDER_PICKER": "false",
        "BU_UNIPROT_ENABLED": "false",
        "IMPORT_UPLOAD_ENABLED": "false",
        "AGENT_IMPORT_ENABLED": "false",
        "ZP_IMPORT_CONVERSION_ENABLED": "false",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _remove_unexpected_entry(entry: Path) -> None:
    if entry.is_dir() and not entry.is_symlink():
        shutil.rmtree(entry)
    else:
        entry.unlink()


def ensure_agent_python_bin(core_python: Path, agent_bin_dir: Path) -> Path:
    """Create a private 0700 directory containing only ``python`` and ``python3`` symlinks to ``core_python``."""
    resolved_python = core_python.resolve()
    try:
        launcher_posix.ensure_private_dir(agent_bin_dir)
    except PermissionError as exc:
        raise LauncherError(f"cannot prepare agent python directory {agent_bin_dir}: {exc}") from exc
    for entry in list(agent_bin_dir.iterdir()):
        if entry.name not in _AGENT_PYTHON_NAMES or (entry.is_dir() and not entry.is_symlink()):
            _remove_unexpected_entry(entry)
    for name in _AGENT_PYTHON_NAMES:
        target = agent_bin_dir / name
        tmp_link = agent_bin_dir / f".{name}.{secrets.token_hex(6)}.tmp"
        try:
            os.symlink(str(resolved_python), tmp_link)
            commit_atomic(tmp_link, target, sync_file=False)
        except OSError as exc:
            with contextlib.suppress(OSError):
                tmp_link.unlink()
            raise LauncherError(f"failed to link {target} -> {resolved_python}: {exc}") from exc
    return agent_bin_dir


def build_backend_env(
    ctx: LaunchContext,
    *,
    tool_config: Path,
    agent_python_bin: Path | None = None,
) -> dict[str, str]:
    """Build the clean environment for the langgraph backend service."""
    forwarded = collect_forwarded_backend_env(ctx.paths.state_dir, env_getter=ctx.env_getter)
    python_bin = agent_python_bin if agent_python_bin is not None else ctx.paths.agent_bin_dir
    return {
        **forwarded,
        **build_base_env(ctx.runtime.core_bin, home=ctx.home, username=ctx.username),
        "STUDIO_SANDBOX_PROFILE": REQUIRED_SANDBOX_PROFILE,
        "STUDIO_DESKTOP_PYTHON_BIN": str(python_bin),
        "STUDIO_DESKTOP_TOKEN": ctx.token,
        "MSRYZEN_DATA_DIR": str(ctx.paths.data_dir),
        "STUDIO_STATE_DIR": str(ctx.paths.state_dir),
        "STUDIO_DB_PATH": str(ctx.paths.state_dir / "jobs.db"),
        "STUDIO_TRUST_DIR": str(ctx.paths.trust_dir),
        "STUDIO_MEMORY_DIR": str(ctx.paths.memory_dir),
        "STUDIO_WORKSPACE": str(ctx.workspace),
        "TOOL_SERVICE_CONFIG": str(tool_config),
        "WINEPREFIX": str(ctx.paths.wine_prefix_dir),
        "WINEDEBUG": "-all",
        "WINEDLLOVERRIDES": "mshtml=d",
        "VIEWER_TD_URL": f"http://127.0.0.1:{ctx.ports.viewer}",
        "VIEWER_TD_PUBLIC_BASE_URL": f"http://127.0.0.1:{ctx.ports.frontend}",
        "TOPDOWN_TEMPLATES_DIR": str(ctx.runtime.app_dir / "templates"),
        "LLM_PREFLIGHT_PROBE": "0",
        "JOB_MONITOR_ENABLED": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def build_frontend_env(ctx: LaunchContext) -> dict[str, str]:
    """Build the clean environment for the Next.js standalone frontend service."""
    return {
        **build_base_env(ctx.runtime.core_bin, home=ctx.home, username=ctx.username),
        "NODE_ENV": "production",
        "NEXT_TELEMETRY_DISABLED": "1",
        "HOSTNAME": "127.0.0.1",
        "PORT": str(ctx.ports.frontend),
        "DESKTOP_TOKEN": ctx.token,
        "TOPDOWN_BACKEND_URL": f"http://127.0.0.1:{ctx.ports.backend}",
        "VIEWER_TD_URL": f"http://127.0.0.1:{ctx.ports.viewer}",
    }


def validate_required_service_env(
    backend_env: Mapping[str, str],
    frontend_env: Mapping[str, str],
) -> None:
    """Enforce mandatory security and sandbox env invariants before starting services."""
    if backend_env.get("STUDIO_SANDBOX_PROFILE") != REQUIRED_SANDBOX_PROFILE:
        raise LauncherError("STUDIO_SANDBOX_PROFILE must be set to 'desktop'")
    backend_token = backend_env.get("STUDIO_DESKTOP_TOKEN", "")
    frontend_token = frontend_env.get("DESKTOP_TOKEN", "")
    if not backend_token or not frontend_token:
        raise LauncherError("STUDIO_DESKTOP_TOKEN and DESKTOP_TOKEN must both be non-empty")
    if backend_token != frontend_token:
        raise LauncherError("STUDIO_DESKTOP_TOKEN and DESKTOP_TOKEN must match")
    if FORBIDDEN_FRONTEND_ENV in backend_env or FORBIDDEN_FRONTEND_ENV in frontend_env:
        raise LauncherError("NEXT_PUBLIC_API_URL must remain unset")


def _viewer_spec(ctx: LaunchContext, env: dict[str, str]) -> ServiceSpec:
    return ServiceSpec(
        name="viewer",
        argv=(
            str(ctx.runtime.viewer_python),
            "-m",
            "uvicorn",
            "viewer_spa:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(ctx.ports.viewer),
        ),
        env=env,
        cwd=ctx.runtime.viewer_back_dir,
        log_path=ctx.paths.logs_dir / "viewer.log",
        port=ctx.ports.viewer,
        cmdline_marker="viewer_spa:app",
    )


def _backend_spec(ctx: LaunchContext, env: dict[str, str]) -> ServiceSpec:
    return ServiceSpec(
        name="backend",
        argv=(
            str(ctx.runtime.core_python),
            "-m",
            "langgraph_cli",
            "dev",
            "--config",
            str(ctx.paths.langgraph_config_file),
            "--no-reload",
            "--no-browser",
            "--allow-blocking",
            "--host",
            "127.0.0.1",
            "--port",
            str(ctx.ports.backend),
        ),
        env=env,
        cwd=ctx.paths.run_dir,
        log_path=ctx.paths.logs_dir / "backend.log",
        port=ctx.ports.backend,
        cmdline_marker="langgraph_cli",
    )


def _frontend_spec(ctx: LaunchContext, env: dict[str, str]) -> ServiceSpec:
    return ServiceSpec(
        name="frontend",
        argv=(
            str(ctx.runtime.node_bin),
            str(ctx.runtime.chatui_dir / "server.js"),
        ),
        env=env,
        cwd=ctx.runtime.chatui_dir,
        log_path=ctx.paths.logs_dir / "frontend.log",
        port=ctx.ports.frontend,
        cmdline_marker="server.js|next-server",
    )


def build_service_specs(ctx: LaunchContext) -> dict[str, ServiceSpec]:
    """Build validated launch specifications for viewer, backend, and frontend."""
    tool_config = ctx.tool_config_builder(ctx.runtime, ctx.paths)
    agent_python_bin = ensure_agent_python_bin(ctx.runtime.core_python, ctx.paths.agent_bin_dir)
    viewer_env = build_viewer_env(ctx)
    backend_env = build_backend_env(ctx, tool_config=tool_config, agent_python_bin=agent_python_bin)
    frontend_env = build_frontend_env(ctx)
    validate_required_service_env(backend_env, frontend_env)
    return {
        "viewer": _viewer_spec(ctx, viewer_env),
        "backend": _backend_spec(ctx, backend_env),
        "frontend": _frontend_spec(ctx, frontend_env),
    }
