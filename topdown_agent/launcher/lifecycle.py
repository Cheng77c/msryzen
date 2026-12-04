"""Lifecycle subcommands: ``--version``, ``update``, ``uninstall``, ``tools list``, ``tools install``."""
from __future__ import annotations

import contextlib
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.config.settings import LauncherEnv
from topdown_agent.launcher.commands import CommandDeps, cmd_start, cmd_stop
from topdown_agent.launcher.generations import (
    INSTALL_LOCK_FILENAME,
    GenerationPointer,
    InstalledModule,
    InstallSource,
    check_entrypoint_ownership,
    entrypoint_path,
    read_current_pointer,
    read_installed_modules,
    rollback_generation,
    run_gc,
    switch_generation,
    write_current_pointer,
    write_install_source,
    write_installed_modules,
)
from topdown_agent.launcher.installer import (
    InstallerDeps,
    confirm_vendor_licenses,
    fetch_release_manifest,
    installed_module_dir_exists,
    resolve_install_source,
    safe_rmtree,
    stage_and_install_modules,
    stage_and_install_runtime,
    write_line,
)
from topdown_agent.launcher.manifest import (
    ReleaseManifest,
    format_version_banner,
    load_release_manifest,
    resolve_module_closure,
)
from topdown_agent.launcher.paths import LauncherError, LauncherPaths
from topdown_agent.launcher.state import read_status
from topdown_agent.launcher.tool_import import imported_restricted_version
from topdown_agent.platform_layer import file_lock


@dataclass(frozen=True)
class UpdateOptions:
    """Options passed to ``msryzen update``."""

    mirror: str | None = None
    offline: str | None = None
    accept_vendor_licenses: bool = False


@dataclass(frozen=True)
class ToolsInstallOptions:
    """Options passed to ``msryzen tools install``."""

    module: str
    mirror: str | None = None
    offline: str | None = None
    accept_vendor_licenses: bool = False


@contextlib.contextmanager
def _acquire_install_lock(data_dir: Path) -> Iterator[None]:
    data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = data_dir / INSTALL_LOCK_FILENAME
    try:
        with file_lock.exclusive(lock_path, timeout=0.0):
            yield
    except file_lock.LockTimeout as exc:
        raise LauncherError(f"another install or update is already in progress ({lock_path})") from exc


def _read_version_metadata(runtime_dir: Path) -> tuple[str, str, tuple[str, ...]]:
    version = "unknown"
    digest = "unknown"
    extra_vendors: list[str] = []
    bundle_path = runtime_dir / "bundle.json"
    if bundle_path.is_file():
        with contextlib.suppress(StateFileCorrupt, FileNotFoundError):
            bundle = read_json(bundle_path, expected_type=dict)
            if isinstance(bundle.get("bundle_version"), str):
                version = bundle["bundle_version"]
            if isinstance(bundle.get("digest"), str):
                digest = bundle["digest"]
    release_path = runtime_dir / "release.json"
    if release_path.is_file():
        with contextlib.suppress(LauncherError):
            manifest = load_release_manifest(release_path)
            if version == "unknown":
                version = manifest.product_version
            if digest == "unknown":
                digest = manifest.runtime.digest
            for mod in manifest.modules.values():
                extra_vendors.extend(mod.vendor_licenses)
    version_file = runtime_dir / "app" / "VERSION"
    if version == "unknown" and version_file.is_file():
        with contextlib.suppress(OSError):
            version = version_file.read_text(encoding="utf-8").strip() or "unknown"
    return version, digest, tuple(extra_vendors)


def cmd_version(paths: LauncherPaths, *, deps: InstallerDeps | None = None) -> int:
    """Print product version, runtime digest, and required vendor copyright notices."""
    active = deps or InstallerDeps()
    try:
        pointer = read_current_pointer(paths.data_dir, missing_ok=True)
    except LauncherError as exc:
        write_line(active.err, str(exc))
        return 1
    if pointer is None:
        banner = format_version_banner(
            product_version="uninstalled",
            runtime_name="none",
            runtime_digest="none",
            runtime_dir=None,
        )
        write_line(active.out, banner)
        return 0
    runtime_dir = paths.data_dir / pointer.current
    if not runtime_dir.is_dir():
        write_line(active.err, f"configured runtime directory does not exist: {runtime_dir}")
        return 1
    version, digest, extra_vendors = _read_version_metadata(runtime_dir)
    banner = format_version_banner(
        product_version=version,
        runtime_name=pointer.current,
        runtime_digest=digest,
        runtime_dir=runtime_dir,
        extra_vendors=extra_vendors,
    )
    write_line(active.out, banner)
    return 0


def _resolve_update_workspace(paths: LauncherPaths) -> Path:
    status = read_status(paths.status_file)
    if status is not None:
        candidate = Path(status.workspace)
        if candidate.is_dir():
            return candidate.resolve()
    return Path.cwd().resolve()


def _rollback_after_failed_start(
    paths: LauncherPaths,
    env: LauncherEnv,
    workspace: Path,
    switched: GenerationPointer,
    prev_installed: dict[str, InstalledModule],
    cmd_deps: CommandDeps,
) -> tuple[bool, str]:
    cmd_stop(paths, deps=cmd_deps)
    rolled = rollback_generation(switched)
    write_current_pointer(paths.data_dir, rolled)
    write_installed_modules(paths.data_dir, prev_installed)
    rc = cmd_start(workspace, paths, env, deps=cmd_deps)
    return rc == 0, rolled.current


@dataclass(frozen=True)
class _UpdateCommit:
    """Staged update state ready to switch and start."""

    manifest: ReleaseManifest
    prev_pointer: GenerationPointer
    prev_installed: dict[str, InstalledModule]
    new_installed: dict[str, InstalledModule]
    source: InstallSource


def _commit_and_start_update(
    paths: LauncherPaths,
    env: LauncherEnv,
    commit: _UpdateCommit,
    cmd_deps: CommandDeps,
    inst_deps: InstallerDeps,
) -> int:
    workspace = _resolve_update_workspace(paths)
    cmd_stop(paths, deps=cmd_deps)
    switched = switch_generation(commit.prev_pointer, commit.manifest.runtime_dir_name)
    write_current_pointer(paths.data_dir, switched)
    write_installed_modules(paths.data_dir, commit.new_installed)
    write_install_source(paths.data_dir, commit.source)

    if cmd_start(workspace, paths, env, deps=cmd_deps) == 0:
        gc_plan = run_gc(paths.data_dir)
        write_line(
            inst_deps.out,
            f"Updated MSRyzen to {commit.manifest.product_version} ({commit.manifest.runtime_dir_name}); "
            f"cleaned {len(gc_plan.remove_runtimes)} old runtime(s) and {len(gc_plan.remove_modules)} old module(s).",
        )
        return 0

    restarted, prev_name = _rollback_after_failed_start(
        paths,
        env,
        workspace,
        switched,
        commit.prev_installed,
        cmd_deps,
    )
    restart_note = "services are running on the previous version" if restarted else "restart of previous version failed"
    write_line(
        inst_deps.err,
        f"Update to {commit.manifest.runtime_dir_name} failed to start; automatically rolled back to {prev_name} "
        f"({restart_note}).",
    )
    return 1


def _perform_update_locked(
    paths: LauncherPaths,
    env: LauncherEnv,
    options: UpdateOptions,
    cmd_deps: CommandDeps,
    inst_deps: InstallerDeps,
) -> int:
    prev_pointer = read_current_pointer(paths.data_dir)
    assert prev_pointer is not None
    prev_installed = read_installed_modules(paths.data_dir)
    source = resolve_install_source(
        paths.data_dir,
        mirror=options.mirror,
        offline=options.offline,
        default_base_url=inst_deps.default_base_url,
    )
    manifest, raw_manifest = fetch_release_manifest(source, deps=inst_deps)
    closure = resolve_module_closure(manifest, manifest.default_module_names)
    pending_mods = [m for m in closure if not installed_module_dir_exists(paths.data_dir, m, prev_installed)]
    if manifest.runtime_dir_name == prev_pointer.current and not pending_mods:
        write_line(inst_deps.out, f"Already up to date ({prev_pointer.current}).")
        return 0
    if not confirm_vendor_licenses(
        pending_mods,
        data_dir=paths.data_dir,
        runtime_name=manifest.runtime_dir_name,
        accept_flag=options.accept_vendor_licenses,
        deps=inst_deps,
    ):
        return 1

    new_rt_dir = stage_and_install_runtime(manifest, raw_manifest, source, paths.data_dir, deps=inst_deps)
    rt_python = new_rt_dir / "core" / "bin" / "python"
    new_installed, _ = stage_and_install_modules(
        closure,
        source,
        paths.data_dir,
        prev_installed,
        deps=inst_deps,
        runtime_python=rt_python if rt_python.is_file() else None,
    )
    commit = _UpdateCommit(
        manifest=manifest,
        prev_pointer=prev_pointer,
        prev_installed=prev_installed,
        new_installed=new_installed,
        source=source,
    )
    return _commit_and_start_update(paths, env, commit, cmd_deps, inst_deps)


def cmd_update(
    paths: LauncherPaths,
    env: LauncherEnv,
    options: UpdateOptions,
    *,
    cmd_deps: CommandDeps | None = None,
    installer_deps: InstallerDeps | None = None,
) -> int:
    """Update MSRyzen to a newer release, rolling back automatically if startup fails."""
    active_cmd = cmd_deps or CommandDeps()
    active_inst = installer_deps or InstallerDeps(out=active_cmd.out, err=active_cmd.err, home=active_cmd.home)
    try:
        with _acquire_install_lock(paths.data_dir):
            return _perform_update_locked(paths, env, options, active_cmd, active_inst)
    except LauncherError as exc:
        write_line(active_inst.err, f"Update failed: {exc}")
        return 1


def _confirm_purge_state(state_dir: Path, deps: InstallerDeps) -> bool:
    deps.out.write(f"Remove MSRyzen state directory '{state_dir}' (database, configuration, logs)? [y/N]: ")
    deps.out.flush()
    answer = (deps.in_stream.readline() or "").strip().lower()
    if answer in {"y", "yes"}:
        return True
    write_line(deps.err, "State purge not confirmed; uninstall aborted.")
    return False


def _remove_entrypoint_if_ours(entry: Path, deps: InstallerDeps) -> bool:
    ownership = check_entrypoint_ownership(entry)
    if ownership == "missing":
        return True
    if ownership == "foreign":
        write_line(
            deps.err,
            f"Warning: leaving '{entry}' untouched because it is not managed by MSRyzen.",
        )
        return False
    entry.unlink()
    return True


def _purge_state_dirs(paths: LauncherPaths) -> None:
    safe_rmtree(paths.state_dir)
    if paths.run_dir != paths.state_dir / "run":
        safe_rmtree(paths.run_dir)
    if paths.pg_sock_fallback:
        safe_rmtree(paths.pg_sock_dir)


def cmd_uninstall(
    paths: LauncherPaths,
    *,
    purge_state: bool = False,
    cmd_deps: CommandDeps | None = None,
    installer_deps: InstallerDeps | None = None,
) -> int:
    """Uninstall MSRyzen runtimes, modules, and managed entrypoint; optionally purge state dir."""
    active_cmd = cmd_deps or CommandDeps()
    active_inst = installer_deps or InstallerDeps(out=active_cmd.out, err=active_cmd.err, home=active_cmd.home)
    if purge_state and not _confirm_purge_state(paths.state_dir, active_inst):
        return 1

    try:
        if paths.data_dir.is_dir():
            with _acquire_install_lock(paths.data_dir):
                cmd_stop(paths, deps=active_cmd)
                _remove_entrypoint_if_ours(entrypoint_path(active_inst.home), active_inst)
                shutil.rmtree(paths.data_dir)
        else:
            cmd_stop(paths, deps=active_cmd)
            _remove_entrypoint_if_ours(entrypoint_path(active_inst.home), active_inst)
    except (LauncherError, OSError) as exc:
        write_line(active_inst.err, f"Uninstall failed: {exc}")
        return 1

    if purge_state:
        _purge_state_dirs(paths)
        write_line(active_inst.out, f"MSRyzen uninstalled and state directory removed ({paths.state_dir}).")
    else:
        write_line(
            active_inst.out,
            f"MSRyzen uninstalled. State directory ({paths.state_dir}) and user workspaces were preserved.",
        )
    return 0


def _load_active_release(paths: LauncherPaths) -> tuple[GenerationPointer, ReleaseManifest]:
    pointer = read_current_pointer(paths.data_dir)
    assert pointer is not None
    runtime_dir = paths.data_dir / pointer.current
    if not runtime_dir.is_dir():
        raise LauncherError(f"configured runtime directory does not exist: {runtime_dir}")
    manifest = load_release_manifest(runtime_dir / "release.json")
    return pointer, manifest


def _write_restricted_tools_list(paths: LauncherPaths, manifest: ReleaseManifest, deps: InstallerDeps) -> None:
    if not manifest.restricted:
        return
    if manifest.modules:
        write_line(deps.out, "")
    write_line(deps.out, "Restricted tools (import required):")
    for name, spec in sorted(manifest.restricted.items()):
        imported_ver = imported_restricted_version(paths, name)
        status = f"imported ({imported_ver})" if imported_ver is not None else "not imported"
        reqs_label = ",".join(spec.requires) if spec.requires else "-"
        row = (
            f"{name:22s} version={spec.version:18s} status={status:20s} "
            f"acquire={spec.acquire} requires={reqs_label} "
            f"official_url={spec.official_url} license_url={spec.license_url}"
        )
        write_line(deps.out, row)


def cmd_tools_list(paths: LauncherPaths, *, deps: InstallerDeps | None = None) -> int:
    """List tool modules and restricted tools declared in the current release."""
    active = deps or InstallerDeps()
    try:
        _, manifest = _load_active_release(paths)
        installed = read_installed_modules(paths.data_dir)
    except LauncherError as exc:
        write_line(active.err, str(exc))
        return 1
    if not manifest.modules and not manifest.restricted:
        write_line(active.out, "No modules declared in current release.")
        return 0
    for name, spec in sorted(manifest.modules.items()):
        rec = installed.get(name)
        mod_dir = paths.data_dir / "modules" / spec.dir_name
        if rec is not None and rec.digest == spec.digest and mod_dir.is_dir():
            status = "installed"
        elif rec is not None:
            status = f"installed ({rec.digest})"
        else:
            status = "available"
        deps_label = ",".join(spec.depends) if spec.depends else "-"
        lic_label = ",".join(spec.vendor_licenses) if spec.vendor_licenses else "-"
        row = (
            f"{name:22s} version={spec.version:18s} digest={spec.digest} "
            f"status={status:12s} depends={deps_label} vendor_licenses={lic_label}"
        )
        write_line(active.out, row)
    _write_restricted_tools_list(paths, manifest, active)
    return 0


def _perform_tools_install_locked(
    paths: LauncherPaths,
    options: ToolsInstallOptions,
    deps: InstallerDeps,
) -> int:
    pointer, manifest = _load_active_release(paths)
    installed = read_installed_modules(paths.data_dir)
    closure = resolve_module_closure(manifest, (options.module,))
    pending = [spec for spec in closure if not installed_module_dir_exists(paths.data_dir, spec, installed)]
    if not pending:
        write_line(deps.out, f"Module '{options.module}' (and dependencies) already installed.")
        return 0
    if not confirm_vendor_licenses(
        pending,
        data_dir=paths.data_dir,
        runtime_name=pointer.current,
        accept_flag=options.accept_vendor_licenses,
        deps=deps,
    ):
        return 1
    source = resolve_install_source(
        paths.data_dir,
        mirror=options.mirror,
        offline=options.offline,
        default_base_url=deps.default_base_url,
    )
    rt_python = paths.data_dir / pointer.current / "core" / "bin" / "python"
    updated, newly = stage_and_install_modules(
        pending,
        source,
        paths.data_dir,
        installed,
        deps=deps,
        runtime_python=rt_python if rt_python.is_file() else None,
    )
    write_installed_modules(paths.data_dir, updated)
    write_line(deps.out, f"Installed module(s): {', '.join(newly)}")
    return 0


def cmd_tools_install(
    paths: LauncherPaths,
    options: ToolsInstallOptions,
    *,
    deps: InstallerDeps | None = None,
) -> int:
    """Install a tool module and its transitive dependencies from the active release."""
    active = deps or InstallerDeps()
    try:
        with _acquire_install_lock(paths.data_dir):
            return _perform_tools_install_locked(paths, options, active)
    except LauncherError as exc:
        write_line(active.err, f"Tool install failed: {exc}")
        return 1
