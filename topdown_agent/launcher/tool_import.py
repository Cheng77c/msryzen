"""Restricted tool verification, safe unpacking, runtime install, and registration."""
from __future__ import annotations

import fnmatch
import hashlib
import logging
import shutil
import stat
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from topdown_agent.launcher import tools_root as tools_root_mod
from topdown_agent.launcher.config_gen import GENERATED_TOOL_SERVICE_TOML, generate_tool_service_config
from topdown_agent.launcher.generations import (
    INSTALL_LOCK_FILENAME,
    GenerationPointer,
    read_current_pointer,
    read_installed_modules,
    write_installed_modules,
)
from topdown_agent.launcher.installer import (
    InstallerDeps,
    confirm_vendor_licenses,
    installed_module_dir_exists,
    prompt_license_acceptance,
    resolve_install_source,
    stage_and_install_modules,
    write_line,
)
from topdown_agent.launcher.manifest import (
    ReleaseManifest,
    RestrictedToolSpec,
    is_safe_relpath,
    load_release_manifest,
    resolve_module_closure,
    sha256_file,
)
from topdown_agent.launcher.paths import InstallLockError, LauncherError, LauncherPaths, load_current_runtime
from topdown_agent.launcher.state import SupervisorPhase, read_status
from topdown_agent.launcher.tool_import_link import (
    assert_expected_tool,
    copy_dir_safe,
    inspect_link_source,
    is_archive_file,
    is_tar_archive,
    is_zip_archive,
    iter_regular_tree_files,
    iter_tree_files,
    os_error_message,
    unwrap_single_root_dir,
    validate_dir_safe,
    validate_link_dir_safe,
)
from topdown_agent.path_bounds import is_within
from topdown_agent.platform_layer import file_lock, launcher_posix
from topdown_agent.service import tool_settings

logger = logging.getLogger(__name__)

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_REDETECT_TIMEOUT_S = 15.0
_SYNTHETIC_ROOT = Path("/stage")


def _license_summary_for_spec(spec: RestrictedToolSpec, display_name: str) -> str:
    """Derive a human-readable license summary from the pack's license declaration or URL."""
    url_low = (spec.license_url or "").lower()
    if "nesvilab.org" in url_low or "license-academic" in url_low:
        return "University of Michigan academic license — academic/non-commercial use only"
    from topdown_agent.service.specs import TOOL_SPECS

    for tspec in TOOL_SPECS.values():
        pack = getattr(tspec, "pack", None)
        if pack is None or pack.suite_id != spec.name:
            continue
        lic = pack.suite.get("license") if isinstance(pack.suite, Mapping) else None
        if isinstance(lic, Mapping) and lic.get("redistributable") is False:
            return f"{display_name} license — third-party terms apply; redistribution prohibited"
    return "Restricted third-party software license (see license URL)"


@dataclass(frozen=True)
class ToolsImportOptions:
    """Options passed to ``msryzen tools import``."""

    source: str
    mirror: str | None = None
    offline: str | None = None
    accept_license: bool = False
    accept_vendor_licenses: bool = False
    link: bool = False
    expected_tool: str | None = None


@dataclass(frozen=True)
class ImportResult:
    """Outcome of a verified restricted-tool import."""

    tool: str
    version: str
    install_dir: Path
    binary_path: Path
    registered_tools: tuple[str, ...]
    installed_modules: tuple[str, ...]
    reloaded_backend: bool
    linked: bool = False


ReloadBackendFn = Callable[[int, str], bool]


def _expected_binary_globs(restricted_name: str) -> tuple[str, ...]:
    from topdown_agent.service import tool_discovery

    prog = tool_discovery.program(restricted_name)
    return prog.files if prog is not None else ()


def format_restricted_license_prompt(spec: RestrictedToolSpec) -> str:
    """Format the restricted-tool license summary displayed before importing."""
    from topdown_agent.service import tool_discovery

    prog = tool_discovery.program(spec.name)
    display_name = prog.label if prog is not None else spec.name
    summary = _license_summary_for_spec(spec, display_name)
    lines = [
        f"Importing restricted tool: {display_name} {spec.version} ({spec.name})",
        f"  License type: {summary}",
        f"  License URL:  {spec.license_url}",
        f"  Official URL: {spec.official_url}",
        "  Accepting confirms that you hold a valid license for this tool and records",
        "  that confirmation in local tool settings (equivalent to Settings confirmation).",
    ]
    return "\n".join(lines)


def confirm_restricted_license(
    spec: RestrictedToolSpec,
    *,
    accept_flag: bool,
    deps: InstallerDeps,
) -> bool:
    """Display the tool's license summary and require explicit consent or ``--accept-license``."""
    banner = format_restricted_license_prompt(spec)
    return prompt_license_acceptance(
        banner,
        accept_flag=accept_flag,
        flag_name="--accept-license",
        subject=f"License terms for {spec.name} {spec.version}",
        deps=deps,
    )


def _matches_tool_filename(restricted_name: str, filename: str) -> bool:
    globs = _expected_binary_globs(restricted_name)
    if not globs:
        return True
    low = filename.lower()
    return any(fnmatch.fnmatchcase(low, pat.lower()) for pat in globs)


def _format_supported_tools(manifest: ReleaseManifest) -> str:
    if not manifest.restricted:
        return "(none)"
    return ", ".join(f"{name} {spec.version}" for name, spec in sorted(manifest.restricted.items()))


def _validate_zip_member(info: zipfile.ZipInfo, dest_resolved: Path) -> Path | None:
    raw_name = info.filename
    if "\\" in raw_name or raw_name.startswith("/"):
        raise LauncherError(f"unsafe path in archive: {raw_name!r}")
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise LauncherError(f"symlink entry rejected in archive: {raw_name!r}")
    if stat.S_ISFIFO(mode) or stat.S_ISBLK(mode) or stat.S_ISCHR(mode) or stat.S_ISSOCK(mode):
        raise LauncherError(f"unsupported special file in archive: {raw_name!r}")
    cleaned = raw_name.rstrip("/")
    if not cleaned:
        return None
    if not is_safe_relpath(cleaned):
        raise LauncherError(f"unsafe path in archive: {raw_name!r}")
    target = (dest_resolved / cleaned).resolve()
    if not is_within(dest_resolved, target):
        raise LauncherError(f"archive entry escapes destination: {raw_name!r}")
    return target


def _write_zip_entry(zf: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path) -> None:
    if info.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(info, "r") as src_fh, open(target, "wb") as dst_fh:
        shutil.copyfileobj(src_fh, dst_fh, length=1 << 16)
    mode = info.external_attr >> 16
    if mode & 0o111:
        target.chmod(0o755)


def _extract_zip_safe(archive: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            entries = [
                (info, target)
                for info in zf.infolist()
                if (target := _validate_zip_member(info, dest_resolved)) is not None
            ]
            for info, target in entries:
                _write_zip_entry(zf, info, target)
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
        raise LauncherError(f"corrupted or unreadable zip archive {archive.name}: {exc}") from exc
    except OSError as exc:
        raise LauncherError(os_error_message(f"failed to extract {archive.name}", exc)) from exc


def _strip_leading_dot_slash(raw_name: str) -> str:
    cleaned = raw_name
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.rstrip("/")


def _validate_tar_member_strict(member: tarfile.TarInfo, dest_resolved: Path) -> Path | None:
    raw_name = member.name
    if member.issym() or member.islnk():
        raise LauncherError(f"symlink or hardlink entry rejected in archive: {raw_name!r}")
    if member.isdev() or member.isfifo():
        raise LauncherError(f"unsupported special file in archive: {raw_name!r}")
    if raw_name.startswith("/") or "\\" in raw_name:
        raise LauncherError(f"unsafe path in archive: {raw_name!r}")
    cleaned = _strip_leading_dot_slash(raw_name)
    if not cleaned or cleaned == ".":
        return None
    if not is_safe_relpath(cleaned):
        raise LauncherError(f"unsafe path in archive: {raw_name!r}")
    target = (dest_resolved / cleaned).resolve()
    if not is_within(dest_resolved, target):
        raise LauncherError(f"archive entry escapes destination: {raw_name!r}")
    return target


def _write_tar_entry(tf: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> None:
    if member.isdir():
        target.mkdir(parents=True, exist_ok=True)
        return
    if not member.isfile():
        raise LauncherError(f"unsupported tar entry type in archive: {member.name!r}")
    src_fh = tf.extractfile(member)
    if src_fh is None:
        raise LauncherError(f"unreadable tar member: {member.name!r}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with src_fh, open(target, "wb") as dst_fh:
        shutil.copyfileobj(src_fh, dst_fh, length=1 << 16)
    if member.mode & 0o111:
        target.chmod(0o755)


def _extract_tar_safe(archive: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    try:
        with tarfile.open(archive, "r:*") as tf:
            entries = [
                (member, target)
                for member in tf.getmembers()
                if (target := _validate_tar_member_strict(member, dest_resolved)) is not None
            ]
            for member, target in entries:
                _write_tar_entry(tf, member, target)
    except (tarfile.TarError, EOFError) as exc:
        raise LauncherError(f"corrupted or unreadable tar archive {archive.name}: {exc}") from exc
    except OSError as exc:
        raise LauncherError(os_error_message(f"failed to extract {archive.name}", exc)) from exc


def _matches_any_restricted_glob(filename: str, manifest: ReleaseManifest) -> bool:
    return any(_matches_tool_filename(name, filename) for name in manifest.restricted)


def _assert_filename_matches(filename: str, spec: RestrictedToolSpec) -> None:
    if not _matches_tool_filename(spec.name, filename):
        globs = ", ".join(_expected_binary_globs(spec.name))
        raise LauncherError(
            f"file {filename!r} matches sha256 of restricted tool {spec.name!r} "
            f"({spec.version}), but its filename does not match expected pattern ({globs})"
        )


def _find_verified_binary_in_tree(
    tree_root: Path,
    manifest: ReleaseManifest,
    sha_map: Mapping[str, RestrictedToolSpec],
) -> tuple[RestrictedToolSpec, Path]:
    matches: dict[str, tuple[RestrictedToolSpec, Path]] = {}
    for file_path in iter_tree_files(tree_root):
        if not _matches_any_restricted_glob(file_path.name, manifest):
            continue
        spec = sha_map.get(sha256_file(file_path))
        if spec is None:
            continue
        _assert_filename_matches(file_path.name, spec)
        matches.setdefault(spec.name, (spec, file_path.relative_to(tree_root)))
    return _select_single_match(matches, manifest)


def _find_binary_for_spec(tree_root: Path, spec: RestrictedToolSpec) -> Path:
    for file_path in iter_tree_files(tree_root):
        if _matches_tool_filename(spec.name, file_path.name):
            return file_path.relative_to(tree_root)
    globs = ", ".join(_expected_binary_globs(spec.name))
    raise LauncherError(
        f"archive matched {spec.name} {spec.version} by sha256, but contains no program matching ({globs})"
    )


def _extract_archive_to_payload(source: Path, payload_dir: Path) -> Path:
    if is_zip_archive(source):
        _extract_zip_safe(source, payload_dir)
    else:
        _extract_tar_safe(source, payload_dir)
    return unwrap_single_root_dir(payload_dir)


def _stage_file_source(
    source: Path,
    manifest: ReleaseManifest,
    sha_map: Mapping[str, RestrictedToolSpec],
    payload_dir: Path,
) -> tuple[RestrictedToolSpec, Path, Path]:
    file_sha = sha256_file(source)
    direct = sha_map.get(file_sha)
    if direct is not None:
        if is_archive_file(source):
            root = _extract_archive_to_payload(source, payload_dir)
            return direct, root, _find_binary_for_spec(root, direct)
        _assert_filename_matches(source.name, direct)
        payload_dir.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(source, payload_dir / source.name)
        except OSError as exc:
            raise LauncherError(os_error_message(f"failed to copy {source.name}", exc)) from exc
        return direct, payload_dir, Path(source.name)

    if is_archive_file(source):
        root = _extract_archive_to_payload(source, payload_dir)
        spec, rel_bin = _find_verified_binary_in_tree(root, manifest, sha_map)
        return spec, root, rel_bin

    raise LauncherError(
        f"unsupported or unrecognized file {source.name!r} (sha256={file_sha}). "
        f"Supported restricted tools: {_format_supported_tools(manifest)}"
    )


def _identify_and_stage(
    source: Path, manifest: ReleaseManifest, stage_dir: Path,
) -> tuple[RestrictedToolSpec, Path, Path]:
    sha_map = {sha: spec for spec in manifest.restricted.values() for sha in spec.accepted_sha256}
    payload_dir = stage_dir / "payload"
    if source.is_dir():
        copy_dir_safe(source, payload_dir)
        root = unwrap_single_root_dir(payload_dir)
        spec, rel_bin = _find_verified_binary_in_tree(root, manifest, sha_map)
        return spec, root, rel_bin
    if source.is_file():
        return _stage_file_source(source, manifest, sha_map, payload_dir)
    raise LauncherError(f"import source must be a regular file or directory: {source}")


def _ensure_executable_if_native(binary: Path) -> None:
    if binary.suffix.lower() in {".jar", ".dll"}:
        return
    mode = binary.stat().st_mode
    if not (mode & stat.S_IXUSR):
        binary.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _commit_unpacked_tool(
    data_dir: Path, spec: RestrictedToolSpec, payload_root: Path, rel_binary: Path,
) -> tuple[Path, Path]:
    tools_root = tools_root_mod.primary_tools_dir(data_dir)
    tools_root.mkdir(parents=True, exist_ok=True)
    final_dir = tools_root / spec.dir_name
    final_binary = final_dir / rel_binary
    if final_dir.is_dir() and final_binary.is_file():
        if sha256_file(final_binary) in spec.accepted_sha256:
            _ensure_executable_if_native(final_binary)
            return final_dir, final_binary
        backup = Path(tempfile.mkdtemp(prefix=".import-backup.", dir=tools_root))
        backup.rmdir()
        final_dir.rename(backup)
        try:
            payload_root.rename(final_dir)
        except OSError as exc:
            backup.rename(final_dir)
            raise LauncherError(os_error_message(f"failed to replace {final_dir}", exc)) from exc
        shutil.rmtree(backup, ignore_errors=True)
    else:
        try:
            payload_root.rename(final_dir)
        except OSError as exc:
            raise LauncherError(os_error_message(f"failed to commit {final_dir}", exc)) from exc
    _ensure_executable_if_native(final_binary)
    return final_dir, final_binary


def _ensure_required_modules(
    paths: LauncherPaths, pointer: GenerationPointer, manifest: ReleaseManifest,
    spec: RestrictedToolSpec, options: ToolsImportOptions, deps: InstallerDeps,
) -> tuple[str, ...]:
    if not spec.requires:
        return ()
    installed = read_installed_modules(paths.data_dir)
    closure = resolve_module_closure(manifest, spec.requires)
    pending = [mod for mod in closure if not installed_module_dir_exists(paths.data_dir, mod, installed)]
    if not pending:
        return ()
    if not confirm_vendor_licenses(
        pending, data_dir=paths.data_dir, runtime_name=pointer.current,
        accept_flag=options.accept_vendor_licenses, deps=deps,
    ):
        raise LauncherError("required runtime module vendor licenses were not accepted")
    source = resolve_install_source(
        paths.data_dir, mirror=options.mirror, offline=options.offline, default_base_url=deps.default_base_url,
    )
    rt_python = paths.data_dir / pointer.current / "core" / "bin" / "python"
    updated, newly = stage_and_install_modules(
        pending, source, paths.data_dir, installed, deps=deps,
        runtime_python=rt_python if rt_python.is_file() else None,
    )
    write_installed_modules(paths.data_dir, updated)
    return newly


def _bound_registered_names(restricted_name: str) -> tuple[str, ...]:
    from topdown_agent.service import tool_supply

    names = tool_supply.bound_tools(restricted_name)
    return tuple(names) if names else (restricted_name,)


def _register_in_tool_settings(
    paths: LauncherPaths, spec: RestrictedToolSpec, binary_path: Path,
) -> tuple[str, ...]:
    from topdown_agent.service import tool_supply

    state_reg = paths.state_dir / "registry"
    registered = _bound_registered_names(spec.name)
    for name in registered:
        tool_settings.set_path(name, str(binary_path), root=state_reg)
        if name in tool_supply.LICENSED:
            tool_settings.set_license(name, True, root=state_reg)
    return registered


def _post_redetect(backend_port: int, token: str) -> bool:
    req = urllib.request.Request(
        f"http://127.0.0.1:{backend_port}/api/tools/redetect",
        data=b"",
        headers={"X-Topdown-Token": token, "Host": f"127.0.0.1:{backend_port}"},
        method="POST",
    )
    try:
        with _NO_PROXY_OPENER.open(req, timeout=_REDETECT_TIMEOUT_S) as resp:
            return 200 <= getattr(resp, "status", 0) < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _refresh_running_backend(paths: LauncherPaths, reload_fn: ReloadBackendFn) -> bool:
    if (paths.run_dir / GENERATED_TOOL_SERVICE_TOML).exists() or paths.status_file.is_file():
        generate_tool_service_config(load_current_runtime(paths.data_dir), paths)
    status = read_status(paths.status_file)
    if status is None or status.phase is not SupervisorPhase.RUNNING:
        return False
    if not launcher_posix.is_instance_locked(paths.lock_file):
        return False
    try:
        token = paths.token_file.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    return bool(token) and reload_fn(status.ports.backend, token)


def imported_restricted_version(paths: LauncherPaths, restricted_name: str) -> str | None:
    """Return the active imported version for ``restricted_name``, or ``None`` if not imported."""
    state_reg = paths.state_dir / "registry"
    saved = tool_settings.read_paths(state_reg)
    tools_root = paths.tools_dir.resolve()
    prefix = f"{restricted_name}-"
    for reg_name in _bound_registered_names(restricted_name):
        raw = saved.get(reg_name)
        if not raw:
            continue
        candidate = Path(raw)
        if not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if is_within(tools_root, resolved):
            top = resolved.relative_to(tools_root).parts[0]
            if top.startswith(prefix) and len(top) > len(prefix):
                return top[len(prefix) :]
        return "custom"
    return None


def _load_active_release(paths: LauncherPaths) -> tuple[GenerationPointer, ReleaseManifest]:
    pointer = read_current_pointer(paths.data_dir)
    assert pointer is not None
    runtime_dir = paths.data_dir / pointer.current
    if not runtime_dir.is_dir():
        raise LauncherError(f"configured runtime directory does not exist: {runtime_dir}")
    return pointer, load_release_manifest(runtime_dir / "release.json")


def import_restricted_tool(
    paths: LauncherPaths,
    options: ToolsImportOptions,
    *,
    deps: InstallerDeps | None = None,
    reload_backend_fn: ReloadBackendFn | None = None,
) -> ImportResult:
    """Verify, unpack (or link in place), install runtime modules for, and register a restricted tool."""
    active = deps or InstallerDeps()
    reload_fn = reload_backend_fn or _post_redetect
    source_raw = Path(options.source)
    if options.link:
        inspect_link_source(source_raw)
        source_arg = source_raw
    else:
        if not source_raw.exists():
            raise LauncherError(f"import source does not exist: {source_raw}")
        source_arg = source_raw.resolve()

    paths.data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = paths.data_dir / INSTALL_LOCK_FILENAME
    try:
        with file_lock.exclusive(lock_path, timeout=0.0):
            if options.link:
                return _link_locked(paths, source_arg, options, active, reload_fn)
            return _import_locked(paths, source_arg, options, active, reload_fn)
    except file_lock.LockTimeout as exc:
        raise InstallLockError(f"another install or import is already in progress ({lock_path})") from exc


def _sha256_stream(stream: IO[bytes]) -> str:
    hasher = hashlib.sha256()
    while chunk := stream.read(1 << 20):
        hasher.update(chunk)
    return hasher.hexdigest()


def _record_matched_member(
    filename: str, digest: str,
    sha_map: Mapping[str, RestrictedToolSpec], matches: dict[str, RestrictedToolSpec],
) -> None:
    spec = sha_map.get(digest)
    if spec is not None:
        _assert_filename_matches(filename, spec)
        matches.setdefault(spec.name, spec)


def _select_single_match[T](matches: Mapping[str, T], manifest: ReleaseManifest) -> T:
    if not matches:
        raise LauncherError(
            "unrecognized tool archive or directory (no file matched any whitelisted sha256). "
            f"Supported restricted tools: {_format_supported_tools(manifest)}"
        )
    if len(matches) > 1:
        names = ", ".join(sorted(matches))
        raise LauncherError(f"ambiguous import source matches multiple restricted tools: {names}")
    return next(iter(matches.values()))


def _hash_zip_member(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, filename: str,
    sha_map: Mapping[str, RestrictedToolSpec], matches: dict[str, RestrictedToolSpec],
) -> None:
    with zf.open(info, "r") as fh:
        _record_matched_member(filename, _sha256_stream(fh), sha_map, matches)


def _identify_zip_in_memory(
    archive: Path, manifest: ReleaseManifest, sha_map: Mapping[str, RestrictedToolSpec],
) -> RestrictedToolSpec:
    matches: dict[str, RestrictedToolSpec] = {}
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            entries = [
                (info, target.name)
                for info in zf.infolist()
                if (target := _validate_zip_member(info, _SYNTHETIC_ROOT)) is not None
                and not info.is_dir() and _matches_any_restricted_glob(target.name, manifest)
            ]
            for info, filename in entries:
                _hash_zip_member(zf, info, filename, sha_map, matches)
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
        raise LauncherError(f"corrupted or unreadable zip archive {archive.name}: {exc}") from exc
    except OSError as exc:
        raise LauncherError(os_error_message(f"failed to read {archive.name}", exc)) from exc
    return _select_single_match(matches, manifest)


def _hash_tar_member(
    tf: tarfile.TarFile, member: tarfile.TarInfo, filename: str,
    sha_map: Mapping[str, RestrictedToolSpec], matches: dict[str, RestrictedToolSpec],
) -> None:
    fh = tf.extractfile(member)
    if fh is None:
        raise LauncherError(f"unreadable tar member: {member.name!r}")
    with fh:
        _record_matched_member(filename, _sha256_stream(fh), sha_map, matches)


def _identify_tar_in_memory(
    archive: Path, manifest: ReleaseManifest, sha_map: Mapping[str, RestrictedToolSpec],
) -> RestrictedToolSpec:
    matches: dict[str, RestrictedToolSpec] = {}
    try:
        with tarfile.open(archive, "r:*") as tf:
            entries = [
                (member, target.name)
                for member in tf.getmembers()
                if (target := _validate_tar_member_strict(member, _SYNTHETIC_ROOT)) is not None
                and member.isfile() and _matches_any_restricted_glob(target.name, manifest)
            ]
            for member, filename in entries:
                _hash_tar_member(tf, member, filename, sha_map, matches)
    except (tarfile.TarError, EOFError) as exc:
        raise LauncherError(f"corrupted or unreadable tar archive {archive.name}: {exc}") from exc
    except OSError as exc:
        raise LauncherError(os_error_message(f"failed to read {archive.name}", exc)) from exc
    return _select_single_match(matches, manifest)


def _identify_source_without_copy(source: Path, manifest: ReleaseManifest) -> RestrictedToolSpec:
    sha_map = {sha: spec for spec in manifest.restricted.values() for sha in spec.accepted_sha256}
    if source.is_dir():
        validate_dir_safe(source)
        return _find_verified_binary_in_tree(source, manifest, sha_map)[0]
    if not source.is_file():
        raise LauncherError(f"import source must be a regular file or directory: {source}")
    file_sha = sha256_file(source)
    direct = sha_map.get(file_sha)
    if direct is not None:
        if not is_archive_file(source):
            _assert_filename_matches(source.name, direct)
        return direct
    if is_zip_archive(source):
        return _identify_zip_in_memory(source, manifest, sha_map)
    if is_tar_archive(source):
        return _identify_tar_in_memory(source, manifest, sha_map)
    raise LauncherError(
        f"unsupported or unrecognized file {source.name!r} (sha256={file_sha}). "
        f"Supported restricted tools: {_format_supported_tools(manifest)}"
    )


def _identify_link_target(
    source_raw: Path,
    manifest: ReleaseManifest,
) -> tuple[RestrictedToolSpec, Path, Path]:
    kind = inspect_link_source(source_raw)
    sha_map = {sha: spec for spec in manifest.restricted.values() for sha in spec.accepted_sha256}
    if kind == "file":
        file_sha = sha256_file(source_raw)
        spec = sha_map.get(file_sha)
        if spec is None:
            raise LauncherError(
                f"unsupported or unrecognized file {source_raw.name!r} (sha256={file_sha}). "
                f"Supported restricted tools: {_format_supported_tools(manifest)}"
            )
        _assert_filename_matches(source_raw.name, spec)
        resolved = source_raw.resolve()
        return spec, resolved.parent, resolved
    dir_resolved = source_raw.resolve()
    validate_link_dir_safe(dir_resolved)
    matches: dict[str, tuple[RestrictedToolSpec, Path]] = {}
    for file_path in iter_regular_tree_files(dir_resolved):
        if not _matches_any_restricted_glob(file_path.name, manifest):
            continue
        spec = sha_map.get(sha256_file(file_path))
        if spec is None:
            continue
        _assert_filename_matches(file_path.name, spec)
        matches.setdefault(spec.name, (spec, file_path.relative_to(dir_resolved)))
    spec, rel_bin = _select_single_match(matches, manifest)
    return spec, dir_resolved, (dir_resolved / rel_bin).resolve()


def _link_locked(
    paths: LauncherPaths,
    source_raw: Path,
    options: ToolsImportOptions,
    deps: InstallerDeps,
    reload_fn: ReloadBackendFn,
) -> ImportResult:
    pointer, manifest = _load_active_release(paths)
    if not manifest.restricted:
        raise LauncherError("current release declares no restricted tools for import")
    spec, install_dir, binary_path = _identify_link_target(source_raw, manifest)
    assert_expected_tool(spec, options.expected_tool)
    if not confirm_restricted_license(spec, accept_flag=options.accept_license, deps=deps):
        raise LauncherError(f"license for {spec.name} ({spec.version}) was not accepted")
    installed_mods = _ensure_required_modules(paths, pointer, manifest, spec, options, deps)
    registered = _register_in_tool_settings(paths, spec, binary_path)
    reloaded = _refresh_running_backend(paths, reload_fn)
    return ImportResult(
        tool=spec.name,
        version=spec.version,
        install_dir=install_dir,
        binary_path=binary_path,
        registered_tools=registered,
        installed_modules=installed_mods,
        reloaded_backend=reloaded,
        linked=True,
    )


def _import_locked(
    paths: LauncherPaths,
    source: Path,
    options: ToolsImportOptions,
    deps: InstallerDeps,
    reload_fn: ReloadBackendFn,
) -> ImportResult:
    pointer, manifest = _load_active_release(paths)
    if not manifest.restricted:
        raise LauncherError("current release declares no restricted tools for import")
    identified = _identify_source_without_copy(source, manifest)
    assert_expected_tool(identified, options.expected_tool)
    if not confirm_restricted_license(identified, accept_flag=options.accept_license, deps=deps):
        raise LauncherError(f"license for {identified.name} ({identified.version}) was not accepted")

    stage_dir = Path(tempfile.mkdtemp(prefix=".import-stage.", dir=paths.data_dir))
    try:
        spec, payload_root, rel_binary = _identify_and_stage(source, manifest, stage_dir)
        assert_expected_tool(spec, options.expected_tool)
        installed_mods = _ensure_required_modules(paths, pointer, manifest, spec, options, deps)
        final_dir, final_binary = _commit_unpacked_tool(paths.data_dir, spec, payload_root, rel_binary)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    registered = _register_in_tool_settings(paths, spec, final_binary)
    reloaded = _refresh_running_backend(paths, reload_fn)
    return ImportResult(
        tool=spec.name,
        version=spec.version,
        install_dir=final_dir,
        binary_path=final_binary,
        registered_tools=registered,
        installed_modules=installed_mods,
        reloaded_backend=reloaded,
        linked=False,
    )


def cmd_tools_import(
    paths: LauncherPaths,
    options: ToolsImportOptions,
    *,
    deps: InstallerDeps | None = None,
    reload_backend_fn: ReloadBackendFn | None = None,
) -> int:
    """CLI handler for ``msryzen tools import <file-or-dir>``."""
    active = deps or InstallerDeps()
    try:
        result = import_restricted_tool(paths, options, deps=active, reload_backend_fn=reload_backend_fn)
    except LauncherError as exc:
        write_line(active.err, f"Tool import failed: {exc}")
        return 1
    mods_note = (
        f"; installed runtime module(s): {', '.join(result.installed_modules)}"
        if result.installed_modules
        else ""
    )
    reload_note = "; reloaded running backend" if result.reloaded_backend else ""
    verb = "Linked" if result.linked else "Imported"
    prep = "at" if result.linked else "into"
    write_line(
        active.out,
        f"{verb} {result.tool} {result.version} {prep} {result.install_dir} "
        f"(registered {', '.join(result.registered_tools)}){mods_note}{reload_note}.",
    )
    return 0
