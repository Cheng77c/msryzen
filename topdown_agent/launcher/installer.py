"""Payload fetching, safe extraction, conda-unpack relocation, and staging helpers."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from topdown_agent.common.atomic import write_json_atomic
from topdown_agent.launcher.generations import (
    InstalledModule,
    InstallSource,
    read_current_pointer,
    read_install_source,
)
from topdown_agent.launcher.manifest import (
    DEFAULT_RELEASE_BASE_URL,
    ArchiveSpec,
    ModuleSpec,
    ReleaseManifest,
    format_vendor_license_prompt,
    is_safe_relpath,
    modules_requiring_vendor_acceptance,
    parse_release_manifest,
    validate_safe_relpath,
    verify_archive_file,
    verify_files_sha256,
)
from topdown_agent.launcher.paths import LauncherError
from topdown_agent.path_bounds import is_within

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DOWNLOAD_CHUNK_BYTES = 1 << 16
_DOWNLOAD_TIMEOUT_S = 120.0
_CONDA_UNPACK_TIMEOUT_S = 300.0
_CONDA_ENV_SUBDIRS = ("core", "viewer-env")


def _default_urlopen(url: str, timeout: float) -> Any:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in _LOOPBACK_HOSTS:
        return _NO_PROXY_OPENER.open(url, timeout=timeout)
    return urllib.request.urlopen(url, timeout=timeout)


def _default_is_tty() -> bool:
    return bool(getattr(sys.stdin, "isatty", lambda: False)())


def run_conda_unpack(env_dir: Path, *, home: Path | None = None, python_bin: Path | None = None) -> None:
    """Run ``<python> -B <env>/bin/conda-unpack`` when present in ``env_dir``."""
    unpack_script = env_dir / "bin" / "conda-unpack"
    if not unpack_script.is_file():
        return
    py_bin = python_bin if python_bin is not None else (env_dir / "bin" / "python")
    if not py_bin.is_file():
        raise LauncherError(f"missing python interpreter for conda-unpack: {py_bin}")
    user_home = Path.home() if home is None else home
    clean_env = {
        "PATH": f"{env_dir / 'bin'}:/usr/bin:/bin",
        "HOME": str(user_home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        proc = subprocess.run(
            [str(py_bin), "-B", str(unpack_script)],
            cwd=str(env_dir),
            env=clean_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_CONDA_UNPACK_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise LauncherError(f"conda-unpack failed for {env_dir}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:400]
        raise LauncherError(f"conda-unpack failed for {env_dir} (exit {proc.returncode}): {detail}")


@dataclass(frozen=True)
class InstallerDeps:
    """Injectable I/O and process helpers for installer/updater operations."""

    out: TextIO = field(default_factory=lambda: sys.stdout)
    err: TextIO = field(default_factory=lambda: sys.stderr)
    in_stream: TextIO = field(default_factory=lambda: sys.stdin)
    is_tty: Callable[[], bool] = _default_is_tty
    urlopen_fn: Callable[[str, float], Any] = _default_urlopen
    conda_unpack_fn: Callable[[Path], None] = run_conda_unpack
    home: Path | None = None
    default_base_url: str = DEFAULT_RELEASE_BASE_URL


def resolve_install_source(
    data_dir: Path,
    *,
    mirror: str | None = None,
    offline: str | None = None,
    default_base_url: str = DEFAULT_RELEASE_BASE_URL,
) -> InstallSource:
    """Resolve effective release source from CLI overrides, saved source, or build-time default."""
    if mirror and offline:
        raise LauncherError("cannot specify both --mirror and --offline")
    if offline:
        return InstallSource(base_url=None, offline_dir=str(Path(offline).resolve()))
    if mirror:
        return InstallSource(base_url=mirror.rstrip("/"), offline_dir=None)
    saved = read_install_source(data_dir)
    if saved is not None and (saved.offline_dir or saved.base_url):
        return saved
    return InstallSource(base_url=default_base_url.rstrip("/"), offline_dir=None)


def _fetch_offline(offline_dir: Path, rel_file: str, dest: Path) -> None:
    if not offline_dir.is_dir():
        raise LauncherError(f"offline release directory does not exist: {offline_dir}")
    src = offline_dir / rel_file
    if not is_within(offline_dir, src):
        raise LauncherError(f"unsafe offline path outside release directory: {rel_file!r}")
    if not src.is_file():
        raise LauncherError(f"missing file in offline directory: {rel_file}")
    try:
        shutil.copy2(src, dest)
    except OSError as exc:
        raise LauncherError(f"failed to copy {rel_file}: {exc}") from exc


def _fetch_http(base_url: str, rel_file: str, dest: Path, deps: InstallerDeps) -> None:
    encoded = urllib.parse.quote(rel_file, safe="/")
    url = f"{base_url.rstrip('/')}/{encoded}"
    try:
        with deps.urlopen_fn(url, _DOWNLOAD_TIMEOUT_S) as resp, open(dest, "wb") as out_fh:
            for chunk in iter(lambda: resp.read(_DOWNLOAD_CHUNK_BYTES), b""):
                out_fh.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LauncherError(f"failed to download {url}: {exc}") from exc


def fetch_file(source: InstallSource, rel_file: str, dest: Path, *, deps: InstallerDeps) -> None:
    """Fetch a manifest-declared relative file into ``dest`` from offline dir or HTTP(S) mirror."""
    safe_rel = validate_safe_relpath(rel_file, "file")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.offline_dir is not None:
        _fetch_offline(Path(source.offline_dir), safe_rel, dest)
        return
    if source.base_url is not None:
        _fetch_http(source.base_url, safe_rel, dest, deps)
        return
    raise LauncherError("no release source configured (missing base_url and offline_dir)")


def fetch_release_manifest(
    source: InstallSource,
    *,
    deps: InstallerDeps,
) -> tuple[ReleaseManifest, dict[str, Any]]:
    """Fetch, decode, and validate ``release.json`` from ``source``."""
    with tempfile.TemporaryDirectory(prefix="msryzen-manifest-") as tmp_dir:
        target = Path(tmp_dir) / "release.json"
        fetch_file(source, "release.json", target, deps=deps)
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LauncherError(f"invalid release.json: {exc}") from exc
    return parse_release_manifest(raw), raw


def _validate_tar_member(member: tarfile.TarInfo) -> None:
    name = member.name.lstrip("./")
    if member.name.startswith("/") or (name and not is_safe_relpath(name)):
        raise LauncherError(f"unsafe path in archive: {member.name!r}")
    if member.isdev() or member.isfifo():
        raise LauncherError(f"unsupported special file in archive: {member.name!r}")


def extract_tar_gz_safe(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a ``.tar.gz`` archive into ``dest_dir``, rejecting traversal and escapes."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive_path, "r:gz") as tar:
            members = tar.getmembers()
            for member in members:
                _validate_tar_member(member)
            tar.extractall(dest_dir, members=members, filter="tar")
    except (tarfile.TarError, OSError) as exc:
        raise LauncherError(f"failed to extract {archive_path.name}: {exc}") from exc


def prompt_license_acceptance(
    banner: str,
    *,
    accept_flag: bool,
    flag_name: str,
    subject: str,
    deps: InstallerDeps,
) -> bool:
    """Display license details and require interactive ``y/N`` acceptance or ``accept_flag``."""
    deps.out.write(f"{banner}\n")
    deps.out.flush()
    if accept_flag:
        deps.out.write(f"{subject} accepted via {flag_name}.\n")
        deps.out.flush()
        return True
    if not deps.is_tty():
        deps.err.write(
            f"Refusing to proceed without accepting {subject.lower()} in non-interactive mode. "
            f"Re-run with {flag_name} to accept.\n"
        )
        deps.err.flush()
        return False
    deps.out.write(f"Do you accept {subject.lower()}? [y/N]: ")
    deps.out.flush()
    answer = (deps.in_stream.readline() or "").strip().lower()
    if answer in {"y", "yes"}:
        return True
    deps.err.write(f"{subject} were not accepted; aborting.\n")
    deps.err.flush()
    return False


def confirm_vendor_licenses(
    modules: Sequence[ModuleSpec],
    *,
    data_dir: Path,
    runtime_name: str,
    accept_flag: bool,
    deps: InstallerDeps,
) -> bool:
    """Display vendor license details and require interactive acceptance or ``accept_flag``."""
    needed = modules_requiring_vendor_acceptance(modules)
    if not needed:
        return True
    banner = format_vendor_license_prompt(needed, data_dir=data_dir, runtime_name=runtime_name)
    return prompt_license_acceptance(
        banner,
        accept_flag=accept_flag,
        flag_name="--accept-vendor-licenses",
        subject="Vendor licenses",
        deps=deps,
    )


def _archive_target_subdir(archive_file: str) -> str | None:
    if archive_file.endswith(".tar.gz"):
        stem = archive_file[: -len(".tar.gz")]
        if not stem or "/" in stem:
            raise LauncherError(f"invalid runtime archive name: {archive_file!r}")
        return stem
    return None


def _can_reuse_runtime(runtime_dir: Path) -> bool:
    if not (runtime_dir / "release.json").is_file():
        return False
    try:
        return verify_files_sha256(runtime_dir).ok
    except LauncherError:
        return False


def _stage_sibling_runtime_metadata(
    manifest: ReleaseManifest,
    source: InstallSource,
    rt_stage: Path,
    deps: InstallerDeps,
) -> None:
    bundle_dst = rt_stage / "bundle.json"
    if not bundle_dst.is_file():
        fetch_file(source, "bundle.json", bundle_dst, deps=deps)
        try:
            bundle_doc = json.loads(bundle_dst.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LauncherError(f"invalid sibling bundle.json: {exc}") from exc
        if not isinstance(bundle_doc, dict) or bundle_doc.get("digest") != manifest.runtime.digest:
            raise LauncherError("bundle.json digest does not match release.json runtime.digest")
    sha_dst = rt_stage / "files.sha256"
    if not sha_dst.is_file():
        fetch_file(source, "files.sha256", sha_dst, deps=deps)


def _verify_and_stage_runtime_files(
    manifest: ReleaseManifest,
    source: InstallSource,
    stage_dir: Path,
    deps: InstallerDeps,
) -> Path:
    dl_dir = stage_dir / "downloads"
    rt_stage = stage_dir / "runtime"
    rt_stage.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[ArchiveSpec, Path]] = []
    for spec in manifest.runtime.archives:
        local_file = dl_dir / spec.file
        fetch_file(source, spec.file, local_file, deps=deps)
        verify_archive_file(local_file, spec)
        staged.append((spec, local_file))
    for spec, local_file in staged:
        subdir = _archive_target_subdir(spec.file)
        if subdir is not None:
            extract_tar_gz_safe(local_file, rt_stage / subdir)
        else:
            dest = rt_stage / spec.file
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_file, dest)
    _stage_sibling_runtime_metadata(manifest, source, rt_stage, deps)
    return rt_stage


def _relocate_and_verify_runtime(final_dir: Path, deps: InstallerDeps) -> None:
    for subdir in _CONDA_ENV_SUBDIRS:
        env_dir = final_dir / subdir
        if env_dir.is_dir():
            deps.conda_unpack_fn(env_dir)
    report = verify_files_sha256(final_dir)
    if not report.ok:
        bad = (*report.missing, *report.changed)[:5]
        raise LauncherError(
            f"files.sha256 verification failed for {final_dir.name}: "
            f"missing={len(report.missing)} changed={len(report.changed)} ({', '.join(bad)})"
        )


def _remove_unreferenced_dir(data_dir: Path, target_dir: Path) -> None:
    if not target_dir.exists():
        return
    pointer = read_current_pointer(data_dir, missing_ok=True)
    protected = {pointer.current, pointer.previous} if pointer is not None else set()
    if target_dir.name in protected:
        raise LauncherError(f"refusing to overwrite active runtime directory: {target_dir}")
    shutil.rmtree(target_dir)


def stage_and_install_runtime(
    manifest: ReleaseManifest,
    raw_manifest: Mapping[str, Any],
    source: InstallSource,
    data_dir: Path,
    *,
    deps: InstallerDeps,
) -> Path:
    """Download, verify, unpack, relocate, and verify a runtime generation under ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    final_dir = data_dir / manifest.runtime_dir_name
    if final_dir.is_dir() and _can_reuse_runtime(final_dir):
        return final_dir
    _remove_unreferenced_dir(data_dir, final_dir)

    stage_dir = Path(tempfile.mkdtemp(prefix=".update-stage.", dir=data_dir))
    moved_final = False
    try:
        rt_stage = _verify_and_stage_runtime_files(manifest, source, stage_dir, deps)
        rt_stage.rename(final_dir)
        moved_final = True
        _relocate_and_verify_runtime(final_dir, deps)
        write_json_atomic(final_dir / "release.json", dict(raw_manifest))
        return final_dir
    except BaseException:
        if moved_final and final_dir.exists():
            shutil.rmtree(final_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _is_module_installed(data_dir: Path, spec: ModuleSpec, installed: Mapping[str, InstalledModule]) -> bool:
    rec = installed.get(spec.name)
    mod_dir = data_dir / "modules" / spec.dir_name
    return rec is not None and rec.digest == spec.digest and mod_dir.is_dir()


def _module_conda_env_dirs(mod_dir: Path) -> tuple[Path, ...]:
    manifest_file = mod_dir / "manifest.json"
    if not manifest_file.is_file():
        return ()
    try:
        doc = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return ()
    if not isinstance(doc, dict):
        return ()
    raw_envs = doc.get("conda_envs")
    if not isinstance(raw_envs, list):
        return ()
    env_dirs: list[Path] = []
    for item in raw_envs:
        if not isinstance(item, str) or not is_safe_relpath(item):
            raise LauncherError(f"unsafe conda_envs entry in {manifest_file}: {item!r}")
        env_dirs.append(mod_dir / item)
    return tuple(env_dirs)


def _relocate_module_envs(mod_dir: Path, runtime_python: Path | None, deps: InstallerDeps) -> None:
    targets: list[Path] = list(_module_conda_env_dirs(mod_dir))
    if (mod_dir / "bin" / "conda-unpack").is_file() and mod_dir not in targets:
        targets.append(mod_dir)
    for env_dir in targets:
        if deps.conda_unpack_fn is run_conda_unpack:
            run_conda_unpack(env_dir, home=deps.home, python_bin=runtime_python)
        else:
            deps.conda_unpack_fn(env_dir)


def _install_one_module(
    spec: ModuleSpec,
    source: InstallSource,
    data_dir: Path,
    stage_dir: Path,
    deps: InstallerDeps,
    runtime_python: Path | None,
) -> None:
    modules_root = data_dir / "modules"
    modules_root.mkdir(parents=True, exist_ok=True)
    final_dir = modules_root / spec.dir_name
    if final_dir.is_dir():
        return
    archive_local = stage_dir / "downloads" / spec.payload.file
    fetch_file(source, spec.payload.file, archive_local, deps=deps)
    verify_archive_file(archive_local, spec.payload)
    mod_stage = stage_dir / "modules" / spec.dir_name
    extract_tar_gz_safe(archive_local, mod_stage)
    moved = False
    try:
        mod_stage.rename(final_dir)
        moved = True
        _relocate_module_envs(final_dir, runtime_python, deps)
    except BaseException:
        if moved and final_dir.exists():
            shutil.rmtree(final_dir, ignore_errors=True)
        raise


def stage_and_install_modules(
    modules: Sequence[ModuleSpec],
    source: InstallSource,
    data_dir: Path,
    installed: Mapping[str, InstalledModule],
    *,
    deps: InstallerDeps,
    runtime_python: Path | None = None,
) -> tuple[dict[str, InstalledModule], tuple[str, ...]]:
    """Install any modules not already present at the matching digest and return updated registry."""
    updated = dict(installed)
    newly_installed: list[str] = []
    pending = [spec for spec in modules if not _is_module_installed(data_dir, spec, installed)]
    if not pending:
        return updated, ()

    data_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".update-stage.", dir=data_dir))
    try:
        for spec in pending:
            _install_one_module(spec, source, data_dir, stage_dir, deps, runtime_python)
            updated[spec.name] = InstalledModule(digest=spec.digest, version=spec.version)
            newly_installed.append(spec.name)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    return updated, tuple(newly_installed)


def installed_module_dir_exists(data_dir: Path, spec: ModuleSpec, installed: Mapping[str, InstalledModule]) -> bool:
    """Return True when ``spec`` is recorded in ``installed`` at matching digest and present on disk."""
    return _is_module_installed(data_dir, spec, installed)


def write_line(stream: TextIO, text: str) -> None:
    """Write a single line to ``stream`` and flush."""
    stream.write(f"{text}\n")
    stream.flush()


def safe_rmtree(path: Path) -> None:
    """Remove a directory tree when it exists as a directory (never following a symlink root)."""
    if path.is_symlink():
        os.unlink(path)
        return
    if path.is_dir():
        shutil.rmtree(path)
