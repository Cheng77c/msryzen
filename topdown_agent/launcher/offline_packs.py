"""Offline tool-pack verification, safe unpacking, and tools-root lookup (situation 1)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
import zstandard

from topdown_agent import path_bounds, platform_layer
from topdown_agent.common import atomic, jsonio
from topdown_agent.launcher import offline_pack_checks, tools_root
from topdown_agent.launcher.offline_pack_lookup import (
    _find_in_pack_dir as _find_in_pack_dir,
)
from topdown_agent.launcher.offline_pack_lookup import (
    _iter_pack_files as _iter_pack_files,
)
from topdown_agent.launcher.offline_pack_lookup import (
    find_installed_pack_binary as find_installed_pack_binary,
)
from topdown_agent.launcher.offline_pack_lookup import (
    find_spec_binary as find_spec_binary,
)
from topdown_agent.launcher.tools_root import pack_roots
from topdown_agent.platform_layer import file_lock

_HASH_CHUNK = 1 << 20
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_SAFE_VER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_SAFE_REL_RE = re.compile(r"^[^\x00-\x1f\\:]+$")
_TAR_SUFFIXES = (".tar.gz", ".tgz", ".tar.xz", ".tar.bz2", ".tar")
_LOCK_FILENAME = ".offline-import.lock"
_SYNC_STAMP_FILENAME = ".offline-import-manifest.json"
_REPLACED_DIR = ".replaced"
_Committed = tuple[Path, Path | None]

ELEVATED_IMPORT_ERROR_CODE = "ELEVATED_IMPORT_FORBIDDEN"
ELEVATED_IMPORT_MESSAGE = (
    f"[{ELEVATED_IMPORT_ERROR_CODE}] Refusing to import tool pack because this Windows process is elevated "
    "or could not be confirmed as non-elevated: directories created while elevated inherit an "
    "Administrators-owned protected ACL that the non-elevated backend cannot read."
)
ELEVATED_IMPORT_NEXT_STEP = (
    "Run MSRyzen and re-run the import from a normal (non-elevated) Windows user session "
    "(do not use Run as administrator or an elevated SSH shell)."
)


class OfflineImportError(RuntimeError):
    """Raised when an offline tool-pack fails manifest, checksum, SAC preflight, or path validation."""

    def __init__(self, message: str, *, error_code: str | None = None, next_step: str | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.next_step = next_step


def _refuse_elevated_import() -> None:
    if platform_layer.is_elevated_windows_process():
        raise OfflineImportError(
            ELEVATED_IMPORT_MESSAGE,
            error_code=ELEVATED_IMPORT_ERROR_CODE,
            next_step=ELEVATED_IMPORT_NEXT_STEP,
        )


def _preflight_staged_pack(staged_pack: Path, label: str) -> None:
    from topdown_agent.service import sac

    try:
        sac.preflight_import([staged_pack], label=label)
    except sac.SacPreflightError as exc:
        raise OfflineImportError(str(exc), error_code=exc.error_code, next_step=exc.next_step) from exc


@dataclass(frozen=True, slots=True)
class ImportedPackResult:
    """Outcome of importing one offline tool-pack into the tools root."""

    suite_id: str
    version: str
    pack_rev: int
    pack_key: str
    install_dir: Path
    status: str  # "imported" | "already_installed"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_safe_rel(rel: str) -> bool:
    if not rel or rel.startswith("/") or not _SAFE_REL_RE.match(rel):
        return False
    return all(seg not in ("", ".", "..") for seg in rel.split("/"))


def _validate_token(val: object, label: str, pat: re.Pattern[str]) -> str:
    if not isinstance(val, str) or not val or not pat.fullmatch(val) or ".." in val:
        raise OfflineImportError(f"invalid {label}: {val!r}")
    return val


def _writable_root(requested: Path | None, fallback: Path | None, *, allow_child: bool = False) -> Path:
    try:
        return tools_root.import_root(requested, fallback, allow_child=allow_child)
    except tools_root.ToolsRootError as exc:
        raise OfflineImportError(str(exc)) from exc


def _sweep_stale_stages(writable_root: Path) -> None:
    """Remove staging dirs a killed import left behind; called under the tools-root lock, so none is live.

    A copy a killed replace had moved aside goes back first when its ``<suite>/<version>`` is missing.
    """
    for child in writable_root.glob(".offline-stage-*"):
        for backup in sorted((child / _REPLACED_DIR).glob("*/*")):
            _restore_orphaned_backup(backup, writable_root / backup.parent.name / backup.name)
        path_bounds.safe_rmtree(child, [writable_root])


def _restore_orphaned_backup(backup: Path, target: Path) -> None:
    if target.exists() or not backup.is_dir() or path_bounds.is_link_or_junction(backup):
        return
    with suppress(OSError):
        target.parent.mkdir(parents=True, exist_ok=True)
        backup.rename(target)


def _strip_dot_slash(raw_name: str) -> str:
    cleaned = raw_name
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.rstrip("/")


def _check_tar_member(member: tarfile.TarInfo) -> str:
    raw_name = member.name
    if raw_name.startswith("/") or "\\" in raw_name or "\x00" in raw_name:
        raise OfflineImportError(f"unsafe archive member path: {raw_name!r}")
    if member.issym() or member.islnk():
        raise OfflineImportError(f"links are forbidden in offline pack archive: {raw_name!r}")
    if not (member.isdir() or member.isfile()):
        raise OfflineImportError(f"unsupported archive member type: {raw_name!r}")
    cleaned = _strip_dot_slash(raw_name)
    if cleaned in ("", ".") and member.isdir():
        return ""
    if not _is_safe_rel(cleaned):
        raise OfflineImportError(f"unsafe archive member path: {raw_name!r}")
    return cleaned


def _write_tar_member(tf: tarfile.TarFile, member: tarfile.TarInfo, dest: Path, rel: str, seen: set[str]) -> None:
    target = dest / rel
    if not path_bounds.is_within_nofollow(dest, target):
        raise OfflineImportError(f"archive member escapes staging dir: {rel!r}")
    if rel in seen or (not member.isdir() and target.exists()):
        raise OfflineImportError(f"duplicate archive member path: {rel!r}")
    if member.isdir():
        target.mkdir(parents=True, exist_ok=True)
        return
    seen.add(rel)
    target.parent.mkdir(parents=True, exist_ok=True)
    src = tf.extractfile(member)
    if src is None:
        raise OfflineImportError(f"unreadable archive member: {rel!r}")
    with src, target.open("xb") as out_fh:
        shutil.copyfileobj(src, out_fh, length=_HASH_CHUNK)
    os.chmod(target, 0o755 if (member.mode & 0o111) else 0o644)


def _extract_tar_stream_safe(tf: tarfile.TarFile, dest: Path, *, required_prefix: str | None = None) -> None:
    seen: set[str] = set()
    for member in tf:
        rel = _check_tar_member(member)
        if not rel:
            continue
        if required_prefix is not None and not path_bounds.str_within(required_prefix, rel, windows=False):
            raise OfflineImportError(f"archive member {rel!r} escapes expected root {required_prefix!r}")
        _write_tar_member(tf, member, dest, rel, seen)


def _extract_zst_members(tf: tarfile.TarFile, stage_dir: Path) -> set[tuple[str, str]]:
    roots: set[tuple[str, str]] = set()
    seen: set[str] = set()
    for member in tf:
        rel = _check_tar_member(member)
        if not rel:
            continue
        parts = rel.split("/")
        if len(parts) < 2:
            raise OfflineImportError(f"offline pack member missing <id>/<version> root: {rel!r}")
        offline_pack_checks.check_zst_member_layout(rel, parts, member, OfflineImportError)
        roots.add((parts[0], parts[1]))
        if len(roots) > 1:
            raise OfflineImportError(f"offline pack contains multiple root directories: {sorted(roots)}")
        _write_tar_member(tf, member, stage_dir, rel, seen)
    return roots


def _extract_tar_zst_safe(archive_path: Path, stage_dir: Path) -> tuple[str, str]:
    dctx = zstandard.ZstdDecompressor()
    try:
        with archive_path.open("rb") as raw_fh, dctx.stream_reader(raw_fh, read_across_frames=True) as zstd_fh:
            with tarfile.open(fileobj=zstd_fh, mode="r|") as tf:
                roots = _extract_zst_members(tf, stage_dir)
            if any(any(chunk) for chunk in iter(lambda: zstd_fh.read(_HASH_CHUNK), b"")):
                raise OfflineImportError(f"trailing data after tar archive in {archive_path.name}")
    except (OSError, tarfile.TarError, zstandard.ZstdError) as exc:
        raise OfflineImportError(f"failed to extract {archive_path.name}: {exc}") from exc
    if len(roots) != 1:
        raise OfflineImportError(f"offline pack {archive_path.name} is empty")
    raw_id, raw_ver = next(iter(roots))
    return _validate_token(raw_id, "id", _SAFE_ID_RE), _validate_token(raw_ver, "version", _SAFE_VER_RE)


def _write_zip_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path) -> None:
    raw = info.filename
    if raw.startswith("/") or "\\" in raw or "\x00" in raw:
        raise OfflineImportError(f"unsafe zip member path: {raw!r}")
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise OfflineImportError(f"symlink forbidden in zip payload: {raw!r}")
    rel = raw.rstrip("/")
    if not rel:
        return
    if not _is_safe_rel(rel):
        raise OfflineImportError(f"unsafe zip member path: {raw!r}")
    target = dest / rel
    if not path_bounds.is_within_nofollow(dest, target):
        raise OfflineImportError(f"zip member escapes payload dir: {rel!r}")
    if info.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(info, "r") as src, target.open("wb") as out_fh:
        shutil.copyfileobj(src, out_fh, length=_HASH_CHUNK)
    os.chmod(target, 0o755 if (mode & 0o111) else 0o644)


def _extract_zip_safe(archive_path: Path, dest: Path) -> None:
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                _write_zip_member(zf, info, dest)
    except (OSError, zipfile.BadZipFile) as exc:
        raise OfflineImportError(f"failed to extract zip payload {archive_path.name}: {exc}") from exc


def _extract_nested_tar_safe(entry: Path, payload_dir: Path) -> None:
    payload_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(entry, "r:*") as tf:
            _extract_tar_stream_safe(tf, payload_dir)
    except (OSError, tarfile.TarError) as exc:
        raise OfflineImportError(f"failed to extract payload {entry.name}: {exc}") from exc


def _unpack_fetch_payloads(pack_root: Path) -> None:
    env_dir = pack_root / "env"
    payload_dir = pack_root / "payload"
    if payload_dir.exists() or payload_dir.is_symlink():
        raise OfflineImportError("offline pack must not contain pre-populated payload/")
    for entry in sorted(env_dir.iterdir()):
        if not entry.is_file() or entry.is_symlink():
            continue
        low = entry.name.lower()
        if any(low.endswith(suf) for suf in _TAR_SUFFIXES):
            _extract_nested_tar_safe(entry, payload_dir)
        elif low.endswith(".zip"):
            payload_dir.mkdir(parents=True, exist_ok=True)
            _extract_zip_safe(entry, payload_dir)


def _load_and_verify_pack_manifest(pack_root: Path, suite_id: str, version: str) -> dict[str, Any]:
    manifest_path = pack_root / "pack-manifest.json"
    suite_path = pack_root / "suite.yml"
    if not manifest_path.is_file() or not suite_path.is_file():
        raise OfflineImportError("offline pack missing pack-manifest.json or suite.yml")
    try:
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        suite_doc = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise OfflineImportError(f"corrupt pack metadata: {exc}") from exc
    if not isinstance(meta, Mapping) or meta.get("schema_version") != 1:
        raise OfflineImportError("unsupported pack-manifest.json schema_version")
    if meta.get("id") != suite_id or str(meta.get("version")) != version:
        raise OfflineImportError(f"pack-manifest id/version mismatch for {suite_id}@{version}")
    if (
        not isinstance(suite_doc, Mapping)
        or suite_doc.get("id") != suite_id
        or str(suite_doc.get("version")) != version
    ):
        raise OfflineImportError(f"suite.yml id/version mismatch for {suite_id}@{version}")
    want_suite_sha = str(meta.get("suite_sha256") or "").lower()
    if not _HEX64_RE.fullmatch(want_suite_sha) or _sha256_file(suite_path) != want_suite_sha:
        raise OfflineImportError(f"suite.yml sha256 mismatch for {suite_id}@{version}")
    _verify_env_files(pack_root / "env", meta.get("env_files"), f"{suite_id}@{version}")
    offline_pack_checks.verify_declared_fetch_env(suite_doc, meta, f"{suite_id}@{version}", OfflineImportError)
    return dict(meta)


def _parse_env_file_records(raw_records: object, label: str) -> dict[str, tuple[str, int]]:
    if not isinstance(raw_records, list) or not raw_records:
        raise OfflineImportError(f"{label}: missing env/ payload or env_files manifest")
    expected: dict[str, tuple[str, int]] = {}
    for rec in raw_records:
        if not isinstance(rec, Mapping):
            raise OfflineImportError(f"{label}: invalid env_files entry")
        rel = rec.get("path")
        sha = str(rec.get("sha256") or "").lower()
        size = rec.get("size")
        bad_entry = (
            not isinstance(rel, str)
            or not _is_safe_rel(rel)
            or not _HEX64_RE.fullmatch(sha)
            or not isinstance(size, int)
        )
        if bad_entry:
            raise OfflineImportError(f"{label}: malformed env_files entry for {rel!r}")
        expected[rel] = (sha, size)
    return expected


def _verify_env_files(env_dir: Path, raw_records: object, label: str) -> None:
    if not env_dir.is_dir():
        raise OfflineImportError(f"{label}: missing env/ payload or env_files manifest")
    expected = _parse_env_file_records(raw_records, label)
    actual: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(env_dir):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        for name in filenames:
            full = cur / name
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                raise OfflineImportError(f"{label}: non-regular file in env/: {name}")
            rel = full.relative_to(env_dir).as_posix()
            actual.add(rel)
            if rel not in expected:
                raise OfflineImportError(f"{label}: unexpected file in env/: {rel}")
            want_sha, want_size = expected[rel]
            if st.st_size != want_size or _sha256_file(full) != want_sha:
                raise OfflineImportError(f"{label}: env file sha256/size mismatch: {rel}")
    if actual != set(expected):
        missing = sorted(set(expected) - actual)
        raise OfflineImportError(f"{label}: missing env files declared in manifest: {missing}")


def _existing_install_matches(dest_dir: Path, incoming_meta: Mapping[str, Any]) -> bool:
    if not dest_dir.is_dir() or dest_dir.is_symlink():
        return False
    try:
        existing = _load_and_verify_pack_manifest(dest_dir, str(incoming_meta["id"]), str(incoming_meta["version"]))
    except OfflineImportError:
        return False
    return (
        existing.get("pack_key") == incoming_meta.get("pack_key")
        and existing.get("suite_sha256") == incoming_meta.get("suite_sha256")
        and existing.get("env_files") == incoming_meta.get("env_files")
    )


@contextmanager
def _tools_root_lock(writable_root: Path) -> Iterator[None]:
    """Serialize concurrent offline-pack imports against the same tools root via OS file lock."""
    lock_path = writable_root / _LOCK_FILENAME
    try:
        with file_lock.exclusive(lock_path):
            yield
    except (OSError, file_lock.LockTimeout) as exc:
        raise OfflineImportError(f"failed to acquire tools-root lock {lock_path}: {exc}") from exc


def _publish_pack(staged_pack: Path, dest_dir: Path, stage_dir: Path, committed: list[_Committed]) -> None:
    """Move any existing copy to ``<stage>/.replaced/<suite>/<version>``, then publish ``staged_pack`` atomically.

    The pack joins ``committed`` as soon as it is published, even when only the directory sync then fails, so a
    rollback always covers it.
    """
    label = f"{dest_dir.parent.name}@{dest_dir.name}"
    backup: Path | None = None
    try:
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        if dest_dir.exists():
            backup = stage_dir / _REPLACED_DIR / dest_dir.parent.name / dest_dir.name
            backup.parent.mkdir(parents=True, exist_ok=True)
            dest_dir.rename(backup)
        atomic.commit_atomic(staged_pack, dest_dir, sync_file=False)
    except OSError as exc:
        if not staged_pack.exists() and dest_dir.exists():
            committed.append((dest_dir, backup))
        elif backup is not None and backup.exists() and not dest_dir.exists():
            with suppress(OSError):
                backup.rename(dest_dir)
        raise OfflineImportError(f"failed to commit offline pack {label}: {exc}") from exc
    committed.append((dest_dir, backup))


def _stage_and_commit_one(
    arc: Path,
    writable_root: Path,
    *,
    before_unpack: Callable[[Path, Mapping[str, Any]], None] | None = None,
) -> ImportedPackResult:
    try:
        with tempfile.TemporaryDirectory(dir=writable_root, prefix=".offline-stage-") as tmp:
            stage_dir = Path(tmp)
            suite_id, version = _extract_tar_zst_safe(arc, stage_dir)
            staged_pack = stage_dir / suite_id / version
            meta = _load_and_verify_pack_manifest(staged_pack, suite_id, version)
            if before_unpack is not None:
                before_unpack(staged_pack, meta)
            dest_dir = writable_root / suite_id / version
            pack_rev = int(meta.get("pack_rev", 1))
            pack_key = str(meta.get("pack_key", f"{suite_id}@{version}"))
            if _existing_install_matches(dest_dir, meta):
                return ImportedPackResult(suite_id, version, pack_rev, pack_key, dest_dir, "already_installed")
            if meta.get("backend") in ("fetch", "build", "manual"):
                _unpack_fetch_payloads(staged_pack)
            _preflight_staged_pack(staged_pack, f"{suite_id}@{version}")
            committed: list[_Committed] = []
            try:
                _publish_pack(staged_pack, dest_dir, stage_dir, committed)
            except OfflineImportError:
                _rollback_committed_packs(committed, stage_dir)
                raise
    except OSError as exc:
        raise OfflineImportError(f"filesystem error during offline pack import of {arc.name}: {exc}") from exc
    return ImportedPackResult(suite_id, version, pack_rev, pack_key, dest_dir, "imported")


def import_offline_pack(
    archive_path: Path, *, tools_root: Path, fallback_tools_root: Path | None = None,
    expected_sha256: str | None = None, staging: bool = False,
    before_unpack: Callable[[Path, Mapping[str, Any]], None] | None = None,
) -> ImportedPackResult:
    """Verify and unpack one ``<id>@<version>-<platform>.tar.zst`` into ``<tools_root>/<id>/<version>/``."""
    _refuse_elevated_import()
    arc = Path(archive_path)
    if arc.is_symlink() or not arc.is_file():
        raise OfflineImportError(f"offline pack archive not found or not a regular file: {arc}")
    if expected_sha256 is not None:
        want = expected_sha256.strip().lower()
        if not _HEX64_RE.fullmatch(want):
            raise OfflineImportError(f"invalid expected sha256: {expected_sha256!r}")
        got = _sha256_file(arc)
        if got != want:
            raise OfflineImportError(f"archive sha256 mismatch for {arc.name}: expected {want}, got {got}")

    writable_root = _writable_root(Path(tools_root), fallback_tools_root, allow_child=staging)
    with _tools_root_lock(writable_root):
        _sweep_stale_stages(writable_root)
        result = _stage_and_commit_one(arc, writable_root, before_unpack=before_unpack)

    if result.status == "imported":
        from topdown_agent.service import tool_supply

        tool_supply.changed()
    return result


def _verify_sums_file(offline_dir: Path, platform: str) -> dict[str, str]:
    sums_path = offline_dir / f"sha256SUMS-{platform}"
    if not sums_path.is_file():
        return {}
    mapping: dict[str, str] = {}
    for lineno, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if "  " not in raw:
            raise OfflineImportError(f"malformed {sums_path.name} line {lineno}")
        digest, fname = raw.split("  ", 1)
        if not _HEX64_RE.fullmatch(digest.strip()) or not _is_safe_rel(fname) or "/" in fname:
            raise OfflineImportError(f"invalid entry in {sums_path.name} line {lineno}")
        mapping[fname] = digest.strip().lower()
    return mapping


def _select_platform_archives(
    doc: Mapping[str, Any],
    sums: Mapping[str, str],
) -> list[tuple[str, str]]:
    selected: list[tuple[str, str]] = []
    for pkg in doc.get("packages") or ():
        if not isinstance(pkg, Mapping) or pkg.get("status") != "packaged":
            continue
        fname = pkg.get("filename")
        sha = pkg.get("sha256")
        if not isinstance(fname, str) or not _is_safe_rel(fname) or "/" in fname:
            raise OfflineImportError(f"unsafe archive filename in manifest: {fname!r}")
        if not isinstance(sha, str) or not _HEX64_RE.fullmatch(sha.lower()):
            raise OfflineImportError(f"missing or invalid sha256 in manifest for {fname}")
        if fname in sums and sums[fname] != sha.lower():
            raise OfflineImportError(f"sha256 disagreement between manifest and checksums for {fname}")
        selected.append((fname, sha))
    return selected


def _resolve_manifest_platform(src_dir: Path, platform: str | None) -> str:
    if platform is not None:
        return platform
    default_plat = "win-64" if os.name == "nt" else "linux-64"
    if (src_dir / f"manifest-{default_plat}.json").is_file():
        return default_plat
    manifests = sorted(src_dir.glob("manifest-*.json"))
    if len(manifests) == 1:
        inferred = manifests[0].name.removeprefix("manifest-").removesuffix(".json")
        if inferred in ("linux-64", "win-64"):
            return inferred
    return default_plat


def _load_verified_dir_manifest(src_dir: Path, platform: str) -> tuple[list[tuple[str, str]], str | None]:
    manifest_name = f"manifest-{platform}.json"
    manifest_path = src_dir / manifest_name
    if not manifest_path.is_file():
        if list(src_dir.glob("*.tar.zst")):
            raise OfflineImportError(f"missing {manifest_name} in {src_dir}")
        return [], None
    sums = _verify_sums_file(src_dir, platform)
    manifest_sha = _sha256_file(manifest_path)
    if manifest_name in sums and manifest_sha != sums[manifest_name]:
        raise OfflineImportError(f"sha256 mismatch for {manifest_name}")
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise OfflineImportError(f"corrupt {manifest_name}: {exc}") from exc
    if not isinstance(doc, Mapping) or doc.get("schema_version") != 1 or doc.get("platform") != platform:
        raise OfflineImportError(f"invalid {manifest_name} header")
    return _select_platform_archives(doc, sums), manifest_sha


def _stage_verified_archive(
    arc: Path,
    expected_sha: str,
    stage_parent: Path,
    writable_root: Path,
    idx: int,
) -> tuple[str, str, Path, Path | None]:
    if arc.is_symlink() or not arc.is_file():
        raise OfflineImportError(f"offline pack archive not found or not a regular file: {arc}")
    want = expected_sha.strip().lower()
    if not _HEX64_RE.fullmatch(want):
        raise OfflineImportError(f"invalid expected sha256: {expected_sha!r}")
    got = _sha256_file(arc)
    if got != want:
        raise OfflineImportError(f"archive sha256 mismatch for {arc.name}: expected {want}, got {got}")
    sub_stage = stage_parent / f"pack-{idx}"
    sub_stage.mkdir(parents=True, exist_ok=True)
    suite_id, version = _extract_tar_zst_safe(arc, sub_stage)
    staged_pack = sub_stage / suite_id / version
    meta = _load_and_verify_pack_manifest(staged_pack, suite_id, version)
    dest_dir = writable_root / suite_id / version
    if _existing_install_matches(dest_dir, meta):
        return suite_id, version, dest_dir, None
    if meta.get("backend") in ("fetch", "build", "manual"):
        _unpack_fetch_payloads(staged_pack)
    _preflight_staged_pack(staged_pack, f"{suite_id}@{version}")
    return suite_id, version, dest_dir, staged_pack


def _rollback_committed_packs(
    committed: Sequence[tuple[Path, Path | None]],
    stage_parent: Path,
) -> None:
    for idx, (dest_dir, backup) in enumerate(reversed(committed)):
        if dest_dir.exists():
            with suppress(OSError):
                dest_dir.rename(stage_parent / f".rollback-{idx}")
        if backup is not None and backup.exists():
            with suppress(OSError):
                backup.rename(dest_dir)


def _commit_staged_packs(
    staged_items: Sequence[tuple[str, str, Path, Path | None]],
    stage_parent: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    imported: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    committed: list[tuple[Path, Path | None]] = []
    for suite_id, version, dest_dir, staged_pack in staged_items:
        if staged_pack is None:
            skipped.append({"suite": suite_id, "version": version, "root": str(dest_dir.resolve())})
            continue
        try:
            _publish_pack(staged_pack, dest_dir, stage_parent, committed)
        except OfflineImportError:
            _rollback_committed_packs(committed, stage_parent)
            raise
        imported.append({"suite": suite_id, "version": version, "root": str(dest_dir.resolve())})
    return imported, skipped


def _write_sync_stamp(
    writable_root: Path,
    platform: str,
    manifest_sha: str | None,
    packs: Sequence[Mapping[str, str]],
) -> None:
    if not manifest_sha:
        return
    stamp_doc = {
        "schema_version": 1,
        "platform": platform,
        "manifest_sha256": manifest_sha,
        "packs": [{"suite": p["suite"], "version": p["version"], "root": p["root"]} for p in packs],
    }
    try:
        atomic.write_text_atomic(
            writable_root / _SYNC_STAMP_FILENAME,
            jsonio.dumps(stamp_doc, indent=2) + "\n",
        )
    except OSError as exc:
        raise OfflineImportError(f"failed to write offline sync stamp: {exc}") from exc


def is_bundled_manifest_synced(
    packs_dir: Path,
    *,
    state_dir: Path,
    tools_root: Path | None = None,
    platform: str | None = None,
) -> tuple[bool, str | None]:
    """Fast startup check: compare only the bundled manifest SHA-256 against the recorded sync stamp."""
    src_dir = Path(packs_dir)
    if not src_dir.is_dir():
        return False, None
    target_platform = _resolve_manifest_platform(src_dir, platform)
    manifest_path = src_dir / f"manifest-{target_platform}.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return False, None
    try:
        current_sha = _sha256_file(manifest_path)
    except OSError:
        return False, None

    extra = () if tools_root is None else (Path(tools_root),)
    roots = pack_roots(None, Path(state_dir), extra)
    for root in roots:
        stamp_path = root / _SYNC_STAMP_FILENAME
        if not stamp_path.is_file():
            continue
        try:
            doc = json.loads(stamp_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            not isinstance(doc, Mapping)
            or doc.get("schema_version") != 1
            or doc.get("platform") != target_platform
            or doc.get("manifest_sha256") != current_sha
        ):
            continue
        packs = doc.get("packs")
        if not isinstance(packs, list) or not packs:
            continue
        if all(
            isinstance(item, Mapping)
            and isinstance(item.get("root"), str)
            and (Path(item["root"]) / "pack-manifest.json").is_file()
            for item in packs
        ):
            return True, current_sha
    return False, current_sha


def import_offline_packs(
    packs_dir: Path,
    *,
    state_dir: Path,
    tools_root: Path | None = None,
    platform: str | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Atomically verify and import all packaged offline suites under ``packs_dir``.

    Returns ``{"imported": [{"suite", "version", "root"}], "skipped": [...]}``.
    Raises ``OfflineImportError`` and rolls back any staged commits when verification or commit fails.
    """
    _refuse_elevated_import()
    src_dir = Path(packs_dir)
    if not src_dir.is_dir():
        return {"imported": [], "skipped": []}
    target_platform = _resolve_manifest_platform(src_dir, platform)
    selected, manifest_sha = _load_verified_dir_manifest(src_dir, target_platform)
    if not selected:
        return {"imported": [], "skipped": []}
    writable_root = _writable_root(None if tools_root is None else Path(tools_root), Path(state_dir) / "tools")
    with _tools_root_lock(writable_root):
        _sweep_stale_stages(writable_root)
        try:
            with tempfile.TemporaryDirectory(dir=writable_root, prefix=".offline-stage-") as tmp:
                stage_parent = Path(tmp)
                # Stage and validate every archive before moving any into the tools root.
                staged_items = [
                    _stage_verified_archive(src_dir / fname, sha, stage_parent, writable_root, idx)
                    for idx, (fname, sha) in enumerate(selected)
                ]
                imported, skipped = _commit_staged_packs(staged_items, stage_parent)
        except OSError as exc:
            raise OfflineImportError(f"filesystem error during offline packs import: {exc}") from exc
        _write_sync_stamp(writable_root, target_platform, manifest_sha, [*imported, *skipped])
    if imported:
        from topdown_agent.service import tool_supply

        tool_supply.changed()
    return {"imported": imported, "skipped": skipped}


def main_tool_supply_cli(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m topdown_agent.service.tool_supply``."""
    parser = argparse.ArgumentParser(prog="python -m topdown_agent.service.tool_supply")
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import-offline", help="Verify and import offline tool packs into the tools root.")
    imp.add_argument("packs_dir", type=Path, help="Directory with packs-offline/ archives and manifest")
    imp.add_argument("--state-dir", type=Path, required=True, help="Product state directory (tools root fallback)")
    imp.add_argument("--tools-root", type=Path, default=None,
                     help="Tools root to import into; must match STUDIO_TOOLS_ROOT when that is set")
    imp.add_argument("--platform", default=None, help="Optional target platform override (linux-64 or win-64)")
    args = parser.parse_args(argv)
    try:
        summary = import_offline_packs(
            args.packs_dir,
            state_dir=args.state_dir,
            tools_root=args.tools_root,
            platform=args.platform,
        )
    except OfflineImportError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        if exc.next_step:
            sys.stderr.write(f"NEXT STEP: {exc.next_step}\n")
        return 1
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_tool_supply_cli())
