"""Deterministic .tar.zst archive writing, hashing, and conflict checks."""
from __future__ import annotations

import fnmatch
import hashlib
import os
import shutil
import stat
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import zstandard

from .models import OverwriteConflictError, PackerError

_HASH_CHUNK_BYTES = 1 << 20
_DEFAULT_ZSTD_LEVEL = 3


def sha256_file(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of a regular file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_staged_env_files(env_dir: Path) -> list[dict[str, Any]]:
    """Walk ``env_dir`` deterministically and reject symlinks, special files, or empty trees."""
    if not env_dir.is_dir():
        raise PackerError(f"staged env directory does not exist: {env_dir}")
    records: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(env_dir):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        for name in dirnames:
            sub = cur / name
            if sub.is_symlink():
                raise PackerError(f"symlink not allowed in staged env: {sub.name}")
        for name in filenames:
            full = cur / name
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                raise PackerError(f"non-regular file not allowed in staged env: {name}")
            rel = full.relative_to(env_dir).as_posix()
            records.append({"path": rel, "sha256": sha256_file(full), "size": st.st_size})
    if not records:
        raise PackerError("backend produced an empty env directory")
    records.sort(key=lambda item: str(item["path"]))
    return records


def _iter_tree_paths(base_dir: Path) -> list[tuple[Path, str, bool]]:
    entries: list[tuple[Path, str, bool]] = []
    for dirpath, dirnames, filenames in os.walk(base_dir):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(base_dir).as_posix()
        entries.append((cur, "" if rel_dir == "." else rel_dir, True))
        for name in filenames:
            full = cur / name
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                raise PackerError(f"refusing to archive non-regular file: {full.name}")
            rel = full.relative_to(base_dir).as_posix()
            entries.append((full, rel, False))
    return entries


def _add_deterministic_entry(tf: tarfile.TarFile, full: Path, arcname: str, is_dir: bool) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    if is_dir:
        info.type = tarfile.DIRTYPE
        info.mode = 0o755
        info.size = 0
        tf.addfile(info)
        return
    st = os.lstat(full)
    info.type = tarfile.REGTYPE
    info.mode = 0o755 if (st.st_mode & 0o111) else 0o644
    info.size = st.st_size
    with full.open("rb") as fh:
        tf.addfile(info, fh)


def write_tar_zst(
    stage_root: Path,
    root_rel: str,
    dest_file: Path,
    *,
    level: int = _DEFAULT_ZSTD_LEVEL,
) -> tuple[str, int]:
    """Pack ``stage_root / root_rel`` into a deterministic ``.tar.zst`` archive."""
    base_dir = stage_root / root_rel
    if not base_dir.is_dir():
        raise PackerError(f"archive source directory missing: {base_dir}")
    entries = _iter_tree_paths(base_dir)
    cctx = zstandard.ZstdCompressor(level=level)
    with (
        dest_file.open("wb") as raw_fh,
        cctx.stream_writer(raw_fh, closefd=False) as zstd_fh,
        tarfile.open(fileobj=zstd_fh, mode="w|") as tf,
    ):
        for full, rel, is_dir in entries:
            arcname = f"{root_rel}/{rel}" if rel else root_rel
            _add_deterministic_entry(tf, full, arcname, is_dir)
    return sha256_file(dest_file), dest_file.stat().st_size


def check_overwrite_conflict(target_file: Path, expected_sha256: str) -> bool:
    """Return True if ``target_file`` already matches ``expected_sha256``, False if absent.

    Raises ``OverwriteConflictError`` when an existing destination differs or is not a regular file.
    """
    if not target_file.exists() and not target_file.is_symlink():
        return False
    if target_file.is_symlink() or not target_file.is_file():
        raise OverwriteConflictError(f"refusing to overwrite non-regular path: {target_file.name}")
    existing_sha = sha256_file(target_file)
    if existing_sha != expected_sha256:
        raise OverwriteConflictError(
            f"refusing to overwrite existing {target_file.name}: "
            f"existing sha256 {existing_sha} differs from {expected_sha256}",
        )
    return True


def _copy_kept_members(zin: zipfile.ZipFile, zout: zipfile.ZipFile, keep: tuple[str, ...]) -> set[str]:
    matched: set[str] = set()
    for info in sorted(zin.infolist(), key=lambda i: i.filename):
        name = info.filename
        if info.is_dir():
            continue
        if name.startswith("/") or "\\" in name or ".." in name.split("/"):
            raise PackerError(f"unsafe member path in manual archive: {name!r}")
        hits = {pat for pat in keep if fnmatch.fnmatchcase(name, pat)}
        if not hits:
            continue
        matched |= hits
        out_info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
        out_info.external_attr = info.external_attr
        out_info.compress_type = zipfile.ZIP_DEFLATED
        with zin.open(info) as rfh, zout.open(out_info, "w") as wfh:
            shutil.copyfileobj(rfh, wfh, length=_HASH_CHUNK_BYTES)
    return matched


def write_pruned_zip(src: Path, dest: Path, keep: tuple[str, ...]) -> None:
    """Rewrite zip ``src`` to ``dest`` holding only members that match a ``keep`` glob.

    Every pattern must match at least one member, so an upstream layout change fails the build instead of
    silently shipping an incomplete tool. Timestamps are fixed so identical input yields identical bytes.
    """
    try:
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zout:
            matched = _copy_kept_members(zin, zout, keep)
    except (OSError, zipfile.BadZipFile) as exc:
        raise PackerError(f"cannot prune manual archive {src.name}: {exc}") from exc
    unmatched = [pat for pat in keep if pat not in matched]
    if unmatched:
        raise PackerError(f"keep pattern(s) matched nothing in {src.name}: {', '.join(unmatched)}")
