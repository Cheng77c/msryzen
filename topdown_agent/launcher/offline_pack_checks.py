"""Strict layout, fetch-declaration, and format checks for offline tool-pack archives."""
from __future__ import annotations

import re
import tarfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import zstandard

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ROOT_META_FILES = frozenset({"pack-manifest.json", "suite.yml"})


def check_zst_member_layout(
    rel: str,
    parts: Sequence[str],
    member: tarfile.TarInfo,
    error_cls: type[Exception],
) -> None:
    """Allow only ``<id>/<version>/{pack-manifest.json,suite.yml,env/...}``; reject payload/ or extras."""
    if len(parts) == 2:
        if not member.isdir():
            raise error_cls(f"unexpected member in offline pack archive: {rel!r}")
        return
    if len(parts) == 3 and parts[2] in _ROOT_META_FILES:
        if not member.isfile():
            raise error_cls(f"unexpected member in offline pack archive: {rel!r}")
        return
    if len(parts) == 3 and parts[2] == "env":
        if not member.isdir():
            raise error_cls(f"unexpected member in offline pack archive: {rel!r}")
        return
    if len(parts) >= 4 and parts[2] == "env":
        return
    raise error_cls(f"unexpected member in offline pack archive: {rel!r}")


def verify_declared_fetch_env(
    suite_doc: Mapping[str, Any],
    meta: Mapping[str, Any],
    label: str,
    error_cls: Any,
) -> None:
    """For fetch packs with inline suite.yml sha256, require env_files to match it before unpacking."""
    if meta.get("backend") != "fetch":
        return
    platform = meta.get("platform")
    platforms = suite_doc.get("platforms")
    plat = platforms.get(platform) if isinstance(platforms, Mapping) and isinstance(platform, str) else None
    if not isinstance(plat, Mapping) or plat.get("source") != "fetch":
        raise error_cls(f"{label}: suite.yml platform {platform!r} does not declare source='fetch'")
    raw_sha = plat.get("sha256")
    if raw_sha is None:
        return
    want_sha = str(raw_sha).strip().lower()
    want_file = str(plat.get("file") or Path(str(plat.get("url") or "").split("?", 1)[0]).name)
    env_files = meta.get("env_files")
    matched = (
        bool(_HEX64_RE.fullmatch(want_sha))
        and bool(want_file)
        and isinstance(env_files, list)
        and len(env_files) == 1
        and isinstance(env_files[0], Mapping)
        and env_files[0].get("path") == want_file
        and str(env_files[0].get("sha256") or "").lower() == want_sha
    )
    if not matched:
        raise error_cls(
            f"{label}: fetch env_files does not match suite.yml declared {want_file} ({want_sha})",
            error_code="SHA256_MISMATCH",
        )


def _scan_tar_for_manifest(
    tf: tarfile.TarFile,
    check_member: Callable[[tarfile.TarInfo], str],
    safe_id_re: re.Pattern[str],
    safe_ver_re: re.Pattern[str],
    error_cls: type[Exception],
) -> bool:
    roots: set[tuple[str, str]] = set()
    for member in tf:
        rel = check_member(member)
        if not rel:
            continue
        parts = rel.split("/")
        if len(parts) < 2:
            return False
        check_zst_member_layout(rel, parts, member, error_cls)
        roots.add((parts[0], parts[1]))
        if len(roots) > 1:
            return False
        if len(parts) == 3 and parts[2] == "pack-manifest.json" and member.isfile():
            return bool(safe_id_re.fullmatch(parts[0]) and safe_ver_re.fullmatch(parts[1]))
    return False


def is_offline_pack_stream(
    raw_fh: Any,
    check_member: Callable[[tarfile.TarInfo], str],
    safe_id_re: re.Pattern[str],
    safe_ver_re: re.Pattern[str],
    error_cls: type[Exception],
) -> bool:
    """True when ``raw_fh`` is a zstd tar archive carrying a packer ``<id>/<version>/pack-manifest.json``."""
    if raw_fh.read(len(_ZSTD_MAGIC)) != _ZSTD_MAGIC:
        return False
    raw_fh.seek(0)
    dctx = zstandard.ZstdDecompressor()
    try:
        with dctx.stream_reader(raw_fh, closefd=False) as zstd_fh, tarfile.open(fileobj=zstd_fh, mode="r|") as tf:
            return _scan_tar_for_manifest(tf, check_member, safe_id_re, safe_ver_re, error_cls)
    except (OSError, tarfile.TarError, zstandard.ZstdError, error_cls):
        return False
