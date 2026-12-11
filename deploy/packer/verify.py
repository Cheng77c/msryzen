"""Verification of a pre-built packs-offline/ directory against checksums, manifest, and preinstall.yml."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .archive import sha256_file
from .models import MANIFEST_SCHEMA_VERSION, PackerError
from .planner import validate_platform

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME_RE = re.compile(r"^[^\x00-\x1f/\\]+$")


def _is_safe_basename(name: object) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and name not in (".", "..")
        and ".." not in name
        and bool(_SAFE_NAME_RE.fullmatch(name))
    )


def _require_regular_file(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise PackerError(f"missing or non-regular {label}: {path}")


def _parse_checksums_file(sums_path: Path) -> dict[str, str]:
    _require_regular_file(sums_path, sums_path.name)
    entries: dict[str, str] = {}
    for lineno, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        if "  " not in raw:
            raise PackerError(f"{sums_path.name}: malformed line {lineno}")
        digest, fname = raw.split("  ", 1)
        clean_sha = digest.strip().lower()
        if not _HEX64_RE.fullmatch(clean_sha) or not _is_safe_basename(fname):
            raise PackerError(f"{sums_path.name}: invalid entry on line {lineno}")
        if fname in entries:
            raise PackerError(f"{sums_path.name}: duplicate entry for {fname}")
        entries[fname] = clean_sha
    if not entries:
        raise PackerError(f"{sums_path.name}: checksums file is empty")
    return entries


def _load_manifest_doc(manifest_path: Path, platform: str, sums: Mapping[str, str]) -> Mapping[str, Any]:
    _require_regular_file(manifest_path, manifest_path.name)
    want_sha = sums.get(manifest_path.name)
    if want_sha is None:
        raise PackerError(f"sha256SUMS-{platform} is missing an entry for {manifest_path.name}")
    got_sha = sha256_file(manifest_path)
    if got_sha != want_sha:
        raise PackerError(f"{manifest_path.name}: sha256 mismatch (expected {want_sha}, got {got_sha})")
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PackerError(f"corrupt {manifest_path.name}: {exc}") from exc
    if (
        not isinstance(doc, Mapping)
        or doc.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or doc.get("platform") != platform
        or not isinstance(doc.get("packages"), list)
    ):
        raise PackerError(f"invalid {manifest_path.name} header or packages list")
    return doc


def _verify_packaged_entries(
    offline_dir: Path,
    packages: Sequence[Any],
    sums: Mapping[str, str],
) -> tuple[list[str], set[str]]:
    selectors: list[str] = []
    filenames: set[str] = set()
    for pkg in packages:
        if not isinstance(pkg, Mapping):
            raise PackerError("manifest packages entry must be an object")
        if pkg.get("status") != "packaged":
            continue
        suite_id, version = str(pkg.get("id") or "").strip(), str(pkg.get("version") or "").strip()
        fname = pkg.get("filename")
        sha = str(pkg.get("sha256") or "").strip().lower()
        size = pkg.get("size")
        if not suite_id or not version or not _is_safe_basename(fname):
            raise PackerError(f"invalid packaged manifest entry: {pkg!r}")
        if not _HEX64_RE.fullmatch(sha) or not isinstance(size, int) or size < 0:
            raise PackerError(f"{suite_id}@{version}: invalid sha256 or size in manifest")
        assert isinstance(fname, str)
        if fname in filenames:
            raise PackerError(f"duplicate archive filename in manifest: {fname}")
        if sums.get(fname) != sha:
            raise PackerError(f"checksum mismatch between manifest and sha256SUMS for {fname}")
        arc_path = offline_dir / fname
        _require_regular_file(arc_path, f"archive {fname}")
        if arc_path.stat().st_size != size:
            raise PackerError(f"{fname}: size mismatch (expected {size}, got {arc_path.stat().st_size})")
        actual_sha = sha256_file(arc_path)
        if actual_sha != sha:
            raise PackerError(f"{fname}: sha256 mismatch (expected {sha}, got {actual_sha})")
        selectors.append(f"{suite_id}@{version}")
        filenames.add(fname)
    return selectors, filenames


def verify_offline_dir(
    offline_dir: Path,
    platform: str,
    *,
    expected_entries: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify an offline packs directory against manifest, sha256SUMS, and optional expected selectors."""
    target_platform = validate_platform(platform)
    root = Path(offline_dir)
    if root.is_symlink() or not root.is_dir():
        raise PackerError(f"packs-offline directory does not exist or is a symlink: {root}")

    manifest_name = f"manifest-{target_platform}.json"
    sums_name = f"sha256SUMS-{target_platform}"
    sums = _parse_checksums_file(root / sums_name)
    doc = _load_manifest_doc(root / manifest_name, target_platform, sums)
    selectors, packaged_files = _verify_packaged_entries(root, doc["packages"], sums)

    expected_sum_keys = {manifest_name, *packaged_files}
    if set(sums) != expected_sum_keys:
        extra_sums = sorted(set(sums) - expected_sum_keys)
        missing_sums = sorted(expected_sum_keys - set(sums))
        raise PackerError(f"{sums_name} file list mismatch (missing={missing_sums}, extra={extra_sums})")

    actual_names = {entry.name for entry in root.iterdir()}
    expected_names = {manifest_name, sums_name, *packaged_files}
    if actual_names != expected_names:
        extra_files = sorted(actual_names - expected_names)
        missing_files = sorted(expected_names - actual_names)
        raise PackerError(
            f"packs-offline directory contains unexpected or missing files "
            f"(missing={missing_files}, extra={extra_files})",
        )

    if len(selectors) != len(set(selectors)):
        raise PackerError(f"duplicate suite@version entries in {manifest_name}")
    if expected_entries is not None:
        want = set(expected_entries)
        got = set(selectors)
        if got != want:
            missing = sorted(want - got)
            extra = sorted(got - want)
            raise PackerError(
                f"packs-offline contents do not match expected {target_platform} preinstall entries "
                f"(missing={missing}, extra={extra})",
            )

    return {
        "ok": True,
        "platform": target_platform,
        "verified_packages": sorted(selectors),
    }
