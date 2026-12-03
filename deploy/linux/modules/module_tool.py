#!/usr/bin/env python3
"""Stdlib-only helper for building Linux tool modules: content digest, manifest.json, and release fragments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HEX12_RE = re.compile(r"^[0-9a-f]{12}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
MODULE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SAFE_REL_RE = re.compile(r"^[^\x00-\x1f\\]+$")


class ModuleBuildError(RuntimeError):
    """Raised when a staged module tree or metadata input is invalid."""


def sha256_file(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of a regular file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_safe_relpath(rel: str) -> bool:
    """Return True when rel is a clean, traversal-free relative POSIX path."""
    if not rel or rel.startswith("/") or not SAFE_REL_RE.match(rel):
        return False
    return all(seg not in ("", ".", "..") for seg in rel.split("/"))


def compute_module_digest(stage_dir: Path) -> tuple[str, str]:
    """Compute deterministic (short_12_hex, full_64_hex) content digest over a staged module tree.

    Excludes ``manifest.json`` so manifest.json can record the module digest without circularity.
    """
    if not stage_dir.is_dir():
        raise ModuleBuildError(f"stage directory does not exist: {stage_dir}")
    entries: list[str] = []
    for dirpath, dirnames, filenames in os.walk(stage_dir):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        for name in list(dirnames):
            full = cur / name
            if full.is_symlink():
                rel = full.relative_to(stage_dir).as_posix()
                entries.append(f"symlink  {rel} -> {os.readlink(full)}\n")
                dirnames.remove(name)
        for name in filenames:
            full = cur / name
            rel = full.relative_to(stage_dir).as_posix()
            if rel == "manifest.json":
                continue
            st = os.lstat(full)
            if stat.S_ISLNK(st.st_mode):
                entries.append(f"symlink  {rel} -> {os.readlink(full)}\n")
            elif stat.S_ISREG(st.st_mode):
                entries.append(f"{sha256_file(full)}  {rel}\n")
    if not entries:
        raise ModuleBuildError(f"staged module directory is empty: {stage_dir}")
    entries.sort()
    full_hex = hashlib.sha256("".join(entries).encode("utf-8")).hexdigest()
    return full_hex[:12], full_hex


def _validate_one_entry(stage_dir: Path, label: str, meta: object) -> None:
    if not isinstance(meta, Mapping):
        raise ModuleBuildError(f"{label} must be an object")
    for key in ("binary", "license_file"):
        rel = meta.get(key)
        if not isinstance(rel, str) or not is_safe_relpath(rel):
            raise ModuleBuildError(f"{label}.{key} must be a safe relative path, got {rel!r}")
        if not (stage_dir / rel).exists():
            raise ModuleBuildError(f"missing staged file for {label}.{key}: {rel}")
        if key == "license_file" and not rel.startswith("licenses/"):
            raise ModuleBuildError(f"{label}.license_file must live under licenses/: {rel}")


def _validate_rel_mapping(stage_dir: Path, key: str, mapping: object) -> None:
    if not isinstance(mapping, Mapping):
        raise ModuleBuildError(f"module spec '{key}' must be an object")
    for name, rel in mapping.items():
        if not isinstance(rel, str) or not is_safe_relpath(rel) or not (stage_dir / rel).exists():
            raise ModuleBuildError(f"missing staged path for {key}.{name}: {rel!r}")


def _validate_stage_paths(stage_dir: Path, spec: Mapping[str, Any]) -> None:
    for kind in ("tools", "runtimes"):
        section = spec.get(kind) or {}
        if not isinstance(section, Mapping):
            raise ModuleBuildError(f"module spec '{kind}' must be an object")
        for tool_name, meta in section.items():
            _validate_one_entry(stage_dir, f"{kind}.{tool_name}", meta)
    for key in ("roots", "env_paths"):
        _validate_rel_mapping(stage_dir, key, spec.get(key) or {})


def build_module_manifest(stage_dir: Path, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate staged module files, compute content digest, and build manifest.json."""
    name = str(spec.get("name") or "").strip()
    if not MODULE_NAME_RE.fullmatch(name):
        raise ModuleBuildError(f"invalid module name: {name!r}")
    version = str(spec.get("version") or "").strip()
    if not version:
        raise ModuleBuildError(f"module {name!r} missing version")
    _validate_stage_paths(stage_dir, spec)
    short_digest, full_digest = compute_module_digest(stage_dir)
    manifest: dict[str, Any] = {
        "schema": 1,
        "name": name,
        "version": version,
        "digest": short_digest,
        "digest_sha256": full_digest,
        "depends": list(spec.get("depends", [])),
        "default": bool(spec.get("default", False)),
        "vendor_licenses": list(spec.get("vendor_licenses", [])),
        "conda_envs": list(spec.get("conda_envs", [])),
        "roots": dict(spec.get("roots", {})),
        "env": dict(spec.get("env", {})),
        "env_paths": dict(spec.get("env_paths", {})),
        "runtimes": dict(spec.get("runtimes", {})),
        "tools": dict(spec.get("tools", {})),
    }
    if "sources" in spec:
        manifest["sources"] = list(spec["sources"])
    return manifest


def build_release_fragment(
    manifest: Mapping[str, Any],
    *,
    tarball_path: Path,
) -> dict[str, Any]:
    """Create the §4.4 <name>-module.json fragment for make-release.py."""
    name = str(manifest["name"])
    digest = str(manifest["digest"])
    expected_name = f"{name}-{digest}.tar.gz"
    if tarball_path.name != expected_name:
        raise ModuleBuildError(f"tarball filename must be {expected_name!r}, got {tarball_path.name!r}")
    if not tarball_path.is_file():
        raise ModuleBuildError(f"tarball does not exist: {tarball_path}")
    release_tools: dict[str, dict[str, str]] = {}
    for section_key in ("tools", "runtimes"):
        section = manifest.get(section_key) or {}
        if isinstance(section, Mapping):
            for tname, tmeta in section.items():
                release_tools[str(tname)] = {
                    "version": str(tmeta["version"]),
                    "license": str(tmeta["license"]),
                    "license_file": str(tmeta["license_file"]),
                }
    if not release_tools:
        raise ModuleBuildError(f"module {name!r} defines neither tools nor runtimes")
    fragment: dict[str, Any] = {
        "name": name,
        "version": str(manifest["version"]),
        "digest": digest,
        "depends": list(manifest.get("depends", [])),
        "default": bool(manifest.get("default", False)),
        "payload": {
            "file": tarball_path.name,
            "size": tarball_path.stat().st_size,
            "sha256": sha256_file(tarball_path),
        },
        "vendor_licenses": list(manifest.get("vendor_licenses", [])),
        "tools": {k: release_tools[k] for k in sorted(release_tools)},
    }
    if "sources" in manifest:
        fragment["sources"] = list(manifest["sources"])
    return fragment


_R_ASSIGN_RE = re.compile(
    r'^(R_HOME_DIR|R_SHARE_DIR|R_INCLUDE_DIR|R_DOC_DIR|SED)=(/[^\n"]+)$',
    re.MULTILINE,
)


def quote_r_wrappers(r_dir: Path) -> int:
    """Quote conda-relocated path assignments and ${SED} uses in R shell wrappers."""
    changed = 0
    for rel in ("bin/R", "lib/R/bin/R"):
        target = r_dir / rel
        if not target.is_file():
            raise ModuleBuildError(f"missing R wrapper script: {target}")
        original = target.read_text(encoding="utf-8")
        updated = _R_ASSIGN_RE.sub(r'\1="\2"', original)
        updated = updated.replace(" ${SED} ", ' "${SED}" ')
        updated = updated.replace("test -d ${R_HOME}/etc${R_ARCH}", 'test -d "${R_HOME}/etc${R_ARCH}"')
        if updated != original:
            target.write_text(updated, encoding="utf-8")
            changed += 1
    return changed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_man = sub.add_parser("write-manifest", help="Compute digest and write manifest.json inside stage_dir")
    p_man.add_argument("--stage-dir", required=True, type=Path)
    p_man.add_argument("--spec", required=True, type=Path, help="JSON spec describing module metadata")

    p_frag = sub.add_parser("write-fragment", help="Write <name>-module.json fragment from manifest.json + tarball")
    p_frag.add_argument("--manifest", required=True, type=Path)
    p_frag.add_argument("--tarball", required=True, type=Path)
    p_frag.add_argument("--out", required=True, type=Path)

    p_r = sub.add_parser("quote-r-wrappers", help="Quote relocated path assignments in R wrapper scripts")
    p_r.add_argument("--r-dir", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for module build helpers."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "write-manifest":
            spec = json.loads(args.spec.read_text(encoding="utf-8"))
            manifest = build_module_manifest(args.stage_dir, spec)
            out_path = args.stage_dir / "manifest.json"
            out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.chmod(out_path, 0o644)
            sys.stdout.write(f"{manifest['digest']}\n")
            return 0
        if args.command == "write-fragment":
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            fragment = build_release_fragment(manifest, tarball_path=args.tarball)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(fragment, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.chmod(args.out, 0o644)
            sys.stdout.write(
                f"fragment={args.out} file={fragment['payload']['file']} "
                f"size={fragment['payload']['size']} sha256={fragment['payload']['sha256']}\n"
            )
            return 0
        if args.command == "quote-r-wrappers":
            changed = quote_r_wrappers(args.r_dir)
            sys.stdout.write(f"quoted={changed}\n")
            return 0
    except (ModuleBuildError, OSError, json.JSONDecodeError, KeyError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
