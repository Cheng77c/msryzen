"""CLI and manifest helper for the Linux core payload build pipeline (stdlib only)."""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import os
import re
import stat
import sys
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from deploy.linux.lock_verify import (
        HEX64_RE,
        CondaLockEntry,
        PayloadError,
        PipRequirement,
        evaluate_linux_marker,
        format_conda_lock,
        normalize_dist_name,
        parse_conda_lock,
        parse_requirements_lock,
        sha256_file,
        snapshot_site_packages,
        verify_conda_env,
        verify_pip_env,
        verify_viewer_source,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from lock_verify import (
        HEX64_RE,
        CondaLockEntry,
        PayloadError,
        PipRequirement,
        evaluate_linux_marker,
        format_conda_lock,
        normalize_dist_name,
        parse_conda_lock,
        parse_requirements_lock,
        sha256_file,
        snapshot_site_packages,
        verify_conda_env,
        verify_pip_env,
        verify_viewer_source,
    )

SAFE_REL_RE = re.compile(r"^[^\x00-\x1f\\]+$")
CORE_ARCHIVES = ("app.tar.gz", "chatui.tar.gz", "core.tar.gz", "viewer-env.tar.gz", "viewer.tar.gz")

__all__ = [
    "CORE_ARCHIVES",
    "CondaLockEntry",
    "PayloadError",
    "PipRequirement",
    "VerifyFilesResult",
    "build_bundle_manifest",
    "compute_payload_digest",
    "dir_stats",
    "evaluate_linux_marker",
    "find_relocated_files",
    "format_conda_lock",
    "is_safe_relpath",
    "main",
    "normalize_dist_name",
    "parse_conda_lock",
    "parse_requirements_lock",
    "sha256_file",
    "snapshot_site_packages",
    "verify_conda_env",
    "verify_files_sha256",
    "verify_pip_env",
    "verify_viewer_source",
    "write_files_sha256",
]


@dataclass(frozen=True)
class VerifyFilesResult:
    """Outcome of verifying an unpacked runtime directory against files.sha256."""

    ok_count: int
    missing: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return True when every manifest entry is present and matches."""
        return not self.missing and not self.changed


def is_safe_relpath(rel: str) -> bool:
    """Return True when rel is a normalized, traversal-free POSIX relative path."""
    if not rel or rel.startswith("/") or not SAFE_REL_RE.match(rel):
        return False
    return all(seg not in ("", ".", "..") for seg in rel.split("/"))


def find_relocated_files(runtime_dir: Path, env_subdirs: tuple[str, ...] = ("core", "viewer-env")) -> set[str]:
    """Return runtime-relative paths that conda-unpack actually rewrites on unpack.

    conda-unpack records candidate files in bin/conda-unpack's _prefix_records list,
    but only modifies files whose bytes contain their recorded placeholder string.
    """
    relocated: set[str] = set()
    for subdir in env_subdirs:
        env_dir = runtime_dir / subdir
        unpack_script = env_dir / "bin" / "conda-unpack"
        if not unpack_script.is_file():
            continue
        records = _extract_prefix_records(unpack_script)
        relocated.update(_match_placeholders(env_dir, subdir, records))
    return relocated


def _extract_prefix_records(unpack_script: Path) -> dict[str, list[bytes]]:
    tree = ast.parse(unpack_script.read_text(encoding="utf-8", errors="replace"))
    records: dict[str, list[bytes]] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "_prefix_records" for t in node.targets):
            continue
        raw_records = ast.literal_eval(node.value)
        for entry in raw_records:
            rel_path, placeholder = str(entry[0]), str(entry[1])
            records.setdefault(rel_path, []).append(placeholder.encode("utf-8"))
        break
    return records


def _match_placeholders(env_dir: Path, subdir: str, records: Mapping[str, list[bytes]]) -> set[str]:
    matched: set[str] = set()
    for rel_path, placeholders in records.items():
        candidate = env_dir / rel_path
        try:
            st = os.lstat(candidate)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        data = candidate.read_bytes()
        if any(ph in data for ph in placeholders):
            matched.add(f"{subdir}/{rel_path}")
    return matched


def compute_payload_digest(archives: Mapping[str, str]) -> tuple[str, str]:
    """Compute (short_12_hex, full_64_hex) content digest over the 5 core payload archives."""
    expected = set(CORE_ARCHIVES)
    got = set(archives.keys())
    if got != expected:
        raise PayloadError(f"payload archives must be exactly {sorted(expected)}, got {sorted(got)}")
    lines: list[str] = []
    for name in sorted(CORE_ARCHIVES):
        sha = str(archives[name]).strip().lower()
        if not HEX64_RE.fullmatch(sha):
            raise PayloadError(f"invalid sha256 for {name}: {sha!r}")
        lines.append(f"{sha}  {name}\n")
    full = hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()
    return full[:12], full


def dir_stats(root: Path) -> tuple[int, int]:
    """Return (total_regular_bytes, regular_file_count) under root without following symlinks."""
    total_bytes = 0
    file_count = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            st = os.lstat(Path(dirpath) / name)
            if stat.S_ISREG(st.st_mode):
                total_bytes += st.st_size
                file_count += 1
    return total_bytes, file_count


def write_files_sha256(
    runtime_dir: Path,
    out_path: Path,
    *,
    exclude: set[str] | None = None,
    workers: int = 16,
) -> int:
    """Write standard sha256sum lines for immutable regular files under runtime_dir."""
    skipped = set(exclude or ())
    skipped.add("files.sha256")
    rels = _collect_regular_files(runtime_dir, skipped)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        digests = list(pool.map(lambda rel: sha256_file(runtime_dir / rel), rels))
    content = "".join(f"{digest}  {rel}\n" for digest, rel in zip(digests, rels, strict=True))
    out_path.write_text(content, encoding="utf-8")
    return len(rels)


def _is_env_bytecode(rel: str) -> bool:
    parts = rel.split("/")
    return (
        len(parts) >= 3
        and parts[0] in ("core", "viewer-env")
        and "__pycache__" in parts[1:-1]
        and parts[-1].endswith(".pyc")
    )


def _collect_regular_files(root: Path, skipped: set[str]) -> list[str]:
    rels: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not os.path.islink(Path(dirpath) / d))
        for fn in sorted(filenames):
            full = Path(dirpath) / fn
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            rel = full.relative_to(root).as_posix()
            if rel in skipped or _is_env_bytecode(rel):
                continue
            if not is_safe_relpath(rel):
                raise PayloadError(f"unsafe relative path in runtime tree: {rel!r}")
            rels.append(rel)
    return rels


def verify_files_sha256(runtime_dir: Path, manifest_path: Path | None = None) -> VerifyFilesResult:
    """Verify every file listed in files.sha256 exists as a regular file and matches its hash."""
    target_manifest = manifest_path or (runtime_dir / "files.sha256")
    if not target_manifest.is_file():
        raise PayloadError(f"missing files.sha256 manifest: {target_manifest}")
    entries = _parse_files_sha256(target_manifest.read_text(encoding="utf-8"))
    missing: list[str] = []
    changed: list[str] = []
    ok_count = 0
    for want_sha, rel in entries:
        path = runtime_dir / rel
        if not _is_regular_file(path):
            missing.append(rel)
            continue
        if sha256_file(path) != want_sha:
            changed.append(rel)
        else:
            ok_count += 1
    return VerifyFilesResult(ok_count=ok_count, missing=tuple(missing), changed=tuple(changed))


def _is_regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def _parse_files_sha256(text: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if "  " not in line:
            raise PayloadError(f"malformed files.sha256 line {lineno}: {line!r}")
        digest, rel = line.split("  ", 1)
        if not HEX64_RE.fullmatch(digest):
            raise PayloadError(f"invalid sha256 on line {lineno}: {digest!r}")
        if not is_safe_relpath(rel):
            raise PayloadError(f"unsafe path on line {lineno}: {rel!r}")
        entries.append((digest, rel))
    if not entries:
        raise PayloadError("files.sha256 is empty")
    return entries


def build_bundle_manifest(
    *,
    version: str,
    source_commit: str,
    components: Mapping[str, dict[str, object]],
    relocated_excluded: int,
    built_at: str | None = None,
) -> dict[str, object]:
    """Assemble the Linux core bundle.json document with content digest and L-4 placeholder."""
    if not version.strip():
        raise PayloadError("bundle version must not be empty")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise PayloadError(f"source_commit must be a 40-char lowercase git sha: {source_commit!r}")
    archive_hashes = {
        str(comp["archive"]): str(comp["sha256"])
        for comp in components.values()
    }
    short_digest, full_digest = compute_payload_digest(archive_hashes)
    timestamp = built_at or dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return {
        "schema": 1,
        "bundle_version": version,
        "runtime_id": f"runtime-{version}-{short_digest}",
        "digest": short_digest,
        "digest_sha256": full_digest,
        "platform": "linux-x86_64",
        "source_commit": source_commit,
        "built_at": timestamp,
        "components": {name: dict(components[name]) for name in sorted(components)},
        "tool_versions": {},
        "files_sha256": "files.sha256",
        "relocated_files_excluded": relocated_excluded,
    }


def _cmd_write_conda_lock(args: argparse.Namespace) -> None:
    payload = json.loads(sys.stdin.read())
    spec_path = Path(args.spec)
    lock_text = format_conda_lock(
        payload,
        spec_name=spec_path.name,
        spec_sha256=sha256_file(spec_path),
        generator=args.generator,
    )
    Path(args.out).write_text(lock_text, encoding="utf-8")
    count = len(parse_conda_lock(lock_text))
    sys.stdout.write(f"wrote {count} packages -> {args.out}\n")


def _cmd_verify_conda_lock(args: argparse.Namespace) -> None:
    entries = verify_conda_env(Path(args.env_dir), Path(args.lock))
    sys.stdout.write(f"conda-lock ok: {len(entries)} packages verified in {args.env_dir}\n")


def _cmd_snapshot_dists(args: argparse.Namespace) -> None:
    dists = snapshot_site_packages(Path(args.env_dir))
    Path(args.out).write_text(json.dumps(dists, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(f"snapshotted {len(dists)} base dists -> {args.out}\n")


def _cmd_verify_pip_lock(args: argparse.Namespace) -> None:
    base_dists = json.loads(Path(args.base_dists).read_text(encoding="utf-8"))
    installed = verify_pip_env(Path(args.env_dir), Path(args.requirements), base_dists)
    sys.stdout.write(f"pip-lock ok: {len(installed)} distributions verified in {args.env_dir}\n")


def _cmd_verify_viewer_source(args: argparse.Namespace) -> None:
    schema_sql = verify_viewer_source(Path(args.src))
    sys.stdout.write(f"{schema_sql}\n")


def _cmd_assemble_manifests(args: argparse.Namespace) -> None:
    runtime_dir = Path(args.runtime_dir)
    out_dir = Path(args.out_dir)
    meta_dir = Path(args.meta_dir)
    components = _load_component_records(out_dir, runtime_dir, meta_dir)
    relocated = find_relocated_files(runtime_dir)
    manifest = build_bundle_manifest(
        version=args.version,
        source_commit=args.source_commit,
        components=components,
        relocated_excluded=len(relocated),
    )
    bundle_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (runtime_dir / "bundle.json").write_text(bundle_text, encoding="utf-8")
    (out_dir / "bundle.json").write_text(bundle_text, encoding="utf-8")
    count = write_files_sha256(runtime_dir, out_dir / "files.sha256", exclude=relocated)
    (runtime_dir / "files.sha256").write_text((out_dir / "files.sha256").read_text(encoding="utf-8"), encoding="utf-8")
    sys.stdout.write(
        f"runtime_id={manifest['runtime_id']} files_hashed={count} relocated_excluded={len(relocated)}\n"
    )


def _load_component_records(
    out_dir: Path,
    runtime_dir: Path,
    meta_dir: Path,
) -> dict[str, dict[str, object]]:
    mapping = (
        ("core", "core.tar.gz", "core"),
        ("viewer-env", "viewer-env.tar.gz", "viewer-env"),
        ("app", "app.tar.gz", "app"),
        ("chatui", "chatui.tar.gz", "chatui"),
        ("viewer", "viewer.tar.gz", "viewer"),
    )
    components: dict[str, dict[str, object]] = {}
    for name, archive_name, target_dir in mapping:
        archive_path = out_dir / archive_name
        if not archive_path.is_file():
            raise PayloadError(f"missing component archive: {archive_path}")
        unpacked_bytes, file_count = dir_stats(runtime_dir / target_dir)
        extra_path = meta_dir / f"{name}.json"
        extra = json.loads(extra_path.read_text(encoding="utf-8")) if extra_path.is_file() else {}
        components[name] = {
            "archive": archive_name,
            "target_dir": target_dir,
            "sha256": sha256_file(archive_path),
            "compressed_bytes": archive_path.stat().st_size,
            "unpacked_bytes": unpacked_bytes,
            "file_count": file_count,
            **extra,
        }
    return components


def _cmd_verify_files(args: argparse.Namespace) -> None:
    manifest = Path(args.manifest) if args.manifest else None
    result = verify_files_sha256(Path(args.runtime_dir), manifest)
    sys.stdout.write(
        f"files.sha256: ok={result.ok_count} missing={len(result.missing)} changed={len(result.changed)}\n"
    )
    for rel in (*result.missing, *result.changed)[:20]:
        sys.stdout.write(f"  BAD {rel}\n")
    if not result.ok:
        raise PayloadError("files.sha256 verification failed")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Linux core payload build helper")
    sub = parser.add_subparsers(dest="command", required=True)

    p_lock = sub.add_parser("write-conda-lock")
    p_lock.add_argument("--spec", required=True)
    p_lock.add_argument("--out", required=True)
    p_lock.add_argument("--generator", required=True)
    p_lock.set_defaults(func=_cmd_write_conda_lock)

    p_vc = sub.add_parser("verify-conda-lock")
    p_vc.add_argument("--env-dir", required=True)
    p_vc.add_argument("--lock", required=True)
    p_vc.set_defaults(func=_cmd_verify_conda_lock)

    p_snap = sub.add_parser("snapshot-dists")
    p_snap.add_argument("--env-dir", required=True)
    p_snap.add_argument("--out", required=True)
    p_snap.set_defaults(func=_cmd_snapshot_dists)

    p_vp = sub.add_parser("verify-pip-lock")
    p_vp.add_argument("--env-dir", required=True)
    p_vp.add_argument("--requirements", required=True)
    p_vp.add_argument("--base-dists", required=True)
    p_vp.set_defaults(func=_cmd_verify_pip_lock)

    p_vv = sub.add_parser("verify-viewer-source")
    p_vv.add_argument("--src", required=True)
    p_vv.set_defaults(func=_cmd_verify_viewer_source)

    p_asm = sub.add_parser("assemble-manifests")
    p_asm.add_argument("--runtime-dir", required=True)
    p_asm.add_argument("--out-dir", required=True)
    p_asm.add_argument("--meta-dir", required=True)
    p_asm.add_argument("--version", required=True)
    p_asm.add_argument("--source-commit", required=True)
    p_asm.set_defaults(func=_cmd_assemble_manifests)

    p_vf = sub.add_parser("verify-files")
    p_vf.add_argument("runtime_dir")
    p_vf.add_argument("manifest", nargs="?")
    p_vf.set_defaults(func=_cmd_verify_files)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for payload_tool.py."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except PayloadError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
