"""Execution engine that stages, verifies, archives, and atomically publishes packs."""
from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any

from topdown_agent.common import atomic, jsonio
from topdown_agent.service.packs import SUITE_FILENAME

from .archive import check_overwrite_conflict, collect_staged_env_files, sha256_file, write_tar_zst
from .backends import ContainerBuildBackend, PackerBackends, default_backends
from .models import (
    MANIFEST_SCHEMA_VERSION,
    HashMismatchError,
    ManifestPackage,
    PackerError,
    PackManifest,
    PackPlan,
    PackPlanItem,
    PackResult,
)

logger = logging.getLogger(__name__)


def _stage_fetch_payload(item: PackPlanItem, backends: PackerBackends, dl_dir: Path, env_dir: Path) -> None:
    if item.fetch is None:
        raise PackerError(f"{item.suite_id}@{item.version}: missing fetch specification")
    dl_file = dl_dir / item.fetch.file
    backends.fetch.download(item.fetch.url, dl_file)
    if dl_file.is_symlink() or not dl_file.is_file():
        raise PackerError(f"{item.suite_id}@{item.version}: fetch backend did not write a regular file")
    actual_sha = sha256_file(dl_file)
    if actual_sha != item.fetch.sha256:
        raise HashMismatchError(
            f"{item.suite_id}@{item.version}: sha256 mismatch for {item.fetch.file}: "
            f"expected {item.fetch.sha256}, got {actual_sha}",
        )
    env_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dl_file, env_dir / item.fetch.file)


def _stage_pixi_payload(item: PackPlanItem, backends: PackerBackends, env_dir: Path) -> None:
    if item.pixi is None:
        raise PackerError(f"{item.suite_id}@{item.version}: missing pixi specification")
    env_dir.mkdir(parents=True, exist_ok=True)
    backends.pixi.pack(item.pixi.lock_file, item.platform, env_dir)


def _stage_build_payload(
    item: PackPlanItem,
    backends: PackerBackends,
    work_dir: Path,
    env_dir: Path,
) -> None:
    if item.build is None:
        raise PackerError(f"{item.suite_id}@{item.version}: missing build specification")
    builder = backends.build if backends.build is not None else ContainerBuildBackend()
    resolved_image = builder.prepare_image(item.build, work_dir=work_dir)
    src_dir = work_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    for src in item.build.sources:
        src_file = src_dir / src.file
        backends.fetch.download(src.url, src_file)
        if src_file.is_symlink() or not src_file.is_file():
            raise PackerError(f"{item.suite_id}@{item.version}: fetch backend did not write a regular source file")
        actual_sha = sha256_file(src_file)
        if actual_sha != src.sha256:
            raise HashMismatchError(
                f"{item.suite_id}@{item.version}: source sha256 mismatch for {src.file}: "
                f"expected {src.sha256}, got {actual_sha}",
            )
    patches_dir = work_dir / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)
    for ppath in item.build.patch_paths:
        shutil.copy2(ppath, patches_dir / ppath.name)
    env_dir.mkdir(parents=True, exist_ok=True)
    builder.build(item.build, image=resolved_image, src_dir=src_dir, patches_dir=patches_dir, out_dir=env_dir)


def _build_pack_manifest_doc(
    item: PackPlanItem,
    suite_sha: str,
    env_files: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "id": item.suite_id,
        "version": item.version,
        "pack_rev": item.pack_rev,
        "pack_key": item.pack_key,
        "platform": item.platform,
        "backend": item.backend,
        "suite_sha256": suite_sha,
        "env_files": env_files,
    }


def _stage_one_archive(
    item: PackPlanItem,
    backends: PackerBackends,
    stage_parent: Path,
) -> tuple[ManifestPackage, tuple[Path, Path, str]]:
    if item.filename is None:
        raise PackerError(f"{item.suite_id}@{item.version}: missing archive filename")
    work_dir = stage_parent / f"work-{item.suite_id}-{item.version}"
    root_rel = f"{item.suite_id}/{item.version}"
    pack_root = work_dir / root_rel
    env_dir = pack_root / "env"

    if item.backend == "fetch":
        _stage_fetch_payload(item, backends, work_dir / "dl", env_dir)
    elif item.backend == "pixi":
        _stage_pixi_payload(item, backends, env_dir)
    elif item.backend == "build":
        _stage_build_payload(item, backends, work_dir, env_dir)
    else:
        raise PackerError(f"unsupported archivable backend: {item.backend!r}")

    env_files = collect_staged_env_files(env_dir)
    if item.backend == "build":
        for rec in env_files:
            logger.info(
                "build artifact %s@%s (%s) %s sha256=%s size=%d",
                item.suite_id,
                item.version,
                item.platform,
                rec["path"],
                rec["sha256"],
                rec["size"],
            )
    suite_copy = pack_root / SUITE_FILENAME
    shutil.copy2(item.suite_dir / SUITE_FILENAME, suite_copy)
    suite_sha = sha256_file(suite_copy)
    meta_doc = _build_pack_manifest_doc(item, suite_sha, env_files)
    (pack_root / "pack-manifest.json").write_text(
        jsonio.dumps(meta_doc, indent=2) + "\n",
        encoding="utf-8",
    )

    staged_archive = stage_parent / item.filename
    archive_sha, archive_size = write_tar_zst(work_dir, root_rel, staged_archive)
    pkg = ManifestPackage(
        suite_id=item.suite_id,
        version=item.version,
        pack_rev=item.pack_rev,
        pack_key=item.pack_key,
        platform=item.platform,
        backend=item.backend,
        status="packaged",
        filename=item.filename,
        sha256=archive_sha,
        size=archive_size,
    )
    return pkg, (staged_archive, Path(item.filename), archive_sha)


def _manifest_only_package(item: PackPlanItem) -> ManifestPackage:
    return ManifestPackage(
        suite_id=item.suite_id,
        version=item.version,
        pack_rev=item.pack_rev,
        pack_key=item.pack_key,
        platform=item.platform,
        backend=item.backend,
        status=item.backend,
        filename=None,
        sha256=None,
        size=None,
        manual=item.manual,
        link=item.link,
    )


def _format_sha256sums(entries: list[tuple[str, str]]) -> str:
    lines = [f"{digest}  {name}\n" for name, digest in sorted(entries, key=lambda pair: pair[0])]
    return "".join(lines)


def _commit_staged_outputs(
    out_dir: Path,
    pending: list[tuple[Path, Path, str]],
) -> None:
    # Validate every destination before publishing any file so conflicts leave zero partial output.
    to_commit: list[tuple[Path, Path]] = []
    for staged_path, rel_name, expected_sha in pending:
        target = out_dir / rel_name
        already_identical = check_overwrite_conflict(target, expected_sha)
        if not already_identical:
            to_commit.append((staged_path, target))
    for staged_path, target in to_commit:
        atomic.commit_atomic(staged_path, target)


def execute_plan(
    plan: PackPlan,
    *,
    out_dir: Path,
    backends: PackerBackends | None = None,
) -> PackResult:
    """Execute ``plan``, verify payloads, stage archives, and atomically publish to ``out_dir``."""
    active_backends = backends if backends is not None else default_backends()
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=dest, prefix=".packer-stage-") as tmp_dir:
        stage_parent = Path(tmp_dir)
        manifest_pkgs: list[ManifestPackage] = []
        pending: list[tuple[Path, Path, str]] = []
        checksum_rows: list[tuple[str, str]] = []
        archive_paths: list[Path] = []

        for item in plan.packages:
            if item.backend in ("manual", "link"):
                manifest_pkgs.append(_manifest_only_package(item))
                continue
            pkg, commit_entry = _stage_one_archive(item, active_backends, stage_parent)
            manifest_pkgs.append(pkg)
            pending.append(commit_entry)
            if pkg.filename is None or pkg.sha256 is None:
                raise PackerError(f"{item.suite_id}@{item.version}: packaged entry missing archive metadata")
            checksum_rows.append((pkg.filename, pkg.sha256))
            archive_paths.append(dest / pkg.filename)

        manifest = PackManifest(
            schema_version=MANIFEST_SCHEMA_VERSION,
            platform=plan.platform,
            packages=tuple(manifest_pkgs),
            skipped=plan.skipped,
        )
        manifest_name = f"manifest-{plan.platform}.json"
        staged_manifest = stage_parent / manifest_name
        staged_manifest.write_text(jsonio.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
        manifest_sha = sha256_file(staged_manifest)
        pending.append((staged_manifest, Path(manifest_name), manifest_sha))
        checksum_rows.append((manifest_name, manifest_sha))

        sums_name = f"sha256SUMS-{plan.platform}"
        staged_sums = stage_parent / sums_name
        staged_sums.write_text(_format_sha256sums(checksum_rows), encoding="utf-8")
        pending.append((staged_sums, Path(sums_name), sha256_file(staged_sums)))

        _commit_staged_outputs(dest, pending)

    return PackResult(
        manifest=manifest,
        manifest_path=dest / manifest_name,
        checksums_path=dest / sums_name,
        archive_paths=tuple(archive_paths),
    )
