"""Helper to assemble a local Linux release directory with release.json for testing (stdlib only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DummyModuleSpec:
    """Parameters for building a synthetic test module archive."""

    name: str
    version: str
    depends: tuple[str, ...] = ()
    default: bool = False
    vendor_licenses: tuple[str, ...] = ()
    extra_files: dict[str, str] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _add_tar_item(tar: tarfile.TarFile, item: Path, rel: str) -> None:
    info = tar.gettarinfo(item, arcname=rel)
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    if item.is_file() and not item.is_symlink():
        with open(item, "rb") as fh:
            tar.addfile(info, fh)
        return
    tar.addfile(info)


def pack_deterministic_tar_gz(src_dir: Path, out_path: Path) -> tuple[int, str]:
    """Pack ``src_dir`` into a deterministic ``.tar.gz`` and return ``(size, sha256)``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz", compresslevel=4) as tar:
        for item in sorted(src_dir.rglob("*")):
            _add_tar_item(tar, item, item.relative_to(src_dir).as_posix())
    return out_path.stat().st_size, sha256_file(out_path)


def create_dummy_module(out_dir: Path, spec: DummyModuleSpec) -> dict[str, Any]:
    """Build a small deterministic module tarball in ``out_dir`` and return its release.json entry."""
    name = spec.name
    version = spec.version
    depends = spec.depends
    default = spec.default
    vendor_licenses = spec.vendor_licenses
    extra_files = spec.extra_files
    stage = out_dir / f".stage-mod-{name}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        (stage / "manifest.json").write_text(
            json.dumps({"schema": 1, "name": name, "version": version}, indent=2) + "\n",
            encoding="utf-8",
        )
        tools: dict[str, dict[str, str]] = {}
        if vendor_licenses:
            lic_dir = stage / "licenses"
            lic_dir.mkdir(parents=True, exist_ok=True)
            for vendor in vendor_licenses:
                lic_rel = f"licenses/{vendor}-EULA.txt"
                (stage / lic_rel).write_text(
                    f"{vendor} vendor reader library license text (test fixture).\n",
                    encoding="utf-8",
                )
                tools[f"{name}-{vendor}"] = {
                    "version": version,
                    "license": "proprietary",
                    "license_file": lic_rel,
                }
        else:
            tools[name] = {"version": version, "license": "Apache-2.0"}
        for rel, content in (extra_files or {}).items():
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        tmp_tar = out_dir / f".tmp-{name}.tar.gz"
        size, sha = pack_deterministic_tar_gz(stage, tmp_tar)
        digest = sha[:12]
        final_name = f"{name}-{digest}.tar.gz"
        tmp_tar.rename(out_dir / final_name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return {
        "version": version,
        "digest": digest,
        "depends": list(depends),
        "default": default,
        "payload": {"file": final_name, "size": size, "sha256": sha},
        "vendor_licenses": list(vendor_licenses),
        "tools": tools,
    }


def _stage_core_archives(core_dir: Path, out_dir: Path) -> list[dict[str, Any]]:
    runtime_files = (
        "core.tar.gz",
        "viewer-env.tar.gz",
        "app.tar.gz",
        "chatui.tar.gz",
        "viewer.tar.gz",
        "bundle.json",
        "files.sha256",
    )
    archives: list[dict[str, Any]] = []
    for fname in runtime_files:
        src = core_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"missing core runtime file: {src}")
        dst = out_dir / fname
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        archives.append({"file": fname, "size": dst.stat().st_size, "sha256": sha256_file(dst)})
    return archives


def _stage_wine_module(wine_dir: Path, out_dir: Path) -> dict[str, Any]:
    wine_meta = json.loads((wine_dir / "wine-module.json").read_text(encoding="utf-8"))
    payload_meta = wine_meta.get("payload")
    if isinstance(payload_meta, dict) and "sha256" in payload_meta:
        wine_sha = str(payload_meta["sha256"])
        wine_digest = str(wine_meta.get("digest") or wine_sha[:12])
    else:
        wine_sha = str(wine_meta["sha256"])
        wine_digest = wine_sha[:12]
    wine_tar_candidates = list(wine_dir.glob("wine-*.tar.gz"))
    if not wine_tar_candidates:
        raise FileNotFoundError(f"no wine-*.tar.gz in {wine_dir}")
    wine_src = wine_tar_candidates[0]
    wine_fname = f"wine-{wine_digest}.tar.gz"
    wine_dst = out_dir / wine_fname
    if wine_src.resolve() != wine_dst.resolve():
        shutil.copy2(wine_src, wine_dst)
    tools = wine_meta.get("tools") or {
        "wine": {"version": str(wine_meta["version"]), "license": "LGPL-2.1-or-later"}
    }
    return {
        "version": str(wine_meta["version"]),
        "digest": wine_digest,
        "depends": list(wine_meta.get("depends", [])),
        "default": bool(wine_meta.get("default", False)),
        "payload": {"file": wine_fname, "size": wine_dst.stat().st_size, "sha256": wine_sha},
        "vendor_licenses": list(wine_meta.get("vendor_licenses", [])),
        "tools": dict(tools),
    }


def _stage_dummy_modules(
    out_dir: Path,
    modules: dict[str, Any],
    *,
    include_vendor_dummy: bool,
    include_optional_dummy: bool,
) -> None:
    if include_vendor_dummy:
        vendor_deps = ("wine",) if "wine" in modules else ()
        modules["vendor-demo"] = create_dummy_module(
            out_dir,
            DummyModuleSpec(
                name="vendor-demo",
                version="1.0.0",
                depends=vendor_deps,
                default=True,
                vendor_licenses=("thermo", "bruker"),
            ),
        )
    if include_optional_dummy:
        modules["extra-helper"] = create_dummy_module(
            out_dir,
            DummyModuleSpec(
                name="extra-helper",
                version="0.1.0",
                extra_files={"bin/helper.txt": "extra-helper-ready\n"},
            ),
        )
        modules["extra-tools"] = create_dummy_module(
            out_dir,
            DummyModuleSpec(
                name="extra-tools",
                version="0.2.0",
                depends=("extra-helper",),
                extra_files={"bin/tool.txt": "extra-tools-ready\n"},
            ),
        )


def assemble_release_dir(
    *,
    core_dir: Path,
    out_dir: Path,
    wine_dir: Path | None = None,
    include_vendor_dummy: bool = False,
    include_optional_dummy: bool = False,
) -> Path:
    """Assemble a self-contained release directory with ``release.json`` from L-3 core + modules."""
    bundle_path = core_dir / "bundle.json"
    files_sha_path = core_dir / "files.sha256"
    if not bundle_path.is_file() or not files_sha_path.is_file():
        raise FileNotFoundError(f"core_dir must contain bundle.json and files.sha256: {core_dir}")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    archives = _stage_core_archives(core_dir, out_dir)
    modules: dict[str, Any] = {}
    if wine_dir is not None:
        modules["wine"] = _stage_wine_module(wine_dir, out_dir)
    _stage_dummy_modules(
        out_dir,
        modules,
        include_vendor_dummy=include_vendor_dummy,
        include_optional_dummy=include_optional_dummy,
    )
    release = {
        "schema": 1,
        "product_version": str(bundle["bundle_version"]),
        "source_commit": str(bundle["source_commit"]),
        "runtime": {"digest": str(bundle["digest"]), "archives": archives},
        "modules": modules,
        "restricted": {},
    }
    rel_path = out_dir / "release.json"
    rel_path.write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    return rel_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for assembling a test release directory."""
    parser = argparse.ArgumentParser(description="Assemble a test release directory with release.json")
    parser.add_argument("--core-dir", required=True, help="Directory with L-3 core artifacts")
    parser.add_argument("--out-dir", required=True, help="Output release directory")
    parser.add_argument("--wine-dir", default=None, help="Optional directory with L-5 wine module build")
    parser.add_argument(
        "--with-vendor-dummy",
        action="store_true",
        help="Include default dummy module with vendor_licenses",
    )
    parser.add_argument(
        "--with-optional-dummy",
        action="store_true",
        help="Include non-default modules for tools install",
    )
    args = parser.parse_args(argv)
    rel = assemble_release_dir(
        core_dir=Path(args.core_dir),
        out_dir=Path(args.out_dir),
        wine_dir=Path(args.wine_dir) if args.wine_dir else None,
        include_vendor_dummy=args.with_vendor_dummy,
        include_optional_dummy=args.with_optional_dummy,
    )
    print(f"assembled {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
