"""Data models and exceptions for the offline tool-pack packer."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
TARGET_PLATFORMS: tuple[str, ...] = ("linux-64", "win-64")
BACKENDS: tuple[str, ...] = ("pixi", "fetch", "build", "manual", "link")


def archive_filename(selector: str, platform: str) -> str:
    """Offline-pack archive name for an ``id@version`` selector."""
    return f"{selector}-{platform}.tar.zst"


class PackerError(RuntimeError):
    """Base error raised when pack planning or packaging fails closed."""


class HashMismatchError(PackerError):
    """Raised when a downloaded payload does not match its declared SHA-256."""


class OverwriteConflictError(PackerError):
    """Raised when an output file already exists with a different SHA-256."""


class BackendError(PackerError):
    """Raised when an external packaging or download backend fails."""


@dataclass(frozen=True, slots=True)
class ManualSpec:
    """User-supplied download metadata recorded for manual suites."""

    file: str | None
    sha256: str | None
    url: str | None = None
    terms_url: str | None = None
    instructions: str | None = None
    keep: tuple[str, ...] = ()
    redistributable: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize manual download requirements for plan/manifest JSON."""
        out: dict[str, Any] = {"file": self.file, "sha256": self.sha256}
        if self.url is not None:
            out["url"] = self.url
        if self.terms_url is not None:
            out["terms_url"] = self.terms_url
        if self.instructions is not None:
            out["instructions"] = self.instructions
        if self.keep:
            out["keep"] = list(self.keep)
        return out


@dataclass(frozen=True, slots=True)
class FetchSpec:
    """Validated direct-download source metadata."""

    url: str
    sha256: str
    file: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize fetch source metadata for plan JSON."""
        return {"url": self.url, "sha256": self.sha256, "file": self.file}


@dataclass(frozen=True, slots=True)
class PixiSpec:
    """Validated lockfile source metadata for pixi-pack."""

    lock_file: Path
    ref: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize lockfile reference for plan JSON."""
        return {"ref": self.ref, "lock_file": self.lock_file.as_posix()}


@dataclass(frozen=True, slots=True)
class BuildSource:
    """One verified upstream source archive for a container build."""

    url: str
    sha256: str
    file: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize source archive metadata for plan JSON."""
        return {"url": self.url, "sha256": self.sha256, "file": self.file}


@dataclass(frozen=True, slots=True)
class BuildSpec:
    """Validated container-build source metadata."""

    sources: tuple[BuildSource, ...]
    image: str
    recipe: str
    recipe_path: Path
    dockerfile: str | None = None
    dockerfile_path: Path | None = None
    dockerfile_sha256: str | None = None
    patches: tuple[str, ...] = ()
    patch_paths: tuple[Path, ...] = ()

    @property
    def src_url(self) -> str:
        """Primary source URL (first declared source entry)."""
        return self.sources[0].url

    @property
    def src_sha256(self) -> str:
        """Primary source SHA-256 (first declared source entry)."""
        return self.sources[0].sha256

    @property
    def src_file(self) -> str:
        """Primary source archive filename (first declared source entry)."""
        return self.sources[0].file

    def to_dict(self) -> dict[str, Any]:
        """Serialize build source metadata for plan JSON."""
        src_val: Any = self.sources[0].to_dict() if len(self.sources) == 1 else [s.to_dict() for s in self.sources]
        out: dict[str, Any] = {
            "src": src_val,
            "image": self.image,
            "recipe": self.recipe,
            "patches": list(self.patches),
        }
        if self.dockerfile is not None:
            out["dockerfile"] = self.dockerfile
            out["dockerfile_sha256"] = self.dockerfile_sha256
        return out


@dataclass(frozen=True, slots=True)
class LinkSpec:
    """Optional compatibility-layer metadata for link-only suites."""

    runtime: str | None = None
    target: str | None = None
    wine: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize non-empty link metadata."""
        out: dict[str, Any] = {}
        if self.runtime is not None:
            out["runtime"] = self.runtime
        if self.target is not None:
            out["target"] = self.target
        if self.wine is not None:
            out["wine"] = self.wine
        return out


@dataclass(frozen=True, slots=True)
class PackPlanItem:
    """One planned suite entry for a target platform."""

    suite_id: str
    version: str
    pack_rev: int
    pack_key: str
    platform: str
    backend: str
    suite_dir: Path
    filename: str | None
    pixi: PixiSpec | None = None
    fetch: FetchSpec | None = None
    build: BuildSpec | None = None
    manual: ManualSpec | None = None
    link: LinkSpec | None = None

    def to_plan_dict(self) -> dict[str, Any]:
        """Serialize this planned entry for ``--plan`` JSON output."""
        if self.backend == "build":
            action = "build"
        elif self.filename is not None and self.backend != "manual":
            action = "package"
        else:
            action = "manifest_only"
        out: dict[str, Any] = {
            "id": self.suite_id,
            "version": self.version,
            "pack_rev": self.pack_rev,
            "pack_key": self.pack_key,
            "platform": self.platform,
            "backend": self.backend,
            "action": action,
            "filename": None if self.backend == "manual" else self.filename,
        }
        if self.pixi is not None:
            out["pixi"] = self.pixi.to_dict()
        if self.fetch is not None:
            out["fetch"] = self.fetch.to_dict()
        if self.build is not None:
            out["build"] = self.build.to_dict()
        if self.manual is not None:
            out["manual"] = self.manual.to_dict()
        if self.link is not None and self.link.to_dict():
            out["link"] = self.link.to_dict()
        return out


@dataclass(frozen=True, slots=True)
class SkippedSuite:
    """Suite skipped because the target platform is declared unsupported."""

    suite_id: str
    version: str
    pack_rev: int
    platform: str
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize skipped entry for plan/manifest JSON."""
        return {
            "id": self.suite_id,
            "version": self.version,
            "pack_rev": self.pack_rev,
            "platform": self.platform,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class PackPlan:
    """Dry-run plan produced before invoking any packaging backend."""

    platform: str
    packs_dir: Path
    out_dir: Path | None
    packages: tuple[PackPlanItem, ...]
    skipped: tuple[SkippedSuite, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full plan for ``--plan`` JSON output."""
        return {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "mode": "plan",
            "platform": self.platform,
            "packs_dir": self.packs_dir.as_posix(),
            "out_dir": self.out_dir.as_posix() if self.out_dir is not None else None,
            "packages": [item.to_plan_dict() for item in self.packages],
            "skipped": [item.to_dict() for item in self.skipped],
        }


@dataclass(frozen=True, slots=True)
class ManifestPackage:
    """One executed suite entry written to ``manifest-<platform>.json``."""

    suite_id: str
    version: str
    pack_rev: int
    pack_key: str
    platform: str
    backend: str
    status: str
    filename: str | None
    sha256: str | None
    size: int | None
    manual: ManualSpec | None = None
    link: LinkSpec | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this manifest record."""
        out: dict[str, Any] = {
            "id": self.suite_id,
            "version": self.version,
            "pack_rev": self.pack_rev,
            "pack_key": self.pack_key,
            "platform": self.platform,
            "backend": self.backend,
            "status": self.status,
            "filename": self.filename,
            "sha256": self.sha256,
            "size": self.size,
        }
        if self.manual is not None:
            out["manual"] = self.manual.to_dict()
        if self.link is not None and self.link.to_dict():
            out["link"] = self.link.to_dict()
        return out


@dataclass(frozen=True, slots=True)
class PackManifest:
    """Platform release manifest emitted by ``--execute``."""

    schema_version: int
    platform: str
    packages: tuple[ManifestPackage, ...]
    skipped: tuple[SkippedSuite, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the platform manifest deterministically."""
        return {
            "schema_version": self.schema_version,
            "platform": self.platform,
            "packages": [item.to_dict() for item in self.packages],
            "skipped": [item.to_dict() for item in self.skipped],
        }


@dataclass(frozen=True, slots=True)
class PackResult:
    """Summary of files published by an ``--execute`` run."""

    manifest: PackManifest
    manifest_path: Path
    checksums_path: Path
    archive_paths: tuple[Path, ...]
