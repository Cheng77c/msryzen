"""Cross-platform offline tool-pack packer."""
from __future__ import annotations

from ._deps import check_dependencies

check_dependencies()

from .backends import (
    BuildBackend,
    ContainerBuildBackend,
    FetchBackend,
    PackerBackends,
    PixiBackend,
    SubprocessPixiBackend,
    UrllibFetchBackend,
    default_backends,
)
from .cli import build_parser, main
from .models import (
    BACKENDS,
    MANIFEST_SCHEMA_VERSION,
    TARGET_PLATFORMS,
    BackendError,
    BuildSpec,
    FetchSpec,
    HashMismatchError,
    LinkSpec,
    ManifestPackage,
    ManualSpec,
    OverwriteConflictError,
    PackerError,
    PackManifest,
    PackPlan,
    PackPlanItem,
    PackResult,
    PixiSpec,
    SkippedSuite,
)
from .planner import load_preinstall_entries, parse_only_selector, plan_packs
from .runner import execute_plan
from .verify import verify_offline_dir

__all__ = [
    "BACKENDS",
    "MANIFEST_SCHEMA_VERSION",
    "TARGET_PLATFORMS",
    "BackendError",
    "BuildBackend",
    "BuildSpec",
    "ContainerBuildBackend",
    "FetchBackend",
    "FetchSpec",
    "HashMismatchError",
    "LinkSpec",
    "ManifestPackage",
    "ManualSpec",
    "OverwriteConflictError",
    "PackManifest",
    "PackPlan",
    "PackPlanItem",
    "PackResult",
    "PackerBackends",
    "PackerError",
    "PixiBackend",
    "PixiSpec",
    "SkippedSuite",
    "SubprocessPixiBackend",
    "UrllibFetchBackend",
    "build_parser",
    "default_backends",
    "execute_plan",
    "load_preinstall_entries",
    "main",
    "parse_only_selector",
    "plan_packs",
    "verify_offline_dir",
]
