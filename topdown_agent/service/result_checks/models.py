"""Data structures for layered result checks (L1-L3) and verification status."""
from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

from .. import artifact_types, beneath_io


class CheckLayer(StrEnum):
    """Layered verification hierarchy implemented by the result check engine."""

    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


class CheckStatus(StrEnum):
    """Outcome of a single deterministic check.

    ``SKIPPED`` and ``ERROR`` are distinct from ``PASSED`` so unexecuted or
    failing checkers are never mistaken for verified results.
    """

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    ERROR = "error"


class VerificationStatus(StrEnum):
    """Three-level verification status derived from L1-L3 check outcomes."""

    DOMAIN_VERIFIED = "domain_verified"
    FORMAT_VALID = "format_valid"
    UNVERIFIED = "unverified"


class VerificationReasonCode(StrEnum):
    """Stable machine-readable codes explaining why a run is unverified."""

    EXIT_FAILED = "exit_failed"
    OUTPUT_MISSING = "output_missing"
    TABLE_EMPTY = "table_empty"
    LOG_ERROR = "log_error"
    FORMAT_INVALID = "format_invalid"
    UNCHECKED_TYPE = "unchecked_type"
    CHECKER_ERROR = "checker_error"
    NOT_CHECKED = "not_checked"


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Immutable outcome of a single L1-L3 check."""

    layer: CheckLayer
    name: str
    status: CheckStatus
    reason: str = ""
    target: str | None = None


@dataclass(frozen=True, slots=True)
class DomainCheckInput:
    """Caller-supplied L3 domain-check outcome for status determination.

    Set ``mapped=False`` when the artifact type does not map to a standard
    domain concept. When ``mapped=True``, supply the evaluated L3 results.
    """

    mapped: bool
    results: tuple[CheckResult, ...] = ()

    def __post_init__(self) -> None:
        if not self.mapped and self.results:
            raise ValueError("unmapped artifact type cannot carry L3 check results")
        if any(item.layer is not CheckLayer.L3 for item in self.results):
            raise ValueError("DomainCheckInput results must belong to layer L3")


@dataclass(frozen=True, slots=True)
class VerificationOutcome:
    """Three-level verification status with per-layer pass flags and explanation."""

    status: VerificationStatus
    reason: str
    l1_passed: bool
    l2_passed: bool
    l3_passed: bool | None


DEFAULT_MAX_HEAD_BYTES = 1 << 20
DEFAULT_MAX_TAIL_BYTES = 64 << 10
DEFAULT_MAX_SCAN_BYTES = 4 << 20


@dataclass(frozen=True, slots=True)
class CheckLimits:
    """Read-size ceilings enforced by L2 format checkers."""

    max_head_bytes: int = DEFAULT_MAX_HEAD_BYTES
    max_tail_bytes: int = DEFAULT_MAX_TAIL_BYTES
    max_scan_bytes: int = DEFAULT_MAX_SCAN_BYTES

    def __post_init__(self) -> None:
        if self.max_head_bytes <= 0 or self.max_tail_bytes <= 0 or self.max_scan_bytes <= 0:
            raise ValueError("all CheckLimits bounds must be positive")


DEFAULT_LIMITS = CheckLimits()


@lru_cache(maxsize=1)
def known_artifact_types() -> dict[str, artifact_types.ArtifactType]:
    """Load and cache the read-only artifact type table once for L1 and L2 checks."""
    return artifact_types.load()


def stat_regular_beneath(
    root: Path, raw: Path | str,
) -> tuple[str, os.stat_result | None, str | None]:
    """Resolve *raw* under *root* without following symlinks and require a regular file.

    Shared by L1 and L2 so non-regular entries (including FIFOs that would block
    ``open``) are rejected before opening.
    """
    try:
        rel = beneath_io.rel_from_path(root, raw)
        st = beneath_io.stat_entry(root, rel, follow=False)
    except FileNotFoundError:
        return "", None, "file does not exist"
    except (beneath_io.BeneathPathError, IsADirectoryError, NotADirectoryError) as exc:
        return "", None, f"refused unsafe or non-file path: {exc}"
    except OSError as exc:
        return "", None, f"unable to stat path: {exc}"
    if stat.S_ISLNK(st.st_mode):
        return rel, None, "refused unsafe or non-file path: symlink"
    if not stat.S_ISREG(st.st_mode):
        return rel, None, "path is not a regular file"
    return rel, st, None


@dataclass(frozen=True, slots=True)
class L4Limits:
    """Resource and safety ceilings enforced across all L4 checks."""

    max_log_bytes: int = 8 << 20
    max_line_bytes: int = 16_384
    max_artifact_bytes: int = 8 << 20
    max_artifact_files: int = 64
    regex_timeout_seconds: float = 0.25
    regex_total_budget_seconds: float = 2.0
    max_script_timeout_seconds: float = 30.0
    max_script_stdout_bytes: int = 256 << 10
    max_script_stderr_bytes: int = 8 << 10

    def __post_init__(self) -> None:
        if any(getattr(self, name) <= 0 for name in self.__slots__):
            raise ValueError("all L4Limits bounds must be positive")


DEFAULT_L4_LIMITS = L4Limits()
PLATFORM_FACT_KEYS: frozenset[str] = frozenset({
    "schema", "facts_status", "database", "non_default_params",
    "identification_rate", "output_summary", "input_spectra", "source_spectra",
})


@dataclass(frozen=True, slots=True)
class L4KeyParamBinding:
    """One declarative mapping from an L4 fact key into receipt ``key_parameters``."""

    fact_key: str
    target_key: str
    replaces: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class L4EffectiveParamBinding:
    """One declarative mapping from an L4 fact key into runtime ``params_used``."""

    fact_key: str
    param: str


class L4EffectiveParamConflictError(ValueError):
    """Raised when multiple L4 checks report conflicting values for the same effective parameter."""


@dataclass(frozen=True, slots=True)
class L4CheckResult:
    """Immutable outcome of a single L4 tool-specific check."""

    name: str
    status: CheckStatus
    reason: str = ""
    target: str | None = None
    facts: Mapping[str, Any] = field(default_factory=dict)
    layer: str = "L4"
    fail_run: bool = False
    advisory: bool = False


@dataclass(frozen=True, slots=True)
class L4RunResult:
    """Aggregated L4 check results and non-conflicting extracted facts."""

    results: tuple[L4CheckResult, ...]
    facts: dict[str, Any]


@dataclass(frozen=True, slots=True)
class L4Input:
    """Inputs evaluated by the L4 check runner."""

    spec: Any
    output_root: Path
    output_files: tuple[str, ...] = ()
    log_file: Path | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    workspace_root: Path | None = None
    limits: L4Limits = DEFAULT_L4_LIMITS


def l4_res(
    name: str, status: CheckStatus, reason: str, *, target: str | None = None, facts: Mapping[str, Any] | None = None,
) -> L4CheckResult:
    """Build an ``L4CheckResult`` with an isolated mutable ``facts`` copy."""
    return L4CheckResult(name=name, status=status, reason=reason, target=target, facts=dict(facts) if facts else {})


def resolve_pack_check_file(suite_dir: Path, rel_path: str) -> tuple[Path | None, str | None]:
    """Resolve a relative ``checks/...`` regular file confined under ``suite_dir``."""
    norm = rel_path.replace("\\", "/")
    if not norm.startswith("checks/") or ".." in Path(norm).parts:
        return None, f"refused check path outside checks/: {rel_path!r}"
    cand = suite_dir / norm
    rel, st, err = stat_regular_beneath(suite_dir, cand)
    if err is not None or st is None or not rel.replace("\\", "/").startswith("checks/"):
        return None, err or f"refused check path outside checks/: {rel_path!r}"
    return cand, None
