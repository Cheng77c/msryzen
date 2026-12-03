"""First-use creation and readiness checks for a bundled Wine prefix.

Prefix initialization is idempotent and serialized across threads and processes
via ``platform_layer.file_lock``. All child processes run through
``platform_layer.proc`` with a clean headless environment.
"""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from topdown_agent.platform_layer import file_lock, proc

logger = logging.getLogger(__name__)

STATUS_CREATED: Literal["created"] = "created"
STATUS_EXISTED: Literal["existed"] = "existed"
STATUS_FAILED: Literal["failed"] = "failed"
PrefixStatus = Literal["created", "existed", "failed"]

DEFAULT_TIMEOUT_S = 120.0
_LOCK_GRACE_S = 10.0
_WINESERVER_WAIT_TIMEOUT_S = 30.0
_KNOWN_PREFIX_ENTRIES = frozenset({
    "dosdevices",
    "drive_c",
    "system.reg",
    "user.reg",
    "userdef.reg",
    ".update-timestamp",
    "wineserver",
})


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """Result of one wine helper invocation."""

    returncode: int | None
    timed_out: bool = False
    output: str = ""


CommandRunner = Callable[[Sequence[str], Mapping[str, str], Path, float], RunOutcome]


@dataclass(frozen=True, slots=True)
class PrefixResult:
    """Structured outcome of ``ensure_prefix``."""

    status: PrefixStatus
    prefix: Path
    reason: str = ""

    @property
    def ok(self) -> bool:
        """True when the prefix is ready for use."""
        return self.status in (STATUS_CREATED, STATUS_EXISTED)


def _initializing_marker(prefix: Path) -> Path:
    return prefix.parent / f".{prefix.name}.initializing"


def _lock_path(prefix: Path) -> Path:
    return prefix.parent / f".{prefix.name}.lock"


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _has_prefix_files(prefix: Path) -> bool:
    if prefix.is_symlink() or not prefix.is_dir():
        return False
    return (
        (prefix / "drive_c").is_dir()
        and _nonempty_file(prefix / "system.reg")
        and _nonempty_file(prefix / "user.reg")
    )


def is_prefix_ready(prefix: str | Path) -> bool:
    """Return True when ``prefix`` is a complete, non-initializing Wine prefix."""
    path = Path(os.path.abspath(prefix))
    if not _has_prefix_files(path):
        return False
    return not _initializing_marker(path).exists()


def _build_wine_env(wine_bin_dir: Path, prefix: Path) -> dict[str, str]:
    # Omit DISPLAY so a dead X11 display cannot block headless wineboot, and
    # set HOME to the prefix parent so callers with unset HOME still succeed.
    return {
        "PATH": f"{wine_bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "HOME": str(prefix.parent),
        "WINEPREFIX": str(prefix),
        "WINEDEBUG": "-all",
        "WINEDLLOVERRIDES": "mshtml=d",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }


def _validate_wine_bin(wine_bin_dir: Path) -> tuple[Path | None, Path | None, str]:
    wine = wine_bin_dir / "wine"
    if not wine.is_file() or not os.access(wine, os.X_OK):
        return None, None, f"wine executable not found or not executable: {wine}"
    wineserver = wine_bin_dir / "wineserver"
    if not (wineserver.is_file() and os.access(wineserver, os.X_OK)):
        wineserver = None
    return wine, wineserver, ""


def _prepare_parent(prefix: Path) -> str | None:
    if prefix.parent == prefix or not prefix.name:
        return f"invalid wine prefix path: {prefix}"
    parent = prefix.parent
    try:
        created = not parent.exists()
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if created:
            os.chmod(parent, 0o700)
    except OSError as exc:
        return f"could not create prefix parent directory {parent}: {exc}"
    if not parent.is_dir():
        return f"prefix parent is not a directory: {parent}"
    return None


def _clean_incomplete_prefix(prefix: Path, marker: Path) -> str | None:
    if prefix.is_symlink():
        return f"prefix path must not be a symlink: {prefix}"
    if not prefix.exists():
        return None
    if not prefix.is_dir():
        return f"prefix path exists and is not a directory: {prefix}"
    if not marker.exists():
        try:
            unknown = [entry.name for entry in prefix.iterdir() if entry.name not in _KNOWN_PREFIX_ENTRIES]
        except OSError as exc:
            return f"could not inspect existing prefix directory: {exc}"
        if unknown:
            return f"incomplete prefix directory contains unrecognized entries: {', '.join(sorted(unknown))}"
    logger.warning("removing incomplete wine prefix before reinitialization: %s", prefix.name)
    try:
        shutil.rmtree(prefix)
    except OSError as exc:
        return f"could not remove incomplete prefix directory: {exc}"
    return None


def _run_via_proc(
    argv: Sequence[str],
    env: Mapping[str, str],
    cwd: Path,
    timeout: float,
) -> RunOutcome:
    from topdown_agent.service.limits import ResourceLimits

    outcome, out, err = proc.run_sync(
        list(argv),
        env=env,
        cwd=cwd,
        limits=ResourceLimits(wall_seconds=timeout),
    )
    text = out.decode("utf-8", errors="replace") + "\n" + err.decode("utf-8", errors="replace")
    if outcome.limit == "WALL":
        return RunOutcome(returncode=None, timed_out=True, output=text)
    if outcome.reason != proc.EXITED:
        raise OSError(outcome.error or outcome.reason)
    return RunOutcome(returncode=outcome.exit_code, timed_out=False, output=text)


def _format_failure(step: str, outcome: RunOutcome) -> str:
    if outcome.timed_out:
        return f"{step} timed out"
    detail = outcome.output.strip().splitlines()
    tail = f": {detail[-1]}" if detail else ""
    return f"{step} failed with exit code {outcome.returncode}{tail}"


def _run_wineboot(
    wine: Path,
    wineserver: Path | None,
    prefix: Path,
    timeout: float,
    runner: CommandRunner,
) -> str | None:
    env = _build_wine_env(wine.parent, prefix)
    try:
        boot = runner([str(wine), "wineboot", "--init"], env, prefix.parent, timeout)
    except OSError as exc:
        return f"wineboot could not start: {exc}"
    if boot.timed_out or boot.returncode != 0:
        return _format_failure("wineboot --init", boot)
    if wineserver is None:
        return None
    wait_timeout = min(timeout, _WINESERVER_WAIT_TIMEOUT_S)
    try:
        wait = runner([str(wineserver), "-w"], env, prefix.parent, wait_timeout)
    except OSError as exc:
        return f"wineserver wait could not start: {exc}"
    if wait.timed_out or wait.returncode != 0:
        return _format_failure("wineserver -w", wait)
    return None


def _initialize_locked(
    wine: Path,
    wineserver: Path | None,
    prefix: Path,
    timeout: float,
    runner: CommandRunner,
) -> PrefixResult:
    if is_prefix_ready(prefix):
        return PrefixResult(status=STATUS_EXISTED, prefix=prefix)
    marker = _initializing_marker(prefix)
    clean_err = _clean_incomplete_prefix(prefix, marker)
    if clean_err:
        return PrefixResult(status=STATUS_FAILED, prefix=prefix, reason=clean_err)
    try:
        marker.touch()
    except OSError as exc:
        return PrefixResult(status=STATUS_FAILED, prefix=prefix, reason=f"could not create init marker: {exc}")
    run_err = _run_wineboot(wine, wineserver, prefix, timeout, runner)
    if run_err:
        return PrefixResult(status=STATUS_FAILED, prefix=prefix, reason=run_err)
    if not _has_prefix_files(prefix):
        return PrefixResult(
            status=STATUS_FAILED,
            prefix=prefix,
            reason="wineboot finished without creating system.reg, user.reg, and drive_c",
        )
    marker.unlink(missing_ok=True)
    return PrefixResult(status=STATUS_CREATED, prefix=prefix)


def ensure_prefix(
    wine_bin_dir: str | Path,
    prefix: str | Path,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    lock_timeout: float | None = None,
    runner: CommandRunner | None = None,
) -> PrefixResult:
    """Ensure ``prefix`` is initialized using the Wine binaries in ``wine_bin_dir``.

    Creates ``prefix.parent`` with mode 0700 if absent, serializes concurrent
    callers via an exclusive file lock in ``prefix.parent``, recreates any
    interrupted half-initialized prefix, and returns a structured ``PrefixResult``.
    """
    prefix_path = Path(os.path.abspath(prefix))
    bin_dir = Path(os.path.abspath(wine_bin_dir))
    if timeout <= 0:
        return PrefixResult(status=STATUS_FAILED, prefix=prefix_path, reason="timeout must be positive")
    wine, wineserver, bin_err = _validate_wine_bin(bin_dir)
    if bin_err or wine is None:
        return PrefixResult(status=STATUS_FAILED, prefix=prefix_path, reason=bin_err)
    parent_err = _prepare_parent(prefix_path)
    if parent_err:
        return PrefixResult(status=STATUS_FAILED, prefix=prefix_path, reason=parent_err)
    effective_lock_timeout = timeout + _LOCK_GRACE_S if lock_timeout is None else lock_timeout
    active_runner = runner or _run_via_proc
    try:
        with file_lock.exclusive(_lock_path(prefix_path), timeout=effective_lock_timeout):
            return _initialize_locked(wine, wineserver, prefix_path, timeout, active_runner)
    except file_lock.LockTimeout as exc:
        return PrefixResult(
            status=STATUS_FAILED,
            prefix=prefix_path,
            reason=f"timed out waiting for prefix lock: {exc}",
        )
    except OSError as exc:
        return PrefixResult(status=STATUS_FAILED, prefix=prefix_path, reason=f"could not acquire prefix lock: {exc}")
