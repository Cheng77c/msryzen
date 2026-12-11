"""Identity-verified termination for detached AutoSearch runner processes."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from topdown_agent.platform_layer import IS_WINDOWS, process_ops, supervisor
from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunnerTerminationResult:
    """Outcome of identity-verified termination for one detached AutoSearch runner."""

    status: Literal["stopped", "already_dead", "skipped"]
    pid: int | None = None
    reason: str = ""


@dataclass(frozen=True)
class _VerifiedProc:
    pid: int
    pgid: int
    start_ticks: int


@dataclass(frozen=True)
class _WaitPolicy:
    grace_seconds: float
    poll_interval: float
    clock: Callable[[], float]
    sleep_fn: Callable[[float], None]


def _verified_leader_pgid(outputs_dir: Path, pid: int) -> int | None:
    if pid <= 0:
        logger.warning("refusing to terminate runner in %s: non-positive pid %s", outputs_dir, pid)
        return None
    pgid = process_ops.process_group_id(pid)
    if pgid is None:
        return None
    if pgid != pid:
        logger.warning(
            "refusing to terminate pid %s in %s: not process-group leader (pgid=%s)",
            pid, outputs_dir, pgid,
        )
        return None
    return pgid


def _read_cmdline_bytes(pid: int) -> bytes | None:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None


def _verified_runner_cmdline(outputs_dir: Path, pid: int) -> bool:
    from . import runner_proc

    cmdline = _read_cmdline_bytes(pid)
    if cmdline is None:
        return False
    if not cmdline:
        logger.warning("refusing to terminate pid %s in %s: empty cmdline", pid, outputs_dir)
        return False
    verdict = runner_proc._classify_runner_cmdline(cmdline, pid, outputs_dir, None, strict=True)
    if verdict != "matched":
        logger.warning(
            "refusing to terminate pid %s in %s: cmdline check failed (%s)",
            pid, outputs_dir, verdict,
        )
        return False
    return True


def _is_dead_or_zombie(pid: int) -> bool:
    if not process_ops.pid_alive(pid):
        return True
    from . import runner_proc

    return runner_proc._is_zombie_pid(pid)


def _same_live_process(pid: int, start_ticks: int) -> bool:
    if _is_dead_or_zombie(pid):
        return False
    return supervisor._start_ticks(pid) == start_ticks


def _read_runner_pid(outputs_dir: Path) -> tuple[int | None, RunnerTerminationResult | None]:
    try:
        pid = int(run_io.read_text_beneath(outputs_dir, "runner.pid").strip())
    except beneath_io.BeneathPathError as exc:
        logger.warning("refusing to terminate runner in %s: %s", outputs_dir, exc)
        return None, RunnerTerminationResult(status="skipped", reason="path_outside_workspace")
    except FileNotFoundError:
        return None, RunnerTerminationResult(status="skipped", reason="missing_pidfile")
    except OSError:
        return None, RunnerTerminationResult(status="skipped", reason="unreadable_pidfile")
    except ValueError:
        return None, RunnerTerminationResult(status="skipped", reason="invalid_pidfile")
    if pid <= 0:
        logger.warning("refusing to terminate runner in %s: non-positive pid %s", outputs_dir, pid)
        return None, RunnerTerminationResult(status="skipped", pid=pid, reason="invalid_pid")
    return pid, None


def _dead_or_skipped(pid: int, skip_reason: str) -> RunnerTerminationResult:
    if _is_dead_or_zombie(pid):
        return RunnerTerminationResult(status="already_dead", pid=pid, reason="process_not_running")
    return RunnerTerminationResult(status="skipped", pid=pid, reason=skip_reason)


def _verify_live_runner(outputs_dir: Path, pid: int) -> tuple[_VerifiedProc | None, RunnerTerminationResult | None]:
    if _is_dead_or_zombie(pid):
        return None, RunnerTerminationResult(status="already_dead", pid=pid, reason="process_not_running")
    if (pgid := _verified_leader_pgid(outputs_dir, pid)) is None:
        return None, _dead_or_skipped(pid, "not_group_leader")
    if (start_before := supervisor._start_ticks(pid)) is None:
        return None, _dead_or_skipped(pid, "unreadable_proc_stat")
    if not _verified_runner_cmdline(outputs_dir, pid):
        return None, _dead_or_skipped(pid, "identity_mismatch")
    start_after = supervisor._start_ticks(pid)
    if start_after != start_before or _verified_leader_pgid(outputs_dir, pid) != pgid:
        logger.warning("refusing to terminate pid %s in %s: process identity changed", pid, outputs_dir)
        return None, RunnerTerminationResult(status="skipped", pid=pid, reason="identity_changed")
    return _VerifiedProc(pid=pid, pgid=pgid, start_ticks=start_before), None


def _wait_or_escalate(outputs_dir: Path, proc: _VerifiedProc, policy: _WaitPolicy) -> str:
    deadline = policy.clock() + policy.grace_seconds
    while policy.clock() < deadline:
        if not _same_live_process(proc.pid, proc.start_ticks):
            return "sigterm"
        policy.sleep_fn(min(policy.poll_interval, max(0.0, deadline - policy.clock())))
    if _same_live_process(proc.pid, proc.start_ticks) and _verified_leader_pgid(outputs_dir, proc.pid) == proc.pgid:
        process_ops.kill_process_group(proc.pid, leader_only=True)
        return "sigkill"
    return "sigterm"


def terminate_verified_runner(
    outputs_dir: Path,
    *,
    grace_seconds: float = 0.0,
    poll_interval: float = 0.1,
    clock: Callable[[], float] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> RunnerTerminationResult:
    """Verify a detached runner via pidfile, leader PGID, strict cmdline, and start_ticks before terminating."""
    if IS_WINDOWS:
        return RunnerTerminationResult(status="skipped", reason="unsupported_platform")
    pid, read_err = _read_runner_pid(outputs_dir)
    if read_err is not None or pid is None:
        return read_err or RunnerTerminationResult(status="skipped", reason="invalid_pidfile")
    verified, verify_err = _verify_live_runner(outputs_dir, pid)
    if verify_err is not None or verified is None:
        return verify_err or RunnerTerminationResult(status="skipped", pid=pid, reason="identity_mismatch")
    if not process_ops.terminate_process_group(verified.pgid):
        return _dead_or_skipped(verified.pid, "signal_failed")
    reason = "sigterm"
    if grace_seconds > 0.0:
        policy = _WaitPolicy(
            grace_seconds=grace_seconds,
            poll_interval=poll_interval,
            clock=clock or time.monotonic,
            sleep_fn=sleep_fn or time.sleep,
        )
        reason = _wait_or_escalate(outputs_dir, verified, policy)
    return RunnerTerminationResult(status="stopped", pid=verified.pid, reason=reason)


def _terminate_runner(outputs_dir: Path) -> bool:
    """Best-effort SIGTERM to the detached runner's process group; True iff a signal was sent."""
    return terminate_verified_runner(outputs_dir).status == "stopped"
