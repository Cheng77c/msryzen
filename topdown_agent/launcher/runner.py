"""Injectable process-runner protocol and real POSIX implementation."""
from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from topdown_agent.launcher.config_gen import ServiceSpec
from topdown_agent.platform_layer import launcher_posix


@dataclass(frozen=True)
class CommandResult:
    """Exit status and captured output of a short one-shot helper command."""

    returncode: int
    stdout: str
    stderr: str


class ManagedProcess(Protocol):
    """Handle to a running supervised child service process."""

    @property
    def pid(self) -> int:
        ...

    def poll(self) -> int | None:
        ...

    def capture_identity(self, cmdline_marker: str) -> launcher_posix.ProcessIdentity | None:
        ...


class ProcessRunner(Protocol):
    """Abstraction over OS process execution and verification for deterministic testing."""

    def run_oneshot(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        timeout: float = 30.0,
    ) -> CommandResult:
        ...

    def start_service(self, spec: ServiceSpec) -> ManagedProcess:
        ...

    def capture_identity(self, pid: int, *, cmdline_marker: str = "") -> launcher_posix.ProcessIdentity | None:
        ...

    def verify_identity(self, identity: launcher_posix.ProcessIdentity) -> bool:
        ...

    def is_listening_on_port(self, identity: launcher_posix.ProcessIdentity, port: int) -> bool:
        ...

    def terminate_group(
        self,
        identity: launcher_posix.ProcessIdentity,
        *,
        grace_seconds: float = 10.0,
    ) -> str:
        ...

    def signal_process(self, identity: launcher_posix.ProcessIdentity, sig_name: str) -> bool:
        ...

    def spawn_supervisor(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        log_path: Path,
    ) -> int:
        ...


class _PopenManagedProcess:
    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        self._proc = proc

    @property
    def pid(self) -> int:
        return self._proc.pid

    def poll(self) -> int | None:
        return self._proc.poll()

    def capture_identity(self, cmdline_marker: str) -> launcher_posix.ProcessIdentity | None:
        return launcher_posix.capture_process_identity(self._proc.pid, cmdline_marker=cmdline_marker)


class RealProcessRunner:
    """Production ``ProcessRunner`` delegating POSIX operations to ``platform_layer.launcher_posix``."""

    def run_oneshot(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        timeout: float = 30.0,
    ) -> CommandResult:
        try:
            proc = subprocess.run(
                list(argv),
                cwd=str(cwd),
                env=dict(env),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return CommandResult(returncode=124, stdout=str(exc.stdout or ""), stderr=f"timeout after {timeout}s")
        except OSError as exc:
            return CommandResult(returncode=127, stdout="", stderr=str(exc))
        return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

    def start_service(self, spec: ServiceSpec) -> ManagedProcess:
        proc = launcher_posix.spawn_service_process(
            spec.argv,
            env=spec.env,
            cwd=spec.cwd,
            log_path=spec.log_path,
        )
        return _PopenManagedProcess(proc)

    def capture_identity(self, pid: int, *, cmdline_marker: str = "") -> launcher_posix.ProcessIdentity | None:
        return launcher_posix.capture_process_identity(pid, cmdline_marker=cmdline_marker)

    def verify_identity(self, identity: launcher_posix.ProcessIdentity) -> bool:
        return launcher_posix.verify_process_identity(identity)

    def is_listening_on_port(self, identity: launcher_posix.ProcessIdentity, port: int) -> bool:
        return launcher_posix.process_tree_listens_on_port(identity, port)

    def terminate_group(
        self,
        identity: launcher_posix.ProcessIdentity,
        *,
        grace_seconds: float = 10.0,
    ) -> str:
        return launcher_posix.terminate_verified_group(identity, grace_seconds=grace_seconds)

    def signal_process(self, identity: launcher_posix.ProcessIdentity, sig_name: str) -> bool:
        return launcher_posix.signal_verified_process(identity, sig_name)

    def spawn_supervisor(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        log_path: Path,
    ) -> int:
        return launcher_posix.spawn_detached(argv, env=env, cwd=cwd, log_path=log_path)
