"""Structured launcher supervisor state and exit reasons persisted in ``status.json``."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from topdown_agent.common.atomic import write_json_atomic
from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.launcher.ports import PortSet
from topdown_agent.platform_layer.launcher_posix import ProcessIdentity

STATUS_SCHEMA_VERSION = 1


class ServiceName(StrEnum):
    """Managed services in startup order."""

    POSTGRES = "postgres"
    VIEWER = "viewer"
    BACKEND = "backend"
    FRONTEND = "frontend"


SERVICE_START_ORDER: tuple[ServiceName, ...] = (
    ServiceName.POSTGRES,
    ServiceName.VIEWER,
    ServiceName.BACKEND,
    ServiceName.FRONTEND,
)
SERVICE_STOP_ORDER: tuple[ServiceName, ...] = tuple(reversed(SERVICE_START_ORDER))


class ServicePhase(StrEnum):
    """Lifecycle phase of a single managed service."""

    STARTING = "starting"
    READY = "ready"
    STOPPING = "stopping"
    STOPPED = "stopped"
    CRASHED = "crashed"
    FAILED = "failed"


class ExitReason(StrEnum):
    """Structured reason recorded whenever a managed service terminates or fails to start."""

    NONE = "none"
    NORMAL_STOP = "normal_stop"
    START_TIMEOUT = "start_timeout"
    PORT_MISMATCH = "port_mismatch"
    EXITED_ZERO = "exited_zero"
    EXITED_NONZERO = "exited_nonzero"
    SIGNALLED = "signalled"
    PROCESS_EXITED = "process_exited"
    SPAWN_FAILED = "spawn_failed"


class SupervisorPhase(StrEnum):
    """Overall lifecycle phase of the supervisor process."""

    STARTING = "starting"
    RUNNING = "running"
    DEGRADED = "degraded"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass(frozen=True)
class ServiceRecord:
    """Persisted runtime state and kernel identity for one managed service."""

    name: ServiceName
    phase: ServicePhase
    pid: int | None
    pgid: int | None
    start_ticks: int | None
    boot_id: str | None
    pid_ns: int | None
    cmdline_marker: str
    port: int | None
    ready: bool
    exit_reason: ExitReason
    exit_code: int | None
    updated_at: str
    detail: str | None = None

    def to_identity(self) -> ProcessIdentity | None:
        """Convert persisted PID fields into a verifiable ``ProcessIdentity``."""
        if self.pid is None or self.pgid is None:
            return None
        return ProcessIdentity(
            pid=self.pid,
            pgid=self.pgid,
            start_ticks=self.start_ticks,
            boot_id=self.boot_id,
            pid_ns=self.pid_ns,
            cmdline_marker=self.cmdline_marker,
        )

    def as_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-compatible dictionary."""
        return {
            "name": self.name.value,
            "phase": self.phase.value,
            "pid": self.pid,
            "pgid": self.pgid,
            "start_ticks": self.start_ticks,
            "boot_id": self.boot_id,
            "pid_ns": self.pid_ns,
            "cmdline_marker": self.cmdline_marker,
            "port": self.port,
            "ready": self.ready,
            "exit_reason": self.exit_reason.value,
            "exit_code": self.exit_code,
            "updated_at": self.updated_at,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServiceRecord:
        """Deserialize a ``ServiceRecord`` from JSON."""
        return cls(
            name=ServiceName(str(data["name"])),
            phase=ServicePhase(str(data["phase"])),
            pid=int(data["pid"]) if data.get("pid") is not None else None,
            pgid=int(data["pgid"]) if data.get("pgid") is not None else None,
            start_ticks=int(data["start_ticks"]) if data.get("start_ticks") is not None else None,
            boot_id=str(data["boot_id"]) if data.get("boot_id") is not None else None,
            pid_ns=int(data["pid_ns"]) if data.get("pid_ns") is not None else None,
            cmdline_marker=str(data.get("cmdline_marker") or ""),
            port=int(data["port"]) if data.get("port") is not None else None,
            ready=bool(data.get("ready", False)),
            exit_reason=ExitReason(str(data.get("exit_reason") or ExitReason.NONE.value)),
            exit_code=int(data["exit_code"]) if data.get("exit_code") is not None else None,
            updated_at=str(data.get("updated_at") or ""),
            detail=str(data["detail"]) if data.get("detail") is not None else None,
        )


@dataclass(frozen=True)
class LauncherStatus:
    """Snapshot of the supervisor and all four services written to ``status.json``."""

    phase: SupervisorPhase
    supervisor_pid: int
    supervisor_pgid: int
    supervisor_start_ticks: int | None
    supervisor_boot_id: str | None
    supervisor_pid_ns: int | None
    runtime_name: str
    workspace: str
    ports: PortSet
    pg_sock_dir: str
    started_at: str
    updated_at: str
    services: dict[str, ServiceRecord]
    error: str | None = None
    schema_version: int = STATUS_SCHEMA_VERSION

    def supervisor_identity(self) -> ProcessIdentity:
        """Return a verifiable ``ProcessIdentity`` for the supervisor process."""
        return ProcessIdentity(
            pid=self.supervisor_pid,
            pgid=self.supervisor_pgid,
            start_ticks=self.supervisor_start_ticks,
            boot_id=self.supervisor_boot_id,
            pid_ns=self.supervisor_pid_ns,
            cmdline_marker="topdown_agent.launcher",
        )

    def as_dict(self) -> dict[str, Any]:
        """Serialize the full supervisor status snapshot."""
        return {
            "schema_version": self.schema_version,
            "phase": self.phase.value,
            "supervisor_pid": self.supervisor_pid,
            "supervisor_pgid": self.supervisor_pgid,
            "supervisor_start_ticks": self.supervisor_start_ticks,
            "supervisor_boot_id": self.supervisor_boot_id,
            "supervisor_pid_ns": self.supervisor_pid_ns,
            "runtime_name": self.runtime_name,
            "workspace": self.workspace,
            "ports": self.ports.as_dict(),
            "pg_sock_dir": self.pg_sock_dir,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "error": self.error,
            "services": {k: v.as_dict() for k, v in self.services.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LauncherStatus:
        """Deserialize a ``LauncherStatus`` snapshot."""
        raw_services = data.get("services") or {}
        services = {
            str(key): ServiceRecord.from_dict(val)
            for key, val in raw_services.items()
            if isinstance(val, dict)
        }
        return cls(
            schema_version=int(data.get("schema_version", STATUS_SCHEMA_VERSION)),
            phase=SupervisorPhase(str(data["phase"])),
            supervisor_pid=int(data["supervisor_pid"]),
            supervisor_pgid=int(data["supervisor_pgid"]),
            supervisor_start_ticks=(
                int(data["supervisor_start_ticks"])
                if data.get("supervisor_start_ticks") is not None
                else None
            ),
            supervisor_boot_id=(
                str(data["supervisor_boot_id"])
                if data.get("supervisor_boot_id") is not None
                else None
            ),
            supervisor_pid_ns=(
                int(data["supervisor_pid_ns"])
                if data.get("supervisor_pid_ns") is not None
                else None
            ),
            runtime_name=str(data["runtime_name"]),
            workspace=str(data["workspace"]),
            ports=PortSet.from_dict(data["ports"]),
            pg_sock_dir=str(data["pg_sock_dir"]),
            started_at=str(data["started_at"]),
            updated_at=str(data["updated_at"]),
            error=str(data["error"]) if data.get("error") is not None else None,
            services=services,
        )


def exit_reason_from_returncode(returncode: int) -> ExitReason:
    """Classify an unexpected child return code into a structured ``ExitReason``."""
    if returncode == 0:
        return ExitReason.EXITED_ZERO
    if returncode < 0:
        return ExitReason.SIGNALLED
    return ExitReason.EXITED_NONZERO


def write_status(path: Path, status: LauncherStatus) -> None:
    """Atomically write ``status.json``."""
    write_json_atomic(path, status.as_dict())


def read_status(path: Path) -> LauncherStatus | None:
    """Read ``status.json``, returning None when absent or corrupt."""
    try:
        data = read_json(path, missing_ok=True, expected_type=dict)
    except StateFileCorrupt:
        return None
    if data is None:
        return None
    try:
        return LauncherStatus.from_dict(data)
    except (KeyError, TypeError, ValueError):
        return None
