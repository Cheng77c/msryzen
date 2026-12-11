"""Supervisor process managing PostgreSQL, viewer, backend, and frontend lifecycles."""
from __future__ import annotations

import contextlib
import logging
import os
import secrets
import shlex
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from topdown_agent.common.atomic import write_text_atomic
from topdown_agent.common.timeutil import utcnow
from topdown_agent.config.settings import secret_env
from topdown_agent.launcher.config_gen import (
    EnvReader,
    LaunchContext,
    ServiceSpec,
    ToolConfigBuilder,
    build_postgres_env,
    build_service_specs,
    generate_langgraph_config,
    generate_tool_service_config,
    installed_wine_bin_dir,
)
from topdown_agent.launcher.paths import LauncherError, LauncherPaths, RuntimeLayout
from topdown_agent.launcher.ports import PortProbe, PortSet, is_port_free, select_port_group, write_ports
from topdown_agent.launcher.probes import (
    probe_backend_ready,
    probe_frontend_ready,
    probe_postgres_ready,
    probe_viewer_ready,
)
from topdown_agent.launcher.runner import ManagedProcess, ProcessRunner, RealProcessRunner
from topdown_agent.launcher.state import (
    SERVICE_START_ORDER,
    SERVICE_STOP_ORDER,
    ExitReason,
    LauncherStatus,
    ServiceName,
    ServicePhase,
    ServiceRecord,
    SupervisorPhase,
    exit_reason_from_returncode,
    write_status,
)
from topdown_agent.platform_layer import launcher_posix
from topdown_agent.wine_prefix import PrefixResult, ensure_prefix

logger = logging.getLogger(__name__)

_PG_STOP_TIMEOUT_S = 15.0
_PORT_MISMATCH_STREAK = 2


def _default_token() -> str:
    return secrets.token_hex(32)


@dataclass(frozen=True)
class SupervisorDeps:
    """Injectable runtime dependencies and timing parameters for ``SupervisorController``."""

    runner: ProcessRunner = field(default_factory=RealProcessRunner)
    port_probe: PortProbe = is_port_free
    clock: Callable[[], float] = time.monotonic
    sleep_fn: Callable[[float], None] = time.sleep
    token_factory: Callable[[], str] = _default_token
    tool_config_builder: ToolConfigBuilder = generate_tool_service_config
    ensure_wine_prefix: Callable[[Path, Path], PrefixResult] = ensure_prefix
    probe_viewer: Callable[[int], bool] = probe_viewer_ready
    probe_backend: Callable[[int], bool] = probe_backend_ready
    probe_frontend: Callable[[int, str], bool] = probe_frontend_ready
    home: Path | None = None
    username: str | None = None
    env_getter: EnvReader = secret_env
    service_start_timeout: float = 120.0
    stop_grace_seconds: float = 10.0
    poll_interval: float = 0.25
    supervise_tick: float = 0.5


def _read_postmaster_pid(pg_data_dir: Path) -> int | None:
    pid_file = pg_data_dir / "postmaster.pid"
    try:
        first_line = pid_file.read_text(encoding="utf-8").splitlines()[0].strip()
        return int(first_line)
    except (OSError, IndexError, ValueError):
        return None


def _blank_record(name: ServiceName, port: int | None, cmdline_marker: str) -> ServiceRecord:
    return ServiceRecord(
        name=name,
        phase=ServicePhase.STARTING,
        pid=None,
        pgid=None,
        start_ticks=None,
        boot_id=None,
        pid_ns=None,
        cmdline_marker=cmdline_marker,
        port=port,
        ready=False,
        exit_reason=ExitReason.NONE,
        exit_code=None,
        updated_at=utcnow(),
    )


def _record_with_identity(
    record: ServiceRecord,
    identity: launcher_posix.ProcessIdentity | None,
    *,
    phase: ServicePhase,
    ready: bool,
) -> ServiceRecord:
    if identity is None:
        return replace(record, phase=phase, ready=ready, updated_at=utcnow())
    return replace(
        record,
        phase=phase,
        pid=identity.pid,
        pgid=identity.pgid,
        start_ticks=identity.start_ticks,
        boot_id=identity.boot_id,
        pid_ns=identity.pid_ns,
        ready=ready,
        updated_at=utcnow(),
    )


@dataclass(frozen=True)
class StopContext:
    """Shared context for verifying and stopping persisted service processes."""

    runtime: RuntimeLayout | None
    paths: LauncherPaths
    runner: ProcessRunner
    home: Path
    username: str
    grace_seconds: float = 10.0


def stop_postgres_verified(
    ctx: StopContext,
    identity: launcher_posix.ProcessIdentity | None,
) -> str:
    """Stop PostgreSQL via ``pg_ctl stop -m fast`` only if its recorded identity is verified."""
    if identity is None or not ctx.runner.verify_identity(identity):
        return "already_stopped"
    if ctx.runtime is None:
        return ctx.runner.terminate_group(identity, grace_seconds=ctx.grace_seconds)
    env = build_postgres_env(ctx.runtime, home=ctx.home, username=ctx.username)
    result = ctx.runner.run_oneshot(
        (str(ctx.runtime.pg_ctl_bin), "-D", str(ctx.paths.pg_data_dir), "stop", "-m", "fast"),
        env=env,
        cwd=ctx.paths.run_dir,
        timeout=_PG_STOP_TIMEOUT_S,
    )
    if result.returncode == 0 and not ctx.runner.verify_identity(identity):
        return "stopped"
    if not ctx.runner.verify_identity(identity):
        return "stopped"
    return ctx.runner.terminate_group(identity, grace_seconds=ctx.grace_seconds)


def stop_persisted_services(status: LauncherStatus, ctx: StopContext) -> dict[str, str]:
    """Stop any verified-own services recorded in ``status`` in reverse startup order."""
    outcomes: dict[str, str] = {}
    for svc in SERVICE_STOP_ORDER:
        record = status.services.get(svc.value)
        if record is None:
            continue
        identity = record.to_identity()
        if identity is None:
            outcomes[svc.value] = "already_stopped"
            continue
        if svc is ServiceName.POSTGRES:
            outcomes[svc.value] = stop_postgres_verified(ctx, identity)
        else:
            outcomes[svc.value] = ctx.runner.terminate_group(identity, grace_seconds=ctx.grace_seconds)
    return outcomes


class SupervisorController:
    """Lifecycle manager that starts, verifies, supervises, and stops the four services."""

    def __init__(
        self,
        runtime: RuntimeLayout,
        paths: LauncherPaths,
        workspace: Path,
        *,
        deps: SupervisorDeps | None = None,
    ) -> None:
        self.runtime = runtime
        self.paths = paths
        self.workspace = workspace.resolve()
        self.deps = deps or SupervisorDeps()
        self.home = Path.home() if self.deps.home is None else self.deps.home
        self.username = launcher_posix.current_username() if self.deps.username is None else self.deps.username
        self._children: dict[ServiceName, ManagedProcess] = {}
        self._records: dict[str, ServiceRecord] = {}
        self._status: LauncherStatus | None = None
        self._token: str = ""
        self._stop_requested = False

    def request_stop(self, _signum: int = 0) -> None:
        """Signal the supervision loop to begin graceful shutdown."""
        self._stop_requested = True

    def _prepare_directories(self) -> None:
        for directory in (
            self.paths.logs_dir,
            self.paths.pg_data_dir.parent,
            self.paths.trust_dir,
            self.paths.memory_dir,
            self.paths.viewer_data_dir,
            self.paths.wine_prefix_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        launcher_posix.ensure_private_dir(self.paths.run_dir)
        launcher_posix.ensure_private_dir(self.paths.pg_sock_dir)

    def _init_status(self, ports: PortSet) -> None:
        me = os.getpid()
        sup_ident = self.deps.runner.capture_identity(me, cmdline_marker="topdown_agent.launcher")
        now = utcnow()
        self._records = {
            ServiceName.POSTGRES.value: _blank_record(ServiceName.POSTGRES, None, "postgres"),
            ServiceName.VIEWER.value: _blank_record(ServiceName.VIEWER, ports.viewer, "viewer_spa:app"),
            ServiceName.BACKEND.value: _blank_record(ServiceName.BACKEND, ports.backend, "langgraph_cli"),
            ServiceName.FRONTEND.value: _blank_record(ServiceName.FRONTEND, ports.frontend, "server.js|next-server"),
        }
        self._status = LauncherStatus(
            phase=SupervisorPhase.STARTING,
            supervisor_pid=me,
            supervisor_pgid=sup_ident.pgid if sup_ident else me,
            supervisor_start_ticks=sup_ident.start_ticks if sup_ident else None,
            supervisor_boot_id=sup_ident.boot_id if sup_ident else None,
            supervisor_pid_ns=sup_ident.pid_ns if sup_ident else None,
            runtime_name=self.runtime.name,
            workspace=str(self.workspace),
            ports=ports,
            pg_sock_dir=str(self.paths.pg_sock_dir),
            started_at=now,
            updated_at=now,
            services=dict(self._records),
        )
        write_status(self.paths.status_file, self._status)

    def _persist(self, *, phase: SupervisorPhase | None = None, error: str | None = None) -> LauncherStatus:
        assert self._status is not None
        next_phase = self._status.phase if phase is None else phase
        next_error = self._status.error if error is None else error
        self._status = replace(
            self._status,
            phase=next_phase,
            error=next_error,
            updated_at=utcnow(),
            services=dict(self._records),
        )
        write_status(self.paths.status_file, self._status)
        return self._status

    def _ensure_postgres_initialized(self, pg_env: dict[str, str]) -> None:
        if (self.paths.pg_data_dir / "PG_VERSION").is_file():
            return
        self.paths.pg_data_dir.mkdir(parents=True, exist_ok=True)
        res = self.deps.runner.run_oneshot(
            (
                str(self.runtime.initdb_bin),
                "-D",
                str(self.paths.pg_data_dir),
                "-U",
                self.username,
                "--encoding=UTF8",
                "--locale=C.UTF-8",
                "--auth=peer",
            ),
            env=pg_env,
            cwd=self.paths.run_dir,
            timeout=60.0,
        )
        if res.returncode != 0:
            raise LauncherError(f"PostgreSQL initdb failed (rc={res.returncode}): {res.stderr.strip()}")

    def _ensure_viewer_database(self, pg_env: dict[str, str]) -> None:
        check = self.deps.runner.run_oneshot(
            (
                str(self.runtime.psql_bin),
                "-h",
                str(self.paths.pg_sock_dir),
                "-U",
                self.username,
                "-d",
                "postgres",
                "-tAc",
                "SELECT 1 FROM pg_database WHERE datname='viewer'",
            ),
            env=pg_env,
            cwd=self.paths.run_dir,
            timeout=15.0,
        )
        if check.returncode == 0 and check.stdout.strip() == "1":
            return
        created = self.deps.runner.run_oneshot(
            (str(self.runtime.createdb_bin), "-h", str(self.paths.pg_sock_dir), "-U", self.username, "viewer"),
            env=pg_env,
            cwd=self.paths.run_dir,
            timeout=15.0,
        )
        if created.returncode != 0:
            raise LauncherError(f"createdb viewer failed (rc={created.returncode}): {created.stderr.strip()}")
        schema = self.deps.runner.run_oneshot(
            (
                str(self.runtime.psql_bin),
                "-h",
                str(self.paths.pg_sock_dir),
                "-U",
                self.username,
                "-d",
                "viewer",
                "-v",
                "ON_ERROR_STOP=1",
                "-f",
                str(self.runtime.viewer_schema_sql),
            ),
            env=pg_env,
            cwd=self.paths.run_dir,
            timeout=30.0,
        )
        if schema.returncode != 0:
            raise LauncherError(f"viewer schema load failed (rc={schema.returncode}): {schema.stderr.strip()}")

    def _start_postgres(self) -> None:
        pg_env = build_postgres_env(self.runtime, home=self.home, username=self.username)
        self._ensure_postgres_initialized(pg_env)
        pg_opts = f"-k {shlex.quote(str(self.paths.pg_sock_dir))} -c listen_addresses=''"
        res = self.deps.runner.run_oneshot(
            (
                str(self.runtime.pg_ctl_bin),
                "-D",
                str(self.paths.pg_data_dir),
                "-l",
                str(self.paths.logs_dir / "postgres.log"),
                "-o",
                pg_opts,
                "start",
            ),
            env=pg_env,
            cwd=self.paths.run_dir,
            timeout=30.0,
        )
        if res.returncode != 0:
            self._mark_failed(ServiceName.POSTGRES, ExitReason.SPAWN_FAILED, res.returncode, res.stderr.strip())
            raise LauncherError(f"pg_ctl start failed (rc={res.returncode}): {res.stderr.strip()}")
        pg_pid = _read_postmaster_pid(self.paths.pg_data_dir)
        pg_ident = self.deps.runner.capture_identity(pg_pid, cmdline_marker="postgres") if pg_pid else None
        self._wait_postgres_ready(pg_ident)
        self._ensure_viewer_database(pg_env)
        rec = _record_with_identity(
            self._records[ServiceName.POSTGRES.value],
            pg_ident,
            phase=ServicePhase.READY,
            ready=True,
        )
        self._records[ServiceName.POSTGRES.value] = rec
        self._persist()

    def _wait_postgres_ready(self, pg_ident: launcher_posix.ProcessIdentity | None) -> None:
        deadline = self.deps.clock() + self.deps.service_start_timeout
        while True:
            if probe_postgres_ready(
                self.runtime,
                self.paths,
                self.deps.runner,
                home=self.home,
                username=self.username,
            ):
                return
            if self.deps.clock() >= deadline:
                self._mark_failed(ServiceName.POSTGRES, ExitReason.START_TIMEOUT, None, "pg_isready timed out")
                raise LauncherError("PostgreSQL did not become ready before timeout")
            if pg_ident is not None and not self.deps.runner.verify_identity(pg_ident):
                self._mark_failed(ServiceName.POSTGRES, ExitReason.PROCESS_EXITED, None, "postgres exited early")
                raise LauncherError("PostgreSQL exited before becoming ready")
            self.deps.sleep_fn(self.deps.poll_interval)

    def _probe_for_service(self, name: ServiceName, port: int) -> bool:
        if name is ServiceName.VIEWER:
            return self.deps.probe_viewer(port)
        if name is ServiceName.BACKEND:
            return self.deps.probe_backend(port)
        return self.deps.probe_frontend(port, self._token)

    def _mark_failed(
        self,
        name: ServiceName,
        reason: ExitReason,
        exit_code: int | None,
        detail: str,
    ) -> None:
        rec = self._records[name.value]
        self._records[name.value] = replace(
            rec,
            phase=ServicePhase.FAILED,
            ready=False,
            exit_reason=reason,
            exit_code=exit_code,
            detail=detail,
            updated_at=utcnow(),
        )
        self._persist()

    def _start_http_service(self, name: ServiceName, spec: ServiceSpec) -> None:
        assert spec.port is not None
        try:
            proc = self.deps.runner.start_service(spec)
        except OSError as exc:
            self._mark_failed(name, ExitReason.SPAWN_FAILED, None, str(exc))
            raise LauncherError(f"failed to start {name.value}: {exc}") from exc
        self._children[name] = proc
        ident = proc.capture_identity(spec.cmdline_marker)
        self._records[name.value] = _record_with_identity(
            self._records[name.value],
            ident,
            phase=ServicePhase.STARTING,
            ready=False,
        )
        self._persist()
        self._wait_http_service(name, proc, ident, spec.port)

    def _wait_http_service(
        self,
        name: ServiceName,
        proc: ManagedProcess,
        ident: launcher_posix.ProcessIdentity | None,
        port: int,
    ) -> None:
        deadline = self.deps.clock() + self.deps.service_start_timeout
        mismatch_streak = 0
        while True:
            rc = proc.poll()
            if rc is not None:
                reason = exit_reason_from_returncode(rc)
                self._mark_failed(name, reason, rc, f"{name.value} exited with code {rc}")
                raise LauncherError(f"{name.value} exited before becoming ready (rc={rc})")
            if ident is None:
                ident = proc.capture_identity(self._records[name.value].cmdline_marker)
            listening = ident is not None and self.deps.runner.is_listening_on_port(ident, port)
            http_ok = self._probe_for_service(name, port)
            if listening and http_ok:
                self._records[name.value] = _record_with_identity(
                    self._records[name.value],
                    ident,
                    phase=ServicePhase.READY,
                    ready=True,
                )
                self._persist()
                return
            if http_ok and not listening:
                mismatch_streak += 1
                if mismatch_streak >= _PORT_MISMATCH_STREAK:
                    self._fail_port_mismatch(name, port)
            else:
                mismatch_streak = 0
            if self.deps.clock() >= deadline:
                if not listening:
                    self._fail_port_mismatch(name, port)
                self._mark_failed(name, ExitReason.START_TIMEOUT, None, f"{name.value} health probe timed out")
                raise LauncherError(f"{name.value} did not become ready on port {port} before timeout")
            self.deps.sleep_fn(self.deps.poll_interval)

    def _fail_port_mismatch(self, name: ServiceName, port: int) -> None:
        detail = f"{name.value} is not listening on expected port {port}"
        self._mark_failed(name, ExitReason.PORT_MISMATCH, None, detail)
        raise LauncherError(detail)

    def _ensure_wine_prefix(self) -> None:
        wine_bin_dir = installed_wine_bin_dir(self.paths.data_dir)
        if wine_bin_dir is None:
            return
        started = self.deps.clock()
        result = self.deps.ensure_wine_prefix(wine_bin_dir, self.paths.wine_prefix_dir)
        elapsed = max(0.0, self.deps.clock() - started)
        if not result.ok:
            raise LauncherError(f"wine prefix initialization failed: {result.reason}")
        logger.info("wine prefix %s in %.2fs", result.status, elapsed)

    def _import_bundled_offline_packs(self) -> None:
        offline_dir = self.runtime.packs_offline_dir
        if not offline_dir.is_dir():
            return
        from topdown_agent.launcher import offline_packs
        from topdown_agent.service import tool_supply

        synced, manifest_sha = offline_packs.is_bundled_manifest_synced(
            offline_dir,
            state_dir=self.paths.state_dir,
            tools_root=self.paths.tools_dir,
        )
        if synced:
            logger.info("bundled offline packs already synced (manifest sha256=%s)", manifest_sha)
            return
        try:
            summary = tool_supply.import_offline_packs(
                offline_dir,
                state_dir=self.paths.state_dir,
                tools_root=self.paths.tools_dir,
            )
        except tool_supply.OfflineImportError as exc:
            hint = f" {exc.next_step}" if exc.next_step else ""
            raise LauncherError(f"bundled offline pack import failed: {exc}{hint}") from exc
        for item in summary["imported"]:
            logger.info("offline pack %s@%s (imported) -> %s", item["suite"], item["version"], item["root"])
        for item in summary["skipped"]:
            logger.info("offline pack %s@%s (skipped) -> %s", item["suite"], item["version"], item["root"])

    def start_all(self) -> LauncherStatus:
        """Initialize state, generate configs, and start all four services in order."""
        self._prepare_directories()
        self._import_bundled_offline_packs()
        self._token = self.deps.token_factory()
        write_text_atomic(self.paths.token_file, self._token, mode=0o600)
        ports = select_port_group(probe=self.deps.port_probe)
        write_ports(self.paths.ports_file, ports, self.paths.pg_sock_dir)
        generate_langgraph_config(self.runtime.app_dir, self.paths.langgraph_config_file)
        ctx = LaunchContext(
            runtime=self.runtime,
            paths=self.paths,
            ports=ports,
            workspace=self.workspace,
            token=self._token,
            home=self.home,
            username=self.username,
            tool_config_builder=self.deps.tool_config_builder,
            env_getter=self.deps.env_getter,
        )
        specs = build_service_specs(ctx)
        self._init_status(ports)
        try:
            self._start_postgres()
            for svc in (ServiceName.VIEWER, ServiceName.BACKEND, ServiceName.FRONTEND):
                if svc is ServiceName.BACKEND:
                    self._ensure_wine_prefix()
                self._start_http_service(svc, specs[svc.value])
        except LauncherError as exc:
            logger.error("startup failed: %s", exc)
            self._persist(phase=SupervisorPhase.FAILED, error=str(exc))
            self.stop_all(mark_stopped=False)
            assert self._status is not None
            return self._status
        return self._persist(phase=SupervisorPhase.RUNNING, error=None)

    def check_once(self) -> bool:
        """Inspect all running services once and record any crash in ``status.json``."""
        crashed = False
        for svc in SERVICE_START_ORDER:
            rec = self._records.get(svc.value)
            if rec is None or rec.phase is not ServicePhase.READY:
                continue
            if svc is ServiceName.POSTGRES:
                ident = rec.to_identity()
                if ident is not None and not self.deps.runner.verify_identity(ident):
                    self._record_crash(svc, ExitReason.PROCESS_EXITED, None, "postgres process exited")
                    crashed = True
                continue
            proc = self._children.get(svc)
            rc = proc.poll() if proc is not None else None
            if rc is not None:
                reason = exit_reason_from_returncode(rc)
                self._record_crash(svc, reason, rc, f"{svc.value} exited with code {rc}")
                crashed = True
        if crashed:
            self._persist(phase=SupervisorPhase.DEGRADED)
        return crashed

    def _record_crash(self, name: ServiceName, reason: ExitReason, exit_code: int | None, detail: str) -> None:
        logger.error("supervised service crashed: %s (%s)", name.value, detail)
        rec = self._records[name.value]
        self._records[name.value] = replace(
            rec,
            phase=ServicePhase.CRASHED,
            ready=False,
            exit_reason=reason,
            exit_code=exit_code,
            detail=detail,
            updated_at=utcnow(),
        )

    def stop_all(self, *, mark_stopped: bool = True) -> None:
        """Gracefully stop all started services in reverse order, verifying process identity."""
        if self._status is not None and mark_stopped:
            self._persist(phase=SupervisorPhase.STOPPING)
        stop_ctx = StopContext(
            runtime=self.runtime,
            paths=self.paths,
            runner=self.deps.runner,
            home=self.home,
            username=self.username,
            grace_seconds=self.deps.stop_grace_seconds,
        )
        for svc in SERVICE_STOP_ORDER:
            rec = self._records.get(svc.value)
            if rec is None:
                continue
            ident = rec.to_identity()
            if ident is not None:
                if svc is ServiceName.POSTGRES:
                    stop_postgres_verified(stop_ctx, ident)
                else:
                    self.deps.runner.terminate_group(ident, grace_seconds=self.deps.stop_grace_seconds)
            if mark_stopped and rec.phase not in (ServicePhase.CRASHED, ServicePhase.FAILED):
                self._records[svc.value] = replace(
                    rec,
                    phase=ServicePhase.STOPPED,
                    ready=False,
                    exit_reason=ExitReason.NORMAL_STOP,
                    updated_at=utcnow(),
                )
        with contextlib.suppress(OSError):
            self.paths.token_file.unlink()
        if self._status is not None and mark_stopped:
            self._persist(phase=SupervisorPhase.STOPPED)

    def run_forever(self, lock: launcher_posix.InstanceLock) -> int:
        """Start all services, supervise until signalled, then shut down cleanly."""
        launcher_posix.install_termination_handlers(self.request_stop, ignore_sighup=True)
        try:
            status = self.start_all()
            if status.phase is not SupervisorPhase.RUNNING:
                return 1
            while not self._stop_requested:
                self.check_once()
                self.deps.sleep_fn(self.deps.supervise_tick)
            self.stop_all(mark_stopped=True)
            return 0
        finally:
            lock.release()
