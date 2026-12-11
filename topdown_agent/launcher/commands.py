"""Implementation of the ``start``, ``stop``, ``status``, ``open``, ``logs``, and ``doctor`` subcommands."""
from __future__ import annotations

import contextlib
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from topdown_agent.common.timeutil import utcnow
from topdown_agent.config.settings import LauncherEnv, secret_env
from topdown_agent.launcher.config_gen import EnvReader, build_base_env, collect_forwarded_backend_env
from topdown_agent.launcher.doctor import BwrapProbeFn, CheckStatus, DoctorHook, run_doctor
from topdown_agent.launcher.paths import LauncherError, LauncherPaths, RuntimeLayout, load_current_runtime
from topdown_agent.launcher.ports import PortProbe, is_port_free
from topdown_agent.launcher.probes import (
    MintCodeError,
    MintCodeResult,
    format_ssh_hint,
    mint_login_code,
    open_url_in_browser,
)
from topdown_agent.launcher.runner import ProcessRunner, RealProcessRunner
from topdown_agent.launcher.state import (
    SERVICE_START_ORDER,
    LauncherStatus,
    ServicePhase,
    SupervisorPhase,
    read_status,
    write_status,
)
from topdown_agent.launcher.supervisor import StopContext, stop_persisted_services
from topdown_agent.platform_layer import launcher_posix

if TYPE_CHECKING:
    from topdown_agent.launcher.autosearch_stop import (
        AutoSearchRunnerOps,
        AutoSearchRunsSource,
        AutoSearchStopRecord,
    )

logger = logging.getLogger(__name__)

_START_WAIT_TIMEOUT_S = 150.0
_STOP_WAIT_TIMEOUT_S = 25.0
_POLL_INTERVAL_S = 0.2


@dataclass(frozen=True)
class CommandDeps:
    """Injectable helpers for CLI command functions."""

    runner: ProcessRunner = field(default_factory=RealProcessRunner)
    port_probe: PortProbe = is_port_free
    bwrap_probe_fn: BwrapProbeFn | None = None
    mint_fn: Callable[[int, str], MintCodeResult] = mint_login_code
    open_fn: Callable[[str], bool] = open_url_in_browser
    clock: Callable[[], float] = time.monotonic
    sleep_fn: Callable[[float], None] = time.sleep
    home: Path | None = None
    username: str | None = None
    hostname: str | None = None
    env_getter: EnvReader = secret_env
    out: TextIO = field(default_factory=lambda: sys.stdout)
    err: TextIO = field(default_factory=lambda: sys.stderr)
    autosearch_runs: AutoSearchRunsSource | None = None
    autosearch_ops: AutoSearchRunnerOps | None = None


def _write_line(stream: TextIO, text: str) -> None:
    stream.write(f"{text}\n")
    stream.flush()


def _read_token(path: Path) -> str | None:
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return token or None


def _build_supervisor_env(
    runtime: RuntimeLayout,
    env: LauncherEnv,
    *,
    home: Path,
    username: str,
    forwarded_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    sup_env = {
        **(dict(forwarded_env) if forwarded_env else {}),
        **build_base_env(runtime.core_bin, home=home, username=username),
        "PYTHONPATH": str(runtime.app_dir),
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if env.xdg_data_home is not None:
        sup_env["XDG_DATA_HOME"] = str(env.xdg_data_home)
    if env.xdg_state_home is not None:
        sup_env["XDG_STATE_HOME"] = str(env.xdg_state_home)
    if env.xdg_runtime_dir is not None:
        sup_env["XDG_RUNTIME_DIR"] = str(env.xdg_runtime_dir)
    return sup_env


def _present_login(
    frontend_port: int,
    token: str,
    env: LauncherEnv,
    deps: CommandDeps,
) -> bool:
    username = launcher_posix.current_username() if deps.username is None else deps.username
    try:
        minted = deps.mint_fn(frontend_port, token)
    except MintCodeError as exc:
        _write_line(deps.err, f"Warning: could not mint one-time login code ({exc}).")
        _write_line(deps.out, f"Frontend listening at: http://127.0.0.1:{frontend_port}/")
        return False
    _write_line(deps.out, f"Login URL (one-time, expires {minted.expires_at}): {minted.login_url}")
    if env.has_graphical_session:
        if not deps.open_fn(minted.login_url):
            _write_line(deps.out, "Open the URL above in your browser (xdg-open unavailable).")
    else:
        hint = format_ssh_hint(frontend_port, username, deps.hostname)
        _write_line(deps.out, f"No graphical session detected. Forward the port with:\n  {hint}")
    return True


def _cleanup_stale_before_start(
    paths: LauncherPaths,
    runtime: RuntimeLayout,
    deps: CommandDeps,
) -> None:
    stale = read_status(paths.status_file)
    if stale is None or stale.phase is SupervisorPhase.STOPPED:
        return
    home = Path.home() if deps.home is None else deps.home
    username = launcher_posix.current_username() if deps.username is None else deps.username
    stop_ctx = StopContext(runtime=runtime, paths=paths, runner=deps.runner, home=home, username=username)
    stop_persisted_services(stale, stop_ctx)


def _wait_for_supervisor_ready(
    paths: LauncherPaths,
    sup_pid: int,
    deps: CommandDeps,
) -> LauncherStatus | None:
    deadline = deps.clock() + _START_WAIT_TIMEOUT_S
    while deps.clock() < deadline:
        status = read_status(paths.status_file)
        if status is not None and status.supervisor_pid == sup_pid:
            if status.phase is SupervisorPhase.RUNNING:
                return status
            if status.phase in (SupervisorPhase.FAILED, SupervisorPhase.STOPPED):
                return status
        if deps.runner.capture_identity(sup_pid) is None:
            return read_status(paths.status_file)
        deps.sleep_fn(_POLL_INTERVAL_S)
    return read_status(paths.status_file)


def cmd_start(
    workspace: Path,
    paths: LauncherPaths,
    env: LauncherEnv,
    *,
    deps: CommandDeps | None = None,
) -> int:
    """Start the daemonized supervisor and wait until all four services are ready."""
    active = deps or CommandDeps()
    if launcher_posix.is_instance_locked(paths.lock_file):
        existing = read_status(paths.status_file)
        pid_hint = f" (pid {existing.supervisor_pid})" if existing else ""
        _write_line(active.err, f"MSRyzen is already running{pid_hint}. Use `msryzen status` or `msryzen stop`.")
        return 1
    if not workspace.is_dir():
        _write_line(active.err, f"Workspace directory does not exist: {workspace}")
        return 1
    try:
        runtime = load_current_runtime(paths.data_dir)
    except LauncherError as exc:
        _write_line(active.err, str(exc))
        return 1
    _cleanup_stale_before_start(paths, runtime, active)
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    launcher_posix.ensure_private_dir(paths.run_dir)
    home = Path.home() if active.home is None else active.home
    username = launcher_posix.current_username() if active.username is None else active.username
    forwarded = collect_forwarded_backend_env(paths.state_dir, env_getter=active.env_getter)
    sup_env = _build_supervisor_env(runtime, env, home=home, username=username, forwarded_env=forwarded)
    argv = (
        str(runtime.core_python),
        "-m",
        "topdown_agent.launcher",
        "_supervise",
        "--workspace",
        str(workspace.resolve()),
    )
    sup_pid = active.runner.spawn_supervisor(
        argv,
        env=sup_env,
        cwd=paths.run_dir,
        log_path=paths.logs_dir / "supervisor.log",
    )
    status = _wait_for_supervisor_ready(paths, sup_pid, active)
    if status is None or status.phase is not SupervisorPhase.RUNNING or status.supervisor_pid != sup_pid:
        detail = status.error if status and status.error else f"check logs in {paths.logs_dir}"
        _write_line(active.err, f"Failed to start MSRyzen: {detail}")
        return 1
    _write_line(
        active.out,
        f"MSRyzen started (pid {status.supervisor_pid}, runtime {status.runtime_name}, workspace {status.workspace}).",
    )
    token = _read_token(paths.token_file)
    if token:
        _present_login(status.ports.frontend, token, env, active)
    return 0


def _try_load_runtime_optional(data_dir: Path) -> RuntimeLayout | None:
    try:
        return load_current_runtime(data_dir)
    except LauncherError:
        return None


def _mark_status_stopped(paths: LauncherPaths, status: LauncherStatus) -> None:
    stopped_services = {
        name: (
            rec
            if rec.phase in (ServicePhase.CRASHED, ServicePhase.FAILED)
            else type(rec)(
                **{
                    **rec.__dict__,
                    "phase": ServicePhase.STOPPED,
                    "ready": False,
                    "updated_at": utcnow(),
                }
            )
        )
        for name, rec in status.services.items()
    }
    write_status(
        paths.status_file,
        LauncherStatus(
            phase=SupervisorPhase.STOPPED,
            supervisor_pid=status.supervisor_pid,
            supervisor_pgid=status.supervisor_pgid,
            supervisor_start_ticks=status.supervisor_start_ticks,
            supervisor_boot_id=status.supervisor_boot_id,
            supervisor_pid_ns=status.supervisor_pid_ns,
            runtime_name=status.runtime_name,
            workspace=status.workspace,
            ports=status.ports,
            pg_sock_dir=status.pg_sock_dir,
            started_at=status.started_at,
            updated_at=utcnow(),
            services=stopped_services,
        ),
    )


def _stop_detached_autosearch_runners(
    paths: LauncherPaths,
    deps: CommandDeps,
) -> tuple[AutoSearchStopRecord, ...]:
    from topdown_agent.launcher.autosearch_stop import (
        AutoSearchStopError,
        format_stop_record,
        stop_autosearch_runners,
    )

    try:
        records = stop_autosearch_runners(
            paths.state_dir,
            runs_source=deps.autosearch_runs,
            runner_ops=deps.autosearch_ops,
            clock=deps.clock,
            sleep_fn=deps.sleep_fn,
        )
    except AutoSearchStopError as exc:
        logger.warning("autosearch runner stop skipped state_dir=%s error=%s", paths.state_dir, exc)
        _write_line(deps.err, f"Warning: could not inspect AutoSearch runners ({exc}).")
        return ()
    for record in records:
        _write_line(deps.out, format_stop_record(record))
    return records


def _stop_supervisor_process(paths: LauncherPaths, status: LauncherStatus, deps: CommandDeps) -> bool:
    if not deps.runner.verify_identity(status.supervisor_identity()):
        return False
    deps.runner.signal_process(status.supervisor_identity(), "SIGTERM")
    deadline = deps.clock() + _STOP_WAIT_TIMEOUT_S
    while deps.clock() < deadline:
        if not launcher_posix.is_instance_locked(paths.lock_file) and not deps.runner.verify_identity(
            status.supervisor_identity()
        ):
            return True
        deps.sleep_fn(_POLL_INTERVAL_S)
    deps.runner.terminate_group(status.supervisor_identity(), grace_seconds=2.0)
    return False


def cmd_stop(paths: LauncherPaths, *, deps: CommandDeps | None = None) -> int:
    """Stop the running supervisor gracefully, residual services, and detached AutoSearch runners."""
    active = deps or CommandDeps()
    locked = launcher_posix.is_instance_locked(paths.lock_file)
    status = read_status(paths.status_file)
    if not locked and (status is None or status.phase is SupervisorPhase.STOPPED):
        records = _stop_detached_autosearch_runners(paths, active)
        if any(rec.status in ("stopped", "already_dead") for rec in records):
            _write_line(active.out, "MSRyzen stopped.")
        else:
            _write_line(active.out, "MSRyzen is not running.")
        return 0
    clean_exit = status is not None and _stop_supervisor_process(paths, status, active)
    if status is not None and not clean_exit:
        runtime = _try_load_runtime_optional(paths.data_dir)
        home = Path.home() if active.home is None else active.home
        username = launcher_posix.current_username() if active.username is None else active.username
        stop_ctx = StopContext(runtime=runtime, paths=paths, runner=active.runner, home=home, username=username)
        stop_persisted_services(status, stop_ctx)
        _mark_status_stopped(paths, status)
    if not clean_exit:
        with contextlib.suppress(OSError):
            paths.token_file.unlink()
    _stop_detached_autosearch_runners(paths, active)
    _write_line(active.out, "MSRyzen stopped.")
    return 0


def cmd_status(paths: LauncherPaths, *, deps: CommandDeps | None = None) -> int:
    """Report supervisor and per-service PID, port, readiness, and crash details."""
    active = deps or CommandDeps()
    status = read_status(paths.status_file)
    locked = launcher_posix.is_instance_locked(paths.lock_file)
    if status is None:
        _write_line(active.out, "MSRyzen is not running.")
        return 1
    sup_alive = locked and active.runner.verify_identity(status.supervisor_identity())
    sup_state = status.phase.value if sup_alive else "stopped"
    sup_line = (
        f"Supervisor: {sup_state} "
        f"(pid={status.supervisor_pid}, runtime={status.runtime_name}, workspace={status.workspace})"
    )
    _write_line(active.out, sup_line)
    all_ready = sup_alive and status.phase is SupervisorPhase.RUNNING
    for svc in SERVICE_START_ORDER:
        rec = status.services.get(svc.value)
        if rec is None:
            continue
        ident = rec.to_identity()
        alive = ident is not None and active.runner.verify_identity(ident)
        port_label = str(rec.port) if rec.port is not None else f"unix:{status.pg_sock_dir}"
        ready_now = alive and rec.ready
        if not ready_now:
            all_ready = False
        keep_phase = alive or rec.phase in (ServicePhase.CRASHED, ServicePhase.FAILED)
        phase_label = rec.phase.value if keep_phase else "stopped"
        reason_suffix = f" exit_reason={rec.exit_reason.value}" if rec.exit_reason.value != "none" else ""
        ready_label = "yes" if ready_now else "no"
        row = (
            f"  {svc.value:10s} pid={rec.pid or '-':<8} port={port_label:<24} "
            f"ready={ready_label:<3} phase={phase_label}{reason_suffix}"
        )
        _write_line(active.out, row)
    return 0 if all_ready else 1


def cmd_open(
    paths: LauncherPaths,
    env: LauncherEnv,
    *,
    deps: CommandDeps | None = None,
) -> int:
    """Mint a fresh one-time login URL for the running instance and open or print it."""
    active = deps or CommandDeps()
    status = read_status(paths.status_file)
    if status is None or not launcher_posix.is_instance_locked(paths.lock_file):
        _write_line(active.err, "MSRyzen is not running. Start it first with `msryzen start`.")
        return 1
    token = _read_token(paths.token_file)
    if not token:
        _write_line(active.err, f"Session token missing: {paths.token_file}")
        return 1
    ok = _present_login(status.ports.frontend, token, env, active)
    return 0 if ok else 1


def _tail_file(path: Path, lines: int) -> list[str]:
    if not path.is_file():
        return []
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return content[-lines:] if lines > 0 else []


def cmd_logs(
    paths: LauncherPaths,
    *,
    service: str | None = None,
    lines: int = 50,
    follow: bool = False,
    deps: CommandDeps | None = None,
) -> int:
    """Tail per-service logs from ``<state>/logs/``."""
    active = deps or CommandDeps()
    valid = ("postgres", "viewer", "backend", "frontend", "supervisor")
    if service is not None and service not in valid:
        _write_line(active.err, f"Unknown service {service!r}; choose from {', '.join(valid)}")
        return 1
    targets = (service,) if service is not None else ("postgres", "viewer", "backend", "frontend")
    for name in targets:
        log_file = paths.logs_dir / f"{name}.log"
        _write_line(active.out, f"==> {log_file} <==")
        for line in _tail_file(log_file, lines):
            _write_line(active.out, line)
    if follow and len(targets) == 1:
        _follow_log(paths.logs_dir / f"{targets[0]}.log", active)
    return 0


def _read_appended_chunk(log_file: Path, offset: int) -> tuple[str, int]:
    if not log_file.is_file():
        return "", offset
    with open(log_file, encoding="utf-8", errors="replace") as fh:
        fh.seek(offset)
        return fh.read(), fh.tell()


def _follow_log(log_file: Path, deps: CommandDeps) -> None:
    offset = log_file.stat().st_size if log_file.is_file() else 0
    try:
        while True:
            chunk, offset = _read_appended_chunk(log_file, offset)
            if chunk:
                deps.out.write(chunk)
                deps.out.flush()
            deps.sleep_fn(0.25)
    except KeyboardInterrupt:
        return


def cmd_doctor(
    paths: LauncherPaths,
    env: LauncherEnv,
    *,
    deps: CommandDeps | None = None,
    extra_hooks: Sequence[DoctorHook] = (),
) -> int:
    """Run launcher diagnostics and return 0 when no checks fail."""
    active = deps or CommandDeps()
    checks = run_doctor(
        paths,
        env,
        runner=active.runner,
        port_probe=active.port_probe,
        extra_hooks=extra_hooks,
        bwrap_probe_fn=active.bwrap_probe_fn,
    )
    failed = False
    for item in checks:
        line = (
            item.formatted_line
            if item.formatted_line is not None
            else f"[{item.status.value:4s}] {item.name}: {item.detail}"
        )
        _write_line(active.out, line)
        if item.status is CheckStatus.FAIL:
            failed = True
    return 1 if failed else 0
