"""Diagnostic checks and extension hooks for ``msryzen doctor``."""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from topdown_agent.config.settings import LauncherEnv
from topdown_agent.launcher.paths import (
    PG_SOCKET_MAX_BYTES,
    LauncherError,
    LauncherPaths,
    RuntimeLayout,
    load_current_runtime,
    pg_socket_path_bytes,
)
from topdown_agent.launcher.ports import PortProbe, is_port_free, select_port_group
from topdown_agent.launcher.probes import (
    probe_backend_ready,
    probe_frontend_ready,
    probe_postgres_ready,
    probe_viewer_ready,
)
from topdown_agent.launcher.runner import ProcessRunner, RealProcessRunner
from topdown_agent.launcher.state import LauncherStatus, read_status
from topdown_agent.platform_layer import IS_WINDOWS, bwrap_probe, launcher_posix

_SPOT_CHECK_LIMIT = 16


class CheckStatus(StrEnum):
    """Outcome of a single ``doctor`` diagnostic check."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass(frozen=True)
class DoctorCheck:
    """One named diagnostic result displayed by ``msryzen doctor``."""

    name: str
    status: CheckStatus
    detail: str
    formatted_line: str | None = None


@dataclass(frozen=True)
class DoctorContext:
    """Shared context passed to built-in checks and extension hooks."""

    paths: LauncherPaths
    runtime: RuntimeLayout | None
    status: LauncherStatus | None
    env: LauncherEnv
    runner: ProcessRunner


DoctorHook = Callable[[DoctorContext], list[DoctorCheck]]
BwrapProbeFn = Callable[[], tuple[bool, str]]

#: Extension hook slots reserved for tools (L-4/L-5) and model checks (L-8).
EXTENSION_SLOTS: tuple[str, ...] = ("tools", "models")
_REGISTERED_HOOKS: dict[str, DoctorHook] = {}


def register_doctor_hook(slot: str, hook: DoctorHook) -> None:
    """Register an extension check hook under ``slot`` (e.g. ``"tools"`` or ``"models"``)."""
    _REGISTERED_HOOKS[slot] = hook


def unregister_doctor_hook(slot: str) -> None:
    """Remove a previously registered extension check hook if present."""
    _REGISTERED_HOOKS.pop(slot, None)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_sha256_manifest(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if "  " not in raw:
            raise ValueError(f"malformed line in {path.name}")
        digest, rel = raw.split("  ", 1)
        entries.append((digest.strip(), rel.strip()))
    return entries


def _select_spot_entries(entries: list[tuple[str, str]], limit: int) -> list[tuple[str, str]]:
    if len(entries) <= limit:
        return entries
    step = max(1, len(entries) // limit)
    picked = entries[::step][:limit]
    if entries[-1] not in picked:
        picked[-1] = entries[-1]
    return picked


def check_runtime_layout(paths: LauncherPaths) -> tuple[DoctorCheck, RuntimeLayout | None]:
    """Check ``current.json`` and verify key runtime entry files exist."""
    try:
        runtime = load_current_runtime(paths.data_dir)
    except LauncherError as exc:
        return DoctorCheck("runtime", CheckStatus.FAIL, str(exc)), None
    required = (
        runtime.core_python,
        runtime.node_bin,
        runtime.initdb_bin,
        runtime.pg_ctl_bin,
        runtime.viewer_python,
        runtime.chatui_dir / "server.js",
        runtime.viewer_schema_sql,
        runtime.app_dir / "langgraph.json",
    )
    missing = [str(p.relative_to(runtime.root)) for p in required if not p.is_file()]
    if missing:
        detail = f"missing files in {runtime.name}: {', '.join(missing)}"
        return DoctorCheck("runtime", CheckStatus.FAIL, detail), runtime
    return DoctorCheck("runtime", CheckStatus.PASS, f"{runtime.name} ({runtime.root})"), runtime


def check_files_sha256(runtime: RuntimeLayout | None) -> DoctorCheck:
    """Spot-check entries in ``<runtime>/files.sha256`` when present."""
    if runtime is None:
        return DoctorCheck("files.sha256", CheckStatus.SKIP, "runtime unavailable")
    manifest = runtime.files_sha256
    if not manifest.is_file():
        return DoctorCheck("files.sha256", CheckStatus.WARN, f"{manifest} not present")
    try:
        entries = _parse_sha256_manifest(manifest)
    except (OSError, ValueError) as exc:
        return DoctorCheck("files.sha256", CheckStatus.FAIL, str(exc))
    if not entries:
        return DoctorCheck("files.sha256", CheckStatus.WARN, "files.sha256 is empty")
    sampled = _select_spot_entries(entries, _SPOT_CHECK_LIMIT)
    for expected, rel in sampled:
        target = runtime.root / rel
        if not target.is_file():
            return DoctorCheck("files.sha256", CheckStatus.FAIL, f"missing file: {rel}")
        if _sha256_file(target) != expected:
            return DoctorCheck("files.sha256", CheckStatus.FAIL, f"digest mismatch: {rel}")
    return DoctorCheck("files.sha256", CheckStatus.PASS, f"spot-checked {len(sampled)}/{len(entries)} files")


def check_run_dir(paths: LauncherPaths) -> DoctorCheck:
    """Verify ``run_dir`` permissions (0700) or parent writability if not created yet."""
    if not paths.run_dir.exists():
        return DoctorCheck("run_dir", CheckStatus.WARN, f"{paths.run_dir} not created yet")
    ok, detail = launcher_posix.check_private_dir_mode(paths.run_dir)
    status = CheckStatus.PASS if ok else CheckStatus.FAIL
    return DoctorCheck("run_dir", status, f"{paths.run_dir} ({detail})")


def check_socket_path(paths: LauncherPaths) -> DoctorCheck:
    """Verify PostgreSQL's Unix socket path length is strictly below 100 UTF-8 bytes."""
    length = pg_socket_path_bytes(paths.pg_sock_dir)
    suffix = " (fallback)" if paths.pg_sock_fallback else ""
    if length >= PG_SOCKET_MAX_BYTES:
        return DoctorCheck(
            "socket_path",
            CheckStatus.FAIL,
            f"{paths.pg_sock_dir} socket path is {length} bytes (>= {PG_SOCKET_MAX_BYTES}){suffix}",
        )
    return DoctorCheck(
        "socket_path",
        CheckStatus.PASS,
        f"{paths.pg_sock_dir} ({length}/{PG_SOCKET_MAX_BYTES} bytes){suffix}",
    )


def check_ports(paths: LauncherPaths, status: LauncherStatus | None, port_probe: PortProbe) -> DoctorCheck:
    """Report active ports when running, or verify a free port group when stopped."""
    if status is not None and launcher_posix.is_instance_locked(paths.lock_file):
        ports = status.ports
        return DoctorCheck(
            "ports",
            CheckStatus.PASS,
            f"active fe={ports.frontend} be={ports.backend} viewer={ports.viewer}",
        )
    try:
        ports = select_port_group(probe=port_probe)
    except LauncherError as exc:
        return DoctorCheck("ports", CheckStatus.FAIL, str(exc))
    return DoctorCheck(
        "ports",
        CheckStatus.PASS,
        f"available fe={ports.frontend} be={ports.backend} viewer={ports.viewer}",
    )


def _read_session_token(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def check_services_ready(
    paths: LauncherPaths,
    runtime: RuntimeLayout | None,
    status: LauncherStatus | None,
    runner: ProcessRunner,
) -> DoctorCheck:
    """Probe all four services when an instance is running; report SKIP when stopped."""
    if status is None or not launcher_posix.is_instance_locked(paths.lock_file):
        return DoctorCheck("services", CheckStatus.SKIP, "instance not running")
    if runtime is None:
        return DoctorCheck("services", CheckStatus.FAIL, "running instance without valid runtime")
    token = _read_session_token(paths.token_file)
    home = Path.home()
    username = launcher_posix.current_username()
    results = {
        "postgres": probe_postgres_ready(runtime, paths, runner, home=home, username=username),
        "viewer": probe_viewer_ready(status.ports.viewer),
        "backend": probe_backend_ready(status.ports.backend),
        "frontend": bool(token) and probe_frontend_ready(status.ports.frontend, token),
    }
    failing = [name for name, ok in results.items() if not ok]
    if failing:
        return DoctorCheck("services", CheckStatus.FAIL, f"not ready: {', '.join(failing)}")
    return DoctorCheck("services", CheckStatus.PASS, "all 4 services ready")


def check_bwrap_sandbox(
    runner: ProcessRunner,
    *,
    probe_fn: BwrapProbeFn | None = None,
) -> DoctorCheck:
    """Verify bubblewrap (bwrap) and unprivileged userns availability for custom/workspace packs."""
    if IS_WINDOWS:
        return DoctorCheck("bwrap", CheckStatus.SKIP, "not required on Windows")

    if probe_fn is not None:
        ok, detail = probe_fn()
    else:
        def _run(argv: list[str]) -> bwrap_probe.RunResult:
            return runner.run_oneshot(argv, env={}, cwd=Path("/"), timeout=5.0)

        ok, detail = bwrap_probe.probe_bwrap(run_fn=_run)
    if ok:
        return DoctorCheck("bwrap", CheckStatus.PASS, "ok (bubblewrap userns available)")
    return DoctorCheck("bwrap", CheckStatus.FAIL, f"{detail}. {bwrap_probe.bwrap_remediation(detail)}")


def run_doctor(
    paths: LauncherPaths,
    env: LauncherEnv,
    *,
    runner: ProcessRunner | None = None,
    port_probe: PortProbe = is_port_free,
    extra_hooks: Sequence[DoctorHook] = (),
    bwrap_probe_fn: BwrapProbeFn | None = None,
) -> list[DoctorCheck]:
    """Execute all built-in launcher diagnostics and registered extension hooks."""
    active_runner = runner or RealProcessRunner()
    runtime_check, runtime = check_runtime_layout(paths)
    status = read_status(paths.status_file)
    checks = [
        runtime_check,
        check_files_sha256(runtime),
        check_run_dir(paths),
        check_socket_path(paths),
        check_ports(paths, status, port_probe),
        check_services_ready(paths, runtime, status, active_runner),
        check_bwrap_sandbox(active_runner, probe_fn=bwrap_probe_fn),
    ]
    ctx = DoctorContext(paths=paths, runtime=runtime, status=status, env=env, runner=active_runner)
    for slot in EXTENSION_SLOTS:
        hook = _REGISTERED_HOOKS.get(slot)
        if hook is not None:
            checks.extend(hook(ctx))
    for slot, hook in _REGISTERED_HOOKS.items():
        if slot not in EXTENSION_SLOTS:
            checks.extend(hook(ctx))
    for hook in extra_hooks:
        checks.extend(hook(ctx))
    return checks


def check_launcher_models(ctx: DoctorContext) -> list[DoctorCheck]:
    """Check model configuration and upstream reachability for ``msryzen doctor``."""
    from topdown_agent.config import preflight
    from topdown_agent.config import settings as cfg

    report = preflight.check_models_doctor(ctx.paths.state_dir, env_getter=cfg.secret_env)
    checks: list[DoctorCheck] = []
    for line in preflight.format_models_doctor(report):
        if line.startswith("[FAIL]"):
            status = CheckStatus.FAIL
        elif line.startswith("[WARN]"):
            status = CheckStatus.WARN
        else:
            status = CheckStatus.PASS
        detail = line.split("] ", 1)[1] if "] " in line else line
        checks.append(DoctorCheck("models", status, detail, formatted_line=line))
    return checks


def _register_default_hooks() -> None:
    from topdown_agent.launcher.doctor_tools import check_launcher_tools

    register_doctor_hook("tools", check_launcher_tools)
    register_doctor_hook("models", check_launcher_models)


_register_default_hooks()
