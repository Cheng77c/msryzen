"""Shared fakes and fixtures for launcher unit tests."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from topdown_agent.launcher.config_gen import ServiceSpec
from topdown_agent.launcher.paths import LauncherPaths, RuntimeLayout
from topdown_agent.launcher.runner import CommandResult
from topdown_agent.platform_layer.launcher_posix import ProcessIdentity


class FakeClock:
    """Deterministic monotonic clock paired with a non-blocking sleep callback."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += max(seconds, 0.01)


@dataclass
class FakeManagedProcess:
    """In-memory handle mimicking a spawned service child process."""

    pid: int
    spec: ServiceSpec
    identity: ProcessIdentity
    returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def capture_identity(self, cmdline_marker: str) -> ProcessIdentity | None:
        if self.returncode is not None:
            return None
        return ProcessIdentity(
            pid=self.identity.pid,
            pgid=self.identity.pgid,
            start_ticks=self.identity.start_ticks,
            boot_id=self.identity.boot_id,
            pid_ns=self.identity.pid_ns,
            cmdline_marker=cmdline_marker,
        )


@dataclass
class FakeProcessRunner:
    """Deterministic fake ``ProcessRunner`` recording all invocations and process state."""

    next_pid: int = 20000
    oneshot_calls: list[tuple[tuple[str, ...], dict[str, str], Path]] = field(default_factory=list)
    started_specs: list[ServiceSpec] = field(default_factory=list)
    processes: dict[str, FakeManagedProcess] = field(default_factory=dict)
    live_identities: dict[int, ProcessIdentity] = field(default_factory=dict)
    listening_ports: dict[int, set[int]] = field(default_factory=dict)
    terminated_order: list[int] = field(default_factory=list)
    signalled: list[tuple[int, str]] = field(default_factory=list)
    oneshot_handler: Callable[[Sequence[str], Mapping[str, str], Path], CommandResult] | None = None
    spawn_supervisor_handler: Callable[[Sequence[str], Mapping[str, str], Path, Path], int] | None = None
    pg_pid: int = 19000
    viewer_db_exists: bool = False
    pg_running: bool = False
    skip_listening_services: set[str] = field(default_factory=set)

    def _alloc_pid(self) -> int:
        pid = self.next_pid
        self.next_pid += 1
        return pid

    def register_identity(self, identity: ProcessIdentity) -> None:
        self.live_identities[identity.pid] = identity

    def run_oneshot(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        timeout: float = 30.0,
    ) -> CommandResult:
        del timeout
        self.oneshot_calls.append((tuple(argv), dict(env), cwd))
        if self.oneshot_handler is not None:
            return self.oneshot_handler(argv, env, cwd)
        cmd = Path(argv[0]).name
        if cmd == "initdb":
            data_dir = Path(argv[argv.index("-D") + 1])
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "PG_VERSION").write_text("18\n", encoding="utf-8")
            return CommandResult(0, "ok", "")
        if cmd == "pg_ctl":
            data_dir = Path(argv[argv.index("-D") + 1])
            action = argv[-1]
            if action == "start":
                self.pg_running = True
                (data_dir / "postmaster.pid").write_text(f"{self.pg_pid}\n", encoding="utf-8")
                self.live_identities[self.pg_pid] = ProcessIdentity(
                    pid=self.pg_pid,
                    pgid=self.pg_pid,
                    start_ticks=500,
                    boot_id="fake-boot",
                    pid_ns=42,
                    cmdline_marker="postgres",
                )
                return CommandResult(0, "started", "")
            if "stop" in argv:
                self.pg_running = False
                self.live_identities.pop(self.pg_pid, None)
                self.terminated_order.append(self.pg_pid)
                return CommandResult(0, "stopped", "")
        if cmd == "pg_isready":
            return CommandResult(0 if self.pg_running else 2, "", "")
        if cmd == "psql" and "pg_database" in " ".join(argv):
            return CommandResult(0, "1\n" if self.viewer_db_exists else "\n", "")
        if cmd == "createdb":
            self.viewer_db_exists = True
            return CommandResult(0, "", "")
        return CommandResult(0, "", "")

    def start_service(self, spec: ServiceSpec) -> FakeManagedProcess:
        self.started_specs.append(spec)
        pid = self._alloc_pid()
        ident = ProcessIdentity(
            pid=pid,
            pgid=pid,
            start_ticks=1000 + pid,
            boot_id="fake-boot",
            pid_ns=42,
            cmdline_marker=spec.cmdline_marker,
        )
        proc = FakeManagedProcess(pid=pid, spec=spec, identity=ident)
        self.processes[spec.name] = proc
        self.live_identities[pid] = ident
        if spec.port is not None and spec.name not in self.skip_listening_services:
            self.listening_ports.setdefault(pid, set()).add(spec.port)
        return proc

    def capture_identity(self, pid: int, *, cmdline_marker: str = "") -> ProcessIdentity | None:
        ident = self.live_identities.get(pid)
        if ident is None:
            return None
        return ProcessIdentity(
            pid=ident.pid,
            pgid=ident.pgid,
            start_ticks=ident.start_ticks,
            boot_id=ident.boot_id,
            pid_ns=ident.pid_ns,
            cmdline_marker=cmdline_marker or ident.cmdline_marker,
        )

    def verify_identity(self, identity: ProcessIdentity) -> bool:
        live = self.live_identities.get(identity.pid)
        if live is None:
            return False
        if identity.start_ticks is not None and live.start_ticks != identity.start_ticks:
            return False
        if identity.boot_id is not None and live.boot_id != identity.boot_id:
            return False
        if identity.pid_ns is not None and live.pid_ns != identity.pid_ns:
            return False
        if not identity.cmdline_marker:
            return True
        parts = [part for part in identity.cmdline_marker.split("|") if part]
        return any(part in live.cmdline_marker for part in parts)

    def is_listening_on_port(self, identity: ProcessIdentity, port: int) -> bool:
        if not self.verify_identity(identity):
            return False
        return port in self.listening_ports.get(identity.pid, set())

    def terminate_group(self, identity: ProcessIdentity, *, grace_seconds: float = 10.0) -> str:
        del grace_seconds
        if not self.verify_identity(identity):
            return "identity_mismatch"
        self.terminated_order.append(identity.pid)
        self.live_identities.pop(identity.pid, None)
        self.listening_ports.pop(identity.pid, None)
        for proc in self.processes.values():
            if proc.pid == identity.pid and proc.returncode is None:
                proc.returncode = 0
        return "stopped"

    def signal_process(self, identity: ProcessIdentity, sig_name: str) -> bool:
        if not self.verify_identity(identity):
            return False
        self.signalled.append((identity.pid, sig_name))
        return True

    def spawn_supervisor(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        log_path: Path,
    ) -> int:
        if self.spawn_supervisor_handler is not None:
            return self.spawn_supervisor_handler(argv, env, cwd, log_path)
        pid = self._alloc_pid()
        self.live_identities[pid] = ProcessIdentity(
            pid=pid,
            pgid=pid,
            start_ticks=2000 + pid,
            boot_id="fake-boot",
            pid_ns=42,
            cmdline_marker="topdown_agent.launcher",
        )
        return pid


def make_fake_runtime(
    data_dir: Path,
    name: str = "runtime-0.2.0-test",
    *,
    previous: str | None = None,
    with_sha256: bool = True,
) -> RuntimeLayout:
    """Create a minimal installed runtime directory tree and ``current.json`` for tests."""
    root = data_dir / name
    files = {
        "core/bin/python": "#!/bin/sh\n",
        "core/bin/node": "#!/bin/sh\n",
        "core/bin/initdb": "#!/bin/sh\n",
        "core/bin/pg_ctl": "#!/bin/sh\n",
        "core/bin/pg_isready": "#!/bin/sh\n",
        "core/bin/createdb": "#!/bin/sh\n",
        "core/bin/psql": "#!/bin/sh\n",
        "viewer-env/bin/python": "#!/bin/sh\n",
        "chatui/server.js": "// fake next standalone\n",
        "viewer/back/viewer_spa.py": "# fake viewer\n",
        "viewer/front/dist/index.html": "<html></html>\n",
        "viewer/schema.sql": "CREATE TABLE dummy(id INT);\n",
        "app/tool_service.toml": "[tools]\n",
        "app/templates/README.txt": "tpl\n",
        "app/langgraph.json": json.dumps(
            {
                "dependencies": ["."],
                "graphs": {"topdown_agent": "./studio_entry.py:graph"},
                "env": ".env.studio",
                "checkpointer": {"path": "./topdown_agent/agent/checkpointer.py:generate_checkpointer"},
                "http": {"app": "./topdown_agent/api/app.py:app"},
            },
            indent=2,
        ),
    }
    manifest_lines: list[str] = []
    for rel, content in sorted(files.items()):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        manifest_lines.append(f"{digest}  {rel}\n")
    if with_sha256:
        (root / "files.sha256").write_text("".join(manifest_lines), encoding="utf-8")
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "current.json").write_text(
        json.dumps({"current": name, "previous": previous}),
        encoding="utf-8",
    )
    return RuntimeLayout(name=name, previous=previous, root=root)


def make_test_paths(tmp_path: Path, *, use_xdg_runtime: bool = True) -> LauncherPaths:
    """Create isolated ``LauncherPaths`` rooted under ``tmp_path``."""
    data_dir = tmp_path / "share" / "msryzen"
    state_dir = tmp_path / "state" / "msryzen"
    run_dir = (tmp_path / "xdg_run" / "msryzen") if use_xdg_runtime else (state_dir / "run")
    pg_sock_dir = run_dir / "pg"
    return LauncherPaths(
        data_dir=data_dir,
        state_dir=state_dir,
        run_dir=run_dir,
        run_dir_from_xdg=use_xdg_runtime,
        pg_sock_dir=pg_sock_dir,
        pg_sock_fallback=False,
    )
