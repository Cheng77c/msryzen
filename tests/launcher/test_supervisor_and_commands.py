"""Unit tests for SupervisorController, CLI commands, mint-code contract, and doctor hooks."""
from __future__ import annotations

import http.server
import io
import json
import os
import threading
from pathlib import Path

import pytest

from tests.launcher.conftest import FakeClock, FakeProcessRunner, make_fake_runtime, make_test_paths
from topdown_agent.config.settings import LauncherEnv
from topdown_agent.launcher.commands import (
    CommandDeps,
    cmd_doctor,
    cmd_logs,
    cmd_open,
    cmd_start,
    cmd_status,
    cmd_stop,
)
from topdown_agent.launcher.doctor import CheckStatus, DoctorCheck, register_doctor_hook, unregister_doctor_hook
from topdown_agent.launcher.probes import MintCodeError, MintCodeResult, mint_login_code
from topdown_agent.launcher.state import (
    ExitReason,
    ServiceName,
    ServicePhase,
    SupervisorPhase,
    read_status,
)
from topdown_agent.launcher.supervisor import SupervisorController, SupervisorDeps
from topdown_agent.platform_layer import launcher_posix


def _make_controller(
    tmp_path: Path,
    runner: FakeProcessRunner,
    clock: FakeClock,
    *,
    port_probe=None,
    probe_viewer=None,
    probe_backend=None,
    probe_frontend=None,
    timeout: float = 5.0,
) -> tuple[SupervisorController, Path]:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    workspace = tmp_path / "工作区 test"
    workspace.mkdir(exist_ok=True)
    deps = SupervisorDeps(
        runner=runner,
        port_probe=port_probe or (lambda _p: True),
        clock=clock,
        sleep_fn=clock.sleep,
        token_factory=lambda: "fixed-token-32bytes",
        probe_viewer=probe_viewer or (lambda _p: True),
        probe_backend=probe_backend or (lambda _p: True),
        probe_frontend=probe_frontend or (lambda _p, _t: True),
        home=tmp_path / "home",
        username="tester",
        service_start_timeout=timeout,
        stop_grace_seconds=1.0,
        poll_interval=0.1,
    )
    return SupervisorController(runtime, paths, workspace, deps=deps), workspace


def test_supervisor_cold_and_warm_start_and_reverse_stop(tmp_path: Path) -> None:
    runner = FakeProcessRunner()
    clock = FakeClock()
    ctrl, _ = _make_controller(tmp_path, runner, clock)

    status = ctrl.start_all()
    assert status.phase is SupervisorPhase.RUNNING
    assert all(status.services[s.value].ready for s in ServiceName)
    assert ctrl.paths.ports_file.is_file()
    assert ctrl.paths.langgraph_config_file.is_file()
    assert ctrl.paths.token_file.read_text(encoding="utf-8") == "fixed-token-32bytes"

    oneshot_bins = [Path(argv[0]).name for argv, _, _ in runner.oneshot_calls]
    assert "initdb" in oneshot_bins
    assert "createdb" in oneshot_bins
    initdb_argv = next(argv for argv, _, _ in runner.oneshot_calls if Path(argv[0]).name == "initdb")
    assert "--encoding=UTF8" in initdb_argv
    assert "--locale=C.UTF-8" in initdb_argv
    assert "--auth=peer" in initdb_argv
    pg_isready_argv = next(argv for argv, _, _ in runner.oneshot_calls if Path(argv[0]).name == "pg_isready")
    assert "-d" in pg_isready_argv and "postgres" in pg_isready_argv

    fe_pid = status.services["frontend"].pid
    be_pid = status.services["backend"].pid
    vw_pid = status.services["viewer"].pid
    pg_pid = status.services["postgres"].pid
    ctrl.stop_all(mark_stopped=True)
    assert runner.terminated_order == [fe_pid, be_pid, vw_pid, pg_pid]
    stopped = read_status(ctrl.paths.status_file)
    assert stopped is not None and stopped.phase is SupervisorPhase.STOPPED
    assert not ctrl.paths.token_file.exists()

    # Warm start must not re-run initdb or createdb when PG_VERSION and viewer DB already exist.
    runner.oneshot_calls.clear()
    runner.terminated_order.clear()
    warm_status = ctrl.start_all()
    assert warm_status.phase is SupervisorPhase.RUNNING
    warm_bins = [Path(argv[0]).name for argv, _, _ in runner.oneshot_calls]
    assert "initdb" not in warm_bins
    assert "createdb" not in warm_bins


def test_supervisor_rejects_port_mismatch_when_backend_switches_port(tmp_path: Path) -> None:
    runner = FakeProcessRunner(skip_listening_services={"backend"})
    clock = FakeClock()
    ctrl, _ = _make_controller(tmp_path, runner, clock, timeout=2.0)

    status = ctrl.start_all()
    assert status.phase is SupervisorPhase.FAILED
    assert status.services["backend"].phase is ServicePhase.FAILED
    assert status.services["backend"].exit_reason is ExitReason.PORT_MISMATCH
    assert status.services["backend"].ready is False
    # Viewer and postgres that started before backend must have been stopped in cleanup.
    assert runner.pg_running is False
    assert status.services["viewer"].pid in runner.terminated_order


def test_supervisor_records_service_crash_without_restarting(tmp_path: Path) -> None:
    runner = FakeProcessRunner()
    clock = FakeClock()
    ctrl, _ = _make_controller(tmp_path, runner, clock)

    status = ctrl.start_all()
    assert status.phase is SupervisorPhase.RUNNING
    initial_starts = len(runner.started_specs)

    runner.processes["backend"].returncode = 137
    assert ctrl.check_once() is True
    assert len(runner.started_specs) == initial_starts

    updated = read_status(ctrl.paths.status_file)
    assert updated is not None
    assert updated.phase is SupervisorPhase.DEGRADED
    be = updated.services["backend"]
    assert be.phase is ServicePhase.CRASHED
    assert be.exit_reason is ExitReason.EXITED_NONZERO
    assert be.exit_code == 137
    assert be.ready is False


def test_cmd_start_refuses_when_lock_held(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    make_fake_runtime(paths.data_dir)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    launcher_posix.ensure_private_dir(paths.run_dir)
    lock = launcher_posix.acquire_instance_lock(paths.lock_file)
    assert lock is not None
    try:
        err = io.StringIO()
        rc = cmd_start(workspace, paths, LauncherEnv(), deps=CommandDeps(runner=FakeProcessRunner(), err=err))
        assert rc == 1
        assert "already running" in err.getvalue()
    finally:
        lock.release()


def test_cmd_stop_while_not_running_and_pid_reuse_not_killed(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    runner = FakeProcessRunner()
    out = io.StringIO()
    assert cmd_stop(paths, deps=CommandDeps(runner=runner, out=out)) == 0
    assert "not running" in out.getvalue()

    # Simulate stale status.json after supervisor kill -9 where PID was reused by an unrelated process.
    clock = FakeClock()
    ctrl, _ = _make_controller(tmp_path, runner, clock)
    status = ctrl.start_all()
    reused_pid = status.services["backend"].pid
    assert reused_pid is not None
    runner.live_identities[reused_pid] = launcher_posix.ProcessIdentity(
        pid=reused_pid,
        pgid=reused_pid,
        start_ticks=9999999,
        boot_id="fake-boot",
        pid_ns=42,
        cmdline_marker="unrelated-daemon",
    )
    runner.terminated_order.clear()
    stop_deps = CommandDeps(runner=runner, clock=clock, sleep_fn=clock.sleep, out=io.StringIO())
    assert cmd_stop(ctrl.paths, deps=stop_deps) == 0
    assert reused_pid not in runner.terminated_order
    assert status.services["frontend"].pid in runner.terminated_order


def test_cmd_start_and_open_mint_code_graphical_and_headless_and_404(tmp_path: Path) -> None:
    runner = FakeProcessRunner()
    clock = FakeClock()
    ctrl, workspace = _make_controller(tmp_path, runner, clock)
    status = ctrl.start_all()
    assert status.phase is SupervisorPhase.RUNNING

    # Hold real lock so cmd_open / cmd_status treat instance as running.
    lock = launcher_posix.acquire_instance_lock(ctrl.paths.lock_file)
    assert lock is not None
    try:
        opened: list[str] = []
        out_gui = io.StringIO()
        rc_gui = cmd_open(
            ctrl.paths,
            LauncherEnv(display=":0"),
            deps=CommandDeps(
                runner=runner,
                mint_fn=lambda port, _tok: MintCodeResult("abc123", "2026-12-02T12:00:00Z", f"http://127.0.0.1:{port}/auth?code=abc123"),
                open_fn=lambda url: (opened.append(url), True)[1],
                out=out_gui,
            ),
        )
        assert rc_gui == 0
        assert opened == [f"http://127.0.0.1:{status.ports.frontend}/auth?code=abc123"]
        assert "/auth?code=abc123" in out_gui.getvalue()

        out_ssh = io.StringIO()
        opened_ssh: list[str] = []
        rc_ssh = cmd_open(
            ctrl.paths,
            LauncherEnv(display=None, wayland_display=None),
            deps=CommandDeps(
                runner=runner,
                mint_fn=lambda port, _tok: MintCodeResult("xyz", "2026-12-02T12:00:00Z", f"http://127.0.0.1:{port}/auth?code=xyz"),
                open_fn=lambda url: (opened_ssh.append(url), True)[1],
                username="alice",
                hostname="srv01",
                out=out_ssh,
            ),
        )
        assert rc_ssh == 0
        assert opened_ssh == []
        assert f"ssh -L {status.ports.frontend}:127.0.0.1:{status.ports.frontend} alice@srv01" in out_ssh.getvalue()

        # Prototype 404 on mint-code fails cmd_open with clear error.
        err_404 = io.StringIO()
        rc_404 = cmd_open(
            ctrl.paths,
            LauncherEnv(),
            deps=CommandDeps(
                runner=runner,
                mint_fn=lambda _p, _t: (_ for _ in ()).throw(MintCodeError("HTTP 404", status_code=404)),
                out=io.StringIO(),
                err=err_404,
            ),
        )
        assert rc_404 == 1
        assert "404" in err_404.getvalue()

        # Status reports all four services.
        out_st = io.StringIO()
        runner.register_identity(status.supervisor_identity())
        assert cmd_status(ctrl.paths, deps=CommandDeps(runner=runner, out=out_st)) == 0
        st_text = out_st.getvalue()
        for svc in ("postgres", "viewer", "backend", "frontend"):
            assert svc in st_text
    finally:
        lock.release()
    assert workspace.is_dir()


def test_mint_login_code_against_local_http_fake() -> None:
    expected_token = "secret-token-value"
    received_headers: list[str | None] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            received_headers.append(self.headers.get("X-Topdown-Token"))
            if self.path == "/internal/mint-code" and self.headers.get("X-Topdown-Token") == expected_token:
                body = json.dumps({"code": "oneTime_123", "expires_at": "2026-12-02T12:05:00Z"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(401)
            self.end_headers()

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        res = mint_login_code(port, expected_token)
        assert res.code == "oneTime_123"
        assert res.expires_at == "2026-12-02T12:05:00Z"
        assert res.login_url == f"http://127.0.0.1:{port}/auth?code=oneTime_123"
        assert received_headers[-1] == expected_token

        with pytest.raises(MintCodeError) as exc_info:
            mint_login_code(port, "wrong-token")
        assert exc_info.value.status_code == 401
    finally:
        server.shutdown()
        server.server_close()


def test_cmd_logs_and_cmd_doctor_with_sha256_and_extension_hooks(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir, with_sha256=True)
    launcher_posix.ensure_private_dir(paths.run_dir)
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    (paths.logs_dir / "backend.log").write_text("line1\nline2\nline3\n", encoding="utf-8")

    out_logs = io.StringIO()
    assert cmd_logs(paths, service="backend", lines=2, deps=CommandDeps(out=out_logs)) == 0
    assert "line2" in out_logs.getvalue() and "line3" in out_logs.getvalue()
    assert "line1" not in out_logs.getvalue()

    register_doctor_hook("tools", lambda _ctx: [DoctorCheck("tools", CheckStatus.PASS, "hook ok")])
    try:
        out_doc = io.StringIO()
        rc = cmd_doctor(
            paths,
            LauncherEnv(),
            deps=CommandDeps(
                runner=FakeProcessRunner(),
                port_probe=lambda _p: True,
                bwrap_probe_fn=lambda: (True, "bwrap"),
                out=out_doc,
            ),
            extra_hooks=(lambda _ctx: [DoctorCheck("models", CheckStatus.PASS, "models hook ok")],),
        )
        assert rc == 0
        doc_text = out_doc.getvalue()
        assert "[PASS] runtime:" in doc_text
        assert "[PASS] files.sha256:" in doc_text
        assert "[PASS] run_dir:" in doc_text
        assert "[PASS] socket_path:" in doc_text
        assert "[PASS] tools: hook ok" in doc_text
        assert "[PASS] models: models hook ok" in doc_text
        assert "[WARN] 模型：未配置，请在“设置 → 模型”中完成配置" in doc_text
    finally:
        unregister_doctor_hook("tools")

    # T-5 red checks: tamper a runtime file -> files.sha256 fails; loosen run_dir mode -> run_dir fails.
    (runtime.chatui_dir / "server.js").write_text("tampered\n", encoding="utf-8")
    os.chmod(paths.run_dir, 0o755)
    out_bad = io.StringIO()
    rc_bad = cmd_doctor(
        paths,
        LauncherEnv(),
        deps=CommandDeps(
            runner=FakeProcessRunner(),
            port_probe=lambda _p: True,
            bwrap_probe_fn=lambda: (True, "bwrap"),
            out=out_bad,
        ),
    )
    assert rc_bad == 1
    assert "[FAIL] files.sha256:" in out_bad.getvalue()
    assert "[FAIL] run_dir:" in out_bad.getvalue()


def test_cmd_start_happy_path_and_prototype_404_warning(tmp_path: Path) -> None:
    runner = FakeProcessRunner()
    clock = FakeClock()
    ctrl, workspace = _make_controller(tmp_path, runner, clock)

    def fake_spawn(_argv, _env, _cwd, _log):
        status = ctrl.start_all()
        runner.register_identity(status.supervisor_identity())
        return status.supervisor_pid

    runner.spawn_supervisor_handler = fake_spawn

    out_ok = io.StringIO()
    err_ok = io.StringIO()
    rc_ok = cmd_start(
        workspace,
        ctrl.paths,
        LauncherEnv(),
        deps=CommandDeps(
            runner=runner,
            mint_fn=lambda port, _tok: MintCodeResult("c1", "2026-12-02T12:00:00Z", f"http://127.0.0.1:{port}/auth?code=c1"),
            clock=clock,
            sleep_fn=clock.sleep,
            username="bob",
            hostname="box",
            out=out_ok,
            err=err_ok,
        ),
    )
    assert rc_ok == 0
    assert "/auth?code=c1" in out_ok.getvalue()
    assert "ssh -L 51003:127.0.0.1:51003 bob@box" in out_ok.getvalue()
    assert err_ok.getvalue() == ""

    # Against a prototype frontend whose /internal/mint-code returns 404, start still succeeds with a clear warning.
    out_404 = io.StringIO()
    err_404 = io.StringIO()
    rc_404 = cmd_start(
        workspace,
        ctrl.paths,
        LauncherEnv(),
        deps=CommandDeps(
            runner=runner,
            mint_fn=lambda _p, _t: (_ for _ in ()).throw(MintCodeError("HTTP 404", status_code=404)),
            clock=clock,
            sleep_fn=clock.sleep,
            out=out_404,
            err=err_404,
        ),
    )
    assert rc_404 == 0
    assert "404" in err_404.getvalue()
    assert "http://127.0.0.1:51003/" in out_404.getvalue()


def test_cmd_start_forwards_proxy_and_model_env_refs_to_supervisor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yaml

    from tests.models.conftest import OPENAI_RECORD, record_dict

    runner = FakeProcessRunner()
    clock = FakeClock()
    ctrl, workspace = _make_controller(tmp_path, runner, clock)
    cfg_dir = ctrl.paths.state_dir / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    rec = record_dict(OPENAI_RECORD, api_key="env:START_MODEL_KEY")
    (cfg_dir / "models.yaml").write_text(
        yaml.safe_dump({"version": 1, "models": {"main": rec, "aux": rec}}, sort_keys=False),
        encoding="utf-8",
    )

    for name in (
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY",
        "http_proxy", "https_proxy", "no_proxy", "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("START_MODEL_KEY", "sk-start-forwarded")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("NO_PROXY", "internal.local")
    monkeypatch.setenv("UNRELATED_SHELL_VAR", "must-not-forward")

    captured_env: dict[str, str] = {}

    def fake_spawn(_argv, sup_env, _cwd, _log):
        captured_env.update(sup_env)
        status = ctrl.start_all()
        runner.register_identity(status.supervisor_identity())
        return status.supervisor_pid

    runner.spawn_supervisor_handler = fake_spawn
    rc = cmd_start(
        workspace,
        ctrl.paths,
        LauncherEnv(),
        deps=CommandDeps(
            runner=runner,
            mint_fn=lambda port, _tok: MintCodeResult("c1", "2026-12-02T12:00:00Z", f"http://127.0.0.1:{port}/auth?code=c1"),
            clock=clock,
            sleep_fn=clock.sleep,
            out=io.StringIO(),
            err=io.StringIO(),
        ),
    )
    assert rc == 0
    assert captured_env["START_MODEL_KEY"] == "sk-start-forwarded"
    assert captured_env["HTTPS_PROXY"] == "http://proxy.example:3128"
    assert set(captured_env["NO_PROXY"].split(",")) >= {"internal.local", "127.0.0.1", "localhost"}
    assert "UNRELATED_SHELL_VAR" not in captured_env


