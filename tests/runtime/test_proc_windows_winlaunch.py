"""Tests for Windows Job-object spawning via ``winlaunch.py`` in ``platform_layer.proc``."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import tomllib
import types
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any, cast

import psutil
import pytest

from topdown_agent.platform_layer import proc
from topdown_agent.platform_layer.proc import Kind, SpawnFailed, spawn
from topdown_agent.service.limits import ResourceLimits

_ON_WINDOWS = sys.platform == "win32"
_CLEAR_S = 15.0


class _FakeLauncherProc:
    """Minimal asyncio subprocess double representing ``winlaunch.py``."""

    def __init__(self, *, pid: int = 4242, returncode: int | None = 0) -> None:
        self.pid = pid
        self.returncode = returncode
        self.stdin = None
        self.stdout = None
        self.stderr = None
        self.killed = False
        self._done = asyncio.Event()
        if returncode is not None:
            self._done.set()

    def finish(self, code: int = 0) -> None:
        self.returncode = code
        self._done.set()

    async def wait(self) -> int:
        await self._done.wait()
        return int(self.returncode or 0)

    def kill(self) -> None:
        self.killed = True
        self.finish(1)


def _patch_simulated_win32(
    monkeypatch: pytest.MonkeyPatch,
    exec_impl: Any,
) -> None:
    """Simulate a Windows host on POSIX for unit tests using real OS pipes."""
    monkeypatch.setattr(proc, "_windows_platform", lambda: True)
    monkeypatch.setitem(sys.modules, "msvcrt", types.SimpleNamespace(get_osfhandle=lambda fd: fd))
    monkeypatch.setattr(subprocess, "STARTUPINFO", lambda: types.SimpleNamespace(), raising=False)
    monkeypatch.setattr(os, "set_handle_inheritable", lambda *_a: None, raising=False)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", exec_impl)


def _write_status_lines(argv: tuple[Any, ...], lines: list[bytes]) -> None:
    args = [str(a) for a in argv]
    status_fd = int(args[args.index("--status-handle") + 1])
    dup_fd = os.dup(status_fd)
    try:
        for line in lines:
            os.write(dup_fd, line)
    finally:
        os.close(dup_fd)


def _read_env_file_from_argv(argv: tuple[Any, ...]) -> tuple[str, dict[str, str]]:
    args = [str(a) for a in argv]
    env_path = args[args.index("--env-file") + 1]
    return env_path, json.loads(Path(env_path).read_text(encoding="utf-8"))


# ── Cross-platform unit tests (simulated win32) ─────────────────────────────


@pytest.mark.asyncio
async def test_spawn_dispatches_to_windows_handle_with_expected_argv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from topdown_agent.platform_layer import proc_windows

    seen: dict[str, Any] = {}
    launcher = _FakeLauncherProc(pid=4242, returncode=0)

    async def fake_exec(*argv: Any, **kwargs: Any) -> _FakeLauncherProc:
        seen["argv"] = [str(a) for a in argv]
        seen["kwargs"] = kwargs
        env_path, env_data = _read_env_file_from_argv(argv)
        seen["env_path"] = env_path
        seen["env_data"] = env_data
        _write_status_lines(
            argv,
            [
                b'{"event": "started", "pid": 9001, "token": "inherited"}\n',
                b'{"event": "result", "reason": "exited", "exit_code": 0, "wall_seconds": 0.1, '
                b'"windows_job_commit_peak_bytes": 4096, "tree_cleared": true}\n',
            ],
        )
        return launcher

    _patch_simulated_win32(monkeypatch, fake_exec)
    monkeypatch.setattr(proc_windows._WindowsHandle, "_set_identity", lambda self: None)

    handle = await spawn(
        Kind.TASK,
        [r"C:\tools\prog.exe", "--flag", "val"],
        env={"FOO": "bar", "UNICODE": "值"},
        cwd=tmp_path,
        limits=ResourceLimits(rss_bytes=64 << 20, cpu_seconds=12, wall_seconds=30.5),
        result_path=tmp_path / "res.json",
    )

    assert isinstance(handle, proc_windows._WindowsHandle)
    assert handle.pid == 9001
    assert handle.launcher_pid == 4242
    argv = seen["argv"]
    assert argv[1] == "-I"
    assert argv[2].endswith("winlaunch.py")
    assert "--kind" in argv and argv[argv.index("--kind") + 1] == "task"
    assert "--control-handle" in argv
    assert "--status-handle" in argv
    assert "--env-file" in argv
    assert "--cwd" in argv and argv[argv.index("--cwd") + 1] == str(tmp_path)
    assert "--mem-limit" in argv and argv[argv.index("--mem-limit") + 1] == str(64 << 20)
    assert "--cpu-seconds" in argv and argv[argv.index("--cpu-seconds") + 1] == "12"
    assert "--wall-seconds" in argv and argv[argv.index("--wall-seconds") + 1] == "30.5"
    assert "--result" in argv and argv[argv.index("--result") + 1] == str(tmp_path / "res.json")
    assert argv[argv.index("--") + 1 :] == [r"C:\tools\prog.exe", "--flag", "val"]
    assert seen["env_data"] == {"FOO": "bar", "UNICODE": "值"}
    assert not Path(seen["env_path"]).exists()
    assert seen["kwargs"]["close_fds"] is True
    assert "handle_list" in seen["kwargs"]["startupinfo"].lpAttributeList

    outcome = await handle.wait()
    assert outcome.reason == proc.EXITED
    assert outcome.exit_code == 0
    assert outcome.peak_memory_bytes == 4096
    assert outcome.memory_measure == "windows_job_commit"
    assert outcome.tree_cleared is True


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [Kind.TASK, Kind.SESSION, Kind.SHARED, Kind.SERVICE])
async def test_all_kinds_and_outlives_backend_use_winlaunch_on_win32(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: Kind,
) -> None:
    from topdown_agent.platform_layer import proc_windows

    captured: list[list[str]] = []

    async def fake_exec(*argv: Any, **kwargs: Any) -> _FakeLauncherProc:
        captured.append([str(a) for a in argv])
        _write_status_lines(
            argv,
            [
                b'{"event": "started", "pid": 7777}\n',
                b'{"event": "result", "reason": "exited", "exit_code": 0, "tree_cleared": true}\n',
            ],
        )
        return _FakeLauncherProc(pid=4242, returncode=0)

    _patch_simulated_win32(monkeypatch, fake_exec)
    monkeypatch.setattr(proc_windows._WindowsHandle, "_set_identity", lambda self: None)

    handle = await spawn(
        kind,
        [r"C:\tools\app.exe"],
        env={"A": "1"},
        cwd=tmp_path,
        outlives_backend=True,
    )
    assert isinstance(handle, proc_windows._WindowsHandle)
    assert captured[0][1] == "-I"
    assert captured[0][2].endswith("winlaunch.py")
    assert captured[0][captured[0].index("--kind") + 1] == kind.value
    assert "--control-handle" in captured[0]
    assert "--status-handle" in captured[0]
    assert "--env-file" in captured[0]
    await handle.wait()


def test_launcher_command_interpreter_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    from topdown_agent.platform_layer import proc_windows

    monkeypatch.setenv(proc.LAUNCHER_PYTHON_ENV, r"C:\override\python.exe")
    cmd = proc_windows.launcher_command()
    assert cmd[0] == r"C:\override\python.exe"
    assert cmd[1] == "-I"
    assert cmd[2].endswith("winlaunch.py")

    monkeypatch.delenv(proc.LAUNCHER_PYTHON_ENV, raising=False)
    monkeypatch.setattr(sys, "_base_executable", r"C:\base\python.exe", raising=False)
    assert proc_windows.launcher_command()[0] == r"C:\base\python.exe"

    monkeypatch.setattr(sys, "_base_executable", "", raising=False)
    assert proc_windows.launcher_command()[0] == sys.executable


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limits",
    [
        ResourceLimits(rss_bytes=-1),
        ResourceLimits(cpu_seconds=-5),
        ResourceLimits(wall_seconds=-0.5),
    ],
)
async def test_negative_limits_raise_fail_closed_on_win32(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, limits: ResourceLimits,
) -> None:
    called = False

    async def fail_if_called(*_a: Any, **_kw: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("create_subprocess_exec should not be called")

    _patch_simulated_win32(monkeypatch, fail_if_called)
    with pytest.raises(ValueError):
        await spawn(Kind.TASK, [r"C:\tools\prog.exe"], env={}, cwd=tmp_path, limits=limits)
    assert not called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limits", "expected_unsupported"),
    [
        (ResourceLimits(rss_bytes=64 << 20, cpu_seconds=12, wall_seconds=30.5, fsize_bytes=1024), ("fsize_bytes",)),
        (ResourceLimits(rss_bytes=64 << 20, cpu_seconds=12, wall_seconds=30.5, nproc=16), ("nproc",)),
        (
            ResourceLimits(rss_bytes=64 << 20, cpu_seconds=12, wall_seconds=30.5, fsize_bytes=1024, nproc=16),
            ("fsize_bytes", "nproc"),
        ),
    ],
)
async def test_unsupported_limits_warn_once_and_spawn_with_supported_flags(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    limits: ResourceLimits,
    expected_unsupported: tuple[str, ...],
) -> None:
    from topdown_agent.platform_layer import proc_windows, winlaunch

    captured: list[list[str]] = []

    async def fake_exec(*argv: Any, **_kw: Any) -> _FakeLauncherProc:
        captured.append([str(a) for a in argv])
        _write_status_lines(
            argv,
            [
                b'{"event": "started", "pid": 9100}\n',
                b'{"event": "result", "reason": "exited", "exit_code": 0, "tree_cleared": true}\n',
            ],
        )
        return _FakeLauncherProc(pid=4242, returncode=0)

    _patch_simulated_win32(monkeypatch, fake_exec)
    monkeypatch.setattr(proc_windows._WindowsHandle, "_set_identity", lambda self: None)
    monkeypatch.setattr(proc_windows, "_WARNED_UNSUPPORTED_LIMITS", set(), raising=False)
    assert proc_windows.unsupported_limits(limits) == expected_unsupported

    other = ResourceLimits(nproc=8) if expected_unsupported == ("fsize_bytes",) else ResourceLimits(fsize_bytes=512)
    with caplog.at_level(logging.DEBUG, logger="topdown_agent.platform_layer.proc_windows"):
        for lim in (limits, limits, other):
            handle = await spawn(Kind.TASK, [r"C:\tools\prog.exe"], env={}, cwd=tmp_path, limits=lim)
            await handle.wait()

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    debugs = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(warnings) == 2
    assert len(debugs) == 1
    for name in expected_unsupported:
        assert name in warnings[0] and name in debugs[0]
    assert proc_windows.unsupported_limits(other)[0] in warnings[1]

    argv = captured[0]
    assert "--file-size-limit" not in argv
    assert not any("fsize" in a or "nproc" in a for a in argv[: argv.index("--")])
    assert argv[argv.index("--mem-limit") + 1] == str(64 << 20)
    assert argv[argv.index("--cpu-seconds") + 1] == "12"
    assert argv[argv.index("--wall-seconds") + 1] == "30.5"
    parsed = winlaunch.parse_args(argv[3:])
    assert (parsed.mem_limit, parsed.cpu_seconds, parsed.wall_seconds) == (64 << 20, 12, 30.5)


def test_repo_default_tool_service_limits_build_valid_winlaunch_argv(tmp_path: Path) -> None:
    from topdown_agent.platform_layer import proc_windows, winlaunch
    from topdown_agent.service.limits import resolve_limits

    repo_root = Path(__file__).resolve().parents[2]
    cfg = tomllib.loads((repo_root / "tool_service.toml").read_text(encoding="utf-8"))
    limits = resolve_limits("toppic", cfg["process"]["limits"], total_mem_bytes=16 << 30)
    assert limits.fsize_bytes is not None
    assert proc_windows.unsupported_limits(limits) == ("fsize_bytes",)

    opts = proc_windows.WindowsSpawnOptions(env={}, cwd=str(tmp_path), limits=limits)
    argv = proc_windows.build_launcher_argv(
        Kind.TASK, [r"C:\tools\toppic.exe", "-h"], opts, env_file=r"C:\env.json", handles=(12, 16),
    )
    assert "--file-size-limit" not in argv
    parsed = winlaunch.parse_args(argv[3:])
    assert parsed.mem_limit == limits.rss_bytes
    assert parsed.cpu_seconds == limits.cpu_seconds
    assert parsed.wall_seconds == limits.wall_seconds


@pytest.mark.asyncio
async def test_sandbox_status_token_rejected_on_win32(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _patch_simulated_win32(monkeypatch, lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not spawn")))
    with pytest.raises(ValueError, match="Linux supervisor"):
        await spawn(
            Kind.TASK,
            [r"C:\tools\prog.exe"],
            env={},
            cwd=tmp_path,
            sandbox_status_token="tok-1",
        )


def test_limit_args_maps_supported_limits_and_ignores_core_and_stall() -> None:
    from topdown_agent.platform_layer import proc_windows

    limits = ResourceLimits(
        rss_bytes=1024,
        cpu_seconds=10,
        wall_seconds=2.5,
        core=0,
        stall_seconds=60,
    )
    assert proc_windows.unsupported_limits(limits) == ()
    assert proc_windows.limit_args(limits) == [
        "--mem-limit", "1024",
        "--cpu-seconds", "10",
        "--wall-seconds", "2.5",
    ]
    assert proc_windows.limit_args(ResourceLimits(rss_bytes=0, cpu_seconds=0, wall_seconds=0)) == []
    assert proc_windows.limit_args(None) == []


@pytest.mark.asyncio
async def test_silent_launcher_exit_raises_spawn_failed_and_redacts_args(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from topdown_agent.platform_layer import proc_windows

    env_seen: list[str] = []

    async def fake_exec(*argv: Any, **_kw: Any) -> _FakeLauncherProc:
        env_path, _ = _read_env_file_from_argv(argv)
        env_seen.append(env_path)
        return _FakeLauncherProc(pid=4242, returncode=2)

    _patch_simulated_win32(monkeypatch, fake_exec)
    monkeypatch.setattr(proc_windows, "_STATUS_TOTAL_S", 600.0)

    with pytest.raises(SpawnFailed) as exc_info:
        await asyncio.wait_for(
            spawn(Kind.TASK, [r"C:\secret\run.exe", "--token", "s3cr3t"], env={}, cwd=tmp_path),
            timeout=10,
        )
    outcome = exc_info.value.outcome
    assert outcome.reason == proc.LAUNCHER_LOST
    assert outcome.error is not None
    assert "not started" in outcome.error
    assert "run.exe (2 arguments)" in outcome.error
    assert "s3cr3t" not in outcome.error and "--token" not in outcome.error
    assert env_seen and not Path(env_seen[0]).exists()


@pytest.mark.asyncio
async def test_spawn_failed_result_from_launcher_raises_spawn_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    async def fake_exec(*argv: Any, **_kw: Any) -> _FakeLauncherProc:
        _write_status_lines(
            argv,
            [b'{"event": "result", "reason": "spawn_failed", "exit_code": null, "error": "access denied"}\n'],
        )
        return _FakeLauncherProc(pid=4242, returncode=2)

    _patch_simulated_win32(monkeypatch, fake_exec)

    with pytest.raises(SpawnFailed) as exc_info:
        await spawn(Kind.TASK, [r"C:\tools\missing.exe"], env={}, cwd=tmp_path)
    assert exc_info.value.outcome.reason == proc.SPAWN_FAILED
    assert exc_info.value.outcome.error == "access denied"


@pytest.mark.asyncio
async def test_create_subprocess_oserror_raises_not_started_and_cleans_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    env_seen: list[str] = []

    async def failing_exec(*argv: Any, **_kw: Any) -> Any:
        env_path, _ = _read_env_file_from_argv(argv)
        env_seen.append(env_path)
        raise FileNotFoundError("no python.exe")

    _patch_simulated_win32(monkeypatch, failing_exec)

    with pytest.raises(SpawnFailed) as exc_info:
        await spawn(Kind.TASK, [r"C:\tools\prog.exe"], env={"K": "V"}, cwd=tmp_path)
    assert exc_info.value.outcome.reason == proc.SPAWN_FAILED
    assert exc_info.value.not_started is True
    assert isinstance(exc_info.value.__cause__, FileNotFoundError)
    assert env_seen and not Path(env_seen[0]).exists()


@pytest.mark.asyncio
async def test_started_then_launcher_crash_returns_launcher_lost_never_exited(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from topdown_agent.platform_layer import proc_windows

    async def fake_exec(*argv: Any, **_kw: Any) -> _FakeLauncherProc:
        _write_status_lines(argv, [b'{"event": "started", "pid": 5151}\n'])
        return _FakeLauncherProc(pid=4242, returncode=1)

    _patch_simulated_win32(monkeypatch, fake_exec)
    monkeypatch.setattr(proc_windows._WindowsHandle, "_set_identity", lambda self: None)

    handle = await spawn(Kind.TASK, [r"C:\tools\prog.exe"], env={}, cwd=tmp_path)
    outcome = await asyncio.wait_for(handle.wait(), timeout=10)
    assert outcome.reason == proc.LAUNCHER_LOST
    assert outcome.exit_code is None
    assert outcome.error is not None
    assert "cannot be confirmed" in outcome.error and "not started" not in outcome.error


@pytest.mark.asyncio
async def test_stop_sends_cancel_and_is_idempotent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from topdown_agent.platform_layer import proc_windows

    launcher = _FakeLauncherProc(pid=4242, returncode=None)
    received: list[bytes] = []

    async def fake_exec(*argv: Any, **_kw: Any) -> _FakeLauncherProc:
        args = [str(a) for a in argv]
        ctl_dup = os.dup(int(args[args.index("--control-handle") + 1]))
        st_dup = os.dup(int(args[args.index("--status-handle") + 1]))
        os.write(st_dup, b'{"event": "started", "pid": 8080}\n')

        def _fake_launcher_thread() -> None:
            try:
                data = os.read(ctl_dup, 64)
                received.append(data)
                os.write(
                    st_dup,
                    b'{"event": "result", "reason": "cancelled", "exit_code": 1, "tree_cleared": true}\n',
                )
            finally:
                os.close(ctl_dup)
                os.close(st_dup)
                loop.call_soon_threadsafe(launcher.finish, 1)

        loop = asyncio.get_running_loop()
        threading.Thread(target=_fake_launcher_thread, daemon=True).start()
        return launcher

    _patch_simulated_win32(monkeypatch, fake_exec)
    monkeypatch.setattr(proc_windows._WindowsHandle, "_set_identity", lambda self: None)

    handle = await spawn(Kind.TASK, [r"C:\tools\prog.exe"], env={}, cwd=tmp_path)
    first = await asyncio.wait_for(handle.stop(), timeout=10)
    second = await asyncio.wait_for(handle.stop(), timeout=10)
    assert received == [b"cancel\n"]
    assert first.reason == proc.CANCELLED
    assert first.tree_cleared is True
    assert second == first


@pytest.mark.asyncio
async def test_cancel_during_start_stops_launcher_and_removes_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    launcher = _FakeLauncherProc(pid=4242, returncode=None)
    entered = asyncio.Event()
    env_seen: list[str] = []
    ctl_seen: list[bytes] = []

    async def fake_exec(*argv: Any, **_kw: Any) -> _FakeLauncherProc:
        args = [str(a) for a in argv]
        env_path, _ = _read_env_file_from_argv(argv)
        env_seen.append(env_path)
        ctl_dup = os.dup(int(args[args.index("--control-handle") + 1]))
        st_dup = os.dup(int(args[args.index("--status-handle") + 1]))
        loop = asyncio.get_running_loop()

        def _wait_for_abort() -> None:
            try:
                ctl_seen.append(os.read(ctl_dup, 64))
            finally:
                os.close(ctl_dup)
                os.close(st_dup)
                loop.call_soon_threadsafe(launcher.finish, 1)

        threading.Thread(target=_wait_for_abort, daemon=True).start()
        entered.set()
        return launcher

    _patch_simulated_win32(monkeypatch, fake_exec)

    task = asyncio.create_task(spawn(Kind.TASK, [r"C:\tools\prog.exe"], env={"SECRET": "x"}, cwd=tmp_path))
    await asyncio.wait_for(entered.wait(), timeout=5)
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert env_seen and not Path(env_seen[0]).exists()
    assert launcher.returncode == 1
    assert ctl_seen == [b"cancel\n"]


@pytest.mark.asyncio
async def test_wait_accepts_late_result_and_bounds_stuck_status_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.platform_layer import proc_windows

    events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    handle = proc_windows._WindowsHandle(
        Kind.TASK,
        cast(Any, _FakeLauncherProc(pid=4242, returncode=0)),
        ctl_w=None,
        events=events,
        started=0.0,
    )
    loop.call_later(0.25, events.put_nowait, {"event": "result", "reason": "exited", "exit_code": 0})
    outcome = await asyncio.wait_for(handle.wait(), timeout=5)
    assert outcome.reason == proc.EXITED and outcome.exit_code == 0

    monkeypatch.setattr(proc_windows, "_STATUS_TOTAL_S", 0.25)
    stuck = proc_windows._WindowsHandle(
        Kind.TASK,
        cast(Any, _FakeLauncherProc(pid=4243, returncode=1)),
        ctl_w=None,
        events=asyncio.Queue(),
        started=0.0,
    )
    stuck._saw_started = True
    stuck._command = "tool.exe (0 arguments)"
    lost = await asyncio.wait_for(stuck.wait(), timeout=5)
    assert lost.reason == proc.LAUNCHER_LOST
    assert lost.error is not None and "cannot be confirmed" in lost.error


@pytest.mark.asyncio
async def test_bare_argv0_resolves_via_env_path_on_win32(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from topdown_agent.platform_layer import proc_windows

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("myjava", "myjava.exe"):
        exe = bin_dir / name
        exe.write_text("", encoding="utf-8")
        os.chmod(exe, 0o755)
    expected = shutil.which("myjava", path=str(bin_dir))
    assert expected is not None
    captured: list[list[str]] = []

    async def fake_exec(*argv: Any, **_kw: Any) -> _FakeLauncherProc:
        captured.append([str(a) for a in argv])
        _write_status_lines(argv, [b'{"event": "started", "pid": 9200}\n',
                                   b'{"event": "result", "reason": "exited", "exit_code": 0}\n'])
        return _FakeLauncherProc(pid=4242, returncode=0)

    _patch_simulated_win32(monkeypatch, fake_exec)
    monkeypatch.setattr(proc_windows._WindowsHandle, "_set_identity", lambda self: None)
    handle = await spawn(Kind.TASK, ["myjava", "-version"], env={"PATH": str(bin_dir)}, cwd=tmp_path)
    await handle.wait()
    assert captured[0][captured[0].index("--") + 1 :] == [expected, "-version"]


@pytest.mark.asyncio
async def test_unresolvable_bare_argv0_fails_not_started_without_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    env_tmp = tmp_path / "tmp"
    env_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(env_tmp))
    _patch_simulated_win32(
        monkeypatch, lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not spawn")),
    )
    with pytest.raises(SpawnFailed) as exc_info:
        await spawn(Kind.TASK, ["no-such-tool-xyz", "--help"], env={"PATH": str(tmp_path)}, cwd=tmp_path)
    assert exc_info.value.outcome.reason == proc.SPAWN_FAILED and exc_info.value.not_started is True
    assert exc_info.value.outcome.error is not None and "no-such-tool-xyz" in exc_info.value.outcome.error
    assert list(env_tmp.iterdir()) == []


@pytest.mark.asyncio
async def test_env_json_encodes_lone_surrogate_as_ascii(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from topdown_agent.platform_layer import proc_windows

    seen: dict[str, Any] = {}

    async def fake_exec(*argv: Any, **_kw: Any) -> _FakeLauncherProc:
        args = [str(a) for a in argv]
        raw = Path(args[args.index("--env-file") + 1]).read_bytes()
        seen.update(raw=raw, data=json.loads(raw.decode("ascii")))
        _write_status_lines(argv, [b'{"event": "started", "pid": 9201}\n',
                                   b'{"event": "result", "reason": "exited", "exit_code": 0}\n'])
        return _FakeLauncherProc(pid=4242, returncode=0)

    _patch_simulated_win32(monkeypatch, fake_exec)
    monkeypatch.setattr(proc_windows._WindowsHandle, "_set_identity", lambda self: None)
    handle = await spawn(Kind.TASK, [r"C:\tools\prog.exe"], env={"BAD": "\udc80", "OK": "值"}, cwd=tmp_path)
    await handle.wait()
    assert seen["raw"].isascii() and seen["data"] == {"BAD": "\udc80", "OK": "值"}


@pytest.mark.asyncio
async def test_finish_start_failure_aborts_launcher_and_removes_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    launcher = _FakeLauncherProc(pid=4242, returncode=None)
    env_seen, ctl_seen = [], []

    async def fake_exec(*argv: Any, **_kw: Any) -> _FakeLauncherProc:
        args = [str(a) for a in argv]
        env_seen.append(_read_env_file_from_argv(argv)[0])
        ctl_dup = os.dup(int(args[args.index("--control-handle") + 1]))
        st_dup = os.dup(int(args[args.index("--status-handle") + 1]))
        os.write(st_dup, b'{"event": "started", "pid": "x"}\n')
        loop = asyncio.get_running_loop()

        def _wait_cancel() -> None:
            try:
                ctl_seen.append(os.read(ctl_dup, 64))
            finally:
                os.close(ctl_dup)
                os.close(st_dup)
                loop.call_soon_threadsafe(launcher.finish, 1)

        threading.Thread(target=_wait_cancel, daemon=True).start()
        return launcher

    _patch_simulated_win32(monkeypatch, fake_exec)
    with pytest.raises(ValueError):
        await asyncio.wait_for(spawn(Kind.TASK, [r"C:\tools\prog.exe"], env={"K": "V"}, cwd=tmp_path), timeout=5)
    assert env_seen and not Path(env_seen[0]).exists()
    assert ctl_seen == [b"cancel\n"] and launcher.returncode == 1


@pytest.mark.asyncio
async def test_stop_and_wait_do_not_block_on_saturated_default_executor() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from topdown_agent.platform_layer import proc_windows

    ctl_r, ctl_w = os.pipe()
    launcher = _FakeLauncherProc(pid=4242, returncode=None)
    events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop, received = asyncio.get_running_loop(), []

    def _reader() -> None:
        try:
            received.append(os.read(ctl_r, 64))
            loop.call_soon_threadsafe(events.put_nowait, {"event": "result", "reason": "cancelled", "exit_code": 1})
            loop.call_soon_threadsafe(events.put_nowait, None)
        finally:
            os.close(ctl_r)
            loop.call_soon_threadsafe(launcher.finish, 1)

    threading.Thread(target=_reader, daemon=True).start()
    handle = proc_windows._WindowsHandle(Kind.TASK, cast(Any, launcher), ctl_w=ctl_w, events=events, started=0.0)
    entered, release = threading.Event(), threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(pool)
    blocker = loop.run_in_executor(None, lambda: (entered.set(), release.wait(10)))
    assert entered.wait(5)
    try:
        outcome = await asyncio.wait_for(handle.stop(), timeout=1.5)
    finally:
        release.set()
        await blocker
        pool.shutdown(wait=True)
        handle._close_control()
    assert received == [b"cancel\n"] and outcome.reason == proc.CANCELLED and handle._ctl_w is None


# ── Real Windows process tests (win32 only) ─────────────────────────────────


@pytest.fixture
def win_dir(request: pytest.FixtureRequest) -> Any:
    """Create a temp directory inheriting user ACLs so restricted-token children can access it."""
    slug = "".join(c if c.isalnum() else "-" for c in request.node.name)[:32]
    root = Path(tempfile.gettempdir()) / "winlaunch-3b-tests" / f"{slug}-{uuid.uuid4().hex[:8]}"
    os.makedirs(root, exist_ok=True)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _win_env(work_dir: Path, **extra: str) -> dict[str, str]:
    sysroot = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return {
        "SYSTEMROOT": sysroot,
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TEMP": str(work_dir),
        "TMP": str(work_dir),
        "PATH": os.pathsep.join([os.path.dirname(sys.executable), rf"{sysroot}\System32"]),
        **extra,
    }


def _base_python() -> str:
    return getattr(sys, "_base_executable", "") or sys.executable


async def _wait_pids_gone(pids: list[int], within: float = _CLEAR_S) -> None:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        alive = [p for p in pids if psutil.pid_exists(p)]
        if not alive:
            return
        await asyncio.sleep(0.1)
    alive = [p for p in pids if psutil.pid_exists(p)]
    raise AssertionError(f"processes still alive after {within}s: {alive}")


@pytest.mark.skipif(not _ON_WINDOWS, reason="Windows real-process tests")
@pytest.mark.asyncio
async def test_real_windows_normal_exit_streams_and_pid(win_dir: Path) -> None:
    from topdown_agent.platform_layer import proc_windows

    code = "import os, sys; print('out:' + os.environ['TAG']); sys.stderr.write('err'); sys.exit(7)"
    handle = await spawn(
        Kind.TASK,
        [_base_python(), "-c", code],
        env=_win_env(win_dir, TAG="ok-3b"),
        cwd=win_dir,
    )
    assert isinstance(handle, proc_windows._WindowsHandle)
    assert handle.pid > 0 and handle.pid != handle.launcher_pid
    assert handle.stdout is not None and handle.stderr is not None
    out, err = await asyncio.gather(handle.stdout.read(), handle.stderr.read())
    outcome = await handle.wait()
    assert out.strip() == b"out:ok-3b"
    assert err == b"err"
    assert outcome.reason == proc.EXITED
    assert outcome.exit_code == 7
    assert outcome.memory_measure == "windows_job_commit"
    assert outcome.tree_cleared is True


@pytest.mark.skipif(not _ON_WINDOWS, reason="Windows real-process tests")
@pytest.mark.asyncio
async def test_real_windows_stdout_pipe_flood_does_not_hang(win_dir: Path) -> None:
    code = "import sys; sys.stdout.buffer.write(b'x' * 524288); sys.stdout.buffer.flush()"
    handle = await spawn(
        Kind.TASK,
        [_base_python(), "-c", code],
        env=_win_env(win_dir),
        cwd=win_dir,
    )
    assert handle.stdout is not None
    data = await asyncio.wait_for(handle.stdout.read(), timeout=15)
    outcome = await asyncio.wait_for(handle.wait(), timeout=15)
    assert len(data) == 524288
    assert outcome.reason == proc.EXITED and outcome.exit_code == 0


@pytest.mark.skipif(not _ON_WINDOWS, reason="Windows real-process tests")
@pytest.mark.asyncio
async def test_real_windows_stop_ends_tree_and_is_cancelled(win_dir: Path) -> None:
    gpid_file = win_dir / "grandchild.pid"
    tree_code = textwrap.dedent(
        """
        import pathlib, subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        pathlib.Path(sys.argv[1]).write_text(str(child.pid), encoding="utf-8")
        print("ready", flush=True)
        time.sleep(120)
        """
    )
    handle = await spawn(
        Kind.TASK,
        [_base_python(), "-c", tree_code, str(gpid_file)],
        env=_win_env(win_dir),
        cwd=win_dir,
    )
    assert handle.stdout is not None
    assert (await asyncio.wait_for(handle.stdout.readline(), timeout=15)).strip() == b"ready"
    gpid = int(gpid_file.read_text(encoding="utf-8").strip())
    assert psutil.pid_exists(handle.pid) and psutil.pid_exists(gpid)

    outcome = await handle.stop()
    assert outcome.reason == proc.CANCELLED
    assert outcome.tree_cleared is True
    await _wait_pids_gone([handle.pid, gpid, handle.launcher_pid])
    assert await handle.stop() == outcome


@pytest.mark.skipif(not _ON_WINDOWS, reason="Windows real-process tests")
@pytest.mark.asyncio
async def test_real_windows_wall_limit_kills_tree(win_dir: Path) -> None:
    gpid_file = win_dir / "wall_grandchild.pid"
    tree_code = textwrap.dedent(
        """
        import pathlib, subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        pathlib.Path(sys.argv[1]).write_text(str(child.pid), encoding="utf-8")
        print("ready", flush=True)
        time.sleep(120)
        """
    )
    handle = await spawn(
        Kind.TASK,
        [_base_python(), "-c", tree_code, str(gpid_file)],
        env=_win_env(win_dir),
        cwd=win_dir,
        limits=ResourceLimits(wall_seconds=1.5),
    )
    assert handle.stdout is not None
    assert (await asyncio.wait_for(handle.stdout.readline(), timeout=15)).strip() == b"ready"
    gpid = int(gpid_file.read_text(encoding="utf-8").strip())
    outcome = await asyncio.wait_for(handle.wait(), timeout=20)
    assert outcome.reason == "limit:WALL" and outcome.limit == "WALL"
    assert outcome.tree_cleared is True
    await _wait_pids_gone([handle.pid, gpid, handle.launcher_pid])


@pytest.mark.skipif(not _ON_WINDOWS, reason="Windows real-process tests")
@pytest.mark.asyncio
async def test_real_windows_log_file_handle_inheritance(win_dir: Path) -> None:
    log_path = win_dir / "runner.log"
    done_path = win_dir / "done.flag"
    code = (
        "import pathlib, sys, time; time.sleep(0.2); "
        "print('from-stdout', flush=True); sys.stderr.write('from-stderr\\n'); sys.stderr.flush(); "
        f"pathlib.Path({str(done_path)!r}).write_text('1', encoding='utf-8')"
    )
    log_fh = open(log_path, "wb")  # noqa: SIM115 — explicit close right after spawn
    try:
        handle = await spawn(
            Kind.TASK,
            [_base_python(), "-c", code],
            env=_win_env(win_dir),
            cwd=win_dir,
            stdin=proc.DEVNULL,
            stdout=log_fh,
            stderr=log_fh,
            outlives_backend=True,
        )
    finally:
        log_fh.close()
    outcome = await asyncio.wait_for(handle.wait(), timeout=15)
    assert outcome.reason == proc.EXITED and outcome.exit_code == 0
    assert done_path.exists()
    content = log_path.read_text(encoding="utf-8")
    assert "from-stdout" in content and "from-stderr" in content


@pytest.mark.skipif(not _ON_WINDOWS, reason="Windows real-process tests")
def test_real_windows_run_sync_uses_winlaunch(win_dir: Path) -> None:
    outcome, out, err = proc.run_sync(
        [_base_python(), "-c", "import sys; print('sync-ok'); sys.stderr.write('e')"],
        env=_win_env(win_dir),
        cwd=win_dir,
        limits=ResourceLimits(wall_seconds=10.0),
    )
    assert outcome.reason == proc.EXITED and outcome.exit_code == 0
    assert outcome.memory_measure == "windows_job_commit"
    assert out.strip() == b"sync-ok"
    assert err == b"e"


@pytest.mark.skipif(not _ON_WINDOWS, reason="Windows real-process tests")
@pytest.mark.asyncio
async def test_real_windows_spawn_failed_missing_program(win_dir: Path) -> None:
    with pytest.raises(SpawnFailed) as exc_info:
        await spawn(
            Kind.TASK,
            [str(win_dir / "does-not-exist.exe")],
            env=_win_env(win_dir),
            cwd=win_dir,
        )
    assert exc_info.value.outcome.reason == proc.SPAWN_FAILED


def _backend_terminate_script(repo_root: str, win_dir: Path) -> str:
    grandchild_code = "import time; time.sleep(180)"
    runner_code = textwrap.dedent(
        f"""
        import pathlib, subprocess, sys, time
        g = subprocess.Popen([sys.executable, "-c", {grandchild_code!r}])
        pathlib.Path(sys.argv[1]).write_text(str(g.pid), encoding="utf-8")
        time.sleep(180)
        """
    )
    return textwrap.dedent(
        f"""
        import asyncio, json, os, pathlib, sys, time
        sys.path.insert(0, {repo_root!r})
        from topdown_agent.platform_layer import proc

        async def main():
            work = pathlib.Path(sys.argv[1])
            gpid_file = work / "gpid.txt"
            env = {json.dumps(_win_env(win_dir))}
            handle = await proc.spawn(
                proc.Kind.TASK,
                [{_base_python()!r}, "-c", {runner_code!r}, str(gpid_file)],
                env=env,
                cwd=str(work),
                outlives_backend=True,
            )
            deadline = time.monotonic() + 15.0
            while not (gpid_file.exists() and gpid_file.read_text(encoding="utf-8").strip()):
                assert time.monotonic() < deadline
                await asyncio.sleep(0.05)
            info = {{
                "backend_pid": os.getpid(),
                "launcher_pid": handle.launcher_pid,
                "runner_pid": handle.pid,
                "grandchild_pid": int(gpid_file.read_text(encoding="utf-8").strip()),
            }}
            pathlib.Path(sys.argv[2]).write_text(json.dumps(info), encoding="utf-8")
            await asyncio.sleep(180)

        asyncio.run(main())
        """
    )


def _kill_leftover_pids(info: dict[str, int]) -> None:
    for key in ("grandchild_pid", "runner_pid", "launcher_pid"):
        pid = info.get(key)
        if pid and psutil.pid_exists(pid):
            with suppress(psutil.Error):
                psutil.Process(pid).kill()


@pytest.mark.skipif(not _ON_WINDOWS, reason="Windows real-process tests")
@pytest.mark.asyncio
async def test_real_windows_backend_terminate_kills_outlives_backend_task_and_grandchild(
    win_dir: Path,
) -> None:
    """E2E: killing the backend with TerminateProcess ends an outlives_backend TASK tree."""
    repo_root = str(Path(__file__).resolve().parents[2])
    pids_file = win_dir / "pids.json"
    backend_code = _backend_terminate_script(repo_root, win_dir)

    backend = subprocess.Popen(
        [sys.executable, "-c", backend_code, str(win_dir), str(pids_file)],
        cwd=str(win_dir),
    )
    info: dict[str, int] = {}
    try:
        deadline = time.monotonic() + 20.0
        while not (pids_file.exists() and pids_file.read_text(encoding="utf-8").strip()):
            assert backend.poll() is None, f"fake backend exited early: {backend.returncode}"
            assert time.monotonic() < deadline, "fake backend never recorded child pids"
            await asyncio.sleep(0.05)
        info = json.loads(pids_file.read_text(encoding="utf-8"))
        assert psutil.pid_exists(info["launcher_pid"])
        assert psutil.pid_exists(info["runner_pid"])
        assert psutil.pid_exists(info["grandchild_pid"])

        # Popen.kill() calls Win32 TerminateProcess directly (no graceful cleanup).
        backend.kill()
        backend.wait(timeout=10)

        await _wait_pids_gone(
            [info["runner_pid"], info["grandchild_pid"], info["launcher_pid"]],
            within=_CLEAR_S,
        )
    finally:
        if backend.poll() is None:
            backend.kill()
        _kill_leftover_pids(info)
