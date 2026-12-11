"""Tests for Windows compatibility of platform_layer.proc and process_ops."""
from __future__ import annotations

import asyncio
import os
import shutil
import signal
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

from topdown_agent.platform_layer import proc, process_ops
from topdown_agent.service.limits import ResourceLimits


def _noop() -> None:
    return None


class _FakeWindowsDispatchHandle:
    async def wait(self) -> proc.Outcome:
        return proc.Outcome(reason=proc.EXITED, exit_code=0, wall_seconds=0.0, memory_measure="windows_job_commit")

    async def stop(self) -> proc.Outcome:
        return proc.Outcome(reason=proc.CANCELLED, exit_code=1, wall_seconds=0.0, memory_measure="windows_job_commit")


def test_subprocess_spawn_kwargs_and_rlimit_exit_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(process_ops, "IS_WINDOWS", False)
    assert process_ops.subprocess_spawn_kwargs(None) == {"start_new_session": True, "preexec_fn": None}
    assert process_ops.subprocess_spawn_kwargs(_noop) == {"start_new_session": True, "preexec_fn": _noop}

    monkeypatch.setattr(process_ops, "IS_WINDOWS", True)
    assert process_ops.subprocess_spawn_kwargs(None) == {}
    assert process_ops.subprocess_spawn_kwargs(_noop) == {}

    monkeypatch.delattr(signal, "SIGXCPU", raising=False)
    monkeypatch.delattr(signal, "SIGXFSZ", raising=False)
    assert process_ops.rlimit_exit_reason(-9) is None

    monkeypatch.setattr(signal, "SIGXCPU", 24, raising=False)
    monkeypatch.setattr(signal, "SIGXFSZ", 25, raising=False)
    assert process_ops.rlimit_exit_reason(-24) == "limit:CPU"
    assert process_ops.rlimit_exit_reason(-25) == "limit:FSIZE"
    assert process_ops.rlimit_exit_reason(0) is None


@pytest.mark.asyncio
async def test_proc_spawn_wait_and_stop_under_windows_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    limits = ResourceLimits(wall_seconds=10.0, stall_seconds=10.0, rss_bytes=None, core=0, cpu_seconds=5)
    if os.name != "nt":
        from topdown_agent.platform_layer import proc_windows

        dispatched: list[proc.Kind] = []

        async def _fake_spawn_windows(
            kind: proc.Kind, _argv: list[str], _opts: proc_windows.WindowsSpawnOptions,
        ) -> _FakeWindowsDispatchHandle:
            dispatched.append(kind)
            return _FakeWindowsDispatchHandle()

        monkeypatch.setattr(proc, "_windows_platform", lambda: True)
        monkeypatch.setattr(proc_windows, "spawn_windows", _fake_spawn_windows)
        monkeypatch.setattr(os, "killpg", lambda *_a: (_ for _ in ()).throw(AssertionError("POSIX killpg called")))

        handle = await proc.spawn(
            proc.Kind.TASK, [sys.executable, "-c", "print('ok')"], env={}, cwd=tmp_path, limits=limits,
        )
        outcome = await handle.wait()
        assert outcome.reason == proc.EXITED and outcome.exit_code == 0

        stopper = await proc.spawn(
            proc.Kind.TASK, [sys.executable, "-c", "import time; time.sleep(30)"], env={}, cwd=tmp_path, limits=limits,
        )
        assert (await stopper.stop()).reason == proc.CANCELLED

        sess = await proc.spawn(proc.Kind.SESSION, [sys.executable, "-c", "pass"], env={}, cwd=tmp_path)
        assert (await sess.stop()).reason == proc.CANCELLED
        assert dispatched == [proc.Kind.TASK, proc.Kind.TASK, proc.Kind.SESSION]
        return

    # Inherit parent user ACL so restricted-token children under winlaunch can write here.
    owned_win_dir = Path(tempfile.gettempdir()) / f"proc-compat-{uuid.uuid4().hex[:8]}"
    os.makedirs(owned_win_dir, exist_ok=True)
    env = {"SYSTEMROOT": r"C:\Windows"}
    try:
        handle = await proc.spawn(
            proc.Kind.TASK,
            [sys.executable, "-c", "print('ok')"],
            env=env,
            cwd=owned_win_dir,
            limits=limits,
        )
        outcome = await handle.wait()
        assert outcome.reason == proc.EXITED
        assert outcome.exit_code == 0

        ready = owned_win_dir / "ready"
        ready_cmd = f"import pathlib, time; pathlib.Path({str(ready)!r}).write_text('1'); time.sleep(30)"
        stopper = await proc.spawn(
            proc.Kind.TASK,
            [sys.executable, "-c", ready_cmd],
            env=env,
            cwd=owned_win_dir,
            limits=limits,
        )
        deadline = time.monotonic() + 10.0
        while not ready.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert ready.exists()
        stop_outcome = await stopper.stop()
        assert stop_outcome.reason == proc.CANCELLED

        sess = await proc.spawn(
            proc.Kind.SESSION,
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=env,
            cwd=owned_win_dir,
        )
        sess_outcome = await sess.stop()
        assert sess_outcome.reason == proc.CANCELLED
    finally:
        shutil.rmtree(owned_win_dir, ignore_errors=True)
