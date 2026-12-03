"""Liveness and resume-start boundaries exercised through the real run store."""
import asyncio
import errno
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.runtime.experimentalist import agent_bridge as bridge
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

SWEEP_THREAD = "t-sweep"


@pytest.fixture
async def run(tmp_path, monkeypatch):
    # This process opened the state, so it holds the state directory: it is the backend.
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    outputs = tmp_path / "runs with spaces" / "old"
    outputs.mkdir(parents=True)
    (outputs / "config.yaml").write_text("run_id: old\n", encoding="utf-8")
    monkeypatch.setattr(bridge, "_RUNNERS", {})
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    await store.insert_run("old", "{}", state="CREATED", outputs_dir=str(outputs), thread_id=SWEEP_THREAD)
    manager = bridge.SweepManager(store, state_db_file(tmp_path), outputs.parent)
    yield manager, store, outputs
    await js.close()


@pytest.mark.parametrize(
    "state,pidfile,returncode,expected",
    [
        ("CREATED", True, "no handle", "CREATED"),
        ("CREATED", False, "no handle", "CREATED"),
        ("CREATED", True, None, "CREATED"),
        ("CREATED", True, 0, "INTERRUPTED"),
        ("RUNNING", True, "no handle", "INTERRUPTED"),
    ],
    ids=["unknown-old-created", "no-pid-created", "live-handle", "exited-handle", "running-unchanged"],
)
async def test_windows_reaps_only_confirmed_created_exit(run, monkeypatch, state, pidfile, returncode, expected):
    manager, store, outputs = run
    monkeypatch.setattr(bridge, "IS_WINDOWS", True)
    if pidfile:
        (outputs / "runner.pid").write_text("123456", encoding="ascii")
    if returncode != "no handle":
        bridge._RUNNERS[str(outputs)] = SimpleNamespace(returncode=returncode)
    await store.update_run_state("old", state, expected_state="CREATED")
    actual = await manager._maybe_reap(await store.get_run("old"))
    assert actual["state"] == expected
    assert (await store.get_run("old"))["state"] == expected


@pytest.mark.skipif(os.name == "nt", reason="POSIX process inspection")
@pytest.mark.parametrize(
    "case,expected",
    [
        ("start-other-config", "INTERRUPTED"),
        ("resume-other-id", "INTERRUPTED"),
        ("start-same-config", "CREATED"),
        ("resume-same-id", "CREATED"),
        ("same-config-alias", "CREATED"),
        ("missing-config", "CREATED"),
        ("relative-config-unknown-cwd", "CREATED"),
        ("unreadable-cmdline", "CREATED"),
        ("hidden-cmdline", "CREATED"),
        ("hidden-process-permission", "CREATED"),
        ("empty-cmdline", "CREATED"),
        ("other-program", "INTERRUPTED"),
        ("process-gone", "INTERRUPTED"),
    ],
)
async def test_posix_reused_pid_checks_run_identity(run, monkeypatch, tmp_path, case, expected):
    manager, store, outputs = run
    monkeypatch.setattr(bridge, "IS_WINDOWS", False)
    (outputs / "runner.pid").write_text("123456", encoding="ascii")
    config = outputs / "config.yaml"
    module = ["python", "-m", "topdown_agent.cli.run", "--db", "jobs.db"]
    commands = {
        "start-other-config": ["start", "--config", str(tmp_path / "other" / "config.yaml")],
        "resume-other-id": ["resume", "other", "--config", str(config)],
        "start-same-config": ["start", "--config", str(config)],
        "resume-same-id": ["resume", "old", "--config=" + str(config)],
        "missing-config": ["start"],
        "relative-config-unknown-cwd": ["start", "--config", "elsewhere/config.yaml"],
    }
    if case == "same-config-alias":
        alias = tmp_path / "alias"
        alias.symlink_to(outputs, target_is_directory=True)
        commands[case] = ["start", "--config", str(alias / "config.yaml")]
    original = Path.read_bytes

    def read_bytes(path):
        if str(path) != "/proc/123456/cmdline":
            return original(path)
        if case == "unreadable-cmdline":
            raise PermissionError(errno.EACCES, "cannot inspect process")
        if case in {"process-gone", "hidden-cmdline", "hidden-process-permission"}:
            raise FileNotFoundError(errno.ENOENT, "process information unavailable")
        if case == "empty-cmdline":
            return b""
        if case == "other-program":
            return b"other-program\0"
        return b"\0".join(os.fsencode(arg) for arg in module + commands[case]) + b"\0"

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    if case in {"process-gone", "hidden-cmdline", "hidden-process-permission"}:
        def probe_process(pid, sig):
            assert (pid, sig) == (123456, 0)
            if case == "process-gone":
                raise ProcessLookupError(errno.ESRCH, "process exited")
            if case == "hidden-process-permission":
                raise PermissionError(errno.EPERM, "process information unavailable")
        monkeypatch.setattr(bridge.os, "kill", probe_process)
    actual = await manager._maybe_reap(await store.get_run("old"))
    assert actual["state"] == expected
    assert (await store.get_run("old"))["state"] == expected


@pytest.mark.skipif(os.name == "nt", reason="POSIX process inspection")
@pytest.mark.parametrize("pid", ["0", "-1"])
async def test_invalid_pid_cannot_confirm_exit(run, monkeypatch, pid):
    manager, store, outputs = run
    monkeypatch.setattr(bridge, "IS_WINDOWS", False)
    (outputs / "runner.pid").write_text(pid, encoding="ascii")

    def unexpected_probe(*args):
        pytest.fail("invalid PID must not be probed")

    monkeypatch.setattr(bridge.os, "kill", unexpected_probe)
    actual = await manager._maybe_reap(await store.get_run("old"))
    assert actual["state"] == "CREATED"
    assert (await store.get_run("old"))["state"] == "CREATED"


@pytest.mark.skipif(os.name == "nt", reason="POSIX process inspection")
async def test_resume_does_not_wait_for_a_different_run_with_same_config(run, monkeypatch):
    manager, store, outputs = run
    await store.update_run_state("old", "INTERRUPTED", expected_state="CREATED")
    monkeypatch.setattr(bridge, "IS_WINDOWS", False)
    (outputs / "runner.pid").write_text("123456", encoding="ascii")
    original = Path.read_bytes

    def read_bytes(path):
        if str(path) == "/proc/123456/cmdline":
            return b"\0".join(os.fsencode(arg) for arg in [
                "python", "-m", "topdown_agent.cli.run", "resume", "other",
                "--config", str(outputs / "config.yaml"),
            ]) + b"\0"
        return original(path)

    async def unexpected_wait(*args, **kwargs):
        pytest.fail("resume waited for a different run")

    async def start_again(*, log_path, **kwargs):
        (log_path.parent / "queue.json").write_text('{"queued": true}', encoding="utf-8")
        return 789

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(bridge, "_wait_runner_gone", unexpected_wait)
    monkeypatch.setattr(bridge, "_respawn_runner", start_again)
    result = await manager.resume("old")
    assert result.pid == 789
    assert (await store.get_run("old"))["state"] == "CREATED"


async def test_resume_accepts_single_argument_liveness_probe(run, monkeypatch):
    manager, store, _ = run
    await store.update_run_state("old", "INTERRUPTED", expected_state="CREATED")
    monkeypatch.setattr(bridge, "_runner_pid_state", lambda outputs_dir: "dead")

    async def start_again(*, log_path, **kwargs):
        (log_path.parent / "queue.json").write_text('{"queued": true}', encoding="utf-8")
        return 789

    monkeypatch.setattr(bridge, "_respawn_runner", start_again)
    result = await manager.resume("old")
    assert result.pid == 789


@pytest.mark.skipif(os.name == "nt", reason="POSIX process creation")
async def test_resume_exec_failure_can_be_retried(run, monkeypatch):
    manager, store, _ = run
    await store.update_run_state("old", "INTERRUPTED", expected_state="CREATED")
    monkeypatch.setattr(bridge, "IS_WINDOWS", False)
    attempts = 0

    async def fail_before_process(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        raise OSError(errno.EAGAIN, "simulated process creation failure")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_before_process)
    for _ in range(2):
        with pytest.raises(OSError, match="simulated process creation failure"):
            await manager.resume("old")
        assert (await store.get_run("old"))["state"] == "INTERRUPTED"
    assert attempts == 2


async def test_resume_log_open_failure_can_be_retried(run):
    manager, store, outputs = run
    await store.update_run_state("old", "INTERRUPTED", expected_state="CREATED")
    (outputs / "runner.log").mkdir()
    for _ in range(2):
        with pytest.raises(OSError):
            await manager.resume("old")
        assert (await store.get_run("old"))["state"] == "INTERRUPTED"


async def test_resume_uncertain_failure_does_not_reap_a_started_process(run, monkeypatch):
    manager, store, outputs = run
    await store.update_run_state("old", "INTERRUPTED", expected_state="CREATED")

    async def fail_after_start(**kwargs):
        bridge._RUNNERS[str(outputs)] = SimpleNamespace(returncode=None)
        raise OSError("simulated failure after process creation")

    monkeypatch.setattr(bridge, "_respawn_runner", fail_after_start)
    with pytest.raises(OSError, match="after process creation"):
        await manager.resume("old")
    assert (await store.get_run("old"))["state"] == "CREATED"


async def test_resume_failed_start_does_not_overwrite_concurrent_state(run, monkeypatch):
    manager, store, _ = run
    await store.update_run_state("old", "INTERRUPTED", expected_state="CREATED")
    mark_interrupted = AsyncMock(wraps=store.mark_interrupted)
    monkeypatch.setattr(store, "mark_interrupted", mark_interrupted)

    async def fail_after_abort(*args, **kwargs):
        await store.update_run_state("old", "ABORTED", expected_state="CREATED")
        raise bridge.proc.SpawnFailed(
            bridge.proc.Outcome(reason=bridge.proc.SPAWN_FAILED, exit_code=None, wall_seconds=0),
            not_started=True,
        )

    monkeypatch.setattr(bridge.proc, "spawn", fail_after_abort)
    with pytest.raises(bridge.proc.SpawnFailed):
        await manager.resume("old")
    mark_interrupted.assert_awaited_once_with("old", "spawn_failed", expected_state="CREATED")
    assert (await store.get_run("old"))["state"] == "ABORTED"
