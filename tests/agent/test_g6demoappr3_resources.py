import asyncio
import json
import os
import threading

import pytest

from topdown_agent.service import sandbox


@pytest.mark.asyncio
async def test_status_pipe_failure_releases_demo_descriptors(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import bash_ops

    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    mounts = sandbox.DemoMountPoints([], {str(tmp_path): descriptor})
    plan = sandbox.demo_writable_mount_plan(str(tmp_path), None)

    async def prepare():
        return str(tmp_path)

    async def planned(*args, **kwargs):
        return ["/usr/bin/bwrap", "--", "true"], mounts

    def failed_pipe():
        raise OSError(24, "status pipe unavailable")

    monkeypatch.setattr(bash_ops, "is_desktop", lambda: False)
    monkeypatch.setattr(bash_ops, "check_sandbox", lambda: "/usr/bin/bwrap")
    monkeypatch.setattr(bash_ops, "prepare_empty_dir", prepare)
    monkeypatch.setattr(bash_ops, "package_dir", lambda: None)
    monkeypatch.setattr(bash_ops, "plan_with_mount_cleanup", planned)
    monkeypatch.setattr(bash_ops, "_status_pipe", failed_pipe)
    token = sandbox.DEMO_CONFINED_EXECUTION.set(plan)
    try:
        error = None
        try:
            result = await bash_ops.run_sandboxed("true", workspace=str(tmp_path))
        except OSError as exc:
            error, result = exc, ""
        try:
            os.fstat(descriptor)
            still_open = True
        except OSError:
            still_open = False
        assert error is None, f"error={error}; descriptor_still_open={still_open}"
        assert json.loads(result)["error_code"] == "SANDBOX_UNAVAILABLE", result
        with pytest.raises(OSError):
            os.fstat(descriptor)
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(token)
        try:
            os.close(descriptor)
        except OSError:
            pass


@pytest.mark.asyncio
async def test_terminal_cancel_during_spawn_releases_descriptors(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import terminal

    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    master, slave = os.dup(descriptor), os.dup(descriptor)
    mounts = sandbox.DemoMountPoints([], {str(tmp_path): descriptor})

    async def planned(*args, **kwargs):
        return ["/bin/true"], mounts

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(terminal.kernel_host, "build_sandbox_argv", planned)
    monkeypatch.setattr(terminal, "_make_pty", lambda: (master, slave))
    monkeypatch.setattr(terminal.asyncio, "create_subprocess_exec", cancelled)
    try:
        with pytest.raises(asyncio.CancelledError):
            await terminal._spawn("true", str(tmp_path))
        for fd in (descriptor, master, slave):
            with pytest.raises(OSError):
                os.fstat(fd)
    finally:
        for fd in (descriptor, master, slave):
            try:
                os.close(fd)
            except OSError:
                pass


@pytest.mark.asyncio
async def test_terminal_cancel_during_spawn_releases_its_mount_lease(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import terminal

    plan = sandbox.demo_writable_mount_plan(str(tmp_path), None, thread_id='demo-session')
    points = sandbox.pin_demo_mounts(plan, sandbox.lease_demo_mount_points(plan, []))
    leased = str(tmp_path / '.msryzen/scratch/demo-session')
    handles = [*points.fds.values(), *(fd for fd, _ in points.parents.values())]
    master = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    slave = os.dup(master)

    async def planned(*args, **kwargs):
        return ['/bin/true'], points

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(sandbox, 'mounted_paths', lambda: set())
    monkeypatch.setattr(terminal.kernel_host, 'build_sandbox_argv', planned)
    monkeypatch.setattr(terminal, '_make_pty', lambda: (master, slave))
    monkeypatch.setattr(terminal.asyncio, 'create_subprocess_exec', cancelled)
    try:
        with pytest.raises(asyncio.CancelledError):
            await terminal._spawn('true', str(tmp_path))
        assert leased not in sandbox._leases
        for fd in [*handles, master, slave]:
            with pytest.raises(OSError):
                os.fstat(fd)
    finally:
        if leased in sandbox._leases:
            sandbox.release_mount_points(points)
        for fd in (master, slave):
            try:
                os.close(fd)
            except OSError:
                pass


@pytest.mark.asyncio
async def test_status_pipe_failure_releases_the_mount_lease(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import bash_ops

    plan = sandbox.demo_writable_mount_plan(str(tmp_path), None, thread_id='demo-session')
    points = sandbox.lease_demo_mount_points(plan, [])
    points = sandbox.pin_demo_mounts(plan, points)
    leased = str(tmp_path / '.msryzen/scratch/demo-session')
    handles = [*points.fds.values(), *(fd for fd, _ in points.parents.values())]
    assert leased in sandbox._leases

    async def prepare():
        return str(tmp_path)

    async def planned(*args, **kwargs):
        return ['/usr/bin/bwrap', '--', 'true'], points

    def failed_pipe():
        raise OSError(24, 'status pipe unavailable')

    monkeypatch.setattr(sandbox, 'mounted_paths', lambda: set())
    monkeypatch.setattr(bash_ops, 'is_desktop', lambda: False)
    monkeypatch.setattr(bash_ops, 'check_sandbox', lambda: '/usr/bin/bwrap')
    monkeypatch.setattr(bash_ops, 'prepare_empty_dir', prepare)
    monkeypatch.setattr(bash_ops, 'package_dir', lambda: None)
    monkeypatch.setattr(bash_ops, 'plan_with_mount_cleanup', planned)
    monkeypatch.setattr(bash_ops, '_status_pipe', failed_pipe)
    token = sandbox.DEMO_CONFINED_EXECUTION.set(plan)
    try:
        result = await bash_ops.run_sandboxed('true', workspace=str(tmp_path), thread_id='demo-session')
        assert json.loads(result)['error_code'] == 'SANDBOX_UNAVAILABLE', result
        assert leased not in sandbox._leases
        assert not (tmp_path / '.msryzen/scratch/demo-session').exists()
        for fd in handles:
            with pytest.raises(OSError):
                os.fstat(fd)
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(token)
        if leased in sandbox._leases:
            sandbox.release_mount_points(points)


@pytest.mark.asyncio
async def test_terminal_cancel_during_pty_creation_releases_every_handle(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import terminal

    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    master, slave = os.dup(descriptor), os.dup(descriptor)
    points = sandbox.DemoMountPoints([], {str(tmp_path): descriptor})
    entered, resume, finished = threading.Event(), threading.Event(), threading.Event()

    async def planned(*args, **kwargs):
        return ['/bin/true'], points

    def delayed_pty():
        entered.set()
        try:
            assert resume.wait(10)
            return master, slave
        finally:
            finished.set()

    monkeypatch.setattr(terminal.kernel_host, 'build_sandbox_argv', planned)
    monkeypatch.setattr(terminal, '_make_pty', delayed_pty)
    task = asyncio.create_task(terminal._spawn('true', str(tmp_path)))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(finished.wait, 10)
        for fd in (descriptor, master, slave):
            with pytest.raises(OSError):
                os.fstat(fd)
    finally:
        resume.set()
        for fd in (descriptor, master, slave):
            try:
                os.close(fd)
            except OSError:
                pass


@pytest.mark.asyncio
async def test_terminal_spawn_error_releases_handles_if_process_cleanup_fails(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import terminal

    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    master, slave = os.pipe()
    points = sandbox.DemoMountPoints([], {str(tmp_path): descriptor})

    async def planned(*args, **kwargs):
        return ['/bin/true'], points

    async def started(*args, **kwargs):
        return object()

    async def failed_pipe(*args, **kwargs):
        raise OSError('terminal pipe unavailable')

    async def failed_stop(_proc):
        raise RuntimeError('process cleanup unavailable')

    monkeypatch.setattr(terminal.kernel_host, 'build_sandbox_argv', planned)
    monkeypatch.setattr(terminal.kernel_host, 'kill_process_tree', failed_stop)
    monkeypatch.setattr(terminal, '_make_pty', lambda: (master, slave))
    monkeypatch.setattr(terminal.asyncio, 'create_subprocess_exec', started)
    monkeypatch.setattr(asyncio.get_running_loop(), 'connect_read_pipe', failed_pipe)
    try:
        with pytest.raises(OSError, match='terminal pipe unavailable'):
            await terminal._spawn('true', str(tmp_path))
        for fd in (descriptor, master, slave):
            with pytest.raises(OSError):
                os.fstat(fd)
    finally:
        for fd in (descriptor, master, slave):
            try:
                os.close(fd)
            except OSError:
                pass


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_stage", ["relocate", "rebind"])
async def test_pin_demo_mounts_closes_all_opened_fds_on_dup_failure(tmp_path, monkeypatch, fail_stage):
    import errno
    import fcntl

    from topdown_agent.service import seccomp

    plan = sandbox.demo_writable_mount_plan(str(tmp_path), None, thread_id="demo-dup-fail")
    points = sandbox.lease_demo_mount_points(plan, list(sandbox.DEFAULT_DENY_WRITE))
    opened_fds: list[int] = []
    real_open_root = sandbox._open_demo_root
    real_open_desc = sandbox._open_demo_descendant
    real_fcntl = fcntl.fcntl

    def spy_root(p):
        fd = real_open_root(p)
        opened_fds.append(fd)
        return fd

    def spy_desc(root_fd, root, path, *, create=False):
        fd = real_open_desc(root_fd, root, path, create=create)
        opened_fds.append(fd)
        return fd

    def failing_fcntl(fd, cmd, *args):
        if cmd == fcntl.F_DUPFD_CLOEXEC and (
            (fail_stage == "relocate" and len(opened_fds) >= 3)
            or (fail_stage == "rebind" and fd > seccomp.SECCOMP_FD)
        ):
            raise OSError(errno.EMFILE, "too many open files")
        res = real_fcntl(fd, cmd, *args)
        if cmd == fcntl.F_DUPFD_CLOEXEC:
            opened_fds.append(res)
        return res

    monkeypatch.setattr(sandbox, "_open_demo_root", spy_root)
    monkeypatch.setattr(sandbox, "_open_demo_descendant", spy_desc)
    monkeypatch.setattr(fcntl, "fcntl", failing_fcntl)
    if fail_stage == "relocate":
        monkeypatch.setattr(seccomp, "SECCOMP_FD", 1000)
    try:
        with pytest.raises(OSError):
            sandbox.pin_demo_mounts(plan, points)
        assert opened_fds
        for fd in opened_fds:
            with pytest.raises(OSError):
                os.fstat(fd)
    finally:
        sandbox.release_mount_points(points)


class _OutcomeStream:
    def __init__(self, *, block: bool):
        self._block = block
        self._release = asyncio.Event()

    async def read(self, _n=-1):
        if self._block:
            await self._release.wait()
        return b""


class _OutcomeProc:
    def __init__(self, *, block: bool):
        self.returncode = None if block else 0
        self.stdout = _OutcomeStream(block=block)

    async def wait(self):
        self.returncode = 0 if self.returncode is None else self.returncode
        return self.returncode

    def kill(self):
        self.returncode = -9
        self.stdout._release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["normal", "cancelled", "timeout"])
async def test_demo_mount_fds_cleared_after_normal_cancel_and_timeout_outcomes(
    tmp_path, monkeypatch, outcome,
):
    from topdown_agent.agent.tools import bash_ops

    plan = sandbox.demo_writable_mount_plan(str(tmp_path), None, thread_id="demo-outcomes")
    captured: dict[str, object] = {}
    orig_pin = bash_ops.pin_demo_mounts

    def spy_pin(p, mp):
        pinned = orig_pin(p, mp)
        captured["points"] = pinned
        captured["handles"] = list(pinned.fds.values())
        return pinned

    async def fake_prepare():
        return str(tmp_path / "empty")

    async def fake_spawn(*_args, **_kwargs):
        return _OutcomeProc(block=(outcome != "normal"))

    (tmp_path / "empty").mkdir(exist_ok=True)
    monkeypatch.setattr(bash_ops, "is_desktop", lambda: False)
    monkeypatch.setattr(bash_ops, "check_sandbox", lambda: "/usr/bin/bwrap")
    monkeypatch.setattr(bash_ops, "prepare_empty_dir", fake_prepare)
    monkeypatch.setattr(bash_ops, "package_dir", lambda: None)
    monkeypatch.setattr(bash_ops, "pin_demo_mounts", spy_pin)
    monkeypatch.setattr(bash_ops, "fresh_proc_mountable", lambda _b: False)
    monkeypatch.setattr(bash_ops, "default_deny_read", lambda: [])
    monkeypatch.setattr(bash_ops, "thread_workspace_root", lambda: None)
    monkeypatch.setattr(bash_ops, "network_allowed", lambda: False)
    monkeypatch.setattr(bash_ops.asyncio, "create_subprocess_exec", fake_spawn)

    token = sandbox.DEMO_CONFINED_EXECUTION.set(plan)
    try:
        if outcome == "cancelled":
            task = asyncio.create_task(
                bash_ops.run_sandboxed("sleep 10", workspace=str(tmp_path), timeout_s=30, thread_id="demo-outcomes")
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif outcome == "timeout":
            res = await bash_ops.run_sandboxed(
                "sleep 10", workspace=str(tmp_path), timeout_s=0.05, thread_id="demo-outcomes",
            )
            assert json.loads(res)["error_code"] == "TIMEOUT", res
        else:
            res = await bash_ops.run_sandboxed(
                "true", workspace=str(tmp_path), timeout_s=10, thread_id="demo-outcomes",
            )
            assert "[Command succeeded with exit code 0]" in res, res
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(token)

    points = captured["points"]
    handles = captured["handles"]
    assert len(handles) >= 3 and len(set(handles)) == len(handles), handles
    assert points.fds == {}
    for fd in handles:
        with pytest.raises(OSError):
            os.fstat(fd)
