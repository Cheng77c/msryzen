"""Real bwrap. A persistent Python kernel that keeps its state between calls.

Skipped when bubblewrap is not installed — there is no mocked variant on
purpose: everything worth testing here (state survival, fd-level output
capture, killing the whole process tree on timeout) is a property of the real
sandboxed process, and a fake one would assert only that the fake behaves.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import time
import uuid
from pathlib import Path

import pytest

from topdown_agent.service import kernel_host

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed"),
]


@pytest.fixture
async def kernel(tmp_path: Path):
    k = kernel_host.PythonKernel(str(tmp_path))
    try:
        yield k
    finally:
        await k.close()


@pytest.fixture(autouse=True)
async def _no_leaked_kernels():
    from topdown_agent.service import sandbox
    before = dict(sandbox._leases)
    yield
    await kernel_host.shutdown_all()
    # A test that builds a sandbox argv itself must release its mount points.
    assert sandbox._leases == before, "test leaked sandbox mount-point leases"


async def test_state_survives_between_calls(kernel):
    first = await kernel.execute("x = 41")
    assert first.ok, first.error
    second = await kernel.execute("x + 1")
    assert second.value == "42"


async def test_the_working_directory_survives_between_calls(kernel, tmp_path):
    (tmp_path / "sub").mkdir()
    await kernel.execute("import os; os.chdir('sub')")
    result = await kernel.execute("os.getcwd()")
    assert result.value.endswith("/sub'")
    assert result.cwd.endswith("/sub")


async def test_stdout_and_stderr_both_come_back(kernel):
    result = await kernel.execute(
        "import sys; print('to-stdout'); print('to-stderr', file=sys.stderr)")
    assert "to-stdout" in result.output
    assert "to-stderr" in result.output


async def test_a_subprocess_writes_into_the_captured_output(kernel):
    """The capture is at the file-descriptor level, not sys.stdout: a child
    process inherits fd 1 and its output has to land in the same place."""
    result = await kernel.execute(
        "import subprocess; subprocess.run(['echo', 'from-a-child'])")
    assert "from-a-child" in result.output


async def test_an_exception_is_reported_and_the_kernel_stays_alive(kernel):
    await kernel.execute("keep = 'me'")
    failed = await kernel.execute("1 / 0")
    assert failed.ok is False
    assert "ZeroDivisionError" in failed.error
    assert "<kernel>" in failed.error          # the user's frame is named
    assert kernel.alive
    assert (await kernel.execute("keep")).value == "'me'"


async def test_the_traceback_does_not_leak_the_bootstrap_frames(kernel):
    failed = await kernel.execute("1 / 0")
    assert "_run_user_code" not in failed.error
    assert 'File "<bootstrap>"' not in failed.error


async def test_sys_exit_does_not_take_the_kernel_down(kernel):
    await kernel.execute("marker = 7")
    result = await kernel.execute("import sys; sys.exit(3)")
    assert result.ok is False
    assert "SystemExit" in result.error
    assert (await kernel.execute("marker")).value == "7"


async def test_a_statement_has_no_value_but_an_expression_does(kernel):
    assert (await kernel.execute("y = 2 + 2")).value is None
    assert (await kernel.execute("y * 10")).value == "40"


async def test_it_is_sandboxed_the_same_way_bash_is(kernel):
    outside = Path.home() / ".td-kernel-escape-probe"
    try:
        result = await kernel.execute(
            f"open({str(outside)!r}, 'w').write('pwned')")
        assert result.ok is False
        assert not outside.exists()
    finally:
        if outside.exists():                  # only reachable if the sandbox broke
            outside.unlink()


async def test_writes_inside_the_workspace_land_on_the_host(kernel, tmp_path):
    result = await kernel.execute("open('note.txt', 'w').write('hi')")
    assert result.ok, result.error
    assert (tmp_path / "note.txt").read_text() == "hi"


def _hosts_running(marker: str) -> list[str]:
    """Host pids whose command line contains *marker* (self excluded)."""
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or pid == str(os.getpid()):
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                raw = fh.read().decode("utf-8", "replace")
        except OSError:
            continue
        if marker in raw:
            found.append(pid)
    return found


async def test_a_timeout_kills_the_whole_process_tree(kernel):
    """A grandchild started by the executed code must not outlive the timeout.

    The sleeper carries a duration no other process on this machine uses, so
    the assertion is about real host processes rather than our own bookkeeping
    — and it does not depend on pid numbers, which inside the sandbox belong to
    its own PID namespace.
    """
    marker = f"119.{os.getpid() % 10000:04d}{uuid.uuid4().int % 10000:04d}"
    assert not _hosts_running(marker), "the marker duration is not unique after all"

    started = await kernel.execute(
        f"import subprocess; p = subprocess.Popen(['sleep', {marker!r}])")
    assert started.ok, started.error
    assert _hosts_running(marker), "the grandchild never reached the host"

    timed_out = await kernel.execute("import time; time.sleep(120)", timeout_s=5)
    assert timed_out.ok is False
    assert timed_out.timed_out is True
    assert kernel.alive is False

    # Wait for the kernel PID namespace and sleeper entry to clear from /proc.
    deadline = time.monotonic() + 5.0
    while _hosts_running(marker) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert not _hosts_running(marker), "the sleeper survived the timeout"


async def test_the_kernel_restarts_itself_after_a_timeout(kernel):
    await kernel.execute("survivor = 1")
    await kernel.execute("import time; time.sleep(60)", timeout_s=3)
    assert kernel.alive is False

    revived = await kernel.execute("survivor")
    assert revived.restarted is True
    assert revived.ok is False                      # state is gone, and it says so
    assert "NameError" in revived.error
    assert kernel.alive


async def test_reset_drops_the_state_and_keeps_the_kernel_usable(kernel):
    await kernel.execute("gone = 1")
    await kernel.reset()
    result = await kernel.execute("'gone' in dir()")
    assert result.value == "False"


async def test_huge_output_is_head_and_tail_with_the_true_size(kernel):
    result = await kernel.execute(
        f"print('A' * {kernel_host.MAX_TRANSFER_CHARS}); print('ZEND')")
    assert result.truncated is True
    assert result.output_bytes > kernel_host.MAX_TRANSFER_CHARS
    assert len(result.output) < kernel_host.MAX_TRANSFER_CHARS + 1000
    assert result.output.startswith("AAAA")
    assert result.output.rstrip().endswith("ZEND")


async def test_each_thread_gets_its_own_kernel(tmp_path):
    a = await kernel_host.get_kernel("thread-a", str(tmp_path))
    b = await kernel_host.get_kernel("thread-b", str(tmp_path))
    assert a is not b
    assert a is await kernel_host.get_kernel("thread-a", str(tmp_path))

    await a.execute("shared = 'a'")
    assert (await b.execute("'shared' in dir()")).value == "False"


async def test_a_thread_that_switched_workspace_gets_a_fresh_kernel(tmp_path):
    first = await kernel_host.get_kernel("t", str(tmp_path))
    other = tmp_path / "other"
    other.mkdir()
    second = await kernel_host.get_kernel("t", str(other))
    assert second is not first
    assert first.closed


async def test_an_idle_kernel_is_reclaimed(tmp_path, monkeypatch):
    monkeypatch.setattr(kernel_host, "KERNEL_IDLE_SECONDS", 0)
    stale = await kernel_host.get_kernel("idle", str(tmp_path))
    await stale.execute("1")
    fresh = await kernel_host.get_kernel("other", str(tmp_path))
    assert fresh is not stale
    assert stale.closed


async def test_the_mount_points_bwrap_created_are_cleaned_up(tmp_path):
    k = kernel_host.PythonKernel(str(tmp_path))
    try:
        await k.execute("1")
        assert (tmp_path / ".git").exists()      # bwrap made the deny-write mount point
    finally:
        await k.close()
    assert not (tmp_path / ".git").exists()


async def test_resource_limits_are_applied_through_prlimit(tmp_path):
    argv, mount_points = await kernel_host.build_sandbox_argv(
        "true", workspace=str(tmp_path), limits_key="python_kernel",
        limits_default=kernel_host.KERNEL_LIMITS_DEFAULT,
    )
    from topdown_agent.service import sandbox as sandbox_mod
    sandbox_mod.release_mount_points(mount_points)
    assert argv[0] == "prlimit"
    assert "--core=0" in argv
    assert any(a.startswith("--cpu=3600:") for a in argv)
    assert f"--fsize={8 * 1024 ** 3}" in argv


async def test_the_kernel_starts_on_the_langgraph_dev_event_loop(tmp_path):
    """langgraph dev installs blockbuster, which aborts on synchronous IO run
    from the event loop. Spawning a sandbox touches the filesystem all over."""
    queue = pytest.importorskip("langgraph_runtime_inmem.queue")
    bb = queue._enable_blockbuster()
    k = kernel_host.PythonKernel(str(tmp_path))
    try:
        result = await k.execute("1 + 1")
        assert result.value == "2"
    finally:
        await k.close()
        bb.deactivate()


async def test_kernel_forwards_thread_id_to_scratch_tmp(tmp_path):
    k = await kernel_host.get_kernel("k-t1", str(tmp_path))
    try:
        res = await k.execute("open('/tmp/kprobe.txt', 'w').write('ok')")
        assert res.ok, res.error
        assert (tmp_path / ".msryzen/scratch/k-t1/kprobe.txt").read_text() == "ok"
    finally:
        await kernel_host.drop_kernel("k-t1")

    argv_none, pts = await kernel_host.build_sandbox_argv(
        "true", workspace=str(tmp_path), limits_key="python_kernel",
        limits_default=kernel_host.KERNEL_LIMITS_DEFAULT,
    )
    from topdown_agent.service import sandbox as sandbox_mod
    from topdown_agent.service import seccomp as seccomp_mod
    sandbox_mod.release_mount_points(pts)
    inner = seccomp_mod.detach(argv_none)
    assert inner[inner.index("--tmpfs") + 1] == "/tmp"


async def test_kernel_rejects_timeout_outside_1_to_600_bounds(tmp_path, monkeypatch):
    assert kernel_host.MAX_EXEC_TIMEOUT_S == 600
    with pytest.raises(ValueError, match="600"):
        kernel_host.PythonKernel(str(tmp_path), exec_timeout_s=601)
    with pytest.raises(ValueError):
        kernel_host.PythonKernel(str(tmp_path), exec_timeout_s=0)

    k = kernel_host.PythonKernel(str(tmp_path))
    monkeypatch.setattr(k, "_start", lambda: (_ for _ in ()).throw(AssertionError("should not spawn")))
    over = await k.execute("1+1", timeout_s=601)
    zero = await k.execute("1+1", timeout_s=0)
    assert over.ok is False and "600" in (over.error or "") and not k.alive
    assert zero.ok is False and not k.alive
