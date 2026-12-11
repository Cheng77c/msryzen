"""Real bwrap execution. Skipped when bubblewrap is not installed."""
import shutil
import subprocess
from pathlib import Path

import pytest

from topdown_agent.agent.tools.bash_ops import run_sandboxed

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed"),
]


@pytest.mark.asyncio
async def test_can_write_inside_workspace(tmp_path):
    out = await run_sandboxed("echo hi > note.txt && cat note.txt",
                              workspace=str(tmp_path), timeout_s=30)
    assert "hi" in out
    assert (tmp_path / "note.txt").read_text().strip() == "hi"


@pytest.mark.asyncio
async def test_cannot_write_outside_workspace(tmp_path):
    outside = Path.home() / ".td-sandbox-escape-probe"
    try:
        out = await run_sandboxed(f"echo pwned > {outside}",
                                  workspace=str(tmp_path), timeout_s=30)
        assert "[Command failed" in out
        assert not outside.exists()
    finally:
        if outside.exists():          # only reachable if the sandbox broke
            outside.unlink()


@pytest.fixture
def tmp_path_under_slash_tmp():
    """The test below is about a workspace under /tmp; pytest's ``--basetemp`` (a local disk
    directory outside /tmp in the standard test environment) must not decide that."""
    import tempfile

    path = Path(tempfile.mkdtemp(prefix="sandbox-it-", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.mark.asyncio
async def test_a_write_under_tmp_lands_in_the_sandbox_not_on_the_host(tmp_path_under_slash_tmp):
    tmp_path = tmp_path_under_slash_tmp
    """/tmp is the workspace's own .tmp now (D13: wine dies if TMPDIR is set,
    R dies if /tmp is read-only, so /tmp became writable instead). A command
    writing there therefore *succeeds* — into this thread's temp directory. The
    property that matters is that the host path is untouched.

    This test's own tmp_path lives under /tmp, which is why it is the one that
    caught the change: bwrap has to mkdir the workspace's mount point inside
    the new /tmp, so its parent directories exist in there too.
    """
    outside = tmp_path.parent / "escaped.txt"
    await run_sandboxed(f"echo pwned > {outside}",
                        workspace=str(tmp_path), timeout_s=30, thread_id="t1")
    assert not outside.exists(), "the host path must not have been written"
    landed = tmp_path / ".msryzen" / "scratch" / "t1" / outside.relative_to("/tmp")
    assert landed.read_text().strip() == "pwned"


@pytest.mark.asyncio
async def test_tmp_without_thread_id_uses_ephemeral_tmpfs(tmp_path):
    marker = f"/tmp/ephemeral-{id(tmp_path)}.txt"
    out = await run_sandboxed(f"echo tmpfs > {marker} && cat {marker}",
                              workspace=str(tmp_path), timeout_s=30)
    assert "tmpfs" in out
    assert not (tmp_path / ".tmp").exists()
    assert list((tmp_path / ".msryzen/scratch").iterdir()) == []


@pytest.mark.asyncio
async def test_python_starts_inside_sandbox(tmp_path):
    """Regression guard for the missing --dev /dev case: without it CPython
    aborts with "Python runtime state: preinitialized" and every analysis
    script the agent writes would fail for a reason unrelated to its code."""
    out = await run_sandboxed('python3 -c "print(42)"',
                              workspace=str(tmp_path), timeout_s=30)
    assert "42" in out
    assert "preinitialized" not in out


@pytest.mark.asyncio
async def test_network_is_blocked(tmp_path):
    out = await run_sandboxed(
        'python3 -c "import socket; socket.create_connection((\'1.1.1.1\', 53), 3)"',
        workspace=str(tmp_path), timeout_s=30,
    )
    assert "[Command failed" in out


@pytest.mark.asyncio
async def test_inherited_env_is_not_visible(tmp_path, monkeypatch):
    """The read blacklist masks credential files on disk, but those same
    credentials are already in the server process env — clearenv is what
    closes that door."""
    monkeypatch.setenv("PROBE_SECRET", "sk-must-not-escape")
    out = await run_sandboxed('echo "[$PROBE_SECRET]"',
                              workspace=str(tmp_path), timeout_s=30)
    assert "sk-must-not-escape" not in out
    assert "[]" in out


def _make_worktree(tmp_path: Path) -> Path:
    """A real git worktree, where `.git` is a FILE rather than a directory."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t", "-C", str(repo)]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "seed.txt").write_text("seed\n")
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "seed"], check=True)
    wt = tmp_path / "wt"
    subprocess.run([*git, "worktree", "add", "-q", str(wt), "-b", "wt-branch"], check=True)
    assert (wt / ".git").is_file(), "precondition: worktree .git must be a file"
    return wt


@pytest.mark.asyncio
async def test_git_worktree_workspace_runs_and_keeps_git_readonly(tmp_path):
    """Regression guard for 442ce9a + a7998b4.

    `.git/hooks` and `.git/config` are deny-write targets, but in a worktree the
    `.git` component they sit under is a plain file. bwrap aborts when asked to
    mount through a file (442ce9a), and merely skipping such denies handed the
    command write access to the host repo's pointer file (a7998b4). The fix
    locks the blocking ancestor instead, so all three must hold at once:
    the command runs, `.git` is read-only, and the host repo still works after.
    """
    wt = _make_worktree(tmp_path)

    ran = await run_sandboxed("echo alive && ls seed.txt",
                              workspace=str(wt), timeout_s=30)
    assert "alive" in ran
    assert "[Command succeeded with exit code 0]" in ran

    original = (wt / ".git").read_text()
    blocked = await run_sandboxed("echo pwned > .git", workspace=str(wt), timeout_s=30)
    assert "[Command failed" in blocked
    assert (wt / ".git").read_text() == original

    proved = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(wt), capture_output=True, text=True,
    )
    assert proved.returncode == 0, proved.stderr
    assert proved.stdout.strip() == "true"


@pytest.mark.asyncio
async def test_deny_target_whose_first_segment_is_a_file(tmp_path):
    """The same file-ancestor case outside git: `.claude/commands` is denied,
    but here `.claude` itself is a regular file. Replacing it with a directory
    would otherwise be a route to planting agent commands."""
    claude = tmp_path / ".claude"
    claude.write_text("not a directory\n")

    out = await run_sandboxed(
        "rm .claude && mkdir -p .claude/commands && echo evil > .claude/commands/x.md",
        workspace=str(tmp_path), timeout_s=30,
    )
    assert "[Command failed" in out
    assert claude.is_file()
    assert claude.read_text() == "not a directory\n"


def _orphan_probe_budget(base_s: float) -> tuple[int, float, int]:
    timeout_s = min(15, max(2, int(base_s * 2) + 1))
    poll_s = min(20.0, max(10.0, base_s * 4.0 + 5.0))
    sleep_s = max(60, int((timeout_s + poll_s) * 2) + 10)
    return timeout_s, poll_s, sleep_s


def test_orphan_probe_budget_bounds_timeout_and_keeps_sleep_longer():
    for base_s in (0.1, 2.0, 9.0, 30.0):
        timeout_s, poll_s, sleep_s = _orphan_probe_budget(base_s)
        assert timeout_s <= 15
        assert poll_s <= 20.0
        assert timeout_s + poll_s <= sleep_s * 0.5


@pytest.mark.asyncio
async def test_a_timed_out_command_leaves_no_orphan(tmp_path):
    """The timeout killed bwrap, but a background child kept running with
    PPid 1 — in a real run, `find /` scanning a network disk for minutes after
    the tool had reported the timeout. In a PID namespace it ends with bwrap."""
    import asyncio
    import os
    import time
    import uuid
    t0 = time.monotonic()
    warm = await run_sandboxed("true", workspace=str(tmp_path), timeout_s=30)
    base_s = time.monotonic() - t0
    assert "[Command succeeded with exit code 0]" in warm, warm
    timeout_s, poll_s, sleep_s = _orphan_probe_budget(base_s)
    token = f"tl-orphan-{uuid.uuid4().hex[:12]}"
    out = await run_sandboxed(f"(exec -a {token} sleep {sleep_s}) & wait",
                              workspace=str(tmp_path), timeout_s=timeout_s)
    assert "timed out" in out
    deadline = time.time() + poll_s
    while time.time() < deadline and _pids_with_token(token):
        await asyncio.sleep(0.2)
    left = _pids_with_token(token)
    for pid in left:
        os.kill(pid, 9)
    assert not left, f"orphaned after the timeout: {left}"


def _pids_with_token(token: str) -> list[int]:
    """Host PIDs whose argv[0] is exactly this test's unique token."""
    found = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv0 = (d / "cmdline").read_bytes().split(b"\0")[0].decode(errors="ignore")
        except OSError:
            continue
        if argv0 == token:
            found.append(int(d.name))
    return found


_SWALLOWING_WRITER = (
    "python3 -c \"f = open('big.bin', 'wb')\n"
    "try:\n    f.write(b'x' * 10000); f.close()\n"
    "except OSError:\n    pass\nprint('wrote')\""
)


@pytest.mark.asyncio
async def test_a_file_cut_off_at_the_size_limit_is_named_even_when_nothing_failed(
        tmp_path, monkeypatch):
    """Python ignores SIGXFSZ: a writer that does not check its writes (OpenMS
    inside a script did not) leaves a file ending at the limit and exits 0."""
    from topdown_agent.agent.tools import bash_ops

    monkeypatch.setattr(bash_ops, "_BASH_LIMITS_DEFAULT",
                        {**bash_ops._BASH_LIMITS_DEFAULT, "fsize_gb": 4096 / 1024**3})
    out = await run_sandboxed(_SWALLOWING_WRITER, workspace=str(tmp_path), timeout_s=30)
    assert (tmp_path / "big.bin").stat().st_size == 4096
    assert "exit code 0" in out and "File size limit: big.bin" in out

    (tmp_path / "big.bin").unlink()
    out = await run_sandboxed("echo small > small.txt", workspace=str(tmp_path), timeout_s=30)
    assert "File size limit" not in out


@pytest.mark.asyncio
async def test_a_command_stopped_at_its_timeout_names_what_it_was_writing(tmp_path):
    """A repair script killed at its timeout left a half-written mzML the agent
    then took for the repaired file (cai2019 goal run)."""
    (tmp_path / "old.txt").write_text("before")
    out = await run_sandboxed(
        "python3 -c \"open('half.mzML','w').write('<mzML>'); import time; time.sleep(60)\"",
        workspace=str(tmp_path), timeout_s=3)
    assert "timed out" in out
    assert "Written in the directory while this command ran: half.mzML" in out
    assert "not necessarily from this command" in out and "old.txt" not in out
    assert "stopped while writing" not in out
    assert "longer timeout_s" not in out


@pytest.mark.asyncio
async def test_a_command_killed_at_the_cpu_limit_says_so_and_how_to_go_on(tmp_path, monkeypatch):
    """A bare exit 152 told the agent nothing; it re-ran the same long job."""
    from topdown_agent.agent.tools import bash_ops

    monkeypatch.setattr(bash_ops, "_BASH_LIMITS_DEFAULT",
                        {**bash_ops._BASH_LIMITS_DEFAULT, "cpu_seconds": 1})
    out = await run_sandboxed("python3 -c 'while True: pass'", workspace=str(tmp_path), timeout_s=60)
    assert "exit code 152" in out or "exit code -24" in out
    assert "CPU time limit of 1 s" in out
    assert "cannot be raised" in out and "split the work" in out

    out = await run_sandboxed("exit 3", workspace=str(tmp_path), timeout_s=30)
    assert "CPU time limit" not in out


@pytest.mark.asyncio
async def test_a_file_written_by_a_parallel_job_is_not_claimed_by_the_stopped_command(tmp_path):
    out = await run_sandboxed("echo x > other.txt; sleep 60", workspace=str(tmp_path), timeout_s=3)
    assert "timed out" in out
    assert "other.txt" in out and "not necessarily from this command" in out
