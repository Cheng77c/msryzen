import asyncio
from contextlib import suppress
import json
import os
import shutil
import time
import uuid

import psutil
import pytest


from topdown_agent.agent.tools.bash_ops import _terminate, run_sandboxed

requires_bwrap = pytest.mark.skipif(
    shutil.which("bwrap") is None, reason="bubblewrap not installed"
)

# Directories the sandbox itself provisions, as opposed to anything the command
# left behind. `.tmp` backs TMPDIR (R's mkstemp needs a writable one) and
# `.msryzen` holds spilled output. The invariant these tests protect is that
# a run leaves no *stray* files — bwrap used to write through an empty .git that
# broke every host-side git command — so infrastructure is subtracted, never
# the assertion loosened to "anything goes".
_INFRA = {".tmp", ".msryzen"}


def _left(path):
    return sorted(n for n in os.listdir(path) if n not in _INFRA)


def test_a_dead_egress_proxy_is_named_in_the_tool_result():
    """B35: the bridge answers 502 with the reason in a header AND in the body,
    but `curl -sI` prints only the headers. The agent that hit this saw a bare
    502, read it as "the internet is unreachable", and spent the rest of the
    session hunting for a local copy of the program — the download capability
    it was sent to test was never exercised. The tool result has to say which
    of the two it was.
    """
    from topdown_agent.agent.tools import bash_ops
    from topdown_agent.service import netproxy

    headers_only = ("HTTP/1.1 502 Bad Gateway\r\n"
                    f"{netproxy.EGRESS_HEADER}: {netproxy.EGRESS_PROXY_UNREACHABLE}\r\n")
    assert netproxy.EGRESS_NOTE in bash_ops._egress_note(headers_only)
    assert netproxy.EGRESS_NOTE in bash_ops._egress_note(
        "curl: (56) Received HTTP code 502\nsandbox proxy socket is not reachable")
    # An ordinary failure must not be dressed up as a proxy outage.
    assert bash_ops._egress_note("curl: (6) Could not resolve host: example.org") == ""
    assert bash_ops._egress_note("") == ""


def _survivors(token):
    """Processes of OUR OWN tree still carrying `token` in their command line.

    This used to scan the WHOLE machine (`pgrep -f <token>`): with several
    agents running this suite in parallel, one agent's sandbox was read as
    another's leak and the assertion failed for a reason that had nothing to do
    with the code under test (cycle-2 debt D9). The command string is part of
    the bwrap argv, so a leaked sandbox is still visible — just as a descendant
    of this pytest process rather than as any process anywhere on the machine.

    The sandbox runs under `--unshare-pid`, so bwrap is PID 1 of its namespace
    and the kernel reaps everything inside the moment it dies: no surviving
    bwrap means no surviving command.
    """
    out = []
    for proc in psutil.Process().children(recursive=True):
        try:
            argv = " ".join(proc.cmdline())
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue        # exited or being reaped while we walk — not a survivor
        if token in argv:
            out.append(f"{proc.pid} {argv[:120]}")
    return out


def _assert_no_survivors(token, timeout_s=5.0):
    """The kill is synchronous inside run_sandboxed, but the kernel tears the
    PID namespace down a moment later; poll rather than race it."""
    deadline = time.monotonic() + timeout_s
    while True:
        alive = _survivors(token)
        if not alive:
            return
        if time.monotonic() > deadline:
            raise AssertionError(f"command survived: {alive}")
        time.sleep(0.1)

@pytest.fixture
def unsandboxed(monkeypatch):
    """Replace the sandbox with a plain shell so the executor itself is what is
    under test (bwrap behaviour has its own suite in tests/service)."""
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.check_sandbox", lambda: None)
    monkeypatch.setattr(
        "topdown_agent.agent.tools.bash_ops.build_bwrap_argv",
        lambda **kw: ["bash", "-c", kw["command"]],
    )


async def test_success_appends_exit_code_footer(tmp_path, unsandboxed):
    out = await run_sandboxed("echo hello", workspace=str(tmp_path), timeout_s=10)
    assert "hello" in out
    assert "[Command succeeded with exit code 0]" in out


async def test_failure_returns_stderr_and_nonzero_footer(tmp_path, unsandboxed):
    out = await run_sandboxed("nosuchcmd_xyz", workspace=str(tmp_path), timeout_s=10)
    # stderr MUST reach the agent — the self-correction loop depends on it.
    assert "nosuchcmd_xyz" in out
    assert "[Command failed with exit code 127]" in out


async def test_timeout_is_reported_not_hung(tmp_path, unsandboxed):
    out = await run_sandboxed("sleep 5", workspace=str(tmp_path), timeout_s=1)
    body = json.loads(out)
    assert body["error_code"] == "TIMEOUT" and body["retryable"] is True
    assert "timed out after 1s" in body["message"]


@requires_bwrap
async def test_a_real_run_leaves_only_what_the_command_created(tmp_path):
    """The whole executor against a real sandbox. bwrap materialises a mount
    point on the host for every deny target that does not exist yet, so without
    the cleanup call this workspace keeps an empty .git/ — and host-side git
    then reports "not a git repository". Mutation testing found that nothing
    below the sandbox module's own unit tests proved run_sandboxed actually
    used them: dropping the cleanup call, or computing the mount points after
    the run instead of before, both left the suite fully green."""
    out = await run_sandboxed("echo hi > f.txt && cat f.txt",
                              workspace=str(tmp_path), timeout_s=20)
    assert "hi" in out
    assert "[Command succeeded with exit code 0]" in out
    assert _left(tmp_path) == ["f.txt"]


@requires_bwrap
async def test_a_flooding_command_is_terminated_instead_of_deadlocking(tmp_path):
    """Regression, measured: wait_for(communicate()) followed by proc.wait()
    never returned while the command was still flooding the pipe — 25s+ with the
    parent holding 1.7 GB of buffered output. Killing is not enough; asyncio's
    wait() only completes once the pipe reaches EOF.

    Runs the real sandbox on purpose. With the builder mocked away bash execs
    `yes` in place, and killing that single direct child releases the pipe by
    itself — the deadlock needs the real bwrap → bash → yes chain.
    """
    token = "TD_BASH_FLOOD_TOKEN"
    started = time.monotonic()
    out = await asyncio.wait_for(
        run_sandboxed(f"yes {token}", workspace=str(tmp_path), timeout_s=20, thread_id="t1"),
        timeout=45,
    )
    elapsed = time.monotonic() - started
    assert "output limit" in out
    assert elapsed < 25, f"took {elapsed:.1f}s — the reap path is blocking"
    _assert_no_survivors(token)
    # Only the spill directory may remain; every bwrap mount point is cleaned.
    assert _left(tmp_path) == [] and (tmp_path / ".msryzen/state/threads/t1/bash-output").is_dir()


@requires_bwrap
async def test_timeout_kills_a_live_command_and_cleans_up(tmp_path):
    """The timeout path with a command that is still running and still writing —
    `sleep` alone closes its pipe immediately and never reaches the reap code."""
    token = "TD_BASH_TIMEOUT_TOKEN"
    started = time.monotonic()
    out = await asyncio.wait_for(
        run_sandboxed(f"while :; do echo {token}; sleep 0.05; done",
                      workspace=str(tmp_path), timeout_s=2),
        timeout=45,
    )
    elapsed = time.monotonic() - started
    assert "timed out after 2s" in out
    assert elapsed < 25, f"took {elapsed:.1f}s"
    _assert_no_survivors(token)
    assert _left(tmp_path) == [], "mount points must be cleaned on timeout"


async def test_terminate_drains_the_pipe_before_waiting():
    """asyncio's Process.wait() only completes once the stdout pipe reaches EOF.
    While a command floods the pipe the transport hits its high-water mark and
    pauses reading; if nobody resumes, the kill is never observed and wait()
    blocks forever — measured directly (a kill-then-wait probe sat there until
    it was force-killed). So the reap ORDER is the fix, and it has to be pinned
    here: the end-to-end tests pass either way depending on whether the
    transport happened to be paused at that instant.
    """
    class FakeProc:
        returncode = None

        def __init__(self):
            self.killed = False
            self._chunks = [b"x" * 8, b"y" * 8]

        def kill(self):
            self.killed = True

        class _Stream:
            def __init__(self, outer):
                self._outer = outer

            async def read(self, n):
                if self._outer._chunks:
                    return self._outer._chunks.pop(0)
                self._outer.at_eof = True
                return b""

        async def wait(self):
            while not getattr(self, "at_eof", False):
                await asyncio.sleep(0.01)   # the real coupling: no EOF, no exit
            self.returncode = -9
            return -9

    proc = FakeProc()
    proc.stdout = FakeProc._Stream(proc)
    await asyncio.wait_for(_terminate(proc), timeout=5)
    assert proc.killed
    assert proc.returncode == -9


async def test_runaway_output_is_capped_instead_of_buffered(tmp_path, unsandboxed,
                                                            monkeypatch):
    """The 100KB cap protects the context window, not the process: output was
    buffered whole by communicate() before any cap applied, so `yes` reached
    2.5 GB RSS in five seconds and the server would OOM long before the 120s
    timeout. Capture has to be bounded at the read, not at the reply."""
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.MAX_CAPTURE_BYTES", 200_000)

    out = await asyncio.wait_for(
        run_sandboxed("yes AAAAAAAAAAAAAAAA", workspace=str(tmp_path), timeout_s=30, thread_id="t1"),
        timeout=30,
    )
    assert "output limit" in out
    spilled = list((tmp_path / ".msryzen/state/threads/t1/bash-output").glob("*.log"))
    assert len(spilled) == 1
    assert spilled[0].stat().st_size < 1_000_000, "captured far past the budget"


async def test_the_spill_dir_cannot_be_squatted_by_the_command(tmp_path):
    """Per-thread spill dirs sit inside THREADS_DIR, which stays read-only inside the sandbox."""
    from topdown_agent.service.sandbox import DEFAULT_DENY_WRITE
    from topdown_agent.workspace import layout

    assert layout.THREADS_DIR in DEFAULT_DENY_WRITE
    assert not hasattr(layout, "BASH_OUTPUT_DIR")


async def test_spill_failure_degrades_to_text(tmp_path, unsandboxed, monkeypatch):
    """A full disk is not hypothetical here — this project has lost files to
    EDQUOT. Whatever goes wrong while saving, the agent must still get its
    output and an explanation, not a traceback it cannot act on."""
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.MAX_OUTPUT_BYTES", 500)
    (tmp_path / ".msryzen/state/threads/t1").mkdir(parents=True)
    (tmp_path / ".msryzen/state/threads/t1/bash-output").write_text("squatting the name")

    out = await run_sandboxed('python3 -c "print(\'x\' * 5000)"',
                              workspace=str(tmp_path), timeout_s=20, thread_id="t1")
    assert "truncated" in out
    assert "could not be saved" in out
    assert "[Command succeeded with exit code 0]" in out


async def test_spawn_failure_is_reported_as_text(tmp_path, monkeypatch):
    """create_subprocess_exec raises OSError of its own accord (ENOMEM, EMFILE,
    a binary that vanished between the check and the spawn)."""
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.check_sandbox",
                        lambda: "/usr/bin/bwrap")
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.build_bwrap_argv",
                        lambda **kw: ["/usr/bin/bwrap"])

    async def _boom(*a, **kw):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.asyncio.create_subprocess_exec",
                        _boom)

    out = await run_sandboxed("echo hi", workspace=str(tmp_path), timeout_s=10)
    assert json.loads(out)["error_code"] == "SANDBOX_UNAVAILABLE", out
    assert "Too many open files" in out
    assert _left(tmp_path) == [], "mount points must still be cleaned"


async def test_empty_dir_failure_is_reported_as_text(tmp_path, monkeypatch):
    """prepare_empty_dir is a mkdtemp — it fails when /tmp is full."""
    async def _boom():
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.check_sandbox",
                        lambda: "/usr/bin/bwrap")
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.prepare_empty_dir", _boom)

    out = await run_sandboxed("echo hi", workspace=str(tmp_path), timeout_s=10)
    assert json.loads(out)["error_code"] == "SANDBOX_UNAVAILABLE", out
    assert "No space left on device" in out


async def test_missing_bwrap_refuses_to_run_anything(tmp_path, monkeypatch):
    """A missing sandbox must NOT degrade into an unconstrained shell."""
    calls = []

    def _boom():
        from topdown_agent.service.sandbox import SandboxUnavailable
        raise SandboxUnavailable("bubblewrap (bwrap) is not installed — install it")

    async def _spy(*a, **kw):
        calls.append(a)
        raise AssertionError("subprocess must not be spawned without a sandbox")

    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.check_sandbox", _boom)
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.asyncio.create_subprocess_exec", _spy)

    out = await run_sandboxed("echo hi", workspace=str(tmp_path), timeout_s=10)
    assert json.loads(out)["error_code"] == "SANDBOX_UNAVAILABLE", out
    assert "bubblewrap" in out
    assert calls == []


async def test_unbuildable_sandbox_is_reported_as_text_not_raised(tmp_path, monkeypatch):
    """A workspace whose .claude is a symlink (baselines are full of symlinks)
    cannot be sandboxed as specified. The agent has to read that and fix it —
    an exception escaping the tool would just abort the turn."""
    calls = []

    def _boom(**kw):
        from topdown_agent.service.sandbox import SandboxConfigError
        raise SandboxConfigError("deny-write target is a symlink and cannot be enforced")

    async def _spy(*a, **kw):
        calls.append(a)
        raise AssertionError("subprocess must not be spawned without a usable sandbox")

    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.check_sandbox", lambda: "/usr/bin/bwrap")
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.build_bwrap_argv", _boom)
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.asyncio.create_subprocess_exec", _spy)

    out = await run_sandboxed("echo hi", workspace=str(tmp_path), timeout_s=10)
    assert json.loads(out)["error_code"] == "SANDBOX_UNAVAILABLE", out
    assert "symlink" in out
    assert calls == []


@pytest.fixture
def spy_exec(monkeypatch):
    """Capture the argv that would be spawned, without spawning anything."""
    seen = {}
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.check_sandbox",
                        lambda: "/usr/bin/bwrap")
    monkeypatch.setattr(
        "topdown_agent.agent.tools.bash_ops.build_bwrap_argv",
        lambda **kw: ["/usr/bin/bwrap", "--", "bash", "-c", kw["command"]],
    )

    class _Stream:
        def __init__(self, data):
            self._data = data

        async def read(self, n):
            chunk, self._data = self._data[:n], self._data[n:]
            return chunk

    async def _fake_exec(*argv, **kw):
        seen["argv"] = argv

        class P:
            returncode = 0
            stdout = _Stream(b"ok")

            async def wait(self):
                return 0

        return P()

    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.asyncio.create_subprocess_exec",
                        _fake_exec)
    return seen


async def test_prlimit_wraps_the_sandbox_argv(tmp_path, monkeypatch, spy_exec):
    """bwrap isolates the filesystem, not the CPU: a runaway loop would pin a
    core for as long as the agent's timeout allows."""
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.prlimit_available", lambda: True)

    await run_sandboxed("echo ok", workspace=str(tmp_path), timeout_s=10)
    argv = spy_exec["argv"]
    assert argv[0] == "prlimit"
    assert any(a.startswith("--cpu=") for a in argv)
    assert any(a.startswith("--fsize=") for a in argv)
    assert "/usr/bin/bwrap" in argv


async def test_missing_prlimit_still_runs_the_command(tmp_path, monkeypatch, spy_exec):
    """prlimit(1) is a util-linux binary, not a guarantee. Quotas are a
    hardening layer on top of the sandbox, so losing them must not lose the
    tool — unlike a missing bwrap, which is the sandbox itself."""
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.prlimit_available", lambda: False)

    out = await run_sandboxed("echo ok", workspace=str(tmp_path), timeout_s=10)
    assert spy_exec["argv"][0] == "/usr/bin/bwrap"
    assert "[Command succeeded with exit code 0]" in out


async def test_large_output_is_spilled_to_disk(tmp_path, unsandboxed, monkeypatch):
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.MAX_OUTPUT_BYTES", 500)

    out = await run_sandboxed('python3 -c "print(\'x\' * 5000)"',
                              workspace=str(tmp_path), timeout_s=20, thread_id="t1")
    assert "truncated" in out
    assert "read_file" in out          # tells the agent how to page through it
    spilled = list((tmp_path / ".msryzen/state/threads/t1/bash-output").glob("*.log"))
    assert len(spilled) == 1
    assert len(spilled[0].read_text()) > 500
    assert len(out) < 2000             # the inline reply stays small

    out2 = await run_sandboxed('python3 -c "print(\'y\' * 5000)"',
                               workspace=str(tmp_path), timeout_s=20, thread_id="t2")
    assert ".msryzen/state/threads/t2/bash-output/" in out2
    assert len(list((tmp_path / ".msryzen/state/threads/t2/bash-output").glob("*.log"))) == 1


# ── registration ────────────────────────────────────────────────────────────

from topdown_agent.agent import bash_rules as _bash_rules
from topdown_agent.agent.permissions import decide
from topdown_agent.agent.tool_registry import TOOL_POLICY


def test_bash_is_registered_as_high_risk():
    assert "bash" in TOOL_POLICY
    assert TOOL_POLICY["bash"].risk == "high"


def test_a_legacy_thread_that_approved_the_whole_tool_still_works(tmp_path):
    """旧线程里勾的是 risk:bash（整个工具一次批准）。只读兼容，不回写。"""
    ws = str(tmp_path)
    state = {"approval_mode": "auto", "approved_categories": ["risk:bash"]}
    assert decide("bash", {"commands": "rm -rf build"}, state,
                  workspace_root=ws).behavior == "allow"


@pytest.mark.skipif(
    not _bash_rules._parser_available(),
    reason="需要 tree_sitter + tree_sitter_bash（requirements.txt 已声明）")
def test_bash_is_judged_per_command_not_once_per_tool(tmp_path):
    """以前 bash 一个线程只问一次，问过之后 rm 也跟着放行。现在逐条判：
    只读命令根本不问，删除命令每个新前缀问一次。"""
    ws = str(tmp_path)
    auto = {"approval_mode": "auto"}
    assert decide("bash", {"commands": "ls"}, auto, workspace_root=ws).behavior == "allow"

    ask = decide("bash", {"commands": "rm -rf build"}, auto, workspace_root=ws)
    assert ask.behavior == "ask"
    assert ask.category == "bash:rm:rm"

    granted = {"approval_mode": "auto", "approved_categories": ["bash:rm:rm"]}
    assert decide("bash", {"commands": "rm -rf build"}, granted,
                  workspace_root=ws).behavior == "allow"
    # 批准了 rm 不等于批准同一次调用里的别的东西
    assert decide("bash", {"commands": "rm -rf build && curl http://x"}, granted,
                  workspace_root=ws).behavior != "allow"


def test_build_bash_tools_exposes_one_tool():
    from topdown_agent.agent.tools.bash_ops import build_bash_tools
    tools = build_bash_tools(adapter=None)
    assert [t.name for t in tools] == ["bash"]


def test_the_description_states_the_network_switch_truthfully(monkeypatch):
    """The system prompt says a missing package can be pip-installed; the tool
    description said "no network access" whatever the switch said. The model
    reads both, so both have to agree with the deployment.
    """
    from topdown_agent.agent.tools.bash_ops import build_bash_tools

    monkeypatch.setenv("STUDIO_SANDBOX_ALLOW_NETWORK", "0")
    off = build_bash_tools(adapter=None)[0].description
    monkeypatch.setenv("STUDIO_SANDBOX_ALLOW_NETWORK", "1")
    on = build_bash_tools(adapter=None)[0].description

    assert "no network access" in off
    assert "no network access" not in on
    assert "network access is enabled" in on.lower()


# ── the network switch must actually reach the builder ──────────────────────

async def test_the_network_switch_reaches_the_sandbox_builder(tmp_path, monkeypatch):
    """A switch the executor never consults is worse than no switch: the
    deployment believes network is off (or on) and the argv says otherwise.
    This project has shipped a dead trigger before — pin the wiring, not just
    the builder's own behaviour.
    """
    seen = {}

    def _spy(**kw):
        seen.update(kw)
        return ["/bin/true"]

    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.check_sandbox",
                        lambda: "/usr/bin/bwrap")
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.build_bwrap_argv", _spy)

    monkeypatch.setenv("STUDIO_SANDBOX_ALLOW_NETWORK", "1")
    await run_sandboxed("echo hi", workspace=str(tmp_path))
    assert seen["allow_network"] is True

    seen.clear()
    monkeypatch.setenv("STUDIO_SANDBOX_ALLOW_NETWORK", "0")
    await run_sandboxed("echo hi", workspace=str(tmp_path))
    assert seen["allow_network"] is False


async def test_the_shared_package_dir_reaches_the_builder_and_is_created(
    tmp_path, monkeypatch
):
    """The directory has to exist before bwrap sees it, and the executor is the
    only place that knows it is about to be used."""
    seen = {}

    def _spy(**kw):
        seen.update(kw)
        return ["/bin/true"]

    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.check_sandbox",
                        lambda: "/usr/bin/bwrap")
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.build_bwrap_argv", _spy)

    pkgs = tmp_path / "shared" / "pkgs"          # deliberately not created
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(pkgs))
    await run_sandboxed("echo hi", workspace=str(tmp_path))

    assert seen["package_dir"] == str(pkgs)
    assert pkgs.is_dir(), "executor must create it, or bwrap aborts"

    seen.clear()
    monkeypatch.delenv("STUDIO_SANDBOX_PKG_DIR")
    await run_sandboxed("echo hi", workspace=str(tmp_path))
    assert seen["package_dir"] is None


# ── the desktop profile: no bwrap, the machine's own /tmp, the same rules ────


def _refuse(*_a, **_kw):
    raise AssertionError("the desktop profile must not touch bwrap")


@pytest.fixture
def desktop(monkeypatch):
    """Run in the desktop profile, with bwrap wired to explode if consulted.

    A desktop install is not required to have bubblewrap at all, so reaching
    `check_sandbox` on this path would turn a supported deployment into
    "Error: bubblewrap (bwrap) is not installed".
    """
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.check_sandbox", _refuse)
    monkeypatch.setattr("topdown_agent.agent.tools.bash_ops.build_bwrap_argv", _refuse)


async def test_the_desktop_profile_runs_in_the_workspace_without_bwrap(tmp_path, desktop):
    out = await run_sandboxed("pwd", workspace=str(tmp_path))
    assert str(tmp_path.resolve()) in out
    assert "[Command succeeded with exit code 0]" in out


async def test_the_desktop_profile_hands_the_command_no_credentials(
        tmp_path, desktop, monkeypatch):
    monkeypatch.setenv("ANTIGRAVITY_API_KEY", "sk-not-for-the-agent")
    monkeypatch.setenv("LLM_API_KEY", "sk-also-not-for-the-agent")
    monkeypatch.setenv("STUDIO_STATE_DIR", "/srv/topdown/state")
    # A shell rc that exports credentials would put them back after `env -i`
    # cleared them — this host's real ~/.bashrc does exactly that.
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text("export RC_PLANTED_SECRET=sk-from-the-rc-file\n")
    monkeypatch.setenv("HOME", str(home))
    out = await run_sandboxed(
        "env | grep -i -e key -e token -e secret -e studio_ ; echo SCAN_DONE",
        workspace=str(tmp_path))
    assert "sk-not-for-the-agent" not in out
    assert "sk-also-not-for-the-agent" not in out
    assert "STUDIO_STATE_DIR" not in out
    assert "RC_PLANTED_SECRET" not in out
    assert "SCAN_DONE" in out


async def test_the_desktop_profile_keeps_tmp_between_two_commands(tmp_path, desktop):
    marker = os.path.join("/tmp", f"td-bash-desktop-{os.getpid()}")
    try:
        await run_sandboxed(f"echo carried > {marker}", workspace=str(tmp_path))
        out = await run_sandboxed(f"cat {marker}", workspace=str(tmp_path))
        assert "carried" in out
    finally:
        try:
            os.unlink(marker)
        except OSError:
            pass


async def test_the_desktop_profile_leaves_no_sandbox_scaffolding(tmp_path, desktop):
    """`.tmp` exists only to be bind-mounted at /tmp inside bwrap. Creating it
    here would litter every workspace with a directory nothing ever reads."""
    await run_sandboxed("echo hi", workspace=str(tmp_path))
    assert not (tmp_path / ".tmp").exists()
    assert os.listdir(tmp_path) == []


async def test_the_desktop_profile_still_reports_the_rule_verdict(tmp_path, desktop):
    """Direct execution is exactly why this layer has to keep working: the
    `rm -rf` the gate asks about now deletes the user's real files."""
    from topdown_agent.agent.tools import bash_ops

    note = bash_ops._rule_note(f"rm -rf {tmp_path.parent / 'elsewhere'}", str(tmp_path))
    assert "Permission rules" in note


def test_the_description_tells_the_model_it_is_on_the_machine(monkeypatch):
    """The model reasons from this sentence. Claiming a filesystem sandbox that
    is not there makes it read a permission refusal as a sandbox boundary and
    stop looking for the real cause."""
    from topdown_agent.agent.tools.bash_ops import build_bash_tools

    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    desktop_desc = build_bash_tools(adapter=None)[0].description
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE")
    sandbox_desc = build_bash_tools(adapter=None)[0].description

    assert "filesystem sandbox" not in desktop_desc
    assert "on this machine" in desktop_desc
    assert "no network access" not in desktop_desc
    assert "filesystem sandbox" in sandbox_desc


def test_the_description_does_not_offer_hand_rolled_analysis_unopposed():
    """D120's other half. This description said "run analysis scripts you have
    written with write_file" with nothing on the other side of the scale, while
    the one place that pointed at the catalogue sat in a section scoped to
    「编排」. Two permitted paths, one of them advertised right here.

    The invitation stays — writing a script is the right answer when no tool
    fits — but it may not stand alone, and the reason has to travel with it:
    a bare "check first" is an order the model can weigh against convenience,
    whereas "sandboxed, with a run record" is a difference it can reason from.
    """
    from topdown_agent.agent.tools.bash_ops import build_bash_tools

    desc = build_bash_tools(adapter=None)[0].description

    assert "analysis scripts you have" in desc        # still allowed
    assert "search the tool catalogue" in desc        # but not unopposed
    assert "run record" in desc                       # with the reason attached


@pytest.mark.asyncio
async def test_subagent_scope_forbids_background_bash_and_leaves_parent_unchanged(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inside sandbox_subagent.current_scope(), run_in_background is rejected and auto mode forces foreground."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from topdown_agent.agent.tools import bash_ops
    from topdown_agent.runtime import background as bg
    from topdown_agent.service import sandbox_subagent
    from topdown_agent.service.sandbox import HUMAN_APPROVED_EXECUTION

    ws = tmp_path / "ws"
    ws.mkdir()
    adapter = SimpleNamespace(
        _workspace_root=ws, get_workspace_for_thread=AsyncMock(return_value=SimpleNamespace(root=ws)),
    )
    tool = bash_ops.build_bash_tools(adapter)[0]
    seen_policies: list[bg.WaitPolicy] = []

    async def _fake_run_or_bg(start, policy, **kw):
        seen_policies.append(policy)
        return bg.Finished(value="ok\n[Command succeeded with exit code 0]", run_id="b-1", kind="bash")

    monkeypatch.setattr(bg, "run_or_background", _fake_run_or_bg)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.05")
    cfg = {"configurable": {"thread_id": "t-sub-bg"}}
    token = HUMAN_APPROVED_EXECUTION.set(True)
    try:
        # Outside subagent scope: run_in_background=True uses background_now and auto keeps threshold_s=0.05.
        out_bg = await tool.ainvoke({"commands": "echo ok", "run_in_background": True}, cfg)
        assert "Command succeeded" in out_bg
        assert seen_policies[-1].mode == "background_now"

        out_auto = await tool.ainvoke({"commands": "echo ok"}, cfg)
        assert "Command succeeded" in out_auto
        assert seen_policies[-1].mode == "auto" and seen_policies[-1].threshold_s == 0.05
        probe_out = "@@bgprobe pid=99 running code="
        probe_parent = bash_ops.background_report("sleep 5 &", probe_out, workspace=str(ws), sandboxed=True)
        assert "run_in_background=true" in probe_parent

        # Inside subagent scope: run_in_background=True is rejected without calling run_or_background.
        calls_before = len(seen_policies)
        with sandbox_subagent.narrowed_scope(str(ws), "demo-tool"):
            refused = json.loads(await tool.ainvoke({"commands": "echo ok", "run_in_background": True}, cfg))
            assert refused["ok"] is False
            assert refused["error_code"] == "SUBAGENT_BASH_BACKGROUND_FORBIDDEN"
            assert "integrate_tool" in refused["message"] or "sub-agent" in refused["message"].lower()
            assert "foreground" in refused["next_step"].lower()
            assert len(seen_policies) == calls_before

            # Inside subagent scope without run_in_background: auto-background is disabled via foreground timeout cap.
            fg_out = await tool.ainvoke({"commands": "echo ok"}, cfg)
            assert "Command succeeded" in fg_out
            assert len(seen_policies) == calls_before + 1
            pol = seen_policies[-1]
            assert pol.mode == "auto"
            assert pol.exec_timeout_s is not None and pol.threshold_s is not None
            assert pol.threshold_s > pol.exec_timeout_s
            probe_sub = bash_ops.background_report("sleep 5 &", probe_out, workspace=str(ws), sandboxed=True)
            assert "run_in_background" not in probe_sub
    finally:
        HUMAN_APPROVED_EXECUTION.reset(token)


async def test_timeout_kills_background_descendants_of_command(tmp_path, unsandboxed):
    from pathlib import Path

    token = f"bg-leak-{uuid.uuid4().hex[:12]}"

    def _pids() -> list[int]:
        found = []
        for d in Path("/proc").iterdir():
            if not d.name.isdigit():
                continue
            with suppress(OSError):
                if (d / "cmdline").read_bytes().split(b"\0")[0].decode(errors="ignore") == token:
                    found.append(int(d.name))
        return found

    try:
        out = await run_sandboxed(f"(exec -a {token} sleep 60) & wait", workspace=str(tmp_path), timeout_s=1)
        assert "timed out" in out
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and _pids():
            await asyncio.sleep(0.1)
        assert not _pids(), f"background descendant survived: {_pids()}"
    finally:
        for pid in _pids():
            with suppress(OSError):
                os.kill(pid, 9)


async def test_terminate_skips_process_group_kill_when_already_reaped(monkeypatch):
    from topdown_agent.platform_layer import process_ops

    called = []

    class _ReapedProc:
        pid = 424242
        returncode = 0

        def __init__(self):
            self.killed = False

        class _Stream:
            async def read(self, n):
                return b""

        stdout = _Stream()

        def kill(self):
            self.killed = True

        async def wait(self):
            return 0

    monkeypatch.setattr(process_ops, "kill_process_group", lambda pid, **kw: called.append(pid) or True)
    proc = _ReapedProc()
    await _terminate(proc)
    assert called == []
    assert proc.killed is False
