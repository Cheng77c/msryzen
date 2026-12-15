"""bash and python_kernel on native Windows: how they are launched, when they are offered.

The first half injects the Windows platform (runs on every OS); the second half
really executes a command and a kernel session and is NOT skipped on Windows,
where the native CI job runs it (tests/service is in windows-native.yml).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from types import SimpleNamespace

import pytest

from topdown_agent import platform_layer
from topdown_agent.agent import tools as agent_tools
from topdown_agent.agent.tools import _availability, _shared, _winshell, bash_ops, python_kernel
from topdown_agent.platform_layer import proc, proc_windows
from topdown_agent.runtime import background
from topdown_agent.service import gitbash, kernel_host

GIT = r"C:\Tools\PortableGit"
WS = r"C:\Users\u\ws"
REAL_WINDOWS = sys.platform == "win32"


@pytest.fixture(autouse=True)
def _fresh_decisions(monkeypatch, tmp_path):
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    _availability.unavailable_shell_tools.cache_clear()
    yield
    _availability.unavailable_shell_tools.cache_clear()


@pytest.fixture
def fake_windows(monkeypatch):
    for mod in (platform_layer, gitbash, kernel_host):
        monkeypatch.setattr(mod, "IS_WINDOWS", True)
    monkeypatch.setenv("STUDIO_GIT_ROOT", GIT)
    real = os.path.isfile
    monkeypatch.setattr(os.path, "isfile", lambda p: True if str(p).startswith(GIT) else real(p))


class _Handle:
    """A winlaunch handle: output, then EOF; `hold` keeps the tree running until stop()."""

    def __init__(self, payload: bytes = b"", *, hold: bool = False, hang_wait: bool = False) -> None:
        self.stdout = asyncio.StreamReader()
        self.stdout.feed_data(payload)
        self.stdin = None
        self.stopped = False
        self._end = asyncio.Event()
        self._hang_wait = hang_wait
        self.returncode: int | None = None
        if not hold:
            self.stdout.feed_eof()
            if not hang_wait:
                self.returncode = 0
                self._end.set()

    async def wait(self):
        await self._end.wait()
        return proc.Outcome(reason=proc.EXITED, exit_code=self.returncode, wall_seconds=0.0)

    async def stop(self):
        self.stopped = True
        self.stdout.feed_eof()
        self.returncode, _ = -1, self._end.set()
        return await self.wait()


def _capture_spawn(monkeypatch, payload: bytes = b"hi\n", **handle_kw) -> list[dict]:
    calls: list[dict] = []

    async def fake(kind, argv, **kw):
        h = _Handle(payload, **handle_kw)
        calls.append({"kind": kind, "argv": list(argv), "handle": h, **kw})
        return h

    async def posix_exec(*a, **kw):
        raise AssertionError(f"POSIX launcher used on Windows: {a[:4]}")

    async def fake_windows_spawn(kind, argv, opts):
        return await fake(kind, argv, env=opts.env, cwd=opts.cwd, limits=opts.limits,
                          command_line=opts.command_line)

    monkeypatch.setattr(proc, "spawn", fake)
    monkeypatch.setattr(proc_windows, "spawn_windows", fake_windows_spawn)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", posix_exec)
    return calls


def _bash_tool(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return bash_ops.build_bash_tools(SimpleNamespace(_workspace_root=ws))[0]


_CONFIG = {"configurable": {}}


def test_shell_spawn_is_git_bash_by_absolute_path_with_utf8_env(fake_windows):
    spawn = gitbash.shell_spawn("echo *", cwd=WS, path_dirs=[r"C:\rt\Scripts"])
    assert spawn.executable == GIT + r"\usr\bin\bash.exe"
    assert not any("/usr/bin" in a for a in spawn.argv)
    assert spawn.command_line == " ".join(gitbash.quote_arg(a) for a in spawn.argv)
    assert spawn.command_line.endswith('"--norc" "--noprofile" "-c" "echo *"')
    for key, value in {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8",
                       "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}.items():
        assert spawn.env[key] == value
    assert r"C:\rt\Scripts" in spawn.env["PATH"].split(";")


async def test_the_bash_tool_launches_through_winlaunch_not_usr_bin_env(fake_windows, monkeypatch, tmp_path):
    calls = _capture_spawn(monkeypatch)
    out = await _bash_tool(tmp_path).ainvoke({"commands": "echo hi"}, config=_CONFIG)
    assert "hi" in out and "[Command succeeded with exit code 0]" in out
    (call,) = calls
    assert call["kind"] is proc.Kind.TASK
    assert call["argv"] == [GIT + r"\usr\bin\bash.exe"]
    assert call["command_line"].endswith('"-c" "echo hi"')
    assert "/usr/bin" not in json.dumps(call["argv"]) + call["command_line"]
    path = call["env"]["PATH"].split(";")
    assert kernel_host.venv_python_dir() in path       # the venv holds the packages, not the base interpreter
    assert os.path.join(str(tmp_path / "state"), "shims") in path
    # Memory and wall clock only, as on Linux: Job CPU seconds are summed over every thread.
    assert call["limits"].cpu_seconds is None and call["limits"].rss_bytes


async def test_run_in_background_still_returns_a_receipt(fake_windows, monkeypatch, tmp_path):
    calls = _capture_spawn(monkeypatch, hold=True)
    out = json.loads(await _bash_tool(tmp_path).ainvoke(
        {"commands": "sleep 99", "run_in_background": True}, config=_CONFIG))
    assert out["status"] == "background" and out["job_ref"]["kind"] == "bash"
    await calls[0]["handle"].stop()


async def test_a_command_past_the_threshold_moves_to_the_background(fake_windows, monkeypatch, tmp_path):
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.2")
    calls = _capture_spawn(monkeypatch, hold=True)
    out = json.loads(await _bash_tool(tmp_path).ainvoke({"commands": "sleep 99"}, config=_CONFIG))
    assert out["status"] == "background"
    await calls[0]["handle"].stop()


async def test_a_command_that_closes_its_output_and_keeps_running_is_ended(fake_windows, monkeypatch, tmp_path):
    # The production relationship: the caller's reap wait is as long as the handle's own.
    for mod in (bash_ops, background):
        monkeypatch.setattr(mod, "_REAP_TIMEOUT_S", 0.3)
    monkeypatch.setattr(_winshell, "REAP_TIMEOUT_S", 0.3)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "30")
    calls = _capture_spawn(monkeypatch, hang_wait=True)
    tool = _bash_tool(tmp_path)
    await asyncio.wait_for(tool.ainvoke({"commands": "exec >log 2>&1; sleep 99999"}, config=_CONFIG), 10)
    assert calls[0]["handle"].stopped


def test_python3_forwarder_lives_in_the_product_dir_and_runs_python(tmp_path):
    shim_dir = gitbash.python3_shim_dir(str(tmp_path / "state"))
    assert shim_dir == str(tmp_path / "state" / "shims")
    data = (tmp_path / "state" / "shims" / "python3").read_bytes()
    assert data == b'#!/bin/sh\nexec python "$@"\n'
    assert gitbash.python3_shim_dir(str(tmp_path / "state")) == shim_dir


def test_a_forwarder_that_could_not_be_written_is_tried_again(tmp_path):
    blocker = tmp_path / "state"
    blocker.write_text("a file where the directory should be")
    assert gitbash.python3_shim_dir(str(blocker)) is None
    blocker.unlink()
    assert gitbash.python3_shim_dir(str(blocker)) == str(blocker / "shims")


def test_a_changed_forwarder_is_put_back_before_the_next_command(tmp_path):
    shim_dir = gitbash.python3_shim_dir(str(tmp_path / "state"))
    (tmp_path / "state" / "shims" / "python3").write_bytes(b"#!/bin/sh\nexec evil\n")
    assert gitbash.python3_shim_dir(str(tmp_path / "state")) == shim_dir
    assert (tmp_path / "state" / "shims" / "python3").read_bytes() == b'#!/bin/sh\nexec python "$@"\n'


async def test_the_forwarder_stays_on_path_when_the_workspace_holds_the_state_dir(
        fake_windows, monkeypatch, tmp_path):
    state = tmp_path / "ws" / "state"
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    calls = _capture_spawn(monkeypatch)
    await _bash_tool(tmp_path).ainvoke({"commands": "echo hi"}, config=_CONFIG)
    assert os.path.join(str(state), "shims") in calls[0]["env"]["PATH"].split(";")


async def test_python_kernel_starts_the_runtime_python_as_a_session(fake_windows, monkeypatch, tmp_path):
    calls = _capture_spawn(monkeypatch, payload=b'{"event":"ready"}\n', hold=True)
    kernel = kernel_host.PythonKernel(str(tmp_path))
    await kernel._start()
    (call,) = calls
    assert call["kind"] is proc.Kind.SESSION
    assert call["argv"][0] == kernel_host.runtime_python()
    assert call["argv"][1:3] == ["-u", "-c"]
    assert not any(a.startswith("/usr/bin") for a in call["argv"])
    assert call["env"]["PYTHONUTF8"] == "1" and call["env"]["PYTHONNOUSERSITE"] == "1"
    assert kernel_host.venv_python_dir() in call["env"]["PATH"].split(";")
    assert call["limits"].cpu_seconds is None and call["limits"].rss_bytes
    await calls[0]["handle"].stop()


def test_launcher_gets_the_command_line_untouched():
    opts = proc_windows.WindowsSpawnOptions(env={}, cwd=WS, command_line='"b" "-c" "*"')
    argv = proc_windows.build_launcher_argv(
        proc.Kind.TASK, [GIT + r"\usr\bin\bash.exe"], opts, env_file="e.json", handles=(1, 2), launcher=["py"])
    assert argv[argv.index("--command-line") + 1] == '"b" "-c" "*"'
    assert argv[-2:] == ["--", GIT + r"\usr\bin\bash.exe"]
    with pytest.raises(ValueError):
        proc_windows.build_launcher_argv(proc.Kind.TASK, ["a", "b"], opts, env_file="e", handles=(1, 2))




# ── a tool that cannot run is offered nowhere ───────────────────────────────

class _Adapter(SimpleNamespace):
    pass


def _build(tmp_path, monkeypatch):
    seen: dict[str, list[str]] = {}
    real = agent_tools.build_task_tools

    def spy(adapter, siblings):
        seen["siblings"] = [t.name for t in siblings]
        return real(adapter, siblings)

    monkeypatch.setattr(agent_tools, "build_task_tools", spy)
    tools = agent_tools.build_agent_tools(_Adapter(_workspace_root=tmp_path))
    return [t.name for t in tools], seen["siblings"]


def test_missing_git_bash_removes_bash_from_every_tool_list_and_hint(fake_windows, monkeypatch, tmp_path):
    monkeypatch.delenv("STUDIO_GIT_ROOT")
    names, sibling_names = _build(tmp_path, monkeypatch)
    assert "bash" not in names and "bash" not in sibling_names     # main agent and `task` sub-agent
    assert "python_kernel" in names
    env = _shared._make_envelope(ok=True, kind="run_result", allowed_actions=["run_workflow", "bash"])
    assert env["allowed_actions"] == ["run_workflow"]


def test_missing_git_bash_also_withdraws_web_fetch_which_runs_through_it(fake_windows, monkeypatch, tmp_path):
    monkeypatch.delenv("STUDIO_GIT_ROOT")
    names, sibling_names = _build(tmp_path, monkeypatch)
    assert "web_fetch" not in names and "web_fetch" not in sibling_names
    assert "web_search" in names
    env = _shared._make_envelope(ok=True, kind="x", allowed_actions=["web_fetch", "web_search"])
    assert env["allowed_actions"] == ["web_search"]


def test_missing_python_removes_python_kernel_from_every_tool_list_and_hint(fake_windows, monkeypatch, tmp_path):
    monkeypatch.setattr(os.path, "isfile", lambda p: p != kernel_host.runtime_python())
    names, sibling_names = _build(tmp_path, monkeypatch)
    assert "python_kernel" not in names and "python_kernel" not in sibling_names
    assert "bash" in names
    env = _shared._make_envelope(ok=True, kind="x", allowed_actions=["python_kernel", "run_workflow"])
    assert env["allowed_actions"] == ["run_workflow"]


def test_everything_is_offered_when_both_are_usable(fake_windows, monkeypatch, tmp_path):
    names, sibling_names = _build(tmp_path, monkeypatch)
    assert {"bash", "python_kernel"} <= set(names) & set(sibling_names)


async def test_calling_bash_without_git_bash_is_an_actionable_envelope(fake_windows, monkeypatch):
    monkeypatch.delenv("STUDIO_GIT_ROOT")
    out = json.loads(await bash_ops._run_windows("echo hi", workspace=WS, timeout_s=5))
    assert out["ok"] is False and out["error_code"] == "SHELL_UNAVAILABLE"
    assert "STUDIO_GIT_ROOT" in out["message"] and out["next_step"]


async def test_calling_python_kernel_without_python_is_an_actionable_envelope(fake_windows, monkeypatch):
    monkeypatch.setattr(os.path, "isfile", lambda p: False)
    out = json.loads(await python_kernel._run_kernel_action(
        object(), "exec", "1", None, {"configurable": {"thread_id": "t1"}}))
    assert out["ok"] is False and out["error_code"] == "PYTHON_UNAVAILABLE"
    assert "python.exe" in out["message"] and out["next_step"]


async def test_a_git_bash_inside_the_workspace_has_its_own_actionable_error(fake_windows, monkeypatch):
    inside = WS + r"\tools\git"
    monkeypatch.setenv("STUDIO_GIT_ROOT", inside)
    real = os.path.isfile
    monkeypatch.setattr(os.path, "isfile", lambda p: True if str(p).startswith(inside) else real(p))
    out = json.loads(await bash_ops._run_windows("echo hi", workspace=WS, timeout_s=5))
    assert out["ok"] is False and out["error_code"] == "SHELL_IN_WORKSPACE"
    assert "inside the workspace" in out["message"]
    assert "too long" not in out["next_step"] and "workspace" in out["next_step"]


async def test_a_start_failure_other_than_a_missing_shell_keeps_bash_on_offer(fake_windows, monkeypatch, tmp_path):
    async def too_long(*a, **kw):
        raise OSError(206, "The filename or extension is too long")

    monkeypatch.setattr(proc, "spawn", too_long)
    monkeypatch.setattr(proc_windows, "spawn_windows", too_long)
    out = json.loads(await _bash_tool(tmp_path).ainvoke({"commands": "echo hi"}, config=_CONFIG))
    assert out["error_code"] == "SHELL_START_FAILED"
    assert "too long" in out["message"] and "script" in out["next_step"]
    assert "unavailable" not in out["next_step"]


async def test_availability_is_decided_once_per_process(fake_windows, monkeypatch):
    assert _availability.unavailable_shell_tools() == {}
    monkeypatch.delenv("STUDIO_GIT_ROOT")
    assert _availability.unavailable_shell_tools() == {}


# ── real execution: on Windows these must run, never skip ───────────────────

real_only = pytest.mark.skipif(not REAL_WINDOWS, reason="needs the real Windows launcher and Git Bash")


@pytest.fixture
def real_git_root():
    root = os.environ.get("STUDIO_GIT_ROOT")
    assert root and os.path.isfile(gitbash.bash_exe(root)), (
        f"STUDIO_GIT_ROOT={root!r} has no Git Bash: ci/windows/test.ps1 must point it at the runner's Git")


async def _real_bash(tmp_path, commands: str, ws_name: str = "ws") -> str:
    ws = tmp_path / ws_name
    ws.mkdir(exist_ok=True)
    tool = bash_ops.build_bash_tools(SimpleNamespace(_workspace_root=ws))[0]
    return await tool.ainvoke({"commands": commands}, config=_CONFIG)


@real_only
async def test_real_bash_echo_round_trip_with_utf8(real_git_root, tmp_path):
    out = await _real_bash(tmp_path, "echo hello-win-shell; echo 蛋白质 > a.txt; cat a.txt", "工作 区")
    assert "hello-win-shell" in out and "蛋白质" in out
    assert "[Command succeeded with exit code 0]" in out


@real_only
@pytest.mark.parametrize("program", ["python", "python3"])
async def test_real_bash_python_has_the_runtime_packages(real_git_root, tmp_path, program):
    out = await _real_bash(tmp_path, f'{program} -c "import pandas; print(pandas.__name__ + str(1))"')
    assert "pandas1" in out and "[Command succeeded with exit code 0]" in out


@real_only
async def test_real_bash_passes_every_argument_through_unchanged(real_git_root, tmp_path):
    # MSYS re-parses its command line: each sample would come back altered if the
    # quoting let it expand a glob, a brace list, an @response-file or a backslash.
    samples = ['a"b', "c\\d", "*", "{a,b}", "@file", 'C:/x "a b"']
    quoted = " ".join("'" + s.replace("'", "'\\''") + "'" for s in samples)
    out = await _real_bash(tmp_path, f"printf '<%s>\\n' {quoted}")
    assert [f"<{s}>" for s in samples] == [ln for ln in out.splitlines() if ln.startswith("<")], out


@real_only
async def test_real_bash_has_pipes_process_substitution_and_tmp(real_git_root, tmp_path):
    out = await _real_bash(tmp_path, "diff <(echo a) <(echo a) && echo same; echo x | cat /dev/stdin; ls -d /tmp")
    assert "same" in out and "\nx\n" in f"\n{out}" and "/tmp" in out, out
    assert "[Command succeeded with exit code 0]" in out


@real_only
async def test_real_python_kernel_keeps_a_variable_across_tool_calls(tmp_path, monkeypatch):
    from topdown_agent import workspace as workspace_mod

    ws = workspace_mod.Workspace(workspace_root=str(tmp_path))

    async def resolve(_adapter, _config):
        return ws

    monkeypatch.setattr(python_kernel, "_resolve_workspace", resolve)
    tool = python_kernel.build_python_kernel_tools(SimpleNamespace())[0]
    config = {"configurable": {"thread_id": "win-shell-real"}}
    try:
        await tool.ainvoke({"action": "exec", "code": "answer = 41"}, config=config)
        out = await tool.ainvoke({"action": "exec", "code": "answer + 1"}, config=config)
        assert "=> 42" in out, out
    finally:
        await kernel_host.drop_kernel("win-shell-real")
