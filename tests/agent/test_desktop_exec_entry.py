"""D149 (cx review 3, P1): on the desktop profile every process the agent starts
is launched from the FIRST exec with a sanitized environment and absolute,
start-up-confirmed launcher paths.

Measured before the fix (d8061c92): the outermost program was the bare name
`env` — or `prlimit` when resource limits were on — and create_subprocess_exec
got no `env=`, so both were looked up in the service's inherited PATH. A
fixed `PATH=` inside the argv took effect only after them. With a writable
directory at the front of that PATH, an auto-allowed `ls` ran an impostor.

Covered here: the four entry points that spawn a desktop command — bash
(bash_ops.run_sandboxed), python_kernel (PythonKernel._start), terminal
(terminal._spawn), user hooks (user_hooks.run_hook_command). Process creation
is replaced; nothing is started.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from topdown_agent.service import sandbox as sandbox_mod

SECRETS = ("ANTIGRAVITY_API_KEY", "DEEPSEEK_API_KEY", "STUDIO_STATE_DIR")


@pytest.fixture
def desktop_env(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "bin").mkdir(parents=True)
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    monkeypatch.setenv("PATH", f"{ws / 'bin'}:.:{os.environ.get('PATH', '/usr/bin:/bin')}")
    for name in SECRETS:
        monkeypatch.setenv(name, f"value-of-{name}")
    captured: list[tuple[tuple, dict]] = []

    async def fake_exec(*argv, **kwargs):
        if "--env-file" in argv:
            # The Linux supervisor (proc.spawn) is itself started with an empty env and
            # takes the command's real one from a file; record that one.
            assert kwargs.get("env") == {}, "the supervisor inherited the service environment"
            with open(argv[argv.index("--env-file") + 1], encoding="utf-8") as fh:
                kwargs = {**kwargs, "env": json.load(fh)}
        captured.append((argv, kwargs))
        raise OSError("spawn captured by test")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    return ws, captured


def _check(ws: Path, captured) -> None:
    assert captured, "the entry point never reached process creation"
    argv, kwargs = captured[0]
    assert os.path.isabs(argv[0]), argv
    env = kwargs.get("env")
    assert env is not None, "the first exec inherited the service environment"
    assert set(env) <= {"PATH", "HOME", "LANG", "LC_ALL"}
    assert env["PATH"] == sandbox_mod.DESKTOP_PATH
    for entry in env["PATH"].split(os.pathsep):
        assert os.path.isabs(entry) and not entry.startswith(str(ws))
    joined = " ".join(map(str, argv)) + " " + " ".join(env.values())
    for name in SECRETS:
        assert f"value-of-{name}" not in joined
    # every launcher in the chain is absolute: prlimit … -- /…/env … /…/bash
    for i, part in enumerate(argv):
        if part in ("env", "bash", "prlimit", "sh"):
            pytest.fail(f"bare launcher {part!r} at argv[{i}]: {argv}")
    assert any(str(p).endswith("/bash") and os.path.isabs(p) for p in argv), argv


@pytest.mark.parametrize("prlimit_on", [True, False], ids=["prlimit", "no-prlimit"])
def test_bash_tool(desktop_env, monkeypatch, prlimit_on):
    from topdown_agent.agent.tools import bash_ops
    ws, captured = desktop_env
    monkeypatch.setattr(bash_ops, "prlimit_available", lambda: prlimit_on)
    asyncio.run(bash_ops.run_sandboxed("ls", workspace=str(ws)))
    _check(ws, captured)


@pytest.mark.parametrize("prlimit_on", [True, False], ids=["prlimit", "no-prlimit"])
def test_python_kernel(desktop_env, monkeypatch, prlimit_on):
    from topdown_agent.service import kernel_host
    ws, captured = desktop_env
    monkeypatch.setattr(kernel_host, "prlimit_available", lambda: prlimit_on)
    with pytest.raises(Exception):
        asyncio.run(kernel_host.PythonKernel(str(ws))._start())
    _check(ws, captured)


def test_terminal(desktop_env, monkeypatch):
    from topdown_agent.agent.tools import terminal
    from topdown_agent.service import kernel_host
    ws, captured = desktop_env
    monkeypatch.setattr(kernel_host, "prlimit_available", lambda: True)
    with pytest.raises(OSError):
        asyncio.run(terminal._spawn("bash", str(ws)))
    _check(ws, captured)


def test_user_hook(desktop_env):
    from topdown_agent.agent.hooks import user_hooks
    ws, captured = desktop_env
    asyncio.run(user_hooks.run_hook_command("true", workspace=str(ws), timeout_s=5, payload={}))
    _check(ws, captured)


def test_desktop_path_leaves_out_the_workspace(tmp_path):
    """A workspace that sits on a PATH directory (or is one) is not searched."""
    argv = sandbox_mod.build_direct_argv(command="ls", cwd="/usr/local")
    path = next(a.split("=", 1)[1] for a in argv if a.startswith("PATH="))
    assert "/usr/local/bin" not in path.split(os.pathsep)
    assert "/usr/bin" in path.split(os.pathsep)
