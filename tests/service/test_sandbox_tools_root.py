"""The configured tools root and the state dir stay read-only for sandboxed bash (no writable mount covers them)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from topdown_agent.agent.tools.bash_ops import run_sandboxed
from topdown_agent.service import sandbox, seccomp

pytestmark = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")


@pytest.fixture
def host_dir():
    """A host directory outside /tmp: the sandbox mounts its own /tmp, which would hide anything under it."""
    d = Path(tempfile.mkdtemp(dir="/var/tmp", prefix="td-tools-root-"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _layout(tmp_path, host_dir, monkeypatch):
    ws, state, tools = tmp_path / "workspace", host_dir / "state.3", host_dir / "Topdown-sid" / "tools"
    ws.mkdir()
    state.mkdir()
    (tools / "sage" / "0.14.7" / "payload").mkdir(parents=True)
    (tools / "sage" / "0.14.7" / "payload" / "sage").write_text("binary")
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    monkeypatch.setenv("STUDIO_TOOLS_ROOT", str(tools))
    monkeypatch.delenv("STUDIO_SANDBOX_READONLY_EXTRA", raising=False)
    return ws, state, tools


def test_no_writable_bind_covers_the_tools_root_or_the_state_dir(tmp_path, host_dir, monkeypatch):
    ws, state, tools = _layout(tmp_path, host_dir, monkeypatch)
    argv = seccomp.detach(sandbox.build_bwrap_argv(
        bwrap="/usr/bin/bwrap", command="true", allow_write=[str(ws)],
        deny_read=sandbox.default_deny_read(), deny_write=[], cwd=str(ws), empty_dir=str(tmp_path),
    ))
    assert argv[argv.index("--ro-bind"):argv.index("--ro-bind") + 3] == ["--ro-bind", "/", "/"]
    writable = [argv[k + 2] for k, t in enumerate(argv) if t in ("--bind", "--bind-fd")]
    for guarded in (tools, state):
        g = str(guarded.resolve())
        assert not [t for t in writable if g == t or g.startswith(t.rstrip("/") + "/")], (g, writable)


async def test_sandboxed_bash_reads_but_cannot_write_the_tools_root_or_state_dir(tmp_path, host_dir, monkeypatch):
    ws, state, tools = _layout(tmp_path, host_dir, monkeypatch)
    pack = tools / "sage" / "0.14.7" / "payload"
    out = await run_sandboxed(f"""
cat '{pack}/sage'; echo
if printf x > '{pack}/sage'; then echo TOOL_WRITTEN; else echo TOOL_BLOCKED; fi
if mkdir '{tools}/evil'; then echo ROOT_WRITTEN; else echo ROOT_BLOCKED; fi
printf x > '{state}/planted' 2>/dev/null
""", workspace=str(ws), timeout_s=30)
    assert "binary" in out and "TOOL_BLOCKED" in out and "ROOT_BLOCKED" in out, out
    assert (pack / "sage").read_text() == "binary"
    # The state dir may be masked by a throwaway tmpfs; either way nothing reaches the host copy.
    assert not (tools / "evil").exists() and not (state / "planted").exists()
