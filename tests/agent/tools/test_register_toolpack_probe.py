"""register_toolpack on a pack with no example: start the program once in the tool sandbox.

Measured: a pack whose interpreter could not start inside the sandbox (its
standard library was not bound) registered with `smoke={ran: false}` and an
ordinary "registered" receipt; the failure surfaced only at the first workflow
run. With no example to run, registration now starts the program once where it
will run, and a failed start is said in the receipt, with the program's own
output, and recorded as a failed verification.
"""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.api.conftest import _FakeService
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import toolpack
from topdown_agent.service import pack_verification, tool_settings, toolsandbox

from tests.agent.tools.test_register_toolpack import PACK
from tests.helpers.user_pack import write_pack_from_legacy

pytestmark = pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")

_BASE_PY = Path(sys.base_prefix) / "bin" / "python3"
_FOREIGN = _BASE_PY.exists() and not os.path.realpath(sys.base_prefix).startswith(
    ("/usr/", "/bin/", "/lib/")) and os.path.realpath(sys.base_prefix) not in ("/usr", "/")


@pytest.fixture(autouse=True)
def _studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    studio = tmp_path / "studio"
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    return studio


def _draft(ws: Path, name: str, binary: str, files: dict[str, str] | None = None) -> Path:
    d = write_pack_from_legacy(
        ws / ".msryzen" / "toolpacks",
        {**PACK, "name": name, "default_binary": binary},
        suite=name,
        tool_files=files,
    )
    tool_dir = d / "tools" / name
    for rel in (files or {}):
        f = tool_dir / rel
        f.chmod(f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return d


class _Service(_FakeService):
    """Locates the program the manifest names: the probe is about that program."""

    def locate(self, spec):
        return spec.default_binary, spec.launcher


async def _call(ws: Path, path: str) -> dict:
    adapter = AgentAdapter(Mock(), _Service(), ws)
    tool = toolpack.build_toolpack_tools(adapter)[0]
    return json.loads(await tool.ainvoke({"path": path}))


_BROKEN_PY = (
    "#!/bin/sh\n"
    "echo \"Fatal Python error: init_fs_encoding: failed to get the Python codec\" >&2\n"
    "echo \"ModuleNotFoundError: No module named 'encodings'\" >&2\n"
    "exit 1\n")


@pytest.mark.asyncio
async def test_an_interpreter_that_cannot_start_is_said_with_its_own_output(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _draft(ws, "broken-py", "bin/python3", {"bin/python3": _BROKEN_PY})

    env = await _call(ws, ".msryzen/toolpacks/broken-py")

    assert env["ok"] is True and env["kind"] == "toolpack_registered", env
    smoke = env["data"]["smoke"]
    assert smoke["ran"] is False and smoke["ok"] is False, smoke
    probe = smoke["probe"]
    assert probe["ran"] is True and probe["ok"] is False and probe["exit_code"] == 1
    assert probe["command"][1:] == ["-c", "import sys"]
    assert "No module named 'encodings'" in probe["output"]
    msg = env["message"]
    assert "did not start in the tool sandbox" in msg
    assert "START-UP CHECK FAILED" in msg and "No module named 'encodings'" in msg
    assert "nothing about it has been verified" not in msg
    where = tool_settings.user_packs_dir() / "broken-py" / "0.3"
    assert pack_verification.state_of("broken-py", where) == "failed"


@pytest.mark.asyncio
async def test_a_program_that_starts_passes_and_records_no_verdict(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _draft(ws, "true-pack", "/bin/true")

    env = await _call(ws, ".msryzen/toolpacks/true-pack")

    probe = env["data"]["smoke"]["probe"]
    assert probe["ran"] is True and probe["ok"] is True and probe["exit_code"] == 0
    assert probe["command"] == ["/bin/true", "--version"]
    assert env["data"]["smoke"]["ok"] is None          # a start is not a verdict
    assert "A start-up check passed" in env["message"]
    assert pack_verification.presence_of("true-pack") == "absent"


@pytest.mark.asyncio
async def test_a_program_that_cannot_be_executed_fails(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    # Executable bit set, but its interpreter line names a program that does not exist.
    _draft(ws, "noexec", "bin/tool", {"bin/tool": "#!/nonexistent/interp\n"})

    env = await _call(ws, ".msryzen/toolpacks/noexec")

    probe = env["data"]["smoke"]["probe"]
    assert probe["ran"] is True and probe["ok"] is False, probe
    assert "START-UP CHECK FAILED" in env["message"]


@pytest.mark.skipif(not _FOREIGN, reason="the test interpreter's prefix is a system path")
@pytest.mark.asyncio
async def test_a_python_outside_the_system_paths_starts_in_the_sandbox(tmp_path: Path) -> None:
    """The measured shape: `default_binary` is conda's interpreter by absolute path."""
    ws = tmp_path / "ws"
    _draft(ws, "py-pack", str(_BASE_PY), {"scripts/tool.py": "print('hello')\n"})

    env = await _call(ws, ".msryzen/toolpacks/py-pack")

    assert env["ok"] is True, env
    probe = env["data"]["smoke"]["probe"]
    assert probe["ok"] is True, probe["output"]
    assert "No module named 'encodings'" not in env["message"]


@pytest.mark.asyncio
async def test_a_program_in_a_protected_directory_is_not_registered(tmp_path: Path, monkeypatch) -> None:
    """Review rvV2 P2-5: registration refuses it, and says why without echoing what is there."""
    area = tmp_path / "protected-area"
    (area / "bin").mkdir(parents=True)
    (area / "MARK").write_text("V2-PROTECTED-MARK\n")
    tool = area / "bin" / "tool"
    tool.write_text("#!/bin/sh\necho V2-PROTECTED-MARK\n")
    tool.chmod(0o755)
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(area)]))
    ws = tmp_path / "ws"
    _draft(ws, "guarded", str(tool))

    env = await _call(ws, ".msryzen/toolpacks/guarded")

    assert env["ok"] is False and env["error_code"] == "TOOLPACK_INVALID", env
    text = json.dumps(env)
    assert "protected directory" in text
    assert "V2-PROTECTED-MARK" not in text
    assert not (tool_settings.user_packs_dir() / "guarded").exists()


def test_the_start_up_check_does_not_pass_a_protected_program(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from topdown_agent.service import user_packs
    area = tmp_path / "protected-area"
    (area / "bin").mkdir(parents=True)
    tool = area / "bin" / "tool"
    tool.write_text("#!/bin/sh\necho V2-PROTECTED-MARK\n")
    tool.chmod(0o755)
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(area)]))
    probe = user_packs.startup_probe(SimpleNamespace(name="guarded"), str(tmp_path),
                                     lambda spec: (str(tool), None))
    assert probe["ok"] is False, probe
    assert "protected directory" in probe["output"]
    assert "V2-PROTECTED-MARK" not in json.dumps(probe)


def test_the_start_up_check_does_not_pass_a_dotdot_interpreter(tmp_path: Path) -> None:
    """`/tmp/../bin/python3` returned ok=True with the host's root bound (rvV2 P0-1).
    Resolved, it is the system interpreter, which starts without any prefix bound."""
    from types import SimpleNamespace

    from topdown_agent.service import user_packs
    dotdot = "/tmp/../bin/python3"
    if not Path(dotdot).exists():
        pytest.skip("no /bin/python3 on this host")
    seen = []
    real_build = toolsandbox.build_argv

    def spy(*a, **kw):
        argv = real_build(*a, **kw)
        seen.append(argv)
        return argv
    import unittest.mock as um
    with um.patch.object(toolsandbox, "build_argv", spy):
        user_packs.startup_probe(SimpleNamespace(name="dd"), str(tmp_path), lambda s: (dotdot, None))
    [argv] = seen
    sources = [argv[i + 1] for i, a in enumerate(argv) if a in ("--ro-bind", "--bind")]
    assert all(os.path.realpath(s) != "/" for s in sources), sources


def test_a_start_up_check_that_times_out_keeps_the_end_of_its_output(tmp_path: Path, monkeypatch) -> None:
    import time
    from types import SimpleNamespace

    from topdown_agent.service import user_packs
    fast = tmp_path / "pack" / "bin" / "fast"
    fast.parent.mkdir(parents=True)
    fast.write_text("#!/bin/sh\nexit 0\n")
    fast.chmod(0o755)
    t0 = time.monotonic()
    user_packs.startup_probe(SimpleNamespace(name="fast"), str(tmp_path / "pack"), lambda spec: (str(fast), None))
    base_s = time.monotonic() - t0
    probe_timeout = max(2, int(base_s * 3) + 2)
    tool = tmp_path / "pack" / "bin" / "slow"
    tool.write_text(f"#!/bin/sh\nfor i in 1 2 3; do echo line-$i; done\nexec sleep {probe_timeout + 25}\n")
    tool.chmod(0o755)
    monkeypatch.setattr(user_packs, "PROBE_TIMEOUT_S", probe_timeout)
    probe = user_packs.startup_probe(SimpleNamespace(name="slow"), str(tmp_path / "pack"),
                                     lambda spec: (str(tool), None))
    assert probe["ok"] is None and probe["exit_code"] is None, probe
    assert f"did not exit within {probe_timeout} s" in probe["output"]
    assert "line-3" in probe["output"], probe["output"]


def _probe_of(tmp_path: Path, body: str) -> dict:
    from types import SimpleNamespace

    from topdown_agent.service import user_packs
    tool = tmp_path / "pack" / "bin" / "tool"
    tool.parent.mkdir(parents=True)
    tool.write_text(body)
    tool.chmod(0o755)
    return user_packs.startup_probe(SimpleNamespace(name="t"), str(tmp_path / "pack"),
                                    lambda spec: (str(tool), None))


def test_a_nonzero_version_exit_is_neither_a_pass_nor_a_failure(tmp_path: Path) -> None:
    probe = _probe_of(tmp_path, "#!/bin/sh\necho 'cannot open parameter file' >&2\nexit 1\n")
    assert probe["ran"] is True and probe["ok"] is None and probe["version_unknown"] is True, probe
    assert probe["exit_code"] == 1


def test_exit_127_and_exec_format_errors_fail(tmp_path: Path) -> None:
    assert _probe_of(tmp_path, "#!/bin/sh\nexit 127\n")["ok"] is False


def test_a_missing_shared_library_fails_even_with_exit_1(tmp_path: Path) -> None:
    probe = _probe_of(tmp_path, "#!/bin/sh\necho 'x: error while loading shared libraries: libz.so' >&2\nexit 1\n")
    assert probe["ok"] is False, probe


def test_the_receipt_says_unknown_not_failed_and_not_passed() -> None:
    probe = {"ran": True, "ok": None, "version_unknown": True, "command": ["comet", "--version"],
             "exit_code": 1, "output": "cannot open parameter file"}
    [line] = toolpack._probe_lines(probe)
    assert "unknown" in line and "neither a failure nor a pass" in line
    assert "FAILED" not in line and "passed" not in line.replace("nor a pass", "")
    assert "cannot open parameter file" in line
