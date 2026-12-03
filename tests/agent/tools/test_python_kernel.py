"""The `python_kernel` tool: real bwrap, real interpreter, real state."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from topdown_agent.agent.tools import python_kernel as pk
from topdown_agent.service import kernel_host

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed"),
]


@pytest.fixture(autouse=True)
async def _no_leaked_kernels():
    yield
    await kernel_host.shutdown_all()


@pytest.fixture
def tool(tmp_path: Path, monkeypatch):
    """The built tool, wired to a workspace rooted at tmp_path."""
    from topdown_agent import workspace as workspace_mod

    # Built here, not inside _resolve: Workspace.__init__ does synchronous
    # filesystem work, and the blockbuster test below runs _resolve on the
    # event loop. Production wraps the same call in asyncio.to_thread.
    ws = workspace_mod.Workspace(workspace_root=str(tmp_path))

    async def _resolve(_adapter, config):
        return ws

    monkeypatch.setattr(pk, "_resolve_workspace", _resolve)
    built = pk.build_python_kernel_tools(MagicMock())
    assert len(built) == 1
    return built[0]


def _config(thread_id: str = "t1"):
    return {"configurable": {"thread_id": thread_id}}


async def test_it_is_one_tool_named_python_kernel(tool):
    assert tool.name == "python_kernel"


async def test_state_carries_across_two_calls(tool):
    await tool.ainvoke({"action": "exec", "code": "frame = 3 * 14"}, _config())
    out = await tool.ainvoke({"action": "exec", "code": "frame"}, _config())
    assert "42" in out


async def test_two_threads_do_not_share_variables(tool):
    await tool.ainvoke({"action": "exec", "code": "secret = 1"}, _config("a"))
    out = await tool.ainvoke({"action": "exec", "code": "secret"}, _config("b"))
    assert "NameError" in out


async def test_printed_output_and_the_value_are_both_reported(tool):
    out = await tool.ainvoke(
        {"action": "exec", "code": "print('printed'); 6 * 7"}, _config())
    assert "printed" in out
    assert "=> 42" in out


async def test_an_error_comes_back_as_text_not_an_exception(tool):
    out = await tool.ainvoke({"action": "exec", "code": "1/0"}, _config())
    assert "ZeroDivisionError" in out


async def test_reset_drops_the_session(tool):
    await tool.ainvoke({"action": "exec", "code": "gone = 1"}, _config())
    reset = await tool.ainvoke({"action": "reset"}, _config())
    assert "重置" in reset or "reset" in reset.lower()
    out = await tool.ainvoke({"action": "exec", "code": "gone"}, _config())
    assert "NameError" in out


async def test_exec_without_code_says_so_instead_of_running_nothing(tool):
    out = await tool.ainvoke({"action": "exec"}, _config())
    body = json.loads(out)
    assert body["error_code"] == "INVALID_ARGUMENT" and body["field"] == "code" and body["next_step"]


async def test_an_unknown_action_is_refused(tool):
    with pytest.raises(ValidationError):
        await tool.ainvoke({"action": "sudo", "code": "1"}, _config())
    out = await tool.coroutine(action="sudo", code="1", config=_config())
    body = json.loads(out)
    assert body["error_code"] == "INVALID_ARGUMENT" and body["field"] == "action"
    assert "sudo" in body["message"] and "exec" in body["next_step"]


async def test_a_timeout_reports_the_lost_state(tool):
    out = await tool.ainvoke(
        {"action": "exec", "code": "import time; time.sleep(60)", "timeout_s": 3},
        _config())
    assert "exceeded 3s" in out
    follow_up = await tool.ainvoke({"action": "exec", "code": "1 + 1"}, _config())
    assert "2" in follow_up


async def test_short_output_is_returned_whole(tool):
    out = await tool.ainvoke(
        {"action": "exec", "code": "print('x' * 100)"}, _config())
    assert "x" * 100 in out
    assert "tool-results/" not in out


async def test_long_output_is_head_and_tail_with_the_rest_on_disk(tool, tmp_path):
    out = await tool.ainvoke(
        {"action": "exec",
         "code": "print('HEAD'); print('m' * 40000); print('TAIL')"},
        _config())
    assert "HEAD" in out and "TAIL" in out
    assert len(out) < 12_000                       # head 4K + tail 4K + framing
    spilled = list((tmp_path / ".msryzen/state/threads/t1/tool-results").glob("python_kernel-*.txt"))
    assert len(spilled) == 1
    body = spilled[0].read_text()
    assert body.count("m") == 40000                # nothing was lost
    assert spilled[0].relative_to(tmp_path).as_posix() in out


async def test_missing_thread_cannot_create_a_kernel_archive(tool, tmp_path):
    out = await tool.ainvoke({"action": "exec", "code": "print('x' * 40000)"})
    assert json.loads(out)["error_code"] == "WORKSPACE_NOT_SELECTED"
    assert not list(tmp_path.rglob("python_kernel-*.txt"))


async def test_the_result_names_the_working_directory_when_it_moved(tool, tmp_path):
    (tmp_path / "sub").mkdir()
    out = await tool.ainvoke(
        {"action": "exec", "code": "import os; os.chdir('sub')"}, _config())
    assert "sub" in out


async def test_it_cannot_write_outside_the_workspace(tool):
    probe = Path.home() / ".td-kernel-tool-escape-probe"
    try:
        out = await tool.ainvoke(
            {"action": "exec", "code": f"open({str(probe)!r}, 'w').write('x')"},
            _config())
        assert "Error" in out or "PermissionError" in out or "Read-only" in out
        assert not probe.exists()
    finally:
        if probe.exists():
            probe.unlink()


async def test_the_description_tells_the_model_when_not_to_use_it(tool):
    assert "run_workflow" in tool.description


async def test_a_file_cut_off_at_the_size_limit_is_named(tool, tmp_path, monkeypatch):
    monkeypatch.setattr(kernel_host, "KERNEL_LIMITS_DEFAULT",
                        {**kernel_host.KERNEL_LIMITS_DEFAULT, "fsize_gb": 4096 / 1024**3})
    out = await tool.ainvoke({"action": "exec", "code": (
        "f = open('big.bin', 'wb')\n"
        "try:\n    f.write(b'x' * 10000); f.close()\n"
        "except OSError:\n    pass\n"
        "print('wrote')")}, config=_config())
    assert (tmp_path / "big.bin").stat().st_size == 4096
    assert "File size limit: big.bin" in out


async def test_code_stopped_at_its_timeout_names_what_it_was_writing(tool, tmp_path):
    out = await tool.ainvoke({"action": "exec", "timeout_s": 3, "code": (
        "open('half.mzML', 'w').write('<mzML>')\n"
        "import time\ntime.sleep(60)")}, config=_config())
    assert "Written in the directory while this command ran: half.mzML" in out
    assert "Run it again with a longer timeout_s and let it finish." in out
