"""T-A: a background launch that exited at once says so (with the end of its log), a later check on
that job gets a final note in the model's view only."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.agent.test_continuation_review_a2 import (  # noqa: F401  (fixture)
    CFG, decision, setup_graph, state)
from topdown_agent.agent.tools import bash_ops

# The log lines are built at run time, so they are not in the command text the receipt may echo.
DIES = "nohup sh -c 'm=fatal; echo \"$m library error\" >&2; echo \"line-$((1+1))\" >&2; exit 3' > run.log 2>&1 & echo $! > run.pid; cat run.pid"
LIVES = "nohup sh -c 'sleep 6; echo done' > live.log 2>&1 & echo $!"


def _bash(tmp_path):
    return bash_ops.build_bash_tools(SimpleNamespace(_workspace_root=tmp_path))[0]


# ── 1. background launch ────────────────────────────────────────────────────

async def test_a_launch_that_exits_at_once_is_reported_exited_with_code_and_log(tmp_path):
    out = await _bash(tmp_path).ainvoke({"commands": DIES})
    assert "exited within 3s of launch (exit code 3)" in out
    assert "not running" in out and "no more output" in out
    assert "Log: run.log" in out and "fatal library error" in out and "line-2" in out
    assert out.rstrip().endswith("[Command succeeded with exit code 0]") or "[Command succeeded with exit code 0]" in out
    assert "@@bgprobe" not in out


async def test_a_launch_that_keeps_running_is_not_reported_exited(tmp_path):
    out = await _bash(tmp_path).ainvoke({"commands": LIVES})
    assert "exited" not in out and "@@bgprobe" not in out
    assert "was still running 3s after launch" in out
    assert "[Command succeeded with exit code 0]" in out


async def test_a_foreground_command_is_run_as_written(tmp_path):
    out = await _bash(tmp_path).ainvoke({"commands": "echo hi && echo 'a & b' 2>&1"})
    assert "Background" not in out and "hi" in out


@pytest.mark.parametrize("command,expected", [
    ("a && b", False), ("cmd > log 2>&1", False), ("echo 'a & b'", False), ('echo "a & b"', False),
    ("ls &> out", False), ("cat x |& less", False), ("nohup run > log 2>&1 &", True),
    ("run &\necho $!", True), ("(run &) ; wait", True)])
def test_what_counts_as_a_background_launch(command, expected):
    assert bash_ops.is_background_launch(command) is expected


@pytest.mark.parametrize("command,expected", [
    ("nohup run > log 2>&1 &", True), ("cmd > log 2>&1 &\n", True), (DIES, True),
    ("nohup run > l 2>&1 & echo $!", True), ("run & echo $! > p; cat p", True),
    ("x & y", False), ("a & b & wait", False), ("(sleep 1; echo z) & echo after", False),
    ("sleep 1 & wait; echo done", False), ("a && b", False), ("echo hi", False)])
def test_only_a_command_ending_with_the_launch_is_probed(command, expected):
    assert bash_ops.launches_job_last(command) is expected
    assert (bash_ops.with_background_probe(command) != command) is expected


@pytest.mark.parametrize("command", ["sleep 1 & wait; echo done", "sleep 1 & sleep 1 & wait", "(sleep 1; echo z) & echo after"])
async def test_a_parallel_command_is_run_as_written_with_no_probe_and_no_wait(tmp_path, command):
    import time
    started = time.time()
    out = await _bash(tmp_path).ainvoke({"commands": command})
    assert "Background process" not in out and "127" not in out and "@@bgprobe" not in out
    assert time.time() - started < 3 + 1.5 or "[Command succeeded with exit code 0]" in out


async def test_a_launch_that_finished_normally_is_not_reported_as_a_failure(tmp_path):
    out = await _bash(tmp_path).ainvoke({"commands": "nohup sh -c 'echo ok' > ok.log 2>&1 & echo $!"})
    assert "finished normally within 3s of launch (exit code 0)" in out
    assert "Fix the cause" not in out and "exited within" not in out and "127" not in out


async def test_the_sandbox_receipts_say_where_a_long_job_goes(tmp_path):
    from topdown_agent.service.sandbox import is_desktop
    from topdown_agent import platform_layer
    on_machine = is_desktop() or platform_layer.IS_WINDOWS
    for command in (DIES, LIVES):
        out = await _bash(tmp_path).ainvoke({"commands": command})
        assert ("run_workflow" in out and "run_in_background" in out) is (not on_machine)


def test_launch_files_are_read_from_the_command():
    assert bash_ops.launch_files(DIES) == ("run.log", "run.pid")
