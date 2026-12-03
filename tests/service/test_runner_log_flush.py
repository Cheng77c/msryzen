from __future__ import annotations


import asyncio
from pathlib import Path

import pytest

from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service import runner
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec
from topdown_agent.runtime.models import InputSpec, InputType


def _slow_echo_spec() -> ToolSpec:
    """A tool that emits 8 lines over ~2.4s so we can read its log mid-run.

    Uses ``python -u`` so the child delivers each line to the pipe immediately
    — this isolates the *runner's* log-file flush (the thing under test) from
    the child's own stdout buffering.
    """
    return ToolSpec(
        name="flushtest",
        default_binary="/usr/bin/python3",
        version="0",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=(),
        build_command=lambda params, inputs, out: [
            "python3",
            "-u",
            "-c",
            "import time\n"
            "for i in range(1, 9):\n"
            "    print('line-%d' % i, flush=True)\n"
            "    time.sleep(0.3)\n",
        ],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None},
    )


@pytest.mark.asyncio
async def test_log_file_is_flushed_during_run(tmp_path: Path) -> None:
    """The on-disk stdout log must receive content *while the tool runs*, not
    only after it exits — the top-down Logs panel polls this file by byte
    offset, so without a mid-run flush every tool shows "Waiting for log
    output…" until completion.
    """
    spec = _slow_echo_spec()
    config = ToolServiceConfig()

    task = asyncio.create_task(
        run_tool_process(spec, (), tmp_path, {"binary_path": "/bin/sh"}, config)
    )
    try:
        # ~1.5s in: the process is still emitting (it runs ~2.4s total), so a
        # correctly-flushed file already holds the first few lines on disk.
        await asyncio.sleep(1.5)
        log_file = tmp_path / "flushtest_stdout.log"
        mid_run = log_file.read_text() if log_file.exists() else ""
        assert "line-" in mid_run, (
            "stdout log empty mid-run — runner buffered without flushing"
        )
    finally:
        result = await task

    assert result.status == "completed"
    assert "line-8" in (tmp_path / "flushtest_stdout.log").read_text()


@pytest.mark.asyncio
async def test_slow_output_is_fully_captured(tmp_path: Path) -> None:
    """Output that dribbles out with >100ms gaps must be captured in full.

    Regression guard: ``asyncio.wait_for(read(), 0.1)`` raises
    ``asyncio.TimeoutError`` which, since Python 3.11, *is* the builtin
    ``TimeoutError`` — a subclass of ``OSError``. If the runner's ``except
    OSError`` (PTY-EOF handler) is ordered before ``except asyncio.TimeoutError``
    it swallows every read timeout and breaks the loop at the first gap, so only
    the pre-gap output survives. This asserts all 8 lines land despite gaps.
    """
    spec = _slow_echo_spec()
    result = await run_tool_process(
        spec, (), tmp_path, {"binary_path": "/usr/bin/python3"}, ToolServiceConfig()
    )
    assert result.status == "completed"
    captured = (tmp_path / "flushtest_stdout.log").read_text()
    for i in range(1, 9):
        assert f"line-{i}" in captured, f"line-{i} missing — slow output truncated"


@pytest.mark.asyncio
async def test_staged_cleanup_error_does_not_mask_completed_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "input.txt"
    src.write_text("x")
    out = tmp_path / "out"

    spec = ToolSpec(
        name="cleanupmask",
        default_binary="/usr/bin/python3",
        version="0",
        supported_input_extensions=(".txt",),
        param_defs={},
        expected_output_patterns=(),
        build_command=lambda params, inputs, out: [
            "python3", "-c", "print('done')",
        ],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None},
        staged_input_indexes=(0,),
    )

    def boom(*args, **kwargs) -> None:
        raise OSError("cleanup failed")

    monkeypatch.setattr(runner.staging, "remove_staged", boom)
    result = await run_tool_process(
        spec,
        (InputSpec(str(src), InputType.PRIMARY, "input"),),
        out,
        {"binary_path": "/usr/bin/python3"},
        ToolServiceConfig(),
    )
    assert result.status == "completed"
