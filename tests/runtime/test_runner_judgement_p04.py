"""P0-4 (DEC-014): the five verdict classes through the REAL runner and real child
processes — the card's "real path". Uses only API the code had before the change,
so it runs red on the code before it (the verdict is wrong), not just fails to import.
The rerun test is the card's: same output directory, first run succeeds, second
writes nothing, and must not be judged by the first run's file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import OutputDecl, ToolSpec
from topdown_agent.service.stepplan import StepPlan, run as step

pytestmark = pytest.mark.integration



def _runner_spec(build, *, accept=False, outputs=None, **kw) -> ToolSpec:
    return ToolSpec(
        name="msconvert",  # a real ToolName; irrelevant to the runner
        default_binary="python", version="test", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=(), build_command=build,
        hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda *a, **k: None},
        accept_nonzero_exit_if_output_valid=accept,
        outputs=(OutputDecl("result.txt", required=True),) if outputs is None else outputs, **kw)


def _cfg() -> ToolServiceConfig:
    return ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


def _params(run_id: str = "r1") -> dict:
    return {"binary_path": "python", "run_id": run_id}


def _py(code: str):
    return step([sys.executable, "-c", code])


def _write(out: Path, name: str = "result.txt", text: str = "x") -> str:
    return f"open(r'{out / name}','w').write({text!r});"


def _plan(*codes: str):
    return StepPlan(tuple(_py(c) for c in codes))


RUNNER_TABLE = [
    # id, steps (callables of out), accept, pre-existing files, status, code, needle
    ("zero-products", lambda o: ["pass"], False, {}, "failed", "OUTPUT_VALIDATION_FAILED", "result.txt"),
    ("stale-product", lambda o: ["pass"], False, {"result.txt": "left by an earlier run"},
     "failed", "OUTPUT_VALIDATION_FAILED", "earlier run"),
    ("zero-byte-product", lambda o: [_write(o, text="")], False, {}, "failed",
     "OUTPUT_VALIDATION_FAILED", "0 byte"),
    ("interrupted-plan-accepted", lambda o: [_write(o) + "import sys; sys.exit(1)", "pass"], True,
     {}, "failed", "NON_ZERO_EXIT", "step 1 of 2"),
    ("nonzero-last-step-accepted", lambda o: ["pass", _write(o) + "import sys; sys.exit(1)"], True,
     {}, "completed", None, ""),
    ("nonzero-accepted-but-stale", lambda o: ["import sys; sys.exit(1)"], True,
     {"result.txt": "old"}, "failed", "OUTPUT_VALIDATION_FAILED", "earlier run"),
    ("fresh-product", lambda o: [_write(o)], False, {}, "completed", None, ""),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", RUNNER_TABLE, ids=[c[0] for c in RUNNER_TABLE])
async def test_runner_table(tmp_path: Path, case) -> None:
    _id, steps, accept, pre, status, code, needle = case
    out = tmp_path / "out"
    out.mkdir()
    for name, text in pre.items():
        (out / name).write_text(text)
    spec = _runner_spec(lambda p, i, o: _plan(*steps(out)), accept=accept)
    result = await run_tool_process(spec, (), out, _params(), _cfg())
    assert (result.status, result.error_code) == (status, code), result.error_message
    assert needle in (result.error_message or "")


@pytest.mark.asyncio
async def test_a_failed_rerun_in_a_reused_directory_is_not_judged_by_the_first_run(tmp_path: Path) -> None:
    """The card's real path: same directory, first run succeeds, second writes
    nothing. Before the change the second one was judged by the first run's file."""
    out = tmp_path / "out"
    mode = {"write": True}

    def build(p, i, o):
        return _plan(_write(out) if mode["write"] else "pass")

    spec = _runner_spec(build)
    first = await run_tool_process(spec, (), out, _params("run-1"), _cfg())
    assert first.status == "completed" and first.output_files == (str(out / "result.txt"),)
    mode["write"] = False
    second = await run_tool_process(spec, (), out, _params("run-2"), _cfg())
    assert second.status == "failed" and second.error_code == "OUTPUT_VALIDATION_FAILED"
    assert second.output_files == ()
    # The earlier product is left where it was: nothing is moved or deleted.
    assert (out / "result.txt").read_text() == "x"
    mode["write"] = True
    third = await run_tool_process(spec, (), out, _params("run-3"), _cfg())
    assert third.status == "completed"


