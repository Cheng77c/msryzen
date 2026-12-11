"""@integration tests for the real subprocess execution path in ``runner.py``.

These drive :func:`run_tool_process` end-to-end against *real* child processes
(``python``/``dd``/``sleep``) through a synthetic :class:`ToolSpec`. They cover
the genuine machinery that unit tests cannot reach — ``create_subprocess_exec``,
PTY capture, the RSS watchdog, prlimit/setrlimit rlimits, SIGTERM kill-group,
cancellation, log capture and on-disk flushing — without depending on any of the
proteomics CLI tools.

The subprocesses are tiny and finish in well under a second, so the whole module
runs in a few seconds; it is marked ``integration`` (real fork/exec) but not
``slow``.
"""
from __future__ import annotations

import asyncio
import dataclasses
import os
import signal
import sys
from pathlib import Path
from typing import Any

import pytest


from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import runner as runner_mod
from topdown_agent.service.execution.staging_io import preview_inputs
from topdown_agent.service.models import ToolProgress, ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import OutputDecl, ToolSpec

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Synthetic spec helpers
# ---------------------------------------------------------------------------

def _noop_validate_inputs(inputs, params) -> None:  # noqa: ANN001
    return None


def _make_spec(
    *,
    build_command,  # noqa: ANN001
    progress_patterns: tuple[str, ...] = (),
    staged_input_indexes: tuple[int, ...] = (),
    accept_nonzero_exit_if_output_valid: bool = False,
    tty_output: bool = False,
    name: str = "msconvert",
) -> ToolSpec:
    """Build a synthetic ToolSpec around an arbitrary command.

    ``name`` reuses a real ToolName literal ("msconvert") so the resulting
    ToolResult/ToolProgress dataclasses construct cleanly; the value is otherwise
    irrelevant to the runner.
    """

    return ToolSpec(
        name=name,  # type: ignore[arg-type]
        default_binary="python",
        version="test",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=(),
        build_command=build_command,
        progress_patterns=progress_patterns,
        staged_input_indexes=staged_input_indexes,
        accept_nonzero_exit_if_output_valid=accept_nonzero_exit_if_output_valid,
        tty_output=tty_output,
    )


def _fast_config(**overrides: Any) -> ToolServiceConfig:
    """A config tuned for fast tests (short heartbeat/flush, low kill grace)."""
    base = dict(
        heartbeat_interval=0.05,
        log_flush_interval=0.05,
        kill_grace_seconds=1.0,
    )
    base.update(overrides)
    return ToolServiceConfig(**base)  # type: ignore[arg-type]


def _base_params() -> dict[str, Any]:
    return {"binary_path": "python", "run_id": "test-run"}


class _Collector:
    def __init__(self) -> None:
        self.events: list[ToolProgress] = []

    async def __call__(self, progress: ToolProgress) -> None:
        self.events.append(progress)


# ---------------------------------------------------------------------------
# Happy path / output validation / analysis
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_completed_run_writes_log_and_returns_outputs(tmp_path: Path) -> None:
    out = tmp_path / "out"

    def build(params, inputs, output_root):  # noqa: ANN001
        # Real python child: print progress lines and write an output file.
        script = (
            "import sys;"
            "print('line 1', flush=True);"
            "print('line 2', flush=True);"
            f"open(r'{output_root / 'result.txt'}','w').write('done')"
        )
        return [sys.executable, "-c", script]

    collector = _Collector()
    # C11: products are what the spec declares, not what the callback returns.
    spec = dataclasses.replace(
        _make_spec(build_command=build),
        outputs=(OutputDecl("result.txt"),),
    )
    result = await run_tool_process(
        spec,
        (),
        out,
        _base_params(),
        _fast_config(),
        on_progress=collector,
    )

    assert result.status == "completed"
    assert result.exit_code == 0
    assert result.output_files == (str(out / "result.txt"),)
    # B1c：回调不再在执行路径上，它的 warnings / metadata 都不进入结果。
    assert result.warnings == ()
    assert "k" not in result.metadata
    # Log file exists and captured both stdout lines.
    log_text = Path(result.log_file).read_text()
    assert "line 1" in log_text and "line 2" in log_text
    # Progress callback saw a running start and a completed terminal event.
    statuses = [e.status for e in collector.events]
    assert statuses[0] == "running"
    assert statuses[-1] == "completed"


@pytest.mark.asyncio
async def test_progress_parser_drives_callback(tmp_path: Path) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        return [sys.executable, "-c", "print('PROGRESS 42', flush=True)"]

    collector = _Collector()
    result = await run_tool_process(
        _make_spec(build_command=build, progress_patterns=(r"^PROGRESS (?P<percent>\d+(?:\.\d+)?)$",)),
        (),
        tmp_path / "out",
        _base_params(),
        _fast_config(),
        on_progress=collector,
    )
    assert result.status == "completed"
    parsed = [e for e in collector.events if e.percent == 42.0]
    assert parsed and parsed[0].percent == 42.0


# ---------------------------------------------------------------------------
# Failure paths
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_nonzero_exit_is_failure(tmp_path: Path) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        return [sys.executable, "-c", "import sys; sys.exit(3)"]

    result = await run_tool_process(
        _make_spec(build_command=build),
        (),
        tmp_path / "out",
        _base_params(),
        _fast_config(),
    )
    assert result.status == "failed"
    assert result.error_code == "NON_ZERO_EXIT"
    assert result.exit_code == 3


@pytest.mark.asyncio
async def test_nonzero_exit_accepted_when_output_valid(tmp_path: Path) -> None:
    out = tmp_path / "out"

    def build(params, inputs, output_root):  # noqa: ANN001
        script = (
            f"open(r'{output_root / 'partial.txt'}','w').write('x');"
            "import sys; sys.exit(1)"
        )
        return [sys.executable, "-c", script]

    result = await run_tool_process(
        _make_spec(
            build_command=build,
            accept_nonzero_exit_if_output_valid=True,
        ),
        (),
        out,
        _base_params(),
        _fast_config(),
    )
    assert result.status == "completed"
    assert result.exit_code == 1
    # The completed-with-warning carries the nonzero-exit note.
    assert any("exited with code 1" in w for w in result.warnings)


@pytest.mark.asyncio
async def test_missing_required_output_is_failure(tmp_path: Path) -> None:
    """C11: a missing required output fails the run; the callback no longer
    decides it (it used to: a ValueError from validate_output was the failure)."""
    def build(params, inputs, output_root):  # noqa: ANN001
        return [sys.executable, "-c", "pass"]

    spec = dataclasses.replace(
        _make_spec(build_command=build),
        outputs=(OutputDecl("expected.txt", required=True),),
    )
    result = await run_tool_process(
        spec,
        (),
        tmp_path / "out",
        _base_params(),
        _fast_config(),
    )
    assert result.status == "failed"
    assert result.error_code == "OUTPUT_VALIDATION_FAILED"
    assert "expected.txt" in (result.error_message or "")


@pytest.mark.asyncio
async def test_build_command_exception_is_execution_error(tmp_path: Path) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        raise RuntimeError("cannot build command")

    result = await run_tool_process(
        _make_spec(build_command=build),
        (),
        tmp_path / "out",
        _base_params(),
        _fast_config(),
    )
    assert result.status == "failed"
    assert result.error_code == "EXECUTION_ERROR"
    assert "cannot build command" in (result.error_message or "")


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cancel_event_kills_process(tmp_path: Path) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        # Long sleep; the cancel event must SIGTERM the process group.
        return [sys.executable, "-c", "import time; time.sleep(30)"]

    cancel = asyncio.Event()

    async def _trip() -> None:
        await asyncio.sleep(0.3)
        cancel.set()

    trip = asyncio.ensure_future(_trip())
    result = await run_tool_process(
        _make_spec(build_command=build),
        (),
        tmp_path / "out",
        _base_params(),
        _fast_config(),
        cancel_requested=cancel,
    )
    await trip
    assert result.status == "cancelled"
    assert result.error_code == "CANCELLED"


@pytest.mark.asyncio
async def test_task_cancellederror_path(tmp_path: Path) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        return [sys.executable, "-c", "import time; time.sleep(30)"]

    task = asyncio.ensure_future(
        run_tool_process(
            _make_spec(build_command=build),
            (),
            tmp_path / "out",
            _base_params(),
            _fast_config(),
        )
    )
    await asyncio.sleep(0.3)
    task.cancel()
    # run_tool_process swallows the CancelledError (uncancel) and returns a
    # structured cancelled result instead of propagating.
    result = await task
    assert result.status == "cancelled"
    assert result.error_code == "CANCELLED"


# ---------------------------------------------------------------------------
# Resource limits (real prlimit / setrlimit + RSS watchdog)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rss_watchdog_kills_over_limit(tmp_path: Path) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        # Allocate ~80 MB and hold it, well above the 8 MB abs limit below.
        script = (
            "import time; buf = bytearray(80 * 1024 * 1024); "
            "time.sleep(30)"
        )
        return [sys.executable, "-c", script]

    cfg = _fast_config(
        tool_limits={"msconvert": {"rss_bytes_abs": 8 * 1024 * 1024}},
    )
    result = await run_tool_process(
        _make_spec(build_command=build),
        (),
        tmp_path / "out",
        _base_params(),
        cfg,
    )
    assert result.status == "failed"
    assert result.error_code == "RESOURCE_LIMIT_EXCEEDED"
    assert result.metadata.get("limit_dimension") == "MEM"


@pytest.mark.asyncio
async def test_cpu_rlimit_classified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pin host core count to 1 so cpu_seconds=1 is not scaled by host cores (e.g. 128s on 128-core CI).
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    monkeypatch.setattr(os, "cpu_count", lambda: 1)

    def build(params, inputs, output_root):  # noqa: ANN001
        # Busy loop burns CPU time; the 1s cpu rlimit triggers SIGXCPU.
        return [sys.executable, "-c", "x = 0\nwhile True:\n    x += 1"]

    cfg = _fast_config(
        tool_limits={"msconvert": {"cpu_seconds": 1}},
    )
    result = await run_tool_process(
        _make_spec(build_command=build),
        (),
        tmp_path / "out",
        _base_params(),
        cfg,
    )
    assert result.status == "failed"
    assert result.error_code == "RESOURCE_LIMIT_EXCEEDED"
    assert result.metadata.get("limit_dimension") == "CPU"


@pytest.mark.asyncio
async def test_setrlimit_fallback_when_prlimit_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Force the preexec_fn fallback by pretending prlimit(1) is missing.

    The choice is platform_layer.proc's, which reads it from limits."""
    from topdown_agent.service import limits as limits_mod

    monkeypatch.setattr(limits_mod, "prlimit_available", lambda: False)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    monkeypatch.setattr(os, "cpu_count", lambda: 1)

    def build(params, inputs, output_root):  # noqa: ANN001
        return [sys.executable, "-c", "x = 0\nwhile True:\n    x += 1"]

    cfg = _fast_config(tool_limits={"msconvert": {"cpu_seconds": 1}})
    result = await run_tool_process(
        _make_spec(build_command=build),
        (),
        tmp_path / "out",
        _base_params(),
        cfg,
    )
    assert result.status == "failed"
    assert result.error_code == "RESOURCE_LIMIT_EXCEEDED"
    assert result.metadata.get("limit_dimension") == "CPU"


# ---------------------------------------------------------------------------
# PTY path + ANSI stripping
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_pty_path_strips_ansi(tmp_path: Path) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        # Emit an ANSI-coloured line; tty_output should strip the escapes.
        script = r"import sys; sys.stdout.write('\x1b[31mRED line\x1b[0m\n'); sys.stdout.flush()"
        return [sys.executable, "-c", script]

    result = await run_tool_process(
        _make_spec(build_command=build, tty_output=True),
        (),
        tmp_path / "out",
        _base_params(),
        _fast_config(),
    )
    assert result.status == "completed"
    log_text = Path(result.log_file).read_text()
    assert "RED line" in log_text
    assert "\x1b[31m" not in log_text  # escapes stripped


# ---------------------------------------------------------------------------
# Input staging
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_staged_input_by_index(tmp_path: Path) -> None:
    src = tmp_path / "input.raw"
    src.write_text("data")
    out = tmp_path / "out"

    def build(params, inputs, output_root):  # noqa: ANN001
        # The staged input must now live inside output_root.
        assert inputs[0].parent == output_root
        return [sys.executable, "-c", "pass"]

    spec = _make_spec(
        build_command=build, staged_input_indexes=(0,)
    )
    ispec = InputSpec(path=str(src), input_type=InputType.PRIMARY, name="input.raw")
    result = await run_tool_process(
        spec, (ispec,), out, _base_params(), _fast_config()
    )
    assert result.status == "completed"
    # The staged symlink is cleaned up in the finally block.
    assert not (out / "input.raw").exists()


@pytest.mark.asyncio
async def test_staged_as_rename(tmp_path: Path) -> None:
    src = tmp_path / "feature.csv"
    src.write_text("x")
    out = tmp_path / "out"
    seen: dict[str, Path] = {}

    def build(params, inputs, output_root):  # noqa: ANN001
        seen["path"] = inputs[0]
        return [sys.executable, "-c", "pass"]

    spec = _make_spec(build_command=build)
    ispec = InputSpec(
        path=str(src),
        input_type=InputType.AUXILIARY,
        name="feature.csv",
        staged_as="renamed.csv",
    )
    result = await run_tool_process(
        spec, (ispec,), out, _base_params(), _fast_config()
    )
    assert result.status == "completed"
    assert seen["path"].name == "renamed.csv"


def test_preview_inputs_rewrites_staged_paths(tmp_path: Path) -> None:
    src = tmp_path / "a.raw"
    out = tmp_path / "out"
    spec = _make_spec(build_command=lambda *a: [], staged_input_indexes=(0,))
    previewed = preview_inputs(spec, (src,), out)
    assert previewed[0] == out / "a.raw"


def test_preview_inputs_applies_staged_as_metadata(tmp_path: Path) -> None:
    src = tmp_path / "feature.csv"
    out = tmp_path / "out"
    spec = _make_spec(build_command=lambda *a: [])
    input_spec = InputSpec(
        path=str(src),
        input_type=InputType.AUXILIARY,
        name=src.name,
        staged_as="renamed.csv",
    )

    previewed = preview_inputs(spec, (input_spec,), out)

    assert previewed == (out / "renamed.csv",)


@pytest.mark.asyncio
async def test_task_cancelled_during_output_validation_returns_cancelled_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation landing during pre-launch output validation returns ToolResult(cancelled)."""
    from topdown_agent.service.execution import engine

    entered = asyncio.Event()
    blocker = asyncio.Event()

    async def blocked_refuse(*args: Any, **kwargs: Any) -> None:
        entered.set()
        await blocker.wait()

    monkeypatch.setattr(engine, "_refuse_invalid_output", blocked_refuse)
    task = asyncio.ensure_future(
        run_tool_process(
            _make_spec(build_command=lambda *a: [sys.executable, "-c", "pass"]),
            (),
            tmp_path / "out",
            _base_params(),
            _fast_config(),
        )
    )
    await entered.wait()
    task.cancel()
    result = await task
    assert result.status == "cancelled"
    assert result.error_code == "CANCELLED"


@pytest.mark.asyncio
async def test_task_cancelled_during_log_open_cleans_up_staged_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation after staging and during log open cleans up staged files and returns cancelled."""
    from topdown_agent.service.execution import engine, stage

    src = tmp_path / "in.raw"
    src.write_text("data", encoding="utf-8")
    entered = asyncio.Event()
    blocker = asyncio.Event()
    cleaned: list[bool] = []
    real_cleanup = stage.cleanup_staged

    async def spy_cleanup(ctx: Any) -> None:
        cleaned.append(True)
        await real_cleanup(ctx)

    async def blocked_log(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        entered.set()
        await blocker.wait()
        return None, None

    monkeypatch.setattr(stage, "cleanup_staged", spy_cleanup)
    monkeypatch.setattr(engine, "_prepare_log_fh", blocked_log)
    ispec = InputSpec(path=str(src), input_type=InputType.PRIMARY, name="in.raw")
    task = asyncio.ensure_future(
        run_tool_process(
            _make_spec(build_command=lambda *a: [sys.executable, "-c", "pass"], staged_input_indexes=(0,)),
            (ispec,),
            tmp_path / "out",
            _base_params(),
            _fast_config(),
        )
    )
    await entered.wait()
    task.cancel()
    result = await task
    assert result.status == "cancelled"
    assert result.error_code == "CANCELLED"
    assert cleaned == [True]
