"""@integration tests for ToolService.submit() and RunHandle against real subprocesses.

``submit()`` wires validation → ``run_tool_process`` (a real child process) →
``RunHandle`` (the async task wrapper the runtime layer polls). These paths are
unreachable by the pure-unit service tests, which stop at ``validate()``. Here we
inject a synthetic :class:`ToolSpec` under a real ToolName key and drive the full
submit/wait/result/cancel lifecycle with a trivial ``python`` child — no
proteomics binary required.

Also covers the config-loading surface (``from_config_file`` / ``auto`` /
``_verify_all_binaries``) which the unit tests touch only partially.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest


from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import service as service_mod
from topdown_agent.service import specs as specs_mod
from topdown_agent.service.models import (
    InvalidStateError,
    ParamError,
    ToolBinaryConfig,
    ToolProgress,
    ToolServiceConfig,
)
from topdown_agent.service.service import RunHandle, ToolService
from topdown_agent.service.specs import ToolSpec

pytestmark = pytest.mark.integration

import sys

_TOOL: str = "msconvert"  # reuse a real ToolName literal


def _inject_spec(monkeypatch: pytest.MonkeyPatch, spec: ToolSpec) -> None:
    """Replace TOOL_SPECS[_TOOL] for the duration of one test.

    ``service.py`` binds TOOL_SPECS by name at import time, so the patch must
    target the service module's reference (patching ``specs`` alone is invisible
    to ``_resolve_tool``).
    """
    patched = dict(specs_mod.TOOL_SPECS)
    patched[_TOOL] = spec  # type: ignore[index]
    monkeypatch.setattr(service_mod, "TOOL_SPECS", patched)


def _make_spec(
    *,
    build_command,  # noqa: ANN001
    param_defs: dict | None = None,
) -> ToolSpec:

    return ToolSpec(
        name=_TOOL,  # type: ignore[arg-type]
        default_binary=sys.executable,
        version="test",
        supported_input_extensions=(),
        param_defs=param_defs or {},
        expected_output_patterns=(),
        build_command=build_command,
        hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda inputs, params: None},
    )


def _fast_config() -> ToolServiceConfig:
    return ToolServiceConfig(
        heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0
    )


# ---------------------------------------------------------------------------
# submit() happy path + RunHandle lifecycle
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_submit_completes_and_exposes_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"

    def build(params, inputs, output_root):  # noqa: ANN001
        script = f"open(r'{output_root / 'r.txt'}','w').write('ok')"
        return [sys.executable, "-c", script]

    def validate(output_root, params, prepared):  # noqa: ANN001
        return ((str(output_root / "r.txt"),), (), {})

    _inject_spec(monkeypatch, _make_spec(build_command=build))
    service = ToolService(config=_fast_config())

    handle = await service.submit(_TOOL, [], str(out))
    assert isinstance(handle, RunHandle)
    assert handle.status == "running"
    # result before completion raises InvalidStateError
    if not handle.done:
        with pytest.raises(InvalidStateError):
            _ = handle.result

    result = await handle.wait(timeout=20)
    assert result.status == "completed"
    assert handle.done
    assert handle.status == "completed"
    assert handle.result is result  # cached
    assert handle.log_file and Path(handle.log_file).exists()


@pytest.mark.asyncio
async def test_submit_drives_a_real_tool_spec_through_output_validation(
    tmp_path: Path,
) -> None:
    fake_topfd = tmp_path / "fake-topfd"
    fake_topfd.write_text(
        """#!/usr/bin/env python3
import pathlib
import sys

inp = pathlib.Path(sys.argv[-1])
out = pathlib.Path.cwd()
stem = inp.stem
(out / f"{stem}_ms1.msalign").write_text("BEGIN IONS\\nEND IONS\\n")
(out / f"{stem}_ms2.msalign").write_text("BEGIN IONS\\nEND IONS\\n")
(out / f"{stem}_ms1.feature").write_text("header\\nrow\\n")
(out / f"{stem}_ms2.feature").write_text("header\\nrow\\n")
print("Processing spectrum scan 1 ... 100.0%", flush=True)
""".strip()
    )
    fake_topfd.chmod(0o755)
    mzml = tmp_path / "sample.mzML"
    mzml.write_text("<mzML/>")
    cfg = ToolServiceConfig(
        binaries={"topfd": ToolBinaryConfig(binary=str(fake_topfd))},
        heartbeat_interval=0.05,
        log_flush_interval=0.05,
        kill_grace_seconds=1.0,
    )
    service = ToolService(config=cfg)

    handle = await service.submit(
        "topfd",
        [InputSpec(path=str(mzml), input_type=InputType.PRIMARY, name=mzml.name)],
        str(tmp_path / "out"),
        {},
    )
    result = await handle.wait(timeout=20)

    assert result.status == "completed"
    # C11：谱图数来自结果事实（facts），不再来自回调 metadata。
    assert result.metadata["execution"]["facts"]["spectra"]["count"] == 1
    assert any(path.endswith("sample_ms2.msalign") for path in result.output_files)


@pytest.mark.asyncio
async def test_submit_progress_is_tracked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        return [sys.executable, "-c", "print('hello', flush=True)"]

    _inject_spec(monkeypatch, _make_spec(build_command=build))
    service = ToolService(config=_fast_config())
    handle = await service.submit(_TOOL, [], str(tmp_path / "out"))
    await handle.wait(timeout=20)
    progress = handle.get_progress()
    assert isinstance(progress, ToolProgress)
    assert progress.status == "completed"


@pytest.mark.asyncio
async def test_submit_failed_run_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        return [sys.executable, "-c", "import sys; sys.exit(2)"]

    _inject_spec(monkeypatch, _make_spec(build_command=build))
    service = ToolService(config=_fast_config())
    handle = await service.submit(_TOOL, [], str(tmp_path / "out"))
    result = await handle.wait(timeout=20)
    assert result.status == "failed"
    assert handle.status == "failed"
    assert result.error_code == "NON_ZERO_EXIT"


# ---------------------------------------------------------------------------
# Cancellation through the handle
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_submit_cancel_via_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        return [sys.executable, "-c", "import time; time.sleep(30)"]

    _inject_spec(monkeypatch, _make_spec(build_command=build))
    service = ToolService(config=_fast_config())
    handle = await service.submit(_TOOL, [], str(tmp_path / "out"))
    await asyncio.sleep(0.2)
    assert handle.cancel() is True
    result = await handle.wait(timeout=20)
    assert result.status == "cancelled"
    # A second cancel after completion is a no-op.
    assert handle.cancel() is False


@pytest.mark.asyncio
async def test_handle_wait_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        return [sys.executable, "-c", "import time; time.sleep(5)"]

    _inject_spec(monkeypatch, _make_spec(build_command=build))
    service = ToolService(config=_fast_config())
    handle = await service.submit(_TOOL, [], str(tmp_path / "out"))
    with pytest.raises(TimeoutError):
        await handle.wait(timeout=0.2)
    handle.cancel()
    await handle.wait(timeout=20)


# ---------------------------------------------------------------------------
# submit() validation rejection (does not spawn)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_submit_rejects_invalid_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def build(params, inputs, output_root):  # noqa: ANN001
        return [sys.executable, "-c", "pass"]

    _inject_spec(monkeypatch, _make_spec(build_command=build))
    service = ToolService(config=_fast_config())
    with pytest.raises(ParamError):
        await service.submit(
            _TOOL, [], str(tmp_path / "out"), params={"bogus_param": 1}
        )


@pytest.mark.asyncio
async def test_submit_stages_real_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "in.raw"
    src.write_text("payload")
    out = tmp_path / "out"

    def build(params, inputs, output_root):  # noqa: ANN001
        assert inputs[0].parent == output_root  # staged into output
        return [sys.executable, "-c", "pass"]

    spec = ToolSpec(
        name=_TOOL,  # type: ignore[arg-type]
        default_binary=sys.executable,
        version="test",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=(),
        build_command=build,
        hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda inputs, params: None},
        staged_input_indexes=(0,),
    )
    _inject_spec(monkeypatch, spec)
    service = ToolService(config=_fast_config())
    ispec = InputSpec(path=str(src), input_type=InputType.PRIMARY, name="in.raw")
    handle = await service.submit(_TOOL, [ispec], str(out))
    result = await handle.wait(timeout=20)
    assert result.status == "completed"


# ---------------------------------------------------------------------------
# Config loading surface
# ---------------------------------------------------------------------------

def test_from_config_file_parses_binaries_and_limits(tmp_path: Path) -> None:
    cfg = tmp_path / "tool_service.toml"
    cfg.write_text(
        """
[tools.topfd]
binary = "/usr/bin/topfd"
version = "1.7.0"

[tools.topfd.limits]
rss_percent = 50

[process]
heartbeat_interval = 2.0
kill_grace_seconds = 3.0

[process.limits]
cpu_seconds = 600

[env]
OMP_NUM_THREADS = "4"
"""
    )
    service = ToolService.from_config_file(cfg)
    info = service.introspect("topfd")
    assert info.binary == "/usr/bin/topfd"
    assert info.version == "1.7.0"


def test_from_config_file_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ToolService.from_config_file(tmp_path / "nope.toml")


def test_from_config_file_bad_toml_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("this is = = not toml")
    with pytest.raises(ValueError):
        ToolService.from_config_file(bad)


def test_auto_returns_default_when_no_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    monkeypatch.setattr(
        ToolService, "_discover_config_path", staticmethod(lambda: None)
    )
    service = ToolService.auto()
    assert set(service.list_tools()) >= {"msconvert", "topfd", "toppic"}


def test_verify_binaries_raises_for_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from topdown_agent.service.models import ToolBinaryConfig

    cfg = ToolServiceConfig(
        binaries={"msconvert": ToolBinaryConfig(binary="/definitely/missing/bin")}
    )
    with pytest.raises(FileNotFoundError):
        ToolService(config=cfg, verify_binaries=True)


@pytest.mark.asyncio
async def test_a_finished_run_reports_its_final_status_before_its_done_callback_runs() -> None:
    """``done`` reads the task, ``status`` used to read a result cached by a
    done-callback. Between the task finishing and that callback running (one
    loop iteration, longer under load) a run was done and still "running"; a
    caller that saw ``wait`` return read the stale status."""
    from topdown_agent.service.models import ToolResult
    from topdown_agent.service.service import RunHandle

    loop = asyncio.get_running_loop()
    task = loop.create_future()
    handle = RunHandle("r1", _TOOL, None, task)
    handle._attach()
    task.set_result(ToolResult(
        tool=_TOOL, run_id="r1", status="completed", output_dir="/o", output_files=(),
        params_used={}, exit_code=0, started_at="t0", finished_at="t1",
        duration_seconds=0.0))
    # No await since set_result: the done-callback has not run yet.
    assert handle.done
    assert handle.status == "completed"
