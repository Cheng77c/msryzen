"""Tests for post-completion L1/L2 verification wiring in execution and runner."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import claiming, runner
from topdown_agent.service.execution import context, judge, post
from topdown_agent.service.models import ToolProgress, ToolServiceConfig
from topdown_agent.service.result_checks import l1 as l1_mod
from topdown_agent.service.result_checks import l2 as l2_mod
from topdown_agent.service.specs import OutputDecl, ToolSpec


def _make_spec(outputs: tuple[OutputDecl, ...], *, script: str = "") -> ToolSpec:
    def _build_cmd(params, _inputs, output_dir):
        return [sys.executable, "-c", script, str(output_dir), str(params.get("payload", ""))]

    return ToolSpec(
        name="sample-tool",
        default_binary=sys.executable,
        version="1",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=tuple(o.pattern for o in outputs),
        outputs=outputs,
        build_command=_build_cmd,
    )


def _make_ctx(output_root: Path, spec: ToolSpec, *, log_lines: tuple[str, ...] = ()) -> context.RunContext:
    cfg = context.RunConfig(
        spec=spec,
        input_specs=(),
        output_root=output_root,
        config=ToolServiceConfig(),
    )
    execution: dict[str, object] = {"binary": sys.executable, "inputs": [], "run_id": "r-1"}
    ctx = context.RunContext.open_run(cfg, {"binary_path": sys.executable, "run_id": "r-1"}, execution)
    ctx.last_progress = ToolProgress(
        tool=spec.name,
        status="running",
        message="running",
        timestamp=ctx.started_at,
        elapsed_seconds=0.0,
        last_log_line=None,
    )
    ctx.return_code = 0
    ctx.log_tail.extend(log_lines)
    return ctx


_VALID_MZML = '<?xml version="1.0" encoding="utf-8"?>\n<mzML id="s1"></mzML>\n'
_TRUNCATED_MZML = '<?xml version="1.0" encoding="utf-8"?>\n<mzML id="s1"><run id="r1">\n'


@pytest.mark.asyncio
async def test_valid_mzml_output_sets_format_valid_verification(tmp_path: Path) -> None:
    out_file = tmp_path / "sample.mzML"
    out_file.write_text(_VALID_MZML, encoding="utf-8")
    spec = _make_spec((OutputDecl("*.mzML", type="mzml", required=True),))
    ctx = _make_ctx(tmp_path, spec)
    outcome = judge.VerdictOutcome(output_files=(str(out_file),), metadata={"judgement": {}})

    result = await post.finalize_completed(ctx, outcome)

    assert result.status == "completed"
    verification = ctx.execution.get("verification")
    assert isinstance(verification, dict)
    assert verification == {"status": "format_valid", "reasons": []}


@pytest.mark.asyncio
async def test_truncated_mzml_output_sets_unverified_with_format_reason(tmp_path: Path) -> None:
    out_file = tmp_path / "broken.mzML"
    out_file.write_text(_TRUNCATED_MZML, encoding="utf-8")
    spec = _make_spec((OutputDecl("*.mzML", type="mzml", required=True),))
    ctx = _make_ctx(tmp_path, spec)
    outcome = judge.VerdictOutcome(output_files=(str(out_file),), metadata={"judgement": {}})

    result = await post.finalize_completed(ctx, outcome)

    assert result.status == "completed"
    verification = ctx.execution.get("verification")
    assert isinstance(verification, dict)
    assert verification["status"] == "unverified"
    assert len(verification["reasons"]) >= 1
    first = verification["reasons"][0]
    assert first["code"] == "format_invalid"
    assert first["file"] == "broken.mzML"
    msg = first["message"].lower()
    assert "truncated" in msg or "closing" in msg


@pytest.mark.asyncio
async def test_unchecked_artifact_type_sets_unverified_with_skipped_reason(tmp_path: Path) -> None:
    out_file = tmp_path / "result.pbf"
    out_file.write_bytes(b"binary-payload")
    spec = _make_spec((OutputDecl("*.pbf", type="pbf", required=True),))
    ctx = _make_ctx(tmp_path, spec)
    outcome = judge.VerdictOutcome(output_files=(str(out_file),), metadata={"judgement": {}})

    result = await post.finalize_completed(ctx, outcome)

    assert result.status == "completed"
    verification = ctx.execution.get("verification")
    assert isinstance(verification, dict)
    assert verification["status"] == "unverified"
    first = verification["reasons"][0]
    assert first["code"] == "unchecked_type"
    assert first["file"] == "result.pbf"
    assert "no format checker" in first["message"].lower()


@pytest.mark.asyncio
async def test_l2_checker_exception_stays_completed_unverified_and_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    out_file = tmp_path / "sample.mzML"
    out_file.write_text(_VALID_MZML, encoding="utf-8")
    spec = _make_spec((OutputDecl("*.mzML", type="mzml", required=True),))
    ctx = _make_ctx(tmp_path, spec)
    outcome = judge.VerdictOutcome(output_files=(str(out_file),), metadata={"judgement": {}})

    def _boom(_path: Path, _limits=None, *, root: Path):
        raise RuntimeError("simulated format checker crash")

    monkeypatch.setitem(l2_mod.DEFAULT_FORMAT_CHECKERS, "mzml", _boom)
    caplog.set_level(logging.ERROR)

    result = await post.finalize_completed(ctx, outcome)

    assert result.status == "completed"
    verification = ctx.execution.get("verification")
    assert isinstance(verification, dict)
    assert verification["status"] == "unverified"
    first = verification["reasons"][0]
    assert first["code"] == "checker_error"
    assert "simulated format checker crash" in first["message"].lower()
    assert any("simulated format checker crash" in rec.getMessage() or rec.exc_info for rec in caplog.records)


@pytest.mark.asyncio
async def test_l1_engine_exception_stays_completed_unverified_and_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    out_file = tmp_path / "sample.mzML"
    out_file.write_text(_VALID_MZML, encoding="utf-8")
    spec = _make_spec((OutputDecl("*.mzML", type="mzml", required=True),))
    ctx = _make_ctx(tmp_path, spec)
    outcome = judge.VerdictOutcome(output_files=(str(out_file),), metadata={"judgement": {}})

    def _explode(_inp):
        raise RuntimeError("unexpected l1 engine crash")

    monkeypatch.setattr(l1_mod, "run_l1_checks", _explode)
    caplog.set_level(logging.ERROR)

    result = await post.finalize_completed(ctx, outcome)

    assert result.status == "completed"
    verification = ctx.execution.get("verification")
    assert isinstance(verification, dict)
    assert verification["status"] == "unverified"
    first = verification["reasons"][0]
    assert first["code"] == "checker_error"
    assert "unexpected l1 engine crash" in first["message"].lower()
    assert any(rec.levelno >= logging.ERROR for rec in caplog.records)


@pytest.mark.asyncio
async def test_setup_exception_in_evaluate_verification_is_fail_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    out_file = tmp_path / "sample.mzML"
    out_file.write_text(_VALID_MZML, encoding="utf-8")
    spec = _make_spec((OutputDecl("*.mzML", type="mzml", required=True),))
    ctx = _make_ctx(tmp_path, spec)
    outcome = judge.VerdictOutcome(output_files=(str(out_file),), metadata={"judgement": {}})

    def _boom(_spec, _alt):
        raise RuntimeError("with_alt crashed")

    monkeypatch.setattr(claiming, "with_alt", _boom)
    caplog.set_level(logging.ERROR)

    result = await post.finalize_completed(ctx, outcome)

    assert result.status == "completed"
    verification = ctx.execution.get("verification")
    assert isinstance(verification, dict)
    assert verification["status"] == "unverified"
    assert verification["reasons"][0]["code"] == "checker_error"
    assert "with_alt crashed" in verification["reasons"][0]["message"]
    assert any(rec.levelno >= logging.ERROR for rec in caplog.records)


@pytest.mark.asyncio
async def test_l2_caps_checked_files_at_200_and_marks_remainder_not_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    files: list[str] = []
    for idx in range(205):
        p = tmp_path / f"sample_{idx:03d}.mzML"
        p.write_text(_VALID_MZML, encoding="utf-8")
        files.append(str(p))
    spec = _make_spec((OutputDecl("*.mzML", type="mzml", required=True),))
    ctx = _make_ctx(tmp_path, spec)
    outcome = judge.VerdictOutcome(output_files=tuple(files), metadata={"judgement": {}})

    calls = 0
    orig_l2 = l2_mod.run_l2_check

    def _counting_l2(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_l2(*args, **kwargs)

    monkeypatch.setattr(l2_mod, "run_l2_check", _counting_l2)

    result = await post.finalize_completed(ctx, outcome)

    assert result.status == "completed"
    assert calls == 200
    verification = ctx.execution.get("verification")
    assert isinstance(verification, dict)
    assert verification["status"] == "unverified"
    not_checked = [r for r in verification["reasons"] if r["code"] == "not_checked"]
    assert len(not_checked) == 1
    assert "5" in not_checked[0]["message"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO requires POSIX mkfifo")
@pytest.mark.timeout(2)
def test_l2_checker_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    fifo_path = tmp_path / "pipe.mzML"
    os.mkfifo(fifo_path)

    res = l2_mod.check_mzml(fifo_path, root=tmp_path)

    assert res.status.value == "failed"
    assert "regular file" in res.reason.lower()


@pytest.mark.asyncio
async def test_runner_persists_verification_on_execution_metadata(tmp_path: Path) -> None:
    script = (
        "import pathlib, sys; "
        "out = pathlib.Path(sys.argv[1]) / 'sample.mzML'; "
        "out.write_text(sys.argv[2], encoding='utf-8')"
    )
    spec = _make_spec((OutputDecl("*.mzML", type="mzml", required=True),), script=script)
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    res = await runner.run_tool_process(
        spec,
        (),
        out_dir,
        {"binary_path": sys.executable, "run_id": "run-ok-1", "payload": _VALID_MZML},
        ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0),
    )

    assert res.status == "completed"
    verification = res.metadata["execution"].get("verification")
    assert verification == {"status": "format_valid", "reasons": []}


@pytest.mark.asyncio
async def test_runner_drops_verification_when_input_integrity_fails_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = (
        "import pathlib, sys; "
        "out = pathlib.Path(sys.argv[1]) / 'sample.mzML'; "
        "out.write_text(sys.argv[2], encoding='utf-8')"
    )
    spec = _make_spec((OutputDecl("*.mzML", type="mzml", required=True),), script=script)
    out_dir = tmp_path / "run_fail_integrity"
    out_dir.mkdir()

    async def _fail_inputs(_spec, res, _src, _exec, _out):
        from dataclasses import replace

        return replace(res, status="failed", error_code="INPUT_MODIFIED", error_message="input changed")

    monkeypatch.setattr(runner, "_judge_inputs", _fail_inputs)
    res = await runner.run_tool_process(
        spec,
        (),
        out_dir,
        {"binary_path": sys.executable, "run_id": "run-fail-1", "payload": _VALID_MZML},
        ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0),
    )

    assert res.status == "failed"
    assert "verification" not in res.metadata.get("execution", {})
    assert isinstance(SimpleNamespace(meta=res.metadata).meta, dict)
