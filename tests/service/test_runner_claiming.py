"""The runner decides a run by exit code + required outputs, not by the callback (design §10.2, C11)."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.execution.post import _run_analysis
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import OutputDecl, ToolSpec

_PY = "/usr/bin/python3"


def _spec(script: str, *, accept: bool = False) -> ToolSpec:
    return ToolSpec(
        name="claimtest",
        default_binary=_PY,
        version="0",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=("*.out", "*.log2"),
        build_command=lambda params, inputs, out: ["python3", "-c", script],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None},
        accept_nonzero_exit_if_output_valid=accept,
        outputs=(OutputDecl("*.out", required=True), OutputDecl("*.log2")),
    )


async def _run(spec: ToolSpec, tmp_path: Path):
    return await run_tool_process(spec, (), tmp_path, {"binary_path": _PY}, ToolServiceConfig())


@pytest.mark.asyncio
async def test_exit_zero_without_the_required_output_fails(tmp_path: Path) -> None:
    result = await _run(_spec("open('a.log2','w').write('x')"), tmp_path)
    assert (result.status, result.error_code) == ("failed", "OUTPUT_VALIDATION_FAILED")
    assert "*.out" in result.error_message
    assert result.output_files == ()


@pytest.mark.asyncio
async def test_products_are_what_the_patterns_claim(tmp_path: Path) -> None:
    script = "open('a.out','w').write('x'); open('b.log2','w').write('y'); open('c.tmp','w')"
    result = await _run(_spec(script), tmp_path)
    assert result.status == "completed"
    assert result.output_files == (str(tmp_path / "a.out"), str(tmp_path / "b.log2"))
    # B1c：回调已不在执行路径上，它的 warnings / metadata 不再进入结果。
    assert result.warnings == ()
    assert "legacy_key" not in result.metadata


@pytest.mark.asyncio
async def test_a_declared_optional_output_that_never_appeared_is_silent(tmp_path: Path) -> None:
    """声明了 *.log2 却没生成：非 required，判成功，且不留提醒。

    可选产物多半取决于参数，逐次罗列没有可操作性、只会淹没真正的警告；产出了
    什么由认领清单和结果事实说明（C11）。"""
    result = await _run(_spec("open('a.out','w').write('x')"), tmp_path)
    assert result.status == "completed" and result.error_code is None
    assert result.warnings == ()


@pytest.mark.asyncio
async def test_nonzero_exit_opted_in_completes_with_a_warning(tmp_path: Path) -> None:
    result = await _run(_spec("open('a.out','w').write('x'); raise SystemExit(1)", accept=True), tmp_path)
    assert result.status == "completed" and result.exit_code == 1
    assert any("exited with code 1" in w for w in result.warnings)


@pytest.mark.asyncio
async def test_nonzero_exit_without_opt_in_still_fails(tmp_path: Path) -> None:
    result = await _run(_spec("open('a.out','w').write('x'); raise SystemExit(3)"), tmp_path)
    assert (result.status, result.error_code) == ("failed", "NON_ZERO_EXIT")


def test_analysis_takes_the_spectrum_count_from_the_facts(tmp_path: Path, monkeypatch) -> None:
    from topdown_agent.analysis import AnalysisResult
    from topdown_agent.analysis.registry import ANALYZERS
    from topdown_agent.service.specs import TOOL_SPECS

    seen: list[int | None] = []

    def fake(path, mzml_ms2_count=None):
        seen.append(mzml_ms2_count)
        return AnalysisResult(tool="topfd", file_type="msalign", profile={})

    monkeypatch.setitem(ANALYZERS, "msalign_quality", fake)
    files = (str(tmp_path / "s_ms2.msalign"),)
    _run_analysis(TOOL_SPECS["topfd"], files, {"spectra": {"count": 3}})
    _run_analysis(TOOL_SPECS["topfd"], files, {"facts_status": "ok"})
    assert seen == [3, None]


def test_toppic_analysis_uses_single_proteoform_table(tmp_path: Path) -> None:
    from topdown_agent.service.specs import TOOL_SPECS

    head = (
        "Proteoform-level cutoff type:\tEVALUE\n"
        "Proteoform-level cutoff value:\t0.01\n"
        "Data file name\tProteoform ID\tProtein accession\tE-value\tProteoform-level Q-value\n"
    )
    row = "d.mzml\t{0}\tP{0}\t0.001\t0.005\n"
    multi = tmp_path / "x_toppic_proteoform.tsv"
    single = tmp_path / "x_toppic_proteoform_single.tsv"
    multi.write_text(head + "".join(row.format(i) for i in range(4)), encoding="utf-8")
    single.write_text(head + "".join(row.format(i) for i in range(2)), encoding="utf-8")
    got = _run_analysis(TOOL_SPECS["toppic"], (str(multi), str(single)), {})
    assert got is not None and got["file_type"] == "toppic_proteoform"
    metrics = {m["id"]: m["value"] for m in got["metrics"]}
    assert metrics["proteoform_total"] == 2 and metrics["proteoform_pass_count"] == 2


def test_there_is_no_verdict_replay_that_assumes_exit_code_zero(tmp_path: Path) -> None:
    """Rewritten (P0-3b, N0). This asserted that recovery confirmed a finished run
    "by the required outputs": ``ToolService.verify_outputs`` replayed ``judge`` with
    the exit code taken as 0. It judged a run still going, or dead half-way, with its
    required files already on disk as COMPLETED. The method is gone; after a restart
    only the run's own result record (``run_records.read_result_record``) can say it
    finished — see tests/runtime/test_closeout.py."""
    cfg = tmp_path / "tool_service.toml"
    cfg.write_text('[env]\nX = "1"\n', encoding="utf-8")
    svc = ToolService.from_config_file(cfg)
    assert not hasattr(svc, "verify_outputs")
