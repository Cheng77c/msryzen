"""Declarative input validation and merged-run preflight tests for topfd."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from topdown_agent.service import checks, graph_rules, input_rules_checks
from topdown_agent.service.models import InputError
from topdown_agent.service.packs.graph import GraphView, StepView
from topdown_agent.service.specs import TOOL_SPECS

SPEC = TOOL_SPECS["topfd"]
COUNT_MSG = "step 'topfd' [inputs.count]: topfd requires exactly one input file"
COLLECT = "step 'topfd' [inputs.collect]: topfd input validation failed: "
EXT_MSG = "topfd only accepts .mzML/.mzXML inputs"


def _graph(
    *,
    merge_val: object = True,
    blocked_by: tuple[str, ...] = ("merge",),
    converter_caps: tuple[str, ...] = ("format_converter",),
    spectra: tuple[str, ...] = ("a.raw", "b.raw"),
    topfd_reused: bool = False,
    edges: tuple[tuple[str, str], ...] = (("convert", "topfd"),),
) -> tuple[StepView, GraphView]:
    convert = StepView(
        step_id="convert",
        params={"merge": merge_val},
        effective={"merge": merge_val},
        capabilities=converter_caps,
        inputs=(),
        reused=False,
        fanout_blocked_by=blocked_by,
    )
    topfd = StepView(
        step_id="topfd",
        params={},
        effective={},
        capabilities=("deconvolution",),
        inputs=(),
        reused=topfd_reused,
    )
    graph = GraphView(
        steps={"convert": convert, "topfd": topfd},
        edges=edges,
        spectra=spectra,
    )
    return topfd, graph


@pytest.mark.parametrize("suffix", [".mzML", ".mzxml"])
def test_validate_inputs_accepts_nonempty_mzml_or_mzxml(tmp_path: Path, suffix: str) -> None:
    inp = tmp_path / f"sample{suffix}"
    inp.write_text("<mzML/>", encoding="utf-8")
    checks.validate_inputs(SPEC, (inp,), {})


def _refusal(tmp_path: Path, inputs: tuple[Path, ...]) -> str:
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(SPEC, inputs, {})
    return str(exc.value).replace(str(tmp_path), "<T>")


def test_validate_inputs_accepts_uppercase_extension(tmp_path: Path) -> None:
    inp = tmp_path / "SAMPLE.MZML"
    inp.write_text("<mzML/>", encoding="utf-8")
    checks.validate_inputs(SPEC, (inp,), {})


@pytest.mark.parametrize("n_inputs", [0, 2])
def test_validate_inputs_wrong_count_refused_before_existence(tmp_path: Path, n_inputs: int) -> None:
    inputs = tuple(tmp_path / f"missing{i}.mzML" for i in range(n_inputs))
    assert _refusal(tmp_path, inputs) == COUNT_MSG


def test_validate_inputs_missing_file_refused(tmp_path: Path) -> None:
    assert _refusal(tmp_path, (tmp_path / "a.mzML",)) == COLLECT + "<T>/a.mzML does not exist"


def test_validate_inputs_empty_file_refused(tmp_path: Path) -> None:
    empty = tmp_path / "a.mzML"
    empty.write_text("", encoding="utf-8")
    assert _refusal(tmp_path, (empty,)) == COLLECT + "<T>/a.mzML is empty"


def test_validate_inputs_directory_refused(tmp_path: Path) -> None:
    (tmp_path / "a.mzML").mkdir()
    assert _refusal(tmp_path, (tmp_path / "a.mzML",)) == COLLECT + "<T>/a.mzML is not a file"


def test_validate_inputs_wrong_extension_refused(tmp_path: Path) -> None:
    raw = tmp_path / "a.raw"
    raw.write_text("data", encoding="utf-8")
    assert _refusal(tmp_path, (raw,)) == COLLECT + EXT_MSG


def test_validate_inputs_missing_and_wrong_extension_aggregated(tmp_path: Path) -> None:
    got = _refusal(tmp_path, (tmp_path / "a.mgf",))
    assert got == COLLECT + "<T>/a.mgf does not exist; " + EXT_MSG
    assert len(re.findall(r"step 'topfd'", got)) == 1


def test_spectra_group_stays_required_for_binding() -> None:
    assert input_rules_checks.declared_required_groups(SPEC) == ("spectra",)


@pytest.mark.parametrize("merge_val", [True, "true", "1", 1])
def test_preflight_flags_merged_upstream_converter_with_multiple_spectra(merge_val: object) -> None:
    step, graph = _graph(merge_val=merge_val)
    issues = graph_rules.evaluate_step(SPEC, step, graph)
    assert len(issues) == 1
    assert issues[0].severity == "error"
    assert issues[0].code == "TOPFD_MERGED_RUNS"
    assert issues[0].field == "steps.convert.params.merge"
    assert issues[0].message == (
        "step 'topfd' [TOPFD_MERGED_RUNS]: "
        "步骤 convert 开启了合并（merge），会把 2 个原始文件合成一个 mzML，"
        "而 topfd（TopFD）不支持这样的输入，运行时会崩溃。"
        "请关闭 convert 的合并，让每个原始文件分别处理"
    )


def test_preflight_ignores_reused_single_spectrum_unmerged_or_unrelated_steps() -> None:
    for kwargs in (
        {"topfd_reused": True},
        {"spectra": ("a.raw",)},
        {"merge_val": False},
        {"converter_caps": ("other",)},
        {"edges": ()},
    ):
        step, graph = _graph(**kwargs)
        assert graph_rules.evaluate_step(SPEC, step, graph) == []


def test_topfd_declares_no_python_hooks() -> None:
    assert SPEC.pack is not None
    assert not SPEC.pack.meta.get("hooks")
    assert not (SPEC.pack.tool_dir / "hooks.py").exists()


def test_zero_max_charge_refused_by_normalize_and_draft_validation() -> None:
    from topdown_agent.runtime.draft_manager import ParamValidationError, _validate_params
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.service import ToolService

    _, errors = ToolService(ToolServiceConfig())._normalize_params(SPEC, {"max_charge": 0})
    assert [(e.field, e.code, e.message) for e in errors] == [
        ("max_charge", "INVALID_PARAM", "max_charge must be at least 1"),
    ]
    with pytest.raises(ParamValidationError) as exc:
        _validate_params("topfd", {"max_charge": 0})
    assert exc.value.field_errors[0]["field"] == "max_charge"
    assert "1" in exc.value.field_errors[0]["message"]
