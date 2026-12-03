"""R1-AGENT8 (DEC-114): the edit_workflow shapes G3-AGENT's 24 runs got wrong, most common first.

15 refused first edits in 14 of 24 runs: 8x data_type written as a file format ("mzML", "raw"),
4x set_map_over 'samples' before the tab referenced a manifest (set_samples after it, or the
manifest proposed in the same batch), 2x bind_input role 'input' (msconvert declares spectra*),
1x a step id guessed after load_template. The validation stays as it is; the description tells the
shape and the refusal says why in words that fix the next try.
"""
from __future__ import annotations

import pytest

from tests.agent.test_edit_workflow import _edit, adapter  # noqa: F401  (fixture)
from topdown_agent.agent.tools.edit_workflow import EditWorkflowSchema

DESC = EditWorkflowSchema.model_fields["ops"].description


def _seg(start: str, end: str) -> str:
    return DESC[DESC.index(start):DESC.index(end)]


def test_description_says_data_type_is_the_acquisition_mode_not_the_file_format() -> None:
    seg = _seg("{op:'propose_samples'", "{op:'set_samples'")
    for needle in ("data_type", "DDA", "DIA-Quant", "不是文件格式", "mzML", "省略"):
        assert needle in seg, needle


def test_description_says_the_list_may_come_before_or_after_a_samples_map_over_in_the_batch() -> None:
    seg = _seg("{op:'set_map_over'", "{op:'remove_step'")
    for needle in ("前后都行", "同一批", "确认"):
        assert needle in seg, needle


def test_description_names_the_input_slot_rule_and_the_template_step_ids() -> None:
    assert "没有叫 input 的槽" in _seg("{op:'bind_input'", "{op:'set_map_over'")
    assert "load_template 之后" in _seg("{op:'load_template'", "{op:'save_template'")


@pytest.mark.asyncio
async def test_a_file_format_in_data_type_is_still_refused_and_the_refusal_explains_it(adapter) -> None:
    env = await _edit(adapter, [{"op": "propose_samples", "name": "n", "rows": [
        {"sample_key": "A1", "file": "数据/A1.mzML", "data_type": "mzML"}]}])
    assert env["ok"] is False and env["error_code"] == "INVALID_OP"      # validation not loosened
    assert "DDA" in env["message"] and "采集方式" in env["message"] and "文件格式" in env["message"]


@pytest.mark.asyncio
async def test_the_acquisition_mode_and_no_data_type_are_both_accepted(adapter) -> None:
    for dt in ("DDA", None):
        row = {"sample_key": "A1", "file": "数据/A1.mzML", **({"data_type": dt} if dt else {})}
        env = await _edit(adapter, [{"op": "propose_samples", "name": f"n-{dt}", "rows": [row]}])
        assert env["ok"] is True, env


@pytest.mark.asyncio
async def test_the_data_type_refusal_says_its_hint_once(adapter) -> None:
    env = await _edit(adapter, [{"op": "propose_samples", "name": "n", "rows": [
        {"sample_key": "A1", "file": "数据/A1.mzML", "data_type": "mzML"}]}])
    assert env["message"].count("采集方式") == 1, env["message"]


def test_result_analysis_card_has_the_agent_check_the_recorded_threshold() -> None:
    from topdown_agent.runtime.knowledge_loader import load_card
    body = load_card("result-analysis") or ""
    for needle in ("psm_fdr.q_threshold", "不一致时如实说明", "不要把运行阈值下的数当成用户问的阈值下的数"):
        assert needle in body, needle
