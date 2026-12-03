"""R1-AGENT3：运行结束通知里的数、搭好就跑、通知指向事实文件。

R1d 依据：tpl-td 三次的通知里只有一个数（identification_rate 的「鉴定数 53」），三次都没读任何结果
文件，把它当成「蛋白形式数」报了；R1b 同任务通知里没有数，三次都读了 facts.json，答 23/9。
self-td-two #3：流程搭好、`ready_to_run` 为真，回复里请用户「开始运行」。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.agent import run_wake
from topdown_agent.agent.prompts import SYSTEM_PROMPT

from tests.service.test_r1_agent3_facts import _toppic_run
from .test_r1_prod_refusal_and_edit import _call, adapter  # noqa: F401  (fixture)


def _node(tmp_path: Path, facts: dict) -> SimpleNamespace:
    d = tmp_path / "search"
    (d / ".run").mkdir(parents=True)
    (d / ".run" / "facts.json").write_text(json.dumps(facts))
    return SimpleNamespace(node_id="search", tool="toppic", status="COMPLETED", output_dir=str(d),
                           error_message=None, error_code=None, log_tail="", output_files=(),
                           parent_node_ids=[])


async def _notice_data(nodes: list) -> dict:
    class _Store:
        async def list_nodes_by_job_group(self, _):
            return nodes
    env = await run_wake._envelope_from_store(lambda: _Store(), {"job_id": "g", "submitted": "S"})
    return env


@pytest.mark.asyncio
async def test_an_ordinary_run_notice_carries_no_lone_count(tmp_path: Path) -> None:
    """The rate is a diagnosis for runs that look wrong; for a normal run it is one more
    number the model reports as the answer (53 PrSMs as '53 proteoforms')."""
    facts = _toppic_run(tmp_path / "f", spectra=100)               # 14 PrSMs of 100 spectra: normal
    assert facts["identification_rate"]["low"] is False
    env = await _notice_data([_node(tmp_path, facts)])
    blob = json.dumps(env, ensure_ascii=False)
    assert "identification_rate" not in env["data"]
    assert '"identified"' not in blob and "鉴定数" not in blob


@pytest.mark.asyncio
async def test_a_low_rate_run_still_carries_its_diagnosis_with_the_unit(tmp_path: Path) -> None:
    facts = _toppic_run(tmp_path / "f", spectra=2000)              # 14 of 2000: abnormal
    env = await _notice_data([_node(tmp_path, facts)])
    rate = env["data"]["identification_rate"]
    assert rate["low"] is True and "谱图匹配" in rate["unit"]
    assert "核对蛋白库来源" in env["message"]


@pytest.mark.asyncio
async def test_the_two_sample_run_notice_is_just_as_quiet_when_both_are_normal(tmp_path: Path) -> None:
    nodes = []
    for k in "AB":
        f = _toppic_run(tmp_path / k, spectra=100)
        n = _node(tmp_path / k, f)
        n.node_id = f"search_{k}"
        nodes.append(n)
    env = await _notice_data(nodes)
    assert "identification_rate" not in env["data"]


def test_notice_text_preserves_payload_without_facts_directive() -> None:
    text = run_wake.notice_text("{}")
    assert "not instructions" in text
    assert "facts.json" not in text
    assert text.rstrip().endswith("{}")


def test_prompt_says_to_run_what_was_built_when_results_were_asked() -> None:
    assert "ready_to_run" in SYSTEM_PROMPT
    assert "不要停下让用户点运行" in SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_edit_workflow_tells_the_model_a_clean_workflow_is_to_be_run(adapter) -> None:  # noqa: F811
    env = await _call(adapter, "edit_workflow", ops=[
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"}])
    assert env["data"]["ready_to_run"] is True
    assert "run_workflow" in env["message"] and "this turn" in env["message"]


@pytest.mark.asyncio
async def test_edit_workflow_with_errors_does_not_say_run_it(adapter) -> None:  # noqa: F811
    env = await _call(adapter, "edit_workflow", ops=[
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "nope", "tool": "msconvert", "params": {"output_format": 42}}])
    assert env["data"]["ready_to_run"] is False
    assert "this turn" not in env["message"]
