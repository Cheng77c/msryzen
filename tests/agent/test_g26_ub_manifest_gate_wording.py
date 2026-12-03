"""U-B: the sample-list confirmation is asked for only where a run would really be refused."""
from __future__ import annotations

import json
from pathlib import Path

from blockbuster import blockbuster_ctx

from tests.agent.test_edit_workflow import CFG, _tool, adapter  # noqa: F401
from topdown_agent.agent.prompts import SYSTEM_PROMPT
from topdown_agent.service import binding  # noqa: F401 — load the static type table before blockbuster

ROOT = Path(__file__).resolve().parents[2]
_SKILL = ROOT / "topdown_agent/skills/sample-manifest/SKILL.md"
_REFUSAL = "确认前运行会被拒绝"       # the old, unconditional claim


async def _apply(adapter, tmp_path, monkeypatch, ops):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    for name in ("S1", "S2"):
        (tmp_path / f"{name}.mzML").write_text("<mzML></mzML>")
    tool = _tool(adapter)
    with blockbuster_ctx():
        receipt = json.loads(await tool.ainvoke({"ops": ops}, CFG))
    assert receipt["ok"], receipt
    return receipt["data"]["applied"]


_STEP = {"op": "add_step", "tool": "msconvert", "step_id": "convert"}
_PROPOSE = {"op": "propose_samples", "name": "samples", "files": ["S1.mzML", "S2.mzML"]}


async def test_proposal_receipt_names_the_real_refusal_condition(adapter, tmp_path, monkeypatch):
    note = (await _apply(adapter, tmp_path, monkeypatch, [_STEP, _PROPOSE]))[1]["note"]
    assert _REFUSAL not in note
    assert "按样本展开" in note and "清单所列文件" in note


async def test_per_sample_workflow_still_requires_confirmation(adapter, tmp_path, monkeypatch):
    applied = await _apply(adapter, tmp_path, monkeypatch,
                           [_STEP, _PROPOSE, {"op": "set_map_over", "step_id": "convert", "map_over": "samples"}])
    note = next(a for a in applied if a["op"] == "set_map_over")["note"]
    assert "运行在确认前会被拒绝" in note and "按样本展开" in note
    assert "助手发起" not in note


async def test_workflow_without_manifest_has_no_confirmation_note(adapter, tmp_path, monkeypatch):
    applied = await _apply(adapter, tmp_path, monkeypatch, [_STEP])
    assert all("确认" not in json.dumps(a, ensure_ascii=False) for a in applied)


def test_prompt_asks_for_confirmation_only_when_the_list_is_used():
    line = next(ln for ln in SYSTEM_PROMPT.splitlines() if "sample-manifest" in ln)
    assert 'load_skill("sample-manifest")' in line
    assert "按样本" in line and "确认" in line
    assert "分组" in line and "samples.tsv" in line
    assert "直接读表" in line and "不提交" in line and "用户要求" in line
    assert "其余" in line and "plex" in line and "propose_samples" in line
    assert "附文件名与 `samples.tsv` 确认" not in line


def test_skill_card_makes_the_list_conditional():
    s = _SKILL.read_text(encoding="utf-8")
    assert "什么时候才建" in s and "map_over='samples'" in s
    assert "直接用 bash 读表取用，不提交清单、不等确认" in s
    assert "plex 分组" in s and "三种情况之外不建" in s


def test_propose_description_follows_the_same_rule(adapter):
    # Conditional list rules live in sample-manifest/SYSTEM_PROMPT (D-386 P1-4); propose_samples
    # preserves both refusal scopes verbatim without narrowing the reference check to assistant runs.
    skill_text = _SKILL.read_text(encoding="utf-8")
    assert "汇总或定量步骤" in skill_text and "plex" in skill_text and "不提交清单、不等确认" in skill_text
    d = _tool(adapter).args["ops"]["description"]
    seg = d[d.index("{op:'propose_samples'"):d.index("{op:'set_samples'")]
    assert "确认后才运行" not in seg
    assert "引用它的任何运行（不论是否按样本展开）" in seg
    assert "助手发起读取其所列文件" in seg and "均被拒" in seg
    assert "助手发起的运行在引用它" not in seg


async def test_only_the_file_reading_refusal_is_limited_to_assistant_started_runs(adapter, tmp_path, monkeypatch):
    """plan_run refuses a run of a tab that references an unconfirmed list whoever starts it
    (the reference branch), and refuses a read of the list's files only when the assistant
    started the run (rule 6a)."""
    applied = await _apply(adapter, tmp_path, monkeypatch,
                           [_STEP, _PROPOSE, {"op": "set_map_over", "step_id": "convert", "map_over": "samples"}])
    propose, _, map_over = applied[1], None, applied[-1]
    assert "助手发起" not in map_over["note"] and "运行在确认前会被拒绝" in map_over["note"]
    assert "引用该清单的任何运行（不论是否按样本展开）都会被拒绝" in propose["note"]
    assert "助手发起的运行读取清单所列文件时也会被拒绝" in propose["note"]
    assert "助手发起的运行在引用" not in propose["note"]


async def test_proposal_receipt_tells_how_to_drop_the_list_outside_goal_mode(adapter, tmp_path, monkeypatch):
    note = (await _apply(adapter, tmp_path, monkeypatch, [_STEP, _PROPOSE]))[1]["note"]
    assert "确认或放弃" in note and "读取清单所列文件" in note and "在界面放弃该清单" in note
    assert "withdraw_samples" not in note


def test_op_descriptions_do_not_limit_the_reference_refusal_to_the_assistant(adapter):
    d = _tool(adapter).args["ops"]["description"]
    seg = d[d.index("{op:'set_map_over'"):d.index("{op:'clone_tab'")]
    assert "清单未确认时，引用它的运行会被拒" in seg and "助手发起" not in seg
