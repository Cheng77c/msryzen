"""R1-AGENT7（DEC-109）：批量数据场景下，agent 看得到的内容要把它引向样本清单。

T-DATA 试跑里 agent 20 多次只建过 1 次清单：dp-infer-manifest 只在文字里列对应关系，
dp-batch-failure 因为没有清单，运行不会停在「等待决策」。这里钉住 agent 可见的几处：
系统提示词一句、技能卡（目录里的触发句与正文）、propose_samples / set_samples / run_workflow 的描述、
等待决策的运行结果。
"""
from __future__ import annotations

from types import SimpleNamespace

from topdown_agent.agent.prompts import SYSTEM_PROMPT
from topdown_agent.agent.tools.edit_workflow import EditWorkflowSchema
from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools
from topdown_agent.runtime.knowledge_loader import catalog, load_card


def _card(name: str):
    return next((m for m in catalog() if m.name == name), None)


def test_system_prompt_sends_batch_data_to_the_manifest_in_one_sentence() -> None:
    line = next((x for x in SYSTEM_PROMPT.splitlines() if "sample-manifest" in x), "")
    for needle in ("samples.tsv", "文件名", "确认", "别只在文字里列对应关系", 'load_skill("sample-manifest")'):
        assert needle in line, needle


def test_skill_card_is_listed_with_its_triggers() -> None:
    m = _card("sample-manifest")
    assert m is not None, "没有 sample-manifest 技能卡"
    for needle in ("samples.tsv", "重复", "按样本", "排除"):
        assert needle in m.description, needle


def test_skill_card_body_covers_the_four_situations() -> None:
    body = load_card("sample-manifest") or ""
    for needle in ("propose_samples", "不要只在文字里列对应关系", "停下", "set_samples",
                   "map_over", "NEEDS_DECISION", "exclude_and_continue", "retry_failed",
                   "追加", "samples.tsv", "必须是你看过确实存在的路径", "相对项目文件夹的路径"):
        assert needle in body, needle


def test_propose_samples_description_says_when_to_use_it() -> None:
    d = EditWorkflowSchema.model_fields["ops"].description
    seg = d[d.index("{op:'propose_samples'"):d.index("{op:'set_samples'")]
    assert "sample_key" in seg and "样本清单界面确认" in seg
    body = load_card("sample-manifest") or ""
    for needle in ("samples.tsv", "不要只在文字里列对应关系", "停下", "相对项目文件夹的路径"):
        assert needle in body, needle


def test_set_samples_description_points_on_to_map_over() -> None:
    d = EditWorkflowSchema.model_fields["ops"].description
    seg = d[d.index("{op:'set_samples'"):d.index("{op:'withdraw_samples'")]
    assert "set_map_over" in seg and "确认" in seg


def test_run_workflow_description_names_the_manifest_path_and_the_decision_actions() -> None:
    text = build_run_workflow_tools(SimpleNamespace())[0].description
    for needle in ("NEEDS_DECISION", "retry_failed", "exclude_and_continue", "批准"):
        assert needle in text, needle
    assert "propose_samples" in EditWorkflowSchema.model_fields["ops"].description
    body = load_card("sample-manifest") or ""
    assert "事先说过" in body and "NEEDS_DECISION" in body


def test_prompt_limits_set_map_over_samples_to_per_sample_steps() -> None:
    """Align sample-manifest map_over scoping with edit_workflow schema."""
    card = load_card("sample-manifest")
    assert card is not None
    assert "map_over='samples'" in card and "一步吃全部文件" in card
    assert 'load_skill("sample-manifest")' in SYSTEM_PROMPT


def test_card_keeps_the_protein_library_in_datasets_when_a_manifest_is_used() -> None:
    """A100 r0-self-td-two：卡上「不要另传 datasets」被读成整个不传，蛋白库没挂上，搜库步骤的 fasta 槽
    绑到了去卷积产物，提交失败。非样本文件仍要经 datasets 传。"""
    body = load_card("sample-manifest") or ""
    assert "datasets` 照常带上蛋白库" in body and "不要另传与清单不同的原始文件" in body
    assert "不要另传与清单不一致的" not in body
