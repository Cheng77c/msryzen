"""R1-AGENT 提示面：静态提示词的两处小改、run_wake 通知、run_workflow 的路径说明。"""
from __future__ import annotations

from types import SimpleNamespace

from topdown_agent.agent.prompts import SYSTEM_PROMPT
from topdown_agent.agent.tools.run_workflow import RunWorkflowSchema, build_run_workflow_tools
from topdown_agent.service.specs import TOOL_SPECS


def test_user_asking_where_a_file_is_is_an_exception_to_the_no_paths_rule() -> None:
    """single-convert r1：纪律写着别把 jobs/<hash> 路径念给用户，用户问「放在哪里」时
    模型照规则回避了。"""
    assert "用户问文件放在哪里时除外" in SYSTEM_PROMPT


def test_a_refusal_that_names_the_fix_is_followed_before_asking() -> None:
    """badfile-v2 r2 / lfq-v2 r2：报错点名了坏文件或补救办法，agent 停下索要。"""
    assert "预检或校验拒绝、且报错点名了坏文件或补救办法时" in SYSTEM_PROMPT


def test_run_workflow_does_not_push_for_absolute_paths() -> None:
    """INV：「数据集用 datasets 传绝对路径」是 PD-3 与 single-convert r2 索要服务器
    绝对路径的共同诱因；相对项目文件夹的路径同样被接受。"""
    tool = build_run_workflow_tools(SimpleNamespace())[0]
    for text in (tool.description, RunWorkflowSchema.model_fields["datasets"].description):
        assert "传绝对路径" not in text and "输入文件绝对路径" not in text
        assert "相对项目文件夹" in text
    assert "datasets 传输入文件绝对路径" not in SYSTEM_PROMPT


def test_agent_gets_the_decoy_wiring_recipe_from_its_tool_description() -> None:
    from pathlib import Path

    # L2 §10.1 moved decoy DB repair out of edit_workflow into templates skill card & pack input checks.
    tpl = (Path(__file__).resolve().parents[2]
           / "topdown_agent/skills/workflow-authoring/references/templates.md").read_text(encoding="utf-8")
    db_slot = next(s for s in TOOL_SPECS["msfragger-closed"].pack.meta["inputs"] if s["role"] == "database")
    decoy_msg = next(c["message"] for c in db_slot["checks"] if c["id"] == "fasta.has_decoys")
    assert "没有诱饵" in tpl and "fp-*" in tpl and "建库步骤" in tpl
    assert "no decoy sequences" in decoy_msg and "Add a step that builds a decoy database" in decoy_msg


def test_result_analysis_card_carries_basis_channel_and_library_checks() -> None:
    from pathlib import Path

    card = (Path(__file__).resolve().parents[2]
            / "topdown_agent/skills/result-analysis/SKILL.md").read_text(encoding="utf-8")
    for needle in ("先核对蛋白库与样品是否匹配", "psm_fdr.target_at_q", "channels.nonmissing",
                   "input_spectra.count", "database.header_examples"):
        assert needle in card, needle
