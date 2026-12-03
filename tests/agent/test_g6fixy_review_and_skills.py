"""Completion review facts and prompt, and skill wording (G6 fix batch Y: Y1, Y2, Y3, Y5)."""
from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent import continuation

SKILLS = Path(continuation.__file__).resolve().parents[1] / "skills"


def _skill(name: str) -> str:
    return (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")


def _draft(root: Path, name: str = "demo_tool") -> None:
    pack = root / ".msryzen" / "toolpacks" / name
    pack.mkdir(parents=True)
    write_tool_yaml(pack, f"name: {name}\n")


def _registered(name: str) -> list:
    call = AIMessage(content="", tool_calls=[{"id": "r1", "name": "register_toolpack",
                                              "args": {"path": f".msryzen/toolpacks/{name}"}}])
    receipt = ToolMessage(content=json.dumps({"ok": True, "kind": "toolpack_registered",
                                              "data": {"tool": {"name": name}}}),
                          name="register_toolpack", tool_call_id="r1")
    return [call, receipt]


def _facts(root: Path, messages: list, request: str = "Do the work.", reply: str = "") -> dict:
    return continuation.evidence(messages, request, [], str(root), None, None, None, reply)


REVIEW_REPORT = "共鉴定1711个蛋白，FDR 控制在 1%。差异蛋白 42 个，log2FC 最大 3.2149。| a | 0.8312 |"
REVIEW_REPLY = ("共鉴定 1711 个蛋白（FDR 1%），差异蛋白 42 个，最大 log2FC 3.21，相关性 0.83；表中另有 57 行。"
                "参数：前体容差 10 ppm、碎片 0.05 m/z，版本 1.8.1，运行日期 2026-11-09，数据在 /data/2024/run。")


# Y1a


# Y1b, Y5
def _system(facts=None) -> str:
    return continuation.review_prompt(facts or {}, AIMessage(content="Done."), {})[0].content


def _numbers_missing(tmp_path, report: str, reply: str, name: str = "report.md") -> list:
    (tmp_path / name).write_text(report, encoding="utf-8")
    facts = _facts(tmp_path, [], request=f"Write `{name}`.", reply=reply)
    return facts.get("reply_numbers_missing_from_report", [])


# Y1c
def test_tool_integration_states_tarball_root_name_rule():
    text = (SKILLS / "tool-integration" / "SUBAGENT.md").read_text(encoding="utf-8")
    assert "根目录名必须等于 tool.yaml 的 `name`" in text
    assert "与所在目录名一致" in text


# Y2
def test_skills_require_job_reference_in_call_records():
    ti_text = (SKILLS / "tool-integration" / "SUBAGENT.md").read_text(encoding="utf-8")
    ra_text = _skill("result-analysis")
    for name, text in (("tool-integration", ti_text), ("result-analysis", ra_text)):
        assert "作业 ID" in text and "argv" in text and "不得手写" in text, name


# Y3
def test_differential_skill_states_per_protein_estimability():
    text = _skill("bio-proteomics-differential-abundance")
    assert "non-estimable" in text
    assert "minimum-norm" in text and "pseudo-inverse" in text
    assert "at least one observation" in text
    assert "|log2FC|" in text


# round 2: false positives of the number check
def _check(tmp_path, report, reply, table=None, request=""):
    (tmp_path / "report.md").write_text(report, encoding="utf-8")
    names = "`report.md`"
    if table is not None:
        (tmp_path / "table.tsv").write_text(table, encoding="utf-8")
        names += " and `table.tsv`"
    facts = _facts(tmp_path, [], request=f"{request} Write {names}.", reply=reply)
    return facts.get("reply_numbers_missing_from_report", []), facts


def test_skills_use_the_exact_exit_code_path_and_a_usable_self_check():
    ti_sub = (SKILLS / "tool-integration" / "SUBAGENT.md").read_text(encoding="utf-8")
    assert "observation.exit_code" in ti_sub
    assert "observation.exit_code" in _skill("result-analysis")
    assert "`trial_report.py` 读自 `.run/execution.json`" in ti_sub
    assert "tar -tzf" in ti_sub and "action='check'" in ti_sub
    combined = _skill("tool-integration") + "\n" + ti_sub
    assert "不要用 `register_toolpack` 做校验" not in combined
    assert "与草稿不同名" not in combined
    assert "imputed result" in _skill("bio-proteomics-differential-abundance")


# round 3: no failure from long digit strings; value-based matching
LONG = "123456789012345678901234567890"


