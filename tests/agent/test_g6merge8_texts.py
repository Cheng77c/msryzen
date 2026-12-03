"""g6merge8: the five wording changes rvTC asked for when T-C was merged.

a. targeted extraction runs several files in parallel inside one foreground bash command
   (`&` plus `wait`) with a large enough timeout_s, never as background jobs that are polled;
b. its run-time note is a general rule (files x ceil(targets / --block), time one file first),
   with no measured numbers;
c. start_autosearch sets the wall-clock budget from the user's total time, else from the
   max_wall_clock_hours description, and says nothing about "a short budget first";
d. the index lines of the skills most easily confused carry the words that tell them apart;
e. find_tools again says its availability verdict is the environment check's result.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from topdown_agent.agent import prompts
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.agent.tools.bash_ops import launches_job_last
from topdown_agent.agent.tools.sweep import StartSweepRunSchema
from topdown_agent.runtime import skills

ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = ROOT / "topdown_agent" / "skills" / "topdown-intact-mass-isoforms"


def _card() -> str:
    return (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")


def _script_doc() -> str:
    text = (SKILL_DIR / "scripts" / "targeted_eic.py").read_text(encoding="utf-8")
    return text.split('"""')[1]


def _run_time_paragraph() -> str:
    return next(p for p in _card().split("\n\n") if p.startswith("**耗时"))


def _run_time_doc() -> str:
    return next(p for p in _script_doc().split("\n\n") if p.startswith("Run time"))


# ── a ────────────────────────────────────────────────────────────────────────

def test_a_files_run_in_parallel_in_one_foreground_command() -> None:
    card = _run_time_paragraph()
    assert "多个文件可在一条前台 bash 命令里用 `&` 加 `wait` 并行处理，跑完再合并结果" in card
    assert "给足 timeout_s（默认 120 s，工具没有上限），也可以拆成多次调用" in card
    doc = " ".join(_run_time_doc().split())
    assert "in one foreground bash command with `&` and `wait`" in doc
    assert "timeout_s (default 120 s; the tool has no upper limit)" in doc
    assert "split the work over several calls" in doc


def test_a_no_background_jobs_or_polling_are_suggested() -> None:
    card = _run_time_paragraph()
    doc = " ".join(_run_time_doc().split()).lower()
    for phrase in ("后台作业", "分批轮询", "轮询"):
        assert phrase not in card, phrase
    for phrase in ("background job", "poll"):
        assert phrase not in doc, phrase


def test_a_the_example_command_is_not_taken_for_a_background_launch() -> None:
    # T-A probes a command whose last statement is put in the background; `a & b & wait` is not one.
    for text in (_run_time_paragraph(), _run_time_doc()):
        examples = [c for c in re.findall(r"`([^`]+)`", " ".join(text.split())) if " & " in c]
        assert examples, text
        for cmd in examples:
            assert not launches_job_last(cmd), cmd


# ── b ────────────────────────────────────────────────────────────────────────

def test_b_the_run_time_note_is_a_general_rule() -> None:
    assert "文件数 × ⌈目标数 / --block⌉" in _run_time_paragraph()
    assert "files x ceil(targets / --block)" in " ".join(_run_time_doc().split())
    assert "先用单个文件试跑计时，再外推" in _run_time_paragraph()
    assert "Time a single file first, then extrapolate" in " ".join(_run_time_doc().split())


def test_b_no_measured_numbers_or_case_traits() -> None:
    card, doc = _run_time_paragraph(), " ".join(_run_time_doc().split())
    for phrase in ("10 秒", "实测", "8 个目标", "7 个", "10 分钟"):
        assert phrase not in card, phrase
    for phrase in ("10 s", "measured", "8 targets", "7 files", "10 min"):
        assert phrase not in doc, phrase
    # the only figure left is the bash tool's default timeout
    assert re.findall(r"\d+", card.replace("120 s", "")) == []
    assert re.findall(r"\d+", doc.replace("120 s", "")) == []


# ── c ────────────────────────────────────────────────────────────────────────

AUTOSEARCH_BUDGET_SENTENCE = (
    "时长按用户可接受的总时间设墙钟预算；用户没说时按 max_wall_clock_hours 的参数说明设；"
    "已完成的运行不能 resume 或延长，需要更多探索时用更长预算另起一次运行")


def _start_autosearch():
    return next(t for t in build_agent_tools(SimpleNamespace(_workspace_root="/tmp"))
                if t.name == "start_autosearch")


def test_c_the_tool_points_to_the_parameter_for_the_default_budget() -> None:
    tool = _start_autosearch()
    assert AUTOSEARCH_BUDGET_SENTENCE in tool.description
    full = json.dumps(convert_to_openai_tool(tool), ensure_ascii=False)
    assert "短预算" not in full and "先设较短" not in full


def test_c_the_default_rule_is_stated_once() -> None:
    desc = _start_autosearch().description
    param = StartSweepRunSchema.model_fields["max_wall_clock_hours"].description
    for phrase in ("当天交付", "不超过 6 小时", "至少两轮"):
        assert phrase not in desc, phrase
        assert phrase in param, phrase
    assert desc.count("不能 resume 或延长") == 1


# ── d ────────────────────────────────────────────────────────────────────────

def _index_lines() -> dict[str, str]:
    skills.reset_cache_for_tests()
    out = {}
    for ln in prompts._build_cards_index_block().splitlines():
        m = re.match(r"- \*\*(.+?)\*\* — (.*)$", ln)
        if m:
            out[m.group(1)] = m.group(2)
    return out


@pytest.mark.parametrize("name,words", [
    ("sample-manifest", ["samples.tsv", "样本与重复", "按样本"]),
    ("topdown-intact-mass-isoforms", ["top-down", "MS1", "mzML", "已知蛋白", "首选靶向 EIC", "不必整批特征检测"]),
    ("interactive-exploration", ["写临时脚本前先读", "三选一"]),
    ("tool-integration", ["把新工具接入为平台工具", "委派子 agent", "返修"]),
    ("bio-proteomics-ptm-analysis", ["bottom-up", "top-down 的 PTM 用 ptm"]),
    ("ptm", ["Top-down"]),
    ("bio-proteomics-quantification", ["蛋白×样本矩阵"]),
    ("bio-proteomics-differential-abundance", ["蛋白组矩阵", "通用检验用 statistical-analysis"]),
    ("statistical-analysis", ["非蛋白组专用", "样本量规划用 statistical-power"]),
    ("statistical-power", ["研究设计阶段"]),
])
def test_d_the_lines_keep_the_words_that_tell_skills_apart(name: str, words: list[str]) -> None:
    line = _index_lines()[name]
    for w in words:
        assert w in line, (name, w)


# ── e ────────────────────────────────────────────────────────────────────────

def test_e_find_tools_says_the_verdict_is_the_environment_check() -> None:
    tool = next(t for t in build_agent_tools(SimpleNamespace(_workspace_root="/tmp"))
                if t.name == "find_tools")
    assert "这个结论就是环境检查的结果，不要到文件系统里查找" in tool.description
