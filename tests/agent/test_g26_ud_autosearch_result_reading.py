"""g6fixUD: how the model reads an AutoSearch result directory (results.json).

The card names every field it tells the model to use, says which half of the spectra it counts,
and gives the order to read them in. The report view's description carries the same wording.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from topdown_agent.agent.tools.sweep import build_sweep_tools

ROOT = Path(__file__).resolve().parents[2]
CARD = ROOT / "topdown_agent/skills/autosearch/SKILL.md"
HEADING = "### 结果目录读法"

# field -> a word its explanation must carry
FIELDS = {
    "decision": "tuned",
    "final_full_pfm": "全量",
    "baseline_heldout": "留出半区",
    "incumbent_heldout": "留出半区",
    "baseline_selection": "选参半区",
    "incumbent_selection": "选参半区",
}
ORDER = ["decision", "final_full_pfm", "baseline_heldout", "baseline_selection"]


def _section() -> str:
    text = CARD.read_text(encoding="utf-8")
    assert HEADING in text, "card lacks the result-directory reading section"
    body = text.split(HEADING, 1)[1]
    return re.split(r"\n#{1,3} ", body, maxsplit=1)[0]


def _entry(sec: str, field: str) -> str:
    m = re.search(rf"^- [^\n]*`{field}`.*?(?=\n- |\n\n|\Z)", sec, flags=re.M | re.S)
    assert m, f"no explanation line for {field}"
    return m.group(0)


@pytest.mark.parametrize("field,word", sorted(FIELDS.items()))
def test_card_explains_each_field(field: str, word: str) -> None:
    assert word in _entry(_section(), field)


def test_card_gives_reading_order_and_summary_column() -> None:
    sec = _section()
    pos = [sec.index(f"`{f}`") for f in ORDER]
    assert pos == sorted(pos), pos
    assert "汇总" in sec and "不得" in sec
    assert "不写数值" not in sec  # field semantics only


def test_card_says_how_default_and_tuned_are_compared() -> None:
    sec = _section()
    assert "默认" in sec and "同一半区" in sec and "配对" in sec


def test_card_has_no_numbers_or_case_names() -> None:
    sec = _section()
    assert not re.search(r"\d{2,}", sec), sec
    assert not re.search(r"PXD|G6-|mzML|MYL|\.tsv", sec), sec


def _report_description() -> str:
    tools = build_sweep_tools(lambda: None) if build_sweep_tools.__code__.co_argcount else build_sweep_tools()
    t = next(t for t in tools if t.name == "inspect_autosearch")
    return t.description


def test_report_view_description_matches_the_card() -> None:
    d = _report_description()
    assert "summary" in d and "autosearch" in d
    sec = _section()
    assert "final_full_pfm" in sec and "选参半区" in sec and "decision" in sec


# ── round 1 follow-up: runs without a full-data result, and where the pair is missing ──

def _para(sec: str, *needles: str) -> str:
    """The list item (bullet) that mentions every needle."""
    for item in re.split(r"\n(?=- )", sec):
        if all(n in item for n in needles):
            return item
    raise AssertionError(f"no item mentions {needles}")


def test_unverified_and_none_must_be_reported_as_such() -> None:
    item = _para(_section(), "`unverified`", "`none`", "final_skipped")
    assert "没有 `final_full_pfm`" in item or "不存在" in item
    assert "如实写明" in item and "未验证" in item and "无基线" in item
    assert "仍为默认" in item or "保留默认" in item
    assert "不得" in item and "选参半区" in item
    assert "未验证（原因" in item


def test_missing_heldout_pair_means_no_comparable_gain() -> None:
    item = _para(_section(), "没有留出", "没有可比")
    assert "default" in item and "如实说明" in item


def test_tuned_has_no_default_full_count_and_pair_is_not_a_full_data_gain() -> None:
    item = _para(_section(), "`tuned`", "另跑", "全量")
    assert "默认配置" in item and "只能说明调参有没有收益" in item


def test_validation_none_selection_counts_cover_all_spectra() -> None:
    item = _para(_section(), "validation=none")
    assert "全部谱图" in item and "selection" in item


def test_final_pfm_is_empty_when_status_is_not_ok() -> None:
    item = _para(_section(), "status", "final.pfm")
    assert "ok" in item and "空" in item


def test_report_view_lists_all_four_decision_values() -> None:
    d = _report_description()
    assert "*_selection" not in d
    sec = _section()
    for v in ("tuned", "default", "unverified", "none"):
        assert v in sec, v
    assert "未验证" in sec and "如实" in sec


def test_default_with_final_skipped_has_no_full_data_column() -> None:
    item = _para(_section(), "汇总表里「最终结果」一列取它", "默认参数的全量计数")
    assert "final_skipped" in item and "没有全量" in item
    assert "墙钟不足" in item


def test_card_distinguishes_default_pair_and_unfinished_verification() -> None:
    sec = _section()
    assert "没有不同的入选候选" in sec and "无需" in sec and "确定" in sec
    assert "留出配对完成" in sec
    assert "verification` 为空" in sec and "未完成" in sec
    assert "finalized" in sec and "不代表验证成功" in sec
    assert "终态" in sec and "另起" in sec


def test_finish_guidance_excludes_terminal_runs() -> None:
    card = CARD.read_text(encoding="utf-8")
    assert "finish" in card and "未到终态" in card
    tools = build_sweep_tools(lambda: None)
    description = next(t.description for t in tools if t.name == "control_autosearch")
    assert "终态" in description and "finish" in description
