"""Fix 5: AutoSearch wake re-read/regenerate instruction & current-run config comparison discipline."""
from __future__ import annotations

import json
import re
from pathlib import Path

from scripts.validate_skills import validate
from topdown_agent.agent import run_wake
from topdown_agent.agent.tool_registry import TOOL_POLICY
from topdown_agent.runtime import skills

_SKILL_PATH = Path(__file__).resolve().parents[2] / "topdown_agent" / "skills" / "autosearch" / "SKILL.md"


def _result_reading_section(text: str) -> str:
    heading = "### 结果目录读法"
    assert heading in text
    body = text.split(heading, 1)[1]
    return re.split(r"\n#{1,3} ", body, maxsplit=1)[0]


def test_autosearch_notice_text_is_facts_only_without_directives() -> None:
    tuned_env = json.dumps(
        {
            "ok": True,
            "kind": "autosearch_result",
            "status": "COMPLETED",
            "data": {
                "run_id": "run-tuned",
                "outputs_dir": "runs/run-tuned",
                "results": {"verification": {"decision": "tuned", "final_full_pfm": 812}},
            },
        }
    )
    default_env = json.dumps(
        {
            "ok": True,
            "kind": "autosearch_result",
            "status": "COMPLETED",
            "data": {
                "run_id": "run-default",
                "outputs_dir": "runs/run-default",
                "results": {"verification": {"decision": "default", "final_full_pfm": 740}},
            },
        }
    )
    for env in (tuned_env, default_env):
        text = run_wake.notice_text(env)
        assert "not instructions" in text
        assert "When you update a report that already exists" not in text
        assert "Before updating or regenerating" not in text
        assert "你" not in text and "您" not in text
        body = text.partition("\n")[2]
        assert not re.search(r"\byou(r|rs)?\b", body, re.I)
        parsed = json.loads(body)
        assert parsed["data"]["run_id"] in {"run-tuned", "run-default"}


def test_autosearch_skill_enforces_current_run_outputs_and_adopted_vs_default_summary() -> None:
    text = _SKILL_PATH.read_text(encoding="utf-8")
    sec = _result_reading_section(text)

    # Preserve existing ORDER constraint from test_g26_ud_autosearch_result_reading.
    order = ["decision", "final_full_pfm", "baseline_heldout", "baseline_selection"]
    positions = [sec.index(f"`{name}`") for name in order]
    assert positions == sorted(positions)

    # Fix 5 requirements: current run's outputs_dir only, accurate `adopted_config` schema field,
    # conditional parameter comparison (aligned with CRITICAL user-phrasing rules), honest fallback.
    assert "outputs_dir" in sec
    assert "`adopted_config`" in sec
    assert not re.search(r"`adopted`\b", sec)
    assert "仅当" in sec and "自然语言" in sec
    assert "硬编码" in sec
    assert "默认值" in sec or "默认配置" in sec
    assert "`decision` 为 `default`" in sec

    # Respect strict g26_ud regex guards + no task/dataset leakage + no second-person pronouns in new rules.
    assert not re.search(r"\d{2,}", sec)
    assert not re.search(r"PXD|G6-|mzML|MYL|\.tsv", sec)
    for line in sec.splitlines():
        if "outputs_dir" in line or "adopted_config" in line:
            assert not re.search(r"你|您|\byou(r|rs)?\b", line, re.I)

    issues = validate(skills._DEFAULT_DIR, set(TOOL_POLICY))
    assert not any("autosearch" in str(i) for i in issues), f"Validation issues: {issues}"
