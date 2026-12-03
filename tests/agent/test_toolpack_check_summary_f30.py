"""L2b-F30: the top-level example-failure summary names the failure, not a trailing hint."""
from __future__ import annotations

from types import SimpleNamespace

from topdown_agent.agent.tools import toolpack_check


def test_failure_summary_uses_first_reason_not_trailing_hint(tmp_path) -> None:
    check_dir = tmp_path / "check-1"
    check_dir.mkdir()
    smoke_res = SimpleNamespace(
        ok=False, facts={},
        reasons=["Example run failed (NON_ZERO_EXIT): exit 2", "Example param db='x.fasta' looks like a file path"],
    )
    env = toolpack_check._example_failure_envelope(check_dir, smoke_res, "p", "r/")
    assert "NON_ZERO_EXIT" in env["message"]
    assert "looks like a file path" not in env["message"]


def test_subagent_card_keeps_large_file_subset_hint_within_budget() -> None:
    from topdown_agent.agent.prompt_budget import SKILL_SUBAGENT_MAX_CHARS
    from topdown_agent.runtime.skills import _DEFAULT_DIR

    text = (_DEFAULT_DIR / "tool-integration" / "SUBAGENT.md").read_text(encoding="utf-8")
    assert "大文件可截子集" in text
    assert len(text) <= SKILL_SUBAGENT_MAX_CHARS
