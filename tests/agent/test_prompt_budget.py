"""Centralized prompt length budgets and byte-for-byte prompt snapshots."""
from __future__ import annotations

import hashlib
import logging
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from topdown_agent.agent import goal, prompt_budget, prompts, run_wake, turn_block, wake
from topdown_agent.runtime import skills
from topdown_agent.service import service as service_mod

SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "golden" / "prompts"
_TOOL_INTEGRATION_SKILL_PATH = (
    Path(__file__).resolve().parents[2] / "topdown_agent" / "skills" / "tool-integration" / "SKILL.md"
)
_TOOL_INTEGRATION_SUBAGENT_PATH = _TOOL_INTEGRATION_SKILL_PATH.with_name("SUBAGENT.md")


def _card_body(text: str) -> str:
    if not text.startswith("---\n"):
        return text
    end = text.find("\n---", 4)
    if end == -1:
        return text
    body = text[end + 4 :]
    return body[1:] if body.startswith("\n") else body


@pytest.fixture
def isolated_prompt_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate user memory, skill overlays, and host config warnings for deterministic snapshots."""
    mem_dir = tmp_path / "memory"
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(mem_dir))
    monkeypatch.setattr(service_mod, "config_warnings", lambda **_kw: [])
    skills.reset_cache_for_tests()
    yield mem_dir
    skills.reset_cache_for_tests()


def _seed_with_explicit_demo_skill(mem_dir: Path) -> Path:
    """The shipped skills plus one synthetic user-only skill, as a seed dir."""
    seed = mem_dir.parent / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for shipped in skills._DEFAULT_DIR.iterdir():
        if (shipped / "SKILL.md").is_file():
            (seed / shipped.name).symlink_to(shipped, target_is_directory=True)
    skill_dir = seed / "explicit-demo"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: explicit-demo\n"
        "description: Synthetic skill for explicit-mention snapshot.\n"
        "metadata:\n"
        '  allow-implicit-invocation: "false"\n'
        "---\n\n"
        "# Explicit Demo\n\nFollow the synthetic checklist.\n",
        encoding="utf-8",
    )
    return seed


def _assert_within_budget(text: str, max_chars: int, label: str) -> None:
    assert len(text) <= max_chars, f"{label} exceeded budget: {len(text)} > {max_chars}"


def _assert_matches_snapshot(actual: str, snapshot_name: str) -> None:
    expected_bytes = (SNAPSHOT_DIR / snapshot_name).read_bytes()
    actual_bytes = actual.encode("utf-8")
    assert actual_bytes == expected_bytes, (
        f"Snapshot mismatch for {snapshot_name}: "
        f"actual {len(actual_bytes)} bytes != expected {len(expected_bytes)} bytes"
    )


def _tail_text(msgs: list) -> str:
    return turn_block.platform_context_text(msgs[-1]) if turn_block.is_platform_context(msgs[-1]) else ""


def _tail_empty(_mem_dir: Path) -> str:
    msgs = prompts.build_prompt_messages({}, [HumanMessage(content="hi")])
    return _tail_text(msgs)


def _tail_tree_and_failures(_mem_dir: Path) -> str:
    msgs = prompts.build_prompt_messages(
        {},
        [HumanMessage(content="hi")],
        canvas_summary=(
            '## Canvas: top-down · tab "td-1" [tab_id=t1] (origin=user, active)\n'
            "1 steps · 0 edges · selected: none\n\n### Nodes\n"
            "- deconv1: tool=topfd, params=0, status=COMPLETED"
        ),
        unresolved_failures="## 待处理的失败\n- n2 (toppic): FAILED — missing FASTA",
    )
    return _tail_text(msgs)


def _tail_wake(_mem_dir: Path) -> str:
    msgs = prompts.build_prompt_messages(
        {},
        [
            HumanMessage(content="Run deconvolution and search."),
            AIMessage(content="Submitted."),
            HumanMessage(content=run_wake.notice_text("{}"), id=run_wake.notice_id("job-0001")),
        ],
    )
    return _tail_text(msgs)


def _tail_explicit_skill(mem_dir: Path) -> str:
    seed = _seed_with_explicit_demo_skill(mem_dir)
    user_msg = HumanMessage(content="Please follow /explicit-demo now", id="explicit-u1")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(skills, "_DEFAULT_DIR", seed)
        skills.reset_cache_for_tests()
        injected = prompts.explicit_skill_messages(user_msg)
        assert len(injected) == 1
        msgs = prompts.build_prompt_messages({}, [user_msg, *injected])
    skills.reset_cache_for_tests()
    return _tail_text(msgs)


_SAMPLE_WAKE_FACTS = {
    "event": "final",
    "request_id": "req-1",
    "job_id": "job-1",
    "job_kind": "workflow",
    "name": "deconv -> search",
    "status": "COMPLETED",
    "duration_seconds": 42,
    "output_path": ".msryzen/runs/job-1",
}


def _wake_continue(_mem_dir: Path) -> str:
    plan = wake.WakePlan(deliver="run", mode="continue", objective=True)
    facts = {
        **_SAMPLE_WAKE_FACTS,
        "acceptance": ["Verify <output> & report metrics"],
        "user_message_index": 1,
    }
    return wake.render_wake_message(
        plan, facts, lang="zh", objective="Analyze <sample> & compare results",
    )["content"]


def _wake_report(_mem_dir: Path) -> str:
    plan = wake.WakePlan(deliver="run", mode="report", objective=False)
    return wake.render_wake_message(
        plan, _SAMPLE_WAKE_FACTS, lang="zh", objective="Analyze <sample> & compare results",
    )["content"]


def _objective_block_snapshot(_mem_dir: Path) -> str:
    return wake.objective_block(
        "Analyze <sample> & compare results",
        acceptance=["Verify <output> & report metrics"],
        lang="zh",
        user_message_index=1,
    )


def _goal_prompt_block_snapshot(_mem_dir: Path) -> str:
    return goal.prompt_block(
        {
            "objective": "Reproduce <analysis> & summarize",
            "active_seconds": 360.0,
            "turns": 1,
            "budget": {"max_turns": 60, "max_hours": 24.0, "max_tokens": 1_000_000},
        }
    )


_SNAPSHOT_BUILDERS: dict[str, Callable[[Path], str]] = {
    "system_prompt.txt": lambda _mem: prompts.SYSTEM_PROMPT,
    "skill_index.txt": lambda _mem: prompts._build_cards_index_block() or "",
    "wake_notice_ordinary.txt": lambda _mem: run_wake.notice_text("{}"),
    "wake_notice_goal.txt": lambda _mem: run_wake.notice_text("{}"),
    "wake_continue.txt": _wake_continue,
    "wake_report.txt": _wake_report,
    "objective_block.txt": _objective_block_snapshot,
    "goal_prompt_block.txt": _goal_prompt_block_snapshot,
    "turn_empty.txt": _tail_empty,
    "turn_tree_and_failures.txt": _tail_tree_and_failures,
    "turn_wake.txt": _tail_wake,
    "turn_explicit_skill.txt": _tail_explicit_skill,
}

def test_system_prompt_stays_within_budget() -> None:
    assert not hasattr(prompts, "MEMORY_RULES_PROMPT")
    _assert_within_budget(prompts.SYSTEM_PROMPT, prompt_budget.SYSTEM_PROMPT_MAX_CHARS, "SYSTEM_PROMPT")


def test_skill_catalog_and_index_lines_stay_within_budget(isolated_prompt_env: Path) -> None:
    block = prompts._build_cards_index_block() or ""
    _assert_within_budget(block, prompt_budget.SKILL_CATALOG_CHAR_BUDGET, "skill_catalog")
    for manifest in skills.discover().values():
        _assert_within_budget(
            manifest.index_line,
            prompt_budget.SKILL_INDEX_LINE_MAX_CHARS,
            f"index_line({manifest.name})",
        )


def test_prompt_budget_constants_match_design_and_prompts_module() -> None:
    assert prompt_budget.SYSTEM_PROMPT_MAX_CHARS == 12_500
    assert prompt_budget.SKILL_CATALOG_CHAR_BUDGET == 16_000
    assert prompt_budget.CONFIG_WARNING_CHAR_BUDGET == 600
    assert not hasattr(prompts, "SKILL_CATALOG_CHAR_BUDGET")
    assert not hasattr(prompts, "CONFIG_WARNING_CHAR_BUDGET")
    assert prompt_budget.MAX_EXPLICIT_SKILLS == 3
    assert not hasattr(prompts, "MAX_EXPLICIT_SKILLS")
    assert prompt_budget.SKILL_PROCEDURE_MAX_CHARS == 4_000
    assert prompt_budget.SKILL_SUBAGENT_MAX_CHARS == 6_000
    assert prompt_budget.SKILL_KNOWLEDGE_MAX_CHARS == 6_000
    assert prompt_budget.SKILL_MAIN_MAX_LINES == 500
    assert prompt_budget.SKILL_STEP_LIST_MAX == 5
    assert prompt_budget.SKILL_CODE_BLOCK_MAX_LINES == 8
    assert prompt_budget.MAX_SKILL_LOADS_PER_SEGMENT == 6
    assert prompt_budget.OBJECTIVE_BLOCK_MAX_CHARS == 2_000
    assert isinstance(prompt_budget.WAKE_FACTS_MAX_CHARS, int)
    assert prompt_budget.WAKE_FACTS_MAX_CHARS == 4_800
    assert not hasattr(prompt_budget, "TOOL_INTEGRATION_SKILL_MAX_CHARS")
    assert not hasattr(prompt_budget, "TOOL_INTEGRATION_SKILL_MAX_BYTES")


@pytest.mark.parametrize("snapshot_name", sorted(_SNAPSHOT_BUILDERS))
def test_prompt_snapshots_match_byte_for_byte(isolated_prompt_env: Path, snapshot_name: str) -> None:
    actual = _SNAPSHOT_BUILDERS[snapshot_name](isolated_prompt_env)
    _assert_matches_snapshot(actual, snapshot_name)


def test_build_prompt_messages_keeps_static_prefix_byte_identical(isolated_prompt_env: Path) -> None:
    empty_msgs = prompts.build_prompt_messages({}, [HumanMessage(content="hi")])
    wf_msgs = prompts.build_prompt_messages({}, [HumanMessage(content="hi")], canvas_summary="## Canvas\n- s1: topfd")
    assert empty_msgs[0].content == wf_msgs[0].content
    assert empty_msgs[0].content[0]["text"] == prompts.SYSTEM_PROMPT
    assert empty_msgs[0].content[1]["text"] == (prompts._build_cards_index_block() or "")


def test_char_budget_guard_rejects_oversized_prompt() -> None:
    oversized = "x" * (prompt_budget.SYSTEM_PROMPT_MAX_CHARS + 1)
    with pytest.raises(AssertionError, match="SYSTEM_PROMPT"):
        _assert_within_budget(oversized, prompt_budget.SYSTEM_PROMPT_MAX_CHARS, "SYSTEM_PROMPT")


def test_system_prompt_hash_logged_on_change(
    isolated_prompt_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    expected = hashlib.sha256(prompts.SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    assert expected == prompts.SYSTEM_PROMPT_HASH
    mutated = prompts.SYSTEM_PROMPT + "\n# hash-probe"
    mutated_hash = hashlib.sha256(mutated.encode("utf-8")).hexdigest()
    monkeypatch.setattr(prompts, "SYSTEM_PROMPT", mutated)
    monkeypatch.setattr(prompts, "_last_logged_prompt_hash", expected)
    with caplog.at_level(logging.INFO, logger=prompts._log.name):
        prompts.build_prompt_messages({}, [HumanMessage(content="hi")])
    assert any(expected in rec.message and mutated_hash in rec.message for rec in caplog.records)


def test_snapshot_guard_rejects_mutated_prompt() -> None:
    mutated = prompts.SYSTEM_PROMPT + "\n"
    with pytest.raises(AssertionError, match="Snapshot mismatch"):
        _assert_matches_snapshot(mutated, "system_prompt.txt")


def test_tool_integration_skill_stays_within_budget() -> None:
    skill_body = _card_body(_TOOL_INTEGRATION_SKILL_PATH.read_text(encoding="utf-8"))
    _assert_within_budget(
        skill_body,
        prompt_budget.SKILL_PROCEDURE_MAX_CHARS,
        "tool-integration SKILL.md body",
    )
    subagent_text = _TOOL_INTEGRATION_SUBAGENT_PATH.read_text(encoding="utf-8")
    _assert_within_budget(
        subagent_text,
        prompt_budget.SKILL_SUBAGENT_MAX_CHARS,
        "tool-integration SUBAGENT.md",
    )


@pytest.mark.parametrize(
    ("path_attr", "filename", "over_limit", "expected_label"),
    [
        (
            "_TOOL_INTEGRATION_SKILL_PATH",
            "SKILL.md",
            prompt_budget.SKILL_PROCEDURE_MAX_CHARS + 1,
            "tool-integration SKILL.md",
        ),
        (
            "_TOOL_INTEGRATION_SUBAGENT_PATH",
            "SUBAGENT.md",
            prompt_budget.SKILL_SUBAGENT_MAX_CHARS + 1,
            "tool-integration SUBAGENT.md",
        ),
    ],
    ids=["skill_body_over_4k", "subagent_over_6k"],
)
def test_tool_integration_skill_budget_guard_rejects_oversized_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path_attr: str,
    filename: str,
    over_limit: int,
    expected_label: str,
) -> None:
    fake_file = tmp_path / filename
    fake_file.write_text("a" * over_limit, encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], path_attr, fake_file)
    with pytest.raises(AssertionError, match=expected_label):
        test_tool_integration_skill_stays_within_budget()


def test_wake_snapshots_objective_block_counts(isolated_prompt_env: Path) -> None:
    continue_text = _wake_continue(isolated_prompt_env)
    report_text = _wake_report(isolated_prompt_env)
    obj_text = _objective_block_snapshot(isolated_prompt_env)
    assert continue_text.count("<objective>") == 1
    assert continue_text.count("</objective>") == 1
    assert continue_text.endswith(f"\n\n{wake._render_payload(_SAMPLE_WAKE_FACTS)}")
    assert report_text.count("<objective>") == 0
    assert obj_text.count("<objective>") == 1
    assert "## 验收标准" in obj_text


def test_wake_facts_budget_rejects_oversized_payload() -> None:
    max_chars = prompt_budget.WAKE_FACTS_MAX_CHARS
    assert isinstance(max_chars, int) and max_chars > 0
    sample_facts = wake._render_payload(_SAMPLE_WAKE_FACTS)
    _assert_within_budget(sample_facts, max_chars, "WAKE_FACTS")
    oversized = "x" * (max_chars + 1)
    with pytest.raises(AssertionError, match="WAKE_FACTS"):
        _assert_within_budget(oversized, max_chars, "WAKE_FACTS")
