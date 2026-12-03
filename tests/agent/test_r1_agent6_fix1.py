"""R1-AGENT6 fix1: the same thing returned twice is paid for on every later call.

* load_skill: a skill already returned in full in this thread comes back as one line (wrongfasta #2
  loaded peptide-identification twice: 30.8K characters). Changed content, another thread, or an
  explicit reload still return it whole.
* run_workflow: a failure's error text was in data.error, steps[].error, the message, and once more
  inside the text itself ("... | input_files=INVALID_INPUT:<same sentence>"): 4 times, 3.2K characters.
"""
from __future__ import annotations

import json

import pytest

from tests.agent.test_run_workflow import (  # noqa: F401  (adapter is a fixture)
    _run, _submit_returning, _tab, _workflow_ref, adapter,
)
from topdown_agent.agent.tools.knowledge import build_knowledge_tools
from topdown_agent.runtime import knowledge_loader


# ── load_skill ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _isolated_skill_records(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))


def _load_skill():
    return next(t for t in build_knowledge_tools(None) if t.name == "load_skill")


def _cfg(tid: str) -> dict:
    return {"configurable": {"thread_id": tid}}


@pytest.mark.asyncio
async def test_a_skill_loaded_again_in_the_same_thread_comes_back_as_one_line() -> None:
    tool = _load_skill()
    first = await tool.ainvoke({"name": "result-analysis"}, _cfg("t-skill-1"))
    again = await tool.ainvoke({"name": "result-analysis"}, _cfg("t-skill-1"))
    assert len(first) > 2000
    assert len(again) < 400 and "result-analysis" in again, again
    assert "reload" in again                      # the way back if the earlier text has been compacted away


@pytest.mark.asyncio
async def test_the_same_skill_in_another_thread_or_asked_to_reload_is_returned_whole() -> None:
    tool = _load_skill()
    first = await tool.ainvoke({"name": "result-analysis"}, _cfg("t-skill-2"))
    assert await tool.ainvoke({"name": "result-analysis"}, _cfg("t-skill-3")) == first
    assert await tool.ainvoke({"name": "result-analysis", "reload": True}, _cfg("t-skill-2")) == first
    assert await tool.ainvoke({"name": "result-analysis"}, None) == first      # no thread: nothing to remember


@pytest.mark.asyncio
async def test_a_skill_whose_content_changed_is_returned_whole_again(monkeypatch) -> None:
    tool = _load_skill()
    first = await tool.ainvoke({"name": "result-analysis"}, _cfg("t-skill-4"))
    real = knowledge_loader.load_card
    monkeypatch.setattr(knowledge_loader, "load_card", lambda *a, **k: (real(*a, **k) or "") + "\nnew bullet")
    changed = await tool.ainvoke({"name": "result-analysis"}, _cfg("t-skill-4"))
    assert changed.endswith("new bullet") and len(changed) > len(first)


@pytest.mark.asyncio
async def test_an_unknown_skill_is_not_remembered() -> None:
    tool = _load_skill()
    a = await tool.ainvoke({"name": "no-such-skill"}, _cfg("t-skill-5"))
    b = await tool.ainvoke({"name": "no-such-skill"}, _cfg("t-skill-5"))
    # Never recorded as a loaded skill; the repeat says the name does not exist (g6fixQ1), not "已在本会话".
    first, repeat = json.loads(a), json.loads(b)
    assert first["error_code"] == repeat["error_code"] == "SKILL_NOT_FOUND" and "已在本会话" not in b
    assert "already reported" in repeat["message"] and "again" in repeat["next_step"]


# ── run_workflow: one copy of the error ─────────────────────────────────────────

SENTENCE = ("database_path 'proteins.fasta' has no decoy sequences: MSFragger closed search needs a "
            "target+decoy database or the downstream FDR is meaningless")
ERROR = f"InputError: input validation failed: {SENTENCE} | input_files=INVALID_INPUT:{SENTENCE}"


@pytest.mark.asyncio
async def test_a_failed_run_says_its_error_once(adapter, monkeypatch) -> None:  # noqa: F811
    tab_id = await _tab(adapter)
    _submit_returning(adapter, monkeypatch, _workflow_ref(
        failed_at="deconv", status="SUBMIT_FAILED", error=ERROR))
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all", wait=True)
    assert env["ok"] is False and env["data"]["failed_at"] == "deconv"
    assert json.dumps(env, ensure_ascii=False).count("has no decoy sequences") == 1, env


@pytest.mark.asyncio
async def test_two_different_errors_are_both_kept(adapter, monkeypatch) -> None:  # noqa: F811
    tab_id = await _tab(adapter)
    _submit_returning(adapter, monkeypatch, _workflow_ref(
        failed_at="deconv", status="FAILED", error="first problem | second problem"))
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all", wait=True)
    text = json.dumps(env, ensure_ascii=False)
    assert "first problem" in text and "second problem" in text


@pytest.mark.asyncio
async def test_the_failure_code_of_a_dropped_repeat_survives(adapter, monkeypatch) -> None:  # noqa: F811
    tab_id = await _tab(adapter)
    _submit_returning(adapter, monkeypatch, _workflow_ref(
        failed_at="deconv", status="FAILED", error="InputError: needs approval | input_files=TRUST_REQUIRED:needs approval"))
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all", wait=True)
    text = json.dumps(env, ensure_ascii=False)
    assert text.count("needs approval") == 1 and "TRUST_REQUIRED" in text


async def test_skill_record_survives_a_new_process():
    import os
    import subprocess
    import sys

    first = await _load_skill().ainvoke({"name": "result-analysis"}, _cfg("restart-skill"))
    assert len(first) > 2000
    code = """
import asyncio
from topdown_agent.agent.tools.knowledge import build_knowledge_tools
async def main():
    tool = next(t for t in build_knowledge_tools(None) if t.name == 'load_skill')
    print(await tool.ainvoke({'name': 'result-analysis'},
                            {'configurable': {'thread_id': 'restart-skill'}}))
asyncio.run(main())
"""
    proc = subprocess.run([sys.executable, "-c", code], env=dict(os.environ),
                          text=True, capture_output=True, timeout=30, check=True)
    assert "result-analysis" in proc.stdout
    assert len(proc.stdout) < 400
    assert "摘要" in proc.stdout


@pytest.mark.asyncio
async def test_load_skill_dedup_message_mentions_compacted_reload_path() -> None:
    tool = _load_skill()
    cfg = _cfg("dedup-wording")
    first = await tool.ainvoke({"name": "result-analysis"}, cfg)
    assert len(first) > 2000
    dup = await tool.ainvoke({"name": "result-analysis"}, cfg)
    assert len(dup) < 400
    assert "摘要" in dup
    assert "不在当前上下文中" in dup and "reload=true" in dup

