"""g6fixTB (DEC-364): the read ledger a checkpoint keeps, the compaction lines,
and the per-reply load_skill limit."""
from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from topdown_agent.agent import compaction
from topdown_agent.agent import compaction_config as cfg
from topdown_agent.agent.prompts import build_prompt_messages
from tests.agent.test_compact_node import (
    _CFG, _PROD_TOOL_TOKENS, _ZH, _CountingSummaryModel, _compact_after_reminder, _make_compact_with_model)
from tests.agent.test_continuation_review_a2 import (  # noqa: F401  (fixture)
    CFG, call, decision, setup_graph, state)


# ── 1. compaction lines ────────────────────────────────────────────────────────────────


def test_read_ledger_caps():
    assert (cfg.READ_LEDGER_DIRS_MAX, cfg.READ_LEDGER_FILES_MAX,
            cfg.READ_LEDGER_SKILLS_MAX, cfg.READ_LEDGER_RANGES_PER_FILE) == (20, 30, 12, 3)


# ── 2. read ledger: extraction and caps ───────────────────────────────────────────────


def _pair(name, args, ident, content="ok", status="success"):
    return [AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": ident}], id=f"a-{ident}"),
            ToolMessage(content=content, tool_call_id=ident, name=name, id=f"t-{ident}", status=status)]


def test_extract_reads_takes_successful_reads_only():
    span = (_pair("list_directory", {"dir_path": "data"}, "d1")
            + _pair("list_directory", {}, "d2")
            + _pair("read_file", {"file_path": "a.py"}, "f1")
            + _pair("read_file", {"file_path": "b.tsv", "offset": 401, "limit": 200}, "f2")
            + _pair("read_file", {"file_path": "gone.txt"}, "f3", content="missing", status="error")
            + _pair("read_file", {"file_path": "bad.txt"}, "f4",
                    content=json.dumps({"ok": False, "error_code": "NOT_FOUND"}))
            + _pair("load_skill", {"name": "plotting"}, "s1", content="# plotting\nbody")
            + _pair("load_skill", {"name": "nope"}, "s2", content=json.dumps(
                {"ok": False, "error_code": "SKILL_NOT_FOUND", "message": "No skill named 'nope'.",
                 "next_step": "Use a listed skill."}))
            + _pair("write_file", {"file_path": "out.txt", "text": "x"}, "w1"))
    got = compaction.extract_reads(span)
    assert got["dirs"] == ["data", "."]
    assert got["files"] == [["a.py", ["第 1 行起"]], ["b.tsv", ["第 401–600 行"]]]
    assert got["skills"] == ["plotting"]


def test_merge_read_ledger_keeps_the_newest_under_each_cap():
    led: dict = {}
    for i in range(cfg.READ_LEDGER_DIRS_MAX + 5):
        led = compaction.merge_read_ledger(led, {"dirs": [f"d{i}"], "files": [], "skills": []})
    assert len(led["dirs"]) == cfg.READ_LEDGER_DIRS_MAX
    assert led["dirs"][-1] == f"d{cfg.READ_LEDGER_DIRS_MAX + 4}" and "d0" not in led["dirs"]
    for i in range(cfg.READ_LEDGER_FILES_MAX + 3):
        led = compaction.merge_read_ledger(led, {"files": [[f"f{i}", ["第 1 行起"]]]})
    assert len(led["files"]) == cfg.READ_LEDGER_FILES_MAX and led["files"][0][0] == "f3"
    for i in range(cfg.READ_LEDGER_SKILLS_MAX + 2):
        led = compaction.merge_read_ledger(led, {"skills": [f"s{i}"]})
    assert len(led["skills"]) == cfg.READ_LEDGER_SKILLS_MAX
    # the same file again: one entry, moved to the end, its latest ranges kept
    for k in range(5):
        led = compaction.merge_read_ledger(led, {"files": [["f5", [f"第 {k}01–{k}50 行"]]]})
    entry = [e for e in led["files"] if e[0] == "f5"]
    assert len(entry) == 1 and led["files"][-1][0] == "f5"
    assert entry[0][1] == ["第 201–250 行", "第 301–350 行", "第 401–450 行"]
    # a repeated directory is listed once, as the newest
    led = compaction.merge_read_ledger(led, {"dirs": [led["dirs"][0]]})
    assert len(set(led["dirs"])) == len(led["dirs"])


# ── 3. the compact node keeps it, the prompt shows it ───────────────────────────────────


def _history_with_reads(rounds=40, usage=150_000):
    msgs = [HumanMessage(content="目标：整理分析目录并交付对照表。", id="goal")]
    msgs += _pair("list_directory", {"dir_path": "analysis"}, "r1", content="a.py\nb.tsv\n" * 200)
    msgs += _pair("read_file", {"file_path": "analysis/a.py", "offset": 1, "limit": 300}, "r2",
                  content="print(1)\n" * 300)
    msgs += _pair("load_skill", {"name": "plotting"}, "r3", content="# plotting\n" + "步骤\n" * 400)
    msgs += _pair("write_file", {"file_path": "analysis/out.tsv", "text": "x" * 900}, "r4")
    msgs += _pair("read_file", {"file_path": "analysis/out.tsv"}, "r5", content="x" * 900)
    for i in range(rounds):
        msgs += [AIMessage(content="", tool_calls=[{"name": "run_workflow", "args": {"workflow_id": f"wf{i}"},
                                                    "id": f"c{i}"}], id=f"a{i}"),
                 ToolMessage(content=_ZH * 80, tool_call_id=f"c{i}", id=f"t{i}", name="run_workflow")]
    msgs.append(AIMessage(content="", id="last", tool_calls=[
        {"name": "read_file", "args": {"file_path": "late.txt"}, "id": "clast"}],
        usage_metadata={"input_tokens": usage, "output_tokens": 300, "total_tokens": usage + 300}))
    msgs.append(ToolMessage(content=_ZH * 10, tool_call_id="clast", id="tlast", name="read_file"))
    return msgs


async def test_a_checkpoint_records_what_the_masked_span_read(monkeypatch):
    monkeypatch.setenv("STUDIO_COMPACTION_DEFAULT_WINDOW_TOKENS", "162500")
    monkeypatch.setenv("STUDIO_COMPACTION_TARGET_RATIO", "0.6538")
    compaction.clear_cooldowns()
    msgs = _history_with_reads()
    compact = _make_compact_with_model(_CountingSummaryModel(), tool_tokens=_PROD_TOOL_TOKENS)
    out = await _compact_after_reminder(compact, {"messages": msgs}, _CFG)
    ctx = out["context"]
    assert ctx["compaction"]["masked_until"]
    led = ctx["read_ledger"]
    assert led["dirs"] == ["analysis"]
    assert ["analysis/a.py", ["第 1–300 行"]] in led["files"]
    assert led["skills"] == ["plotting"]
    assert all(p != "late.txt" for p, _ in led["files"])        # the verbatim tail is not in it
    tail = str(build_prompt_messages({"context": ctx}, out["llm_input_messages"])[-1].content)
    block = tail.split("## 已压缩部分读过的内容", 1)[1].split("\n---\n", 1)[0]
    assert "`analysis`" in block and "`analysis/a.py`（第 1–300 行）" in block and "plotting" in block
    # the artifact ledger already names the file written; it is not listed again
    assert "write_file: analysis/out.tsv" in ctx["artifact_ledger"]
    assert "analysis/out.tsv" not in block
    # Fixed order: read ledger follows the artifact ledger; Session state is removed.
    assert tail.index("## 已压缩部分的工件") < tail.index("## 已压缩部分读过的内容")
    assert "## Session state" not in tail


def test_the_read_ledger_block_states_its_caps_and_how_to_reread():
    ctx = {"read_ledger": {"dirs": ["."], "files": [["a.tsv", ["第 1 行起"]]], "skills": ["plotting"]}}
    tail = str(build_prompt_messages({"context": ctx}, [HumanMessage(content="hi")])[-1].content)
    block = tail.split("## 已压缩部分读过的内容", 1)[1].split("\n---\n", 1)[0]
    for cap in (cfg.READ_LEDGER_DIRS_MAX, cfg.READ_LEDGER_FILES_MAX, cfg.READ_LEDGER_SKILLS_MAX):
        assert f"最多 {cap} 条" in block
    assert "按需重读" in block and "不要整体重读" in block
    assert "reload=true" in block
    assert len(block) < 600
    for empty in ({}, {"read_ledger": {}}, {"read_ledger": {"dirs": [], "files": [], "skills": []}}):
        again = build_prompt_messages({"context": empty}, [HumanMessage(content="hi")])
        assert "已压缩部分读过的内容" not in "\n".join(str(m.content) for m in again)


# ── 4. per-segment load_skill cap ───────────────────────────────────────────────────────


@pytest.fixture
def four_skills(tmp_path, monkeypatch):
    return _seed_skills(tmp_path, monkeypatch, ("alpha", "beta", "gamma", "delta"))


@pytest.fixture
def seven_skills(tmp_path, monkeypatch):
    return _seed_skills(
        tmp_path, monkeypatch, ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta"),
    )


def _seed_skills(tmp_path, monkeypatch, names):
    from topdown_agent.runtime import skills
    d = tmp_path / "skills"
    for name in names:
        (d / name).mkdir(parents=True)
        (d / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d {name}\n---\n# {name}\nbody of {name}\n")
    monkeypatch.setattr(skills, "_DEFAULT_DIR", d)
    skills.reset_cache_for_tests()
    return d


async def test_a_segment_loading_seven_skills_caps_at_segment_limit(setup_graph, seven_skills):
    from topdown_agent.agent.prompt_budget import MAX_SKILL_LOADS_PER_SEGMENT

    names = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta")
    batch = AIMessage(content="", tool_calls=[
        {"name": "load_skill", "args": {"name": n}, "id": f"ls-{n}"}
        for n in names])
    graph, model = setup_graph([batch, AIMessage(content="done")], decision("complete", remaining=[], next_step=""))
    cfg_ = {**CFG, "configurable": {**CFG["configurable"], "thread_id": "tb-m6"}}
    result = await graph.ainvoke(state(), cfg_)
    receipts = {m.tool_call_id: str(m.content) for m in result["messages"] if isinstance(m, ToolMessage)}
    loaded_names = {n for n in names if f"body of {n}" in receipts[f"ls-{n}"]}
    rejected_names = set(names) - loaded_names
    assert len(loaded_names) == MAX_SKILL_LOADS_PER_SEGMENT and len(rejected_names) >= 1
    rejected = next(iter(rejected_names))
    body = json.loads(receipts[f"ls-{rejected}"])
    assert body["error_code"] == "SKILL_LOAD_LIMIT" and body["ok"] is False
    assert "本段" in body["message"] and all(n in body["message"] for n in loaded_names)
    assert "从用户消息或作业唤醒开始，到给出最终回复为止" in body["message"]
    assert "已达上限" in body["message"] and "本段内再申请都会被拒" in body["message"]
    assert str(MAX_SKILL_LOADS_PER_SEGMENT) in body["message"]
    assert "下一次用户消息或作业唤醒" in body["next_step"]
    assert "Cannot load skill" not in body["message"]
    # only the skills that ran count as loaded
    assert set(result.get("loaded_capabilities") or {}) == loaded_names


async def test_two_loads_in_one_reply_both_run(setup_graph, four_skills):
    batch = AIMessage(content="", tool_calls=[
        {"name": "load_skill", "args": {"name": n}, "id": f"ls2-{n}"} for n in ("gamma", "delta")])
    graph, model = setup_graph([batch, AIMessage(content="done")], decision("complete", remaining=[], next_step=""))
    cfg_ = {**CFG, "configurable": {**CFG["configurable"], "thread_id": "tb-m6-two"}}
    result = await graph.ainvoke(state(), cfg_)
    receipts = {m.tool_call_id: str(m.content) for m in result["messages"] if isinstance(m, ToolMessage)}
    assert "body of gamma" in receipts["ls2-gamma"] and "body of delta" in receipts["ls2-delta"]


def test_skills_the_user_names_are_built_as_hidden_history_messages(four_skills):
    from topdown_agent.agent.prompt_budget import MAX_EXPLICIT_SKILLS
    from topdown_agent.agent.prompts import explicit_skill_messages

    msgs = explicit_skill_messages(HumanMessage(content="请按 /alpha /beta /gamma 处理", id="u-tb"))
    assert MAX_EXPLICIT_SKILLS == 3
    assert [m.additional_kwargs["skill_invocation"] for m in msgs] == ["alpha", "beta", "gamma"]
    assert all(f"body of {n}" in str(m.content) for n, m in zip(("alpha", "beta", "gamma"), msgs, strict=True))


# ── 5. failed reads in the plain-text form the file tools return (rvTB P1-1) ───────────


async def test_reads_that_failed_with_the_tools_own_text_are_not_in_the_ledger(tmp_path, file_workspace):
    from unittest.mock import AsyncMock, Mock
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.agent.tools.file_ops import build_file_tools
    (tmp_path / "data.tsv").write_text("a\tb\n")
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02" * 50)
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    tools = {t.name: t for t in build_file_tools(adapter)}
    cfg_ = await file_workspace(adapter, "tb-p1")
    calls = [("read_file", {"file_path": "missing.tsv"}),               # does not exist
             ("read_file", {"file_path": str(tmp_path.parent / "elsewhere" / "server.key")}),  # refused outside
             ("list_directory", {"dir_path": "data.tsv"}),              # not a directory
             ("list_directory", {"dir_path": "nodir"}),                 # does not exist
             ("read_file", {"file_path": "data.tsv", "offset": 9999}),  # nothing at this offset
             ("read_file", {"file_path": "blob.bin"}),                  # not text
             ("read_file", {"file_path": "data.tsv"}),                  # the one real read
             ("list_directory", {"dir_path": "."})]
    span = []
    for i, (name, args) in enumerate(calls):
        text = await tools[name].ainvoke(args, cfg_)
        span += _pair(name, args, f"p{i}", content=text)
    texts = [str(m.content) for m in span if isinstance(m, ToolMessage)]
    codes = [json.loads(t)["error_code"] for t in texts[:4]]              # the tools' own failure form
    assert codes == ["FILE_NOT_FOUND", "PATH_OUT_OF_SCOPE", "NOT_A_DIRECTORY", "FILE_NOT_FOUND"], texts[:4]
    got = compaction.extract_reads(span)
    assert got["files"] == [["data.tsv", ["第 1 行起"]]], got
    assert got["dirs"] == ["."], got
