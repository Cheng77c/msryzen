"""Tests for L0 tool-result reference layer (spill + handle + budget + read)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage

from topdown_agent.agent import compaction_config as cfg
from topdown_agent.agent import tool_result_storage as trs
from topdown_agent.path_bounds import PathBoundsError


def test_threads_archive_the_same_call_id_independently(tmp_path):
    content = {
        thread_id: "File written successfully to " + thread_id * cfg.TOOL_RESULT_SPILL_CHARS
        for thread_id in ("a", "b")
    }
    handles = {
        thread_id: trs.spill_tool_result(result, tool_name="write_file", tool_call_id="shared",
                                         workspace_root=tmp_path, thread_id=thread_id)
        for thread_id, result in content.items()
    }
    for thread_id, result in content.items():
        rel = f".msryzen/state/threads/{thread_id}/tool-results/shared.txt"
        assert (tmp_path / rel).read_text() == result
        assert rel in handles[thread_id]
    trs.spill_tool_result(content["a"], tool_name="write_file", tool_call_id="shared",
                         workspace_root=tmp_path, thread_id="b")
    receipt = ToolMessage(content=handles["a"], tool_call_id="shared", name="write_file")
    assert trs.verified_receipt_content(receipt, str(tmp_path), thread_id="a") == content["a"]
    assert trs.verified_receipt_content(receipt, str(tmp_path), thread_id="b") is None


@pytest.mark.parametrize("thread_id", ["", "../x", "a/b", ".", "x" * 65, "CON"])
def test_invalid_thread_ids_cannot_spill(tmp_path, thread_id):
    with pytest.raises(PathBoundsError):
        trs.spill_tool_result("x" * (cfg.TOOL_RESULT_SPILL_CHARS + 1), tool_name="bash", tool_call_id="one",
                              workspace_root=tmp_path, thread_id=thread_id)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("path", [
    ".msryzen/state/" + "tool-results/one.txt",
    ".msryzen/state/threads/t/tool-results-old/one.txt",
    ".msryzen/state/threads/x/../tool-results/one.txt",
    ".msryzen/state/threads/x/../t/tool-results/one.txt",
])
def test_unmanaged_archive_paths_are_not_reads(path):
    assert not trs.reads_tool_results("read_file", {"file_path": path})


def test_other_thread_archive_read_spills(tmp_path):
    content = "x" * (cfg.TOOL_RESULT_SPILL_CHARS + 1)
    source = trs.write_archive(content, tool_call_id="source", workspace_root=tmp_path, thread_id="a")
    result = trs.spill_tool_result(
        content, tool_name="read_file", tool_call_id="read", workspace_root=tmp_path, thread_id="b",
        tool_args={"file_path": source},
    )
    assert trs.is_handle(result)
    assert trs.read_tool_result(
        tool_call_id="read", offset=0, limit=len(content), workspace_root=tmp_path, thread_id="b",
    ) == content


def test_backslash_archive_read_truncates(tmp_path):
    content = "x" * (cfg.TOOL_RESULT_SPILL_CHARS + 1)
    result = trs.spill_tool_result(
        content, tool_name="read_file", tool_call_id="read", workspace_root=tmp_path, thread_id="t",
        tool_args={"file_path": r"C:\ws\.msryzen\state\threads\t\tool-results\source.txt"},
    )
    assert not trs.is_handle(result)
    assert len(result) <= cfg.TOOL_RESULT_SPILL_CHARS
    assert not trs.results_dir(tmp_path, "t").exists()


@pytest.mark.parametrize(("size", "already_inlined"), [
    pytest.param(cfg.TOOL_RESULT_ARCHIVE_CHARS + 1, 0, id="checkpoint-archive"),
    pytest.param(cfg.TOOL_RESULT_SPILL_CHARS, cfg.TOOL_RESULT_TURN_BUDGET_CHARS, id="turn-budget"),
    pytest.param(cfg.TOOL_RESULT_SPILL_CHARS + 1, 0, id="single-result"),
])
def test_linked_state_returns_truncated_tool_result(tmp_path, size, already_inlined):
    from topdown_agent.agent.graph import _apply_l0_to_tool_messages

    workspace = tmp_path / "workspace"
    state = workspace / ".msryzen/state"
    state.parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    state.symlink_to(outside, target_is_directory=True)
    head = "Tool output\n"
    tail = "\n[Command failed with exit code 1]"
    content = head + "x" * (size - len(head) - len(tail)) + tail
    message = ToolMessage(content=content, name="bash", tool_call_id="call", status="error")

    [result] = _apply_l0_to_tool_messages(
        [message], workspace_root=str(workspace), thread_id="t", already_inlined=already_inlined,
    )

    assert (result.name, result.tool_call_id, result.status) == ("bash", "call", "error")
    assert result.content.startswith(head) and result.content.endswith(tail)
    assert len(result.content) < len(content)
    assert not trs.is_handle(result.content)
    assert list(outside.iterdir()) == []


def test_small_result_passes_through_unchanged(tmp_path):
    content = "small result"
    out = trs.spill_tool_result(
        content, tool_name="read_file", tool_call_id="call_1",
        workspace_root=str(tmp_path), thread_id="t",
    )
    assert out == content
    assert not (tmp_path / ".msryzen/state/threads/t/tool-results").exists()


def test_large_result_is_persisted_and_handle_returned(tmp_path):
    content = "X" * (cfg.TOOL_RESULT_SPILL_CHARS + 10)
    out = trs.spill_tool_result(
        content, tool_name="edit_workflow", tool_call_id="call_abc",
        workspace_root=str(tmp_path), thread_id="t",
    )
    # file written verbatim
    spilled = tmp_path / ".msryzen/state/threads/t/tool-results" / "call_abc.txt"
    assert spilled.read_text(encoding="utf-8") == content
    # handle carries tool, id, byte count, a bounded preview, and read hint
    assert trs.is_handle(out)
    assert 'tool="edit_workflow"' in out
    assert 'id="call_abc"' in out
    assert f'bytes="{len(content)}"' in out
    assert '.msryzen/state/threads/t/tool-results/call_abc.txt' in out
    assert '纯文本' in out
    # preview bounded
    assert out.count("X") <= cfg.TOOL_RESULT_PREVIEW_CHARS


def test_turn_budget_spills_largest_until_under(tmp_path):
    # Each result is under the single-result threshold, but together they blow
    # the per-turn budget → the largest are spilled first until under budget.
    big = "A" * 150_000      # largest
    mid = "B" * 90_000
    small = "C" * 10_000
    items = [
        {"content": small, "tool_name": "t1", "tool_call_id": "c_small"},
        {"content": big, "tool_name": "t2", "tool_call_id": "c_big"},
        {"content": mid, "tool_name": "t3", "tool_call_id": "c_mid"},
    ]
    out = trs.enforce_turn_budget(items, workspace_root=str(tmp_path), thread_id="t")
    # big must be spilled (largest), bringing 250k → 100k < 200k budget,
    # so mid stays inline.
    by_id = {it["tool_call_id"]: it for it in out}
    assert trs.is_handle(by_id["c_big"]["content"])
    assert (tmp_path / ".msryzen/state/threads/t/tool-results" / "c_big.txt").read_text() == big
    assert not trs.is_handle(by_id["c_mid"]["content"])
    assert not trs.is_handle(by_id["c_small"]["content"])


def test_turn_budget_noop_when_under(tmp_path):
    items = [{"content": "x" * 1000, "tool_name": "t", "tool_call_id": "c1"}]
    out = trs.enforce_turn_budget(items, workspace_root=str(tmp_path), thread_id="t")
    assert out[0]["content"] == "x" * 1000
    assert not (tmp_path / ".msryzen/state/threads/t/tool-results").exists()


def test_read_tool_result_paging(tmp_path):
    content = "0123456789" * 1000  # 10_000 chars
    d = tmp_path / ".msryzen/state/threads/t/tool-results"
    d.mkdir(parents=True)
    (d / "c1.txt").write_text(content, encoding="utf-8")

    page0 = trs.read_tool_result(
        tool_call_id="c1", offset=0, limit=8000, workspace_root=str(tmp_path), thread_id="t",
    )
    assert page0.startswith("0123456789")
    assert "offset=8000" in page0  # continuation hint when more remains

    page1 = trs.read_tool_result(
        tool_call_id="c1", offset=8000, limit=8000, workspace_root=str(tmp_path), thread_id="t",
    )
    assert content[8000:] in page1
    assert "offset=" not in page1.split(content[8000:])[-1]  # no further hint


def test_read_tool_result_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        trs.read_tool_result(
            tool_call_id="nope", offset=0, limit=10, workspace_root=str(tmp_path), thread_id="t",
        )


def test_read_tool_result_offset_out_of_range_raises(tmp_path):
    d = tmp_path / ".msryzen/state/threads/t/tool-results"
    d.mkdir(parents=True)
    (d / "c1.txt").write_text("short", encoding="utf-8")
    with pytest.raises(ValueError):
        trs.read_tool_result(
            tool_call_id="c1", offset=999, limit=10, workspace_root=str(tmp_path), thread_id="t",
        )


def test_read_tool_result_offset_at_end_raises(tmp_path):
    content = "hello"
    d = tmp_path / ".msryzen/state/threads/t/tool-results"
    d.mkdir(parents=True)
    (d / "c1.txt").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        trs.read_tool_result(
            tool_call_id="c1", offset=len(content), limit=10, workspace_root=str(tmp_path), thread_id="t",
        )


def test_spill_id_with_path_traversal_stays_in_results_dir(tmp_path):
    content = "X" * (cfg.TOOL_RESULT_SPILL_CHARS + 10)
    trs.spill_tool_result(
        content, tool_name="t", tool_call_id="../escaped",
        workspace_root=str(tmp_path), thread_id="t",
    )
    results_dir = tmp_path / ".msryzen/state/threads/t/tool-results"
    # All files must be inside the results dir — none escaped to the parent
    for f in results_dir.iterdir():
        assert results_dir in f.parents or f.parent == results_dir


# ── D20：回合预算跨批累计 ────────────────────────────────────────────────────

def test_turn_budget_counts_what_earlier_batches_left_inline(tmp_path):
    """同一回合的第 3 批：单批没超预算，加上前两批就超了 —— 必须落盘。

    改之前 `already_inlined` 不存在，每一批各拿一份完整的 200K 预算，一个回合调
    20 轮工具就是 20 份（m3a §六-2）。
    """
    def _batch(tag):
        return [{"content": "A" * 45_000, "tool_name": "t", "tool_call_id": f"{tag}-1"},
                {"content": "B" * 45_000, "tool_name": "t", "tool_call_id": f"{tag}-2"}]

    already = 0
    spilled_per_batch = []
    for tag in ("b1", "b2", "b3"):
        items = _batch(tag)
        out = trs.enforce_turn_budget(items, workspace_root=str(tmp_path), thread_id="t",
                                      already_inlined=already)
        spilled_per_batch.append(sum(1 for it in out if trs.is_handle(it["content"])))
        already += sum(len(it["content"]) for it in out if not trs.is_handle(it["content"]))

    assert spilled_per_batch[0] == 0
    assert spilled_per_batch[1] == 0
    assert spilled_per_batch[2] > 0, "第 3 批累计 270K 已超 200K 预算，必须落盘"


def test_turn_budget_only_spills_the_current_batch(tmp_path):
    """前几批的决定不重做 —— 重做会把前缀缓存冲掉。"""
    items = [{"content": "C" * 30_000, "tool_name": "t", "tool_call_id": "c1"}]
    out = trs.enforce_turn_budget(items, workspace_root=str(tmp_path), thread_id="t",
                                  already_inlined=500_000)
    # 本批唯一一条被落盘，但函数拿不到、也不碰之前那 500K
    assert trs.is_handle(out[0]["content"])
    assert len(out) == 1


def test_turn_inlined_chars_starts_at_the_last_human_message(tmp_path):
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from topdown_agent.agent.graph import _turn_inlined_chars

    handle = trs.spill_tool_result(
        "Z" * (cfg.TOOL_RESULT_SPILL_CHARS + 10), tool_name="t",
        tool_call_id="old", workspace_root=str(tmp_path), thread_id="t")
    msgs = [
        HumanMessage(content="第一轮"),
        ToolMessage(content="X" * 1000, tool_call_id="a", name="t"),
        HumanMessage(content="第二轮"),           # 回合边界
        AIMessage(content="", tool_calls=[
            {"name": "t", "args": {}, "id": "b", "type": "tool_call"}]),
        ToolMessage(content="Y" * 700, tool_call_id="b", name="t"),
        ToolMessage(content=handle, tool_call_id="old", name="t"),   # 句柄不计
    ]
    assert _turn_inlined_chars(msgs) == 700


@pytest.mark.asyncio
async def test_three_batches_in_one_turn_spill_on_the_third(tmp_path, monkeypatch):
    """接线版判据：同一个用户回合连跑 3 批、每批 5 条约 19K 字符（单条都低于 20K
    落盘线），第 3 批触发落盘。

    前两批合计约 190K 仍在 200K 预算内，第 3 批把累计推到约 285K。改之前每批各拿一份
    完整预算，三批都不会落盘。
    """
    import json

    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from tests.agent import test_permission_gating as pg
    from topdown_agent.agent import tool_registry

    class _Tool:
        name = "r_bulk"

        async def ainvoke(self, args, config=None):
            return json.dumps({"ok": True, "kind": "data", "blob": "Q" * 18_900})

    monkeypatch.setitem(tool_registry.TOOL_POLICY, "r_bulk",
                        tool_registry.ToolPolicy(risk="low", read_only=True))
    monkeypatch.setattr(pg, "build_agent_tools", lambda adapter: [_Tool()])

    def _batch(tag):
        return AIMessage(content="", tool_calls=[
            {"name": "r_bulk", "args": {}, "id": f"{tag}-{j}", "type": "tool_call"}
            for j in range(1, 6)])

    compiled = pg._build_graph(tmp_path, [_batch("b1"), _batch("b2"), _batch("b3"),
                                          AIMessage(content="读完了。")])
    cfg = {"configurable": {"thread_id": "t-d20"}}
    await compiled.ainvoke(
        {"messages": [HumanMessage(content="连读三批")], "approval_mode": "auto",
         "pending_approval": None, "approved_call_ids": []},
        cfg)
    snap = await compiled.aget_state(cfg)

    spilled = {m.tool_call_id: trs.is_handle(str(m.content))
               for m in snap.values["messages"] if isinstance(m, ToolMessage)}
    assert len(spilled) == 15
    assert not any(v for k, v in spilled.items() if k.startswith("b1")), spilled
    assert not any(v for k, v in spilled.items() if k.startswith("b2")), spilled
    assert any(v for k, v in spilled.items() if k.startswith("b3")), spilled


@pytest.mark.parametrize("command", [
    "ls .msryzen/state/threads/t/tool-results; python big.py",
    "ls .msryzen/state/threads/t/tool-results | wc -l; python big.py",
    "echo .msryzen/state/threads/t/tool-results/a.txt; python big.py",
    "cat .msryzen/state/threads/t/tool-results/a.txt; python big.py",
    "cat other.txt # .msryzen/state/threads/t/tool-results/a.txt",
])
def test_incidental_archive_mentions_still_spill(tmp_path, command):
    content = "HEAD\n" + "z" * 60_000 + "\nFINAL ERROR LINE"
    out = trs.spill_tool_result(content, tool_name="bash", tool_call_id="incidental",
                                workspace_root=tmp_path, thread_id="t", tool_args={"commands": command})
    assert trs.is_handle(out)
    assert (trs.results_dir(tmp_path, "t") / "incidental.txt").read_text() == content


@pytest.mark.parametrize("name,args", [
    ("bash", {"commands": "cat .msryzen/state/threads/t/tool-results/a.txt"}),
    ("bash", {"command": "tail -n 500 /tmp/ws/.msryzen/state/threads/t/tool-results/a.json"}),
    ("bash", {"commands": "sed -n '1,100p' '.msryzen/state/threads/t/tool-results/a.txt' | head -c 50000"}),
    ("read_file", {"file_path": ".msryzen/state/threads/t/tool-results/a.txt"}),
    ("python_kernel", {"code": "print(open('.msryzen/state/threads/t/tool-results/a.txt').read())"}),
])
def test_archive_reads_keep_head_and_failure_tail(tmp_path, name, args):
    tail = "Traceback (most recent call last):\nValueError: bad\n[Command failed with exit code 1]"
    out = trs.spill_tool_result("HEAD\n" + "x" * 60_000 + tail, tool_name=name,
                                tool_call_id="read", workspace_root=tmp_path, thread_id="t", tool_args=args)
    assert out.startswith("HEAD\n") and out.endswith(tail)
    assert len(out) <= cfg.TOOL_RESULT_SPILL_CHARS
    assert not trs.is_handle(out) and not trs.results_dir(tmp_path, "t").exists()


@pytest.mark.parametrize("already", [0, 190_000])
def test_archive_reads_share_turn_budget(tmp_path, already):
    items = [{"content": "HEAD\n" + "x" * 19_900 + "\nTraceback: bad; exit code 1",
              "tool_name": "bash", "tool_call_id": f"c{i}",
              "tool_args": {"commands": "cat .msryzen/state/threads/t/tool-results/a.txt"}} for i in range(12)]
    out = trs.enforce_turn_budget(items, workspace_root=tmp_path, thread_id="t", already_inlined=already)
    assert already + sum(len(i["content"]) for i in out) <= cfg.TOOL_RESULT_TURN_BUDGET_CHARS
    assert all(i["content"].startswith("HEAD") and i["content"].endswith("exit code 1") for i in out)
    assert not trs.results_dir(tmp_path, "t").exists()


@pytest.mark.parametrize("command", [
    '''python -c "print(open('.msryzen/state/threads/t/tool-results/a.txt').read())"''',
    "python3 - <<'PY'\nprint(open('.msryzen/state/threads/t/tool-results/a.txt').read())\nPY",
])
def test_python_archive_read_commands_do_not_recurse(tmp_path, command):
    out = trs.spill_tool_result("HEAD\n" + "x" * 60_000 + "\nexit code 1",
                                tool_name="bash", tool_call_id="pyread", workspace_root=tmp_path, thread_id="t",
                                tool_args={"commands": command})
    assert not trs.is_handle(out)
    assert out.startswith("HEAD\n") and out.endswith("exit code 1")


@pytest.mark.parametrize("name,args", [
    ("bash", {"commands": "cat .msryzen/state/threads/t/tool-results/a.txt\npython big.py"}),
    ("bash", {"commands": "cat .msryzen/state/threads/t/tool-results/../big.txt"}),
    ("bash", {"commands": "cat .msryzen/state/threads/t/tool-results/a.txt > report.txt"}),
    ("python_kernel", {"code": "open('.msryzen/state/threads/t/tool-results/a.txt', 'w').write('x')"}),
    ("python_kernel", {"code": "open('.msryzen/state/threads/t/tool-results/a.txt', mode='w').write('x')"}),
])
def test_nonreading_archive_references_do_not_truncate(name, args):
    assert not trs.reads_tool_results(name, args)


# Verbatim bash calls selected by reviewer B's replay_reads.py from the diagnosis traces.
_TRACE_READS = json.loads((Path(__file__).parents[1] / "fixtures/tool_result_reads.json").read_text())


@pytest.mark.parametrize("sample", _TRACE_READS,
                         ids=lambda s: f"{s['run']}-msg{s['message']}")
def test_real_trace_archive_reads_do_not_recurse(tmp_path, sample):
    args = {"commands": sample["commands"]}
    assert trs.reads_tool_results("bash", args)
    out = trs.spill_tool_result("HEAD\n" + "x" * 60_000 + "\nexit code 1",
                                tool_name="bash", tool_call_id="trace-read",
                                workspace_root=tmp_path, thread_id="t", tool_args=args)
    assert out.startswith("HEAD\n") and out.endswith("exit code 1")
    assert not trs.is_handle(out) and not trs.results_dir(tmp_path, "t").exists()


@pytest.mark.parametrize("command", [
    "cd /ws && jq . .msryzen/state/threads/t/tool-results/a.json",
    "less .msryzen/state/threads/t/tool-results/a.txt",
    "more .msryzen/state/threads/t/tool-results/a.txt",
    "cat .msryzen/state/threads/t/tool-results/a.txt; wc -c .msryzen/state/threads/t/tool-results/a.txt",
    "cd '/ws with spaces' && cat .msryzen/state/threads/t/tool-results/a.txt "
    "&& tail .msryzen/state/threads/t/tool-results/b.txt | head",
    "cd /ws && python3 - <<'PY'\np='.msryzen/state/threads/t/tool-results/a.txt'\nprint(open(p).read())\nPY",
])
def test_chained_archive_readers(command):
    assert trs.reads_tool_results("bash", {"commands": command})


@pytest.mark.parametrize("code", [
    "p='.msryzen/state/threads/t/tool-results/a.txt'",
    "p='.msryzen/state/threads/t/tool-results/a.txt'; print(open(p).read())",
    "p=Path('.msryzen/state/threads/t/tool-results/a.txt'); print(p.read_text())",
    "p=Path('.msryzen/state/threads/t/tool-results/a.txt'); print(p.open('r').read())",
    "p='.msryzen/state/threads/t/tool-results/a.json'; print(json.load(open(p)))",
])
def test_python_archive_constants_count_as_reads(code):
    assert trs.reads_tool_results("python_kernel", {"code": code})


@pytest.mark.parametrize("code", [
    "p='.msryzen/state/threads/t/tool-results/a.txt'; open(p, 'w')",
    "p='.msryzen/state/threads/t/tool-results/a.txt'; open(p, mode='a')",
    "p=Path('.msryzen/state/threads/t/tool-results/a.txt'); p.open('w')",
    "p=Path('.msryzen/state/threads/t/tool-results/a.txt'); p.write_text('changed')",
    "p=Path('.msryzen/state/threads/t/tool-results/a.txt'); p.write_bytes(b'changed')",
    "p='.msryzen/state/threads/t/tool-results/a.txt'; s=open(p).read(); open('out', 'w').write(s)",
])
def test_python_archive_writes_still_spill(code):
    assert not trs.reads_tool_results("python_kernel", {"code": code})


@pytest.mark.parametrize("already", [199_990, 200_000, 205_000])
def test_exhausted_turn_keeps_an_explicit_archive_notice(tmp_path, already):
    items = [{"content": "HEAD\n" + "x" * 1000 + "\nexit code 1",
              "tool_name": "read_file", "tool_call_id": f"read-{i}",
              "tool_args": {"file_path": ".msryzen/state/threads/t/tool-results/original.txt"}} for i in range(2)]
    out = trs.enforce_turn_budget(items, workspace_root=tmp_path, thread_id="t", already_inlined=already)
    for item in out:
        assert "turn output limit reached" in item["content"].lower()
        assert ".msryzen/state/threads/t/tool-results/" in item["content"]
        assert not trs.is_handle(item["content"])
    assert not trs.results_dir(tmp_path, "t").exists()


def test_a_loaded_skill_is_never_cut_to_a_preview(tmp_path):
    """pruk2026 PXD060431: the 41 KB tool-integration skill came back as a
    2,000-char preview on every load, so the rule the agent needed (far down
    the file) never reached it. A skill stays whole — over the single-result
    threshold and when the turn budget has to spill something."""
    skill = "# 工具集成\n" + "x" * (cfg.TOOL_RESULT_SPILL_CHARS * 2) + "\nTHE RULE AT THE END"
    out = trs.spill_tool_result(skill, tool_name="load_skill", tool_call_id="c1",
                                workspace_root=tmp_path, thread_id="t")
    assert out == skill

    other = "y" * (cfg.TOOL_RESULT_TURN_BUDGET_CHARS // 2)
    items = [{"content": skill, "tool_name": "load_skill", "tool_call_id": "c1"},
             {"content": other, "tool_name": "bash", "tool_call_id": "c2"}]
    items = trs.enforce_turn_budget(items, workspace_root=tmp_path, thread_id="t",
                                    already_inlined=cfg.TOOL_RESULT_TURN_BUDGET_CHARS)
    assert items[0]["content"] == skill
    assert trs.is_handle(items[1]["content"])


def test_loaded_skills_do_not_use_up_the_turn_budget(tmp_path):
    """After skills stayed whole, a 41 KB skill loaded a few times in one turn
    spent the budget, and every later result — even 337 bytes — was replaced
    by a handle (pruk2026 PXD060431)."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from topdown_agent.agent.graph import _turn_inlined_chars

    skill = "s" * 41_000
    msgs = [HumanMessage(content="go")]
    for i in range(6):
        msgs += [AIMessage(content="", tool_calls=[{"name": "load_skill", "args": {},
                                                    "id": f"k{i}"}]),
                 ToolMessage(content=skill, tool_call_id=f"k{i}", name="load_skill")]
    assert _turn_inlined_chars(msgs) == 0

    small = {"content": "x" * 337, "tool_name": "find_tools", "tool_call_id": "c1"}
    items = trs.enforce_turn_budget(
        [{"content": skill, "tool_name": "load_skill", "tool_call_id": "k9"}, small],
        workspace_root=tmp_path, thread_id="t", already_inlined=_turn_inlined_chars(msgs))
    assert not trs.is_handle(items[1]["content"])
