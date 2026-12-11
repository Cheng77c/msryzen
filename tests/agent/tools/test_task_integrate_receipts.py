"""Tests for integrate_tool receipt isolation guidance and shared script path helper (L5S-F7)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from topdown_agent.agent import bash_rules
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import task as task_mod
from topdown_agent.agent.tools import task_integrate


class _ScriptedModel(BaseModel):
    responses: list[Any]
    model_config = {"arbitrary_types_allowed": True}

    async def ainvoke(self, messages: list[Any], config: Any = None, **kwargs: Any) -> AIMessage:
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _setup_integrate_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, responses: list[Any]) -> tuple[Path, Any]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    model = _ScriptedModel(responses=list(responses))
    monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: model)
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    adapter = AgentAdapter(MagicMock(), None, ws)
    tools = task_mod.build_task_tools(adapter, [])
    return ws, tools[0]


def _assert_receipt_raw_read_guard(res: dict[str, Any]) -> None:
    data = res["data"]
    assert data["record_dir"] == ".msryzen/integrations/demo-tool"
    assert isinstance(data["transcript"], str) and data["transcript"]
    for key in ("status", "check", "smoke", "note", "next"):
        assert key in data, key
    nxt = data["next"]
    for token in ("transcript", "record_dir", "help.txt", "tool.ini", "subagents/*.jsonl", "UI"):
        assert token in nxt, token
    nxt_low = nxt.lower()
    for wake_token in ("wake", "fact", "log"):
        assert wake_token in nxt_low, nxt


@pytest.mark.asyncio
async def test_integrate_receipt_keeps_record_fields_and_adds_raw_read_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """integrate_tool keeps record_dir/transcript while adding raw-read isolation in next across outcomes."""
    submit_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "s1",
                "name": "submit_result",
                "args": {"status": "needs_user", "note": "missing flag info"},
            }
        ],
    )
    ws_ok, task_ok = _setup_integrate_task(tmp_path / "ok", monkeypatch, [submit_msg])
    res_ok = json.loads(
        await task_ok.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"workspace_root": str(ws_ok), "thread_id": "t-ok"}},
        )
    )
    assert res_ok["ok"] is True
    _assert_receipt_raw_read_guard(res_ok)

    big_questions = [
        {"question": "Q" * 400, "why": "W" * 400, "options": ["A" * 200, "B" * 200], "default": "A" * 200}
        for _ in range(7)
    ]
    clamp_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "s2",
                "name": "submit_result",
                "args": {"status": "needs_user", "questions": big_questions, "note": "N" * 2500},
            }
        ],
    )
    ws_clamp, task_clamp = _setup_integrate_task(tmp_path / "clamp", monkeypatch, [clamp_msg])
    raw_clamp = await task_clamp.ainvoke(
        {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"workspace_root": str(ws_clamp), "thread_id": "t-clamp"}},
    )
    assert len(raw_clamp) <= task_mod.TASK_SUMMARY_MAX_CHARS
    _assert_receipt_raw_read_guard(json.loads(raw_clamp))

    ws_err, task_err = _setup_integrate_task(tmp_path / "err", monkeypatch, [RuntimeError("provider down")])
    raw_err = await task_err.ainvoke(
        {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"workspace_root": str(ws_err), "thread_id": "t-err"}},
    )
    assert len(raw_err) <= task_mod.TASK_SUMMARY_MAX_CHARS
    res_err = json.loads(raw_err)
    assert res_err["ok"] is False and res_err["error_code"] == "SUBAGENT_FAILED"
    _assert_receipt_raw_read_guard(res_err)


def test_tool_integration_script_path_returns_existing_absolute_paths() -> None:
    """Shared script-path helper resolves each bundled tool-integration script to an existing file."""
    for name in ("probe_tool.py", "scaffold_manifest.py", "lint_pack.py", "trial_report.py"):
        resolved = task_integrate.tool_integration_script_path(name)
        path = Path(resolved)
        assert path.is_absolute() and path.is_file() and path.name == name


def _lint_envelope_json(
    *,
    errors: list[str] = (),
    warnings: list[str] = (),
) -> str:
    err_items = [{"code": c, "field": "summary", "message": "x", "next_step": "y"} for c in errors]
    warn_items = [{"code": c, "field": "params.x", "message": "x", "next_step": "y"} for c in warnings]
    payload: dict[str, Any] = {
        "ok": not err_items,
        "data": {
            "pack_dir": ".msryzen/toolpacks/demo-tool",
            "errors": err_items,
            "warnings": warn_items,
            "probe_text_check": "checked against help.txt: 0 field(s) overlap",
        },
        "next": "no lint warnings",
    }
    if err_items:
        payload["error_code"] = err_items[0]["code"]
        payload["message"] = f"{len(err_items)} lint error(s)"
        payload["next_step"] = "rewrite in your own words"
        payload["field"] = "summary"
    return json.dumps(payload)


@pytest.mark.asyncio
async def test_lint_warnings_replace_and_clear_with_latest_lint_envelope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Receipt lint_warnings reflects only the latest lint_pack run and clears when clean."""
    from tests.agent.test_subagent_integrate import _setup_task, _submit_tc

    lint_err_1 = _lint_envelope_json(errors=["DRAFT_PLACEHOLDER_LEFT"])
    lint_err_2 = _lint_envelope_json(errors=["PROBE_TEXT_COPIED"], warnings=["MODE_SWITCH_EXPOSED"])
    lint_clean = _lint_envelope_json()
    trial_ok = json.dumps({
        "ok": True,
        "data": {"job_id": "job-1", "trial_path": ".msryzen/integrations/demo-tool/trial-1.json"},
        "next": "verification passed",
    })

    responses_replace = [
        AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "python3 lint_pack.py"}}]),
        AIMessage(content="", tool_calls=[{"id": "b2", "name": "bash", "args": {"commands": "python3 lint_pack.py"}}]),
        AIMessage(content="", tool_calls=[{"id": "b3", "name": "bash", "args": {"commands": "ls example/"}}]),
        AIMessage(
            content="",
            tool_calls=[{"id": "b4", "name": "bash", "args": {"commands": "python3 trial_report.py"}}],
        ),
        _submit_tc("needs_user", note="latest lint errors remain"),
    ]
    outputs_a = [
        f"{lint_err_1}\n[Command failed with exit code 1]",
        f"{lint_err_2}\n[Command failed with exit code 1]",
        "sample.tsv\n[Command succeeded with exit code 0]",
        f"{trial_ok}\n[Command succeeded with exit code 0]",
    ]
    _, task_a, _, _, _ = _setup_task(
        tmp_path / "replace", monkeypatch, responses_replace, bash_handler=lambda _cmd: outputs_a.pop(0),
    )
    res_a = json.loads(
        await task_a.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-lw-replace"}},
        )
    )
    assert res_a["data"]["lint_warnings"] == ["PROBE_TEXT_COPIED", "MODE_SWITCH_EXPOSED"]

    responses_clear = [
        AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "python3 lint_pack.py"}}]),
        AIMessage(content="", tool_calls=[{"id": "b2", "name": "bash", "args": {"commands": "python3 lint_pack.py"}}]),
        _submit_tc("needs_user", note="lint clean now"),
    ]
    outputs_b = [
        f"{lint_err_1}\n[Command failed with exit code 1]",
        f"{lint_clean}\n[Command succeeded with exit code 0]",
    ]
    _, task_b, _, _, _ = _setup_task(
        tmp_path / "clear", monkeypatch, responses_clear, bash_handler=lambda _cmd: outputs_b.pop(0),
    )
    res_b = json.loads(
        await task_b.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-lw-clear"}},
        )
    )
    assert res_b["data"]["lint_warnings"] == []


def test_lint_warnings_regex_fallback_replaces_and_clears_on_clean_json(tmp_path: Path) -> None:
    """Unparseable lint output falls back to regex replacement and still clears on clean JSON."""
    tracker = task_integrate.IntegrationTracker(
        ws_real=tmp_path,
        draft_dir=tmp_path / ".msryzen" / "toolpacks" / "demo-tool",
        integ_dir=tmp_path / ".msryzen" / "integrations" / "demo-tool",
    )
    task_integrate._collect_lint_warnings('truncated {"code": "DRAFT_PLACEHOLDER_LEFT"', tracker)
    assert tracker.lint_warnings == ["DRAFT_PLACEHOLDER_LEFT"]
    task_integrate._collect_lint_warnings('truncated {"code": "PROBE_TEXT_COPIED"', tracker)
    assert tracker.lint_warnings == ["PROBE_TEXT_COPIED"]
    task_integrate._collect_lint_warnings(f"{_lint_envelope_json()}\n[Command succeeded with exit code 0]", tracker)
    assert tracker.lint_warnings == []


@pytest.mark.asyncio
async def test_non_lint_bash_output_does_not_clear_or_pollute_lint_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-lint bash commands never clear existing lint codes or inject regex codes."""
    from tests.agent.test_subagent_integrate import _setup_task, _submit_tc

    lint_err = _lint_envelope_json(errors=["DRAFT_PLACEHOLDER_LEFT"])
    non_lint_cmds = [
        "ls example/",
        'python3 -c \'print("{\\"errors\\":[]}")\'',
        "cat /opt/skills/tool-integration/scripts/lint_pack.py",
        "echo lint_pack.py",
        "python3 trial_report.py",
    ]
    responses_keep = [
        AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "python3 lint_pack.py"}}]),
        *[
            AIMessage(content="", tool_calls=[{"id": f"n{i}", "name": "bash", "args": {"commands": cmd}}])
            for i, cmd in enumerate(non_lint_cmds, start=1)
        ],
        _submit_tc("needs_user", note="non-lint output must not clear lint error"),
    ]
    outputs_keep = [
        f"{lint_err}\n[Command failed with exit code 1]",
        '{"errors": [], "warnings": []}\n[Command succeeded with exit code 0]',
        '{"errors": []}\n[Command succeeded with exit code 0]',
        '{"data": {"errors": [], "warnings": []}}\n[Command succeeded with exit code 0]',
        '{"errors": []}\n[Command succeeded with exit code 0]',
        'line 1\n{"code": "FAKE_TRIAL_CODE"}\n[Command succeeded with exit code 0]',
    ]
    _, task_keep, _, _, _ = _setup_task(
        tmp_path / "keep", monkeypatch, responses_keep, bash_handler=lambda _cmd: outputs_keep.pop(0),
    )
    res_keep = json.loads(
        await task_keep.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-nonlint-keep"}},
        )
    )
    assert res_keep["data"]["lint_warnings"] == ["DRAFT_PLACEHOLDER_LEFT"]

    code_cmd = 'python3 -c \'print("{\\"code\\":\\"X\\"}")\''
    responses_empty = [
        AIMessage(content="", tool_calls=[{"id": "e1", "name": "bash", "args": {"commands": code_cmd}}]),
        AIMessage(
            content="",
            tool_calls=[{"id": "e2", "name": "bash", "args": {"commands": "cat log.txt"}}],
        ),
        _submit_tc("needs_user", note="no lint run"),
    ]
    outputs_empty = [
        'header\n{"code": "X"}\n[Command succeeded with exit code 0]',
        'detail\n{"code": "Y"}\n[Command succeeded with exit code 0]',
    ]
    _, task_empty, _, _, _ = _setup_task(
        tmp_path / "empty", monkeypatch, responses_empty, bash_handler=lambda _cmd: outputs_empty.pop(0),
    )
    res_empty = json.loads(
        await task_empty.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-nonlint-empty"}},
        )
    )
    assert res_empty["data"]["lint_warnings"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("error_code", ["MANIFEST_NOT_FOUND", "MANIFEST_UNREADABLE", "TIMEOUT"])
async def test_lint_pack_fatal_error_records_code_and_does_not_clear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_code: str,
) -> None:
    """Fatal lint_pack failures (MANIFEST_NOT_FOUND, MANIFEST_UNREADABLE, etc.) record their error_code."""
    from tests.agent.test_subagent_integrate import _setup_task, _submit_tc

    lint_err = _lint_envelope_json(errors=["DRAFT_PLACEHOLDER_LEFT"])
    fatal_env = json.dumps({
        "ok": False,
        "error_code": error_code,
        "message": f"failed with {error_code}",
        "next_step": "fix manifest",
        "field": "pack_dir",
    })
    responses = [
        AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "python3 lint_pack.py"}}]),
        AIMessage(
            content="",
            tool_calls=[{
                "id": "b2",
                "name": "bash",
                "args": {"commands": "python3 -B /tmp/scripts/lint_pack.py .msryzen/toolpacks/demo-tool"},
            }],
        ),
        _submit_tc("needs_user", note="lint itself failed"),
    ]
    outputs = [
        f"{lint_err}\n[Command failed with exit code 1]",
        f"{fatal_env}\n[Command failed with exit code 1]",
    ]
    _, task_tool, _, _, _ = _setup_task(
        tmp_path, monkeypatch, responses, bash_handler=lambda _cmd: outputs.pop(0),
    )
    res = json.loads(
        await task_tool.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": f"t-fatal-{error_code}"}},
        )
    )
    assert res["data"]["lint_warnings"] == [error_code]


@pytest.mark.asyncio
async def test_lint_warnings_multiline_json_with_bash_trailer_parses_and_clears(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiline lint JSON with trailing bash status lines parses cleanly and clears old codes."""
    from tests.agent.test_subagent_integrate import _setup_task, _submit_tc

    multiline_err = json.dumps(json.loads(_lint_envelope_json(errors=["PROBE_TEXT_COPIED"])), indent=2)
    multiline_clean = json.dumps(json.loads(_lint_envelope_json()), indent=2)

    responses_clear = [
        AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "python3 lint_pack.py"}}]),
        AIMessage(
            content="",
            tool_calls=[{
                "id": "b2",
                "name": "bash",
                "args": {"commands": "cd ./.msryzen && python3 /tmp/scripts/lint_pack.py ./toolpacks/demo-tool"},
            }],
        ),
        _submit_tc("needs_user", note="clean multiline"),
    ]
    outputs_clear = [
        f"{multiline_err}\n[Command failed with exit code 1]",
        f"{multiline_clean}\n[Command succeeded with exit code 0]\n[Permission rules: python3 -> skill(allow)]",
    ]
    _, task_clear, _, _, _ = _setup_task(
        tmp_path / "clear", monkeypatch, responses_clear, bash_handler=lambda _cmd: outputs_clear.pop(0),
    )
    res_clear = json.loads(
        await task_clear.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-ml-clear"}},
        )
    )
    assert res_clear["data"]["lint_warnings"] == []

    responses_err = [
        AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "python3 lint_pack.py"}}]),
        _submit_tc("needs_user", note="multiline error"),
    ]
    outputs_err = [f"notice: checking\n{multiline_err}\n[Command failed with exit code 1]"]
    _, task_err, _, _, _ = _setup_task(
        tmp_path / "err", monkeypatch, responses_err, bash_handler=lambda _cmd: outputs_err.pop(0),
    )
    res_err = json.loads(
        await task_err.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-ml-err"}},
        )
    )
    assert res_err["data"]["lint_warnings"] == ["PROBE_TEXT_COPIED"]

    tracker = task_integrate.IntegrationTracker(
        ws_real=tmp_path,
        draft_dir=tmp_path / ".msryzen" / "toolpacks" / "demo-tool",
        integ_dir=tmp_path / ".msryzen" / "integrations" / "demo-tool",
    )
    task_integrate._collect_lint_warnings(
        '{\n  "ok": false,\n  "data": {\n    "errors": [{"code": "DRAFT_PLACEHOLDER_LEFT"}],\n    "warnings": [',
        tracker,
    )
    assert tracker.lint_warnings == ["DRAFT_PLACEHOLDER_LEFT"]
    task_integrate._collect_lint_warnings(
        json.dumps({"ok": True, "exit_code": 0, "stdout": f"{multiline_clean}\n[Command succeeded with exit code 0]"}),
        tracker,
    )
    assert tracker.lint_warnings == []


@pytest.mark.asyncio
async def test_partial_budget_without_tool_yaml_or_check_returns_resume_guidance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial/budget receipts with missing pack manifests or unpassed check guide parent to resume integrate_tool."""
    from tests.agent.test_subagent_integrate import _check_tc, _real_check_envelope, _setup_task, _submit_tc

    assert task_integrate.PROFILES["integrate_tool"].max_iterations == 50

    short_prof = task_integrate.SubagentProfile(
        name="integrate_tool", max_iterations=2, wall_clock_s=1800.0, max_checks=6, max_summary_chars=4000,
    )
    responses_budget = [
        AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "echo probe"}}]),
        AIMessage(content="", tool_calls=[{"id": "b2", "name": "bash", "args": {"commands": "echo probe2"}}]),
    ]
    _, task_budget, _, _, _ = _setup_task(tmp_path / "budget", monkeypatch, responses_budget)
    with monkeypatch.context() as mp:
        mp.setitem(task_integrate.PROFILES, "integrate_tool", short_prof)
        args = {"instruction": "Integrate demo", "profile": "integrate_tool", "tool_name": "demo-tool"}
        res_budget = json.loads(await task_budget.ainvoke(args, config={"configurable": {"thread_id": "t-b-res"}}))
    assert res_budget["ok"] is True and res_budget["data"]["status"] == "partial"
    assert res_budget["data"]["stopped_by"] == "budget"
    _assert_receipt_raw_read_guard(res_budget)
    nxt_low = res_budget["data"]["next"].lower()
    assert "resume" in nxt_low and "integrate_tool" in nxt_low and "suite.yml" in nxt_low
    assert "bash" in nxt_low and "register_toolpack" in nxt_low
    acts = res_budget["data"]["parent_actions"]
    assert acts and "integrate_tool" in acts[0]["detail"]

    write_suite = AIMessage(content="", tool_calls=[{"id": "w1", "name": "write_file", "args": {
        "file_path": ".msryzen/toolpacks/demo-tool/1.0/suite.yml",
        "text": "pack_schema: 1\nid: demo-tool\nversion: '1.0'\n",
    }}])
    write_meta = AIMessage(content="", tool_calls=[{"id": "w1b", "name": "write_file", "args": {
        "file_path": ".msryzen/toolpacks/demo-tool/1.0/tools/demo-tool/meta.yml", "text": "id: demo-tool\n",
    }}])
    responses_unready = [
        write_suite, write_meta, AIMessage(content="", tool_calls=[_check_tc()]), AIMessage(content="stop"),
    ]
    _, task_unready, _, _, _ = _setup_task(
        tmp_path / "unready", monkeypatch, responses_unready,
        check_handler=lambda _p, _a, _r: _real_check_envelope(ready=False, missing=["example"]),
    )
    res_unready = json.loads(await task_unready.ainvoke(args, config={"configurable": {"thread_id": "t-u-res"}}))
    assert res_unready["data"]["status"] == "partial"
    assert "resume" in res_unready["data"]["next"].lower() and "integrate_tool" in res_unready["data"]["next"]

    responses_ready = [
        write_suite, write_meta, AIMessage(content="", tool_calls=[_check_tc()]), _submit_tc("ready_to_register"),
    ]
    _, task_ready, _, _, _ = _setup_task(tmp_path / "ready", monkeypatch, responses_ready)
    res_ready = json.loads(await task_ready.ainvoke(args, config={"configurable": {"thread_id": "t-r-res"}}))
    assert res_ready["data"]["status"] == "ready_to_register"
    assert "resume via task" not in res_ready["data"]["next"].lower()
    assert res_ready["data"]["parent_actions"] == []


@pytest.mark.asyncio
async def test_partial_with_tool_yaml_and_no_check_omits_after_edits_wording(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resume guidance omits 'after edits' when check never ran or failed without post-check edits."""
    from tests.agent.test_subagent_integrate import _check_tc, _real_check_envelope, _setup_task

    args = {"instruction": "Integrate demo", "profile": "integrate_tool", "tool_name": "demo-tool"}
    write_suite = AIMessage(content="", tool_calls=[{"id": "w1", "name": "write_file", "args": {
        "file_path": ".msryzen/toolpacks/demo-tool/1.0/suite.yml",
        "text": "pack_schema: 1\nid: demo-tool\nversion: '1.0'\n",
    }}])
    write_meta = AIMessage(content="", tool_calls=[{"id": "w1b", "name": "write_file", "args": {
        "file_path": ".msryzen/toolpacks/demo-tool/1.0/tools/demo-tool/meta.yml", "text": "id: demo-tool\n",
    }}])

    _, task_no_check, _, _, _ = _setup_task(
        tmp_path / "no_check", monkeypatch, [write_suite, write_meta, AIMessage(content="paused without check")],
    )
    res_no_check = json.loads(await task_no_check.ainvoke(args, config={"configurable": {"thread_id": "t-nc"}}))
    assert res_no_check["data"]["status"] == "partial"
    assert res_no_check["data"]["check"] is None
    nxt_no_check = res_no_check["data"]["next"].lower()
    assert "after edits" not in nxt_no_check
    assert "check" in nxt_no_check and "resume" in nxt_no_check

    _, task_failed_check, _, _, _ = _setup_task(
        tmp_path / "failed_check", monkeypatch,
        [write_suite, write_meta, AIMessage(content="", tool_calls=[_check_tc()])],
        check_handler=lambda _p, _a, _r: _real_check_envelope(ready=False, missing=["example"]),
    )
    short_prof = task_integrate.SubagentProfile(
        name="integrate_tool", max_iterations=3, wall_clock_s=1800.0, max_checks=6, max_summary_chars=4000,
    )
    with monkeypatch.context() as mp:
        mp.setitem(task_integrate.PROFILES, "integrate_tool", short_prof)
        res_fail = json.loads(await task_failed_check.ainvoke(args, config={"configurable": {"thread_id": "t-fc"}}))
    assert res_fail["data"]["status"] == "partial"
    assert "after edits" not in res_fail["data"]["next"].lower()

    edit_after = AIMessage(content="", tool_calls=[{"id": "w2", "name": "write_file", "args": {
        "file_path": ".msryzen/toolpacks/demo-tool/extra.txt", "text": "v2",
    }}])
    _, task_edited, _, _, _ = _setup_task(
        tmp_path / "edited", monkeypatch,
        [write_suite, write_meta, AIMessage(content="", tool_calls=[_check_tc()]), edit_after],
    )
    short_prof_4 = task_integrate.SubagentProfile(
        name="integrate_tool", max_iterations=4, wall_clock_s=1800.0, max_checks=6, max_summary_chars=4000,
    )
    with monkeypatch.context() as mp:
        mp.setitem(task_integrate.PROFILES, "integrate_tool", short_prof_4)
        res_edited = json.loads(await task_edited.ainvoke(args, config={"configurable": {"thread_id": "t-ed"}}))
    assert res_edited["data"]["status"] == "partial"
    assert "after edits" in res_edited["data"]["next"].lower()
