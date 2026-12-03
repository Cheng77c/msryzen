"""P0-6a T5-T8: edit_workflow writes against the version it read and replays.

A "race" is injected by wrapping ``store.save_graph_doc``: before the agent's
first write goes through, somebody else (the user, in another window) writes the
document. Only the tool entry point and ``JobStore`` are used, so on the old code
these fail on the assertion, not on a missing name.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Awaitable, Callable

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact

TID = "t-cas"
CFG = {"configurable": {"thread_id": TID}}
CLOSED = "2026-10-03T08:00:00+00:00"


class _FakeService:
    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        # The product asks ToolService.locate for availability (tool_status).
        return "/bin/true", None


@pytest_asyncio.fixture
async def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentAdapter:  # type: ignore[misc]
    # save_template writes under the templates root: keep it out of the repo.
    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path / "tpl"))
    store = await make_job_store(tmp_path)
    jm = JobManager(service=_FakeService(), workspace_root=tmp_path,
                    store=store, lineage_store=LineageStore())
    yield AgentAdapter(jm, _FakeService(), tmp_path)
    await store.close()


async def _edit(adapter: AgentAdapter, ops: list[dict], **extra: Any) -> dict:
    tool = next(t for t in build_agent_tools(adapter) if t.name == "edit_workflow")
    return json.loads(await tool.ainvoke({"ops": ops, **extra}, CFG))


async def _doc(adapter: AgentAdapter) -> dict:
    return await adapter._jm._store.get_graph_doc(TID)


def _race_once(adapter: AgentAdapter, mutate: Callable[[dict], None]) -> list[str]:
    """Before the agent's FIRST ``save_graph_doc`` lands, apply ``mutate`` to the
    stored document and write it (the user's save). Returns an event log."""
    store = adapter._jm._store
    real = store.save_graph_doc
    log: list[str] = []
    state = {"raced": False}

    async def wrapped(thread_id: str, doc: dict, **kw: Any):
        if not state["raced"]:
            state["raced"] = True
            current = await store.get_graph_doc(thread_id)
            mutate(current)
            await real(thread_id, current)          # the user's write: no base_version
            log.append("user-write")
        log.append(f"agent-write base={kw.get('base_version')}")
        try:
            out = await real(thread_id, doc, **kw)
        except Exception as exc:
            log.append(f"agent-write failed {type(exc).__name__}")
            raise
        log.append("agent-write ok")
        return out

    store.save_graph_doc = wrapped  # type: ignore[method-assign]
    return log


def _user_tab(tab_id: str = "tab-user", **extra: Any) -> dict:
    return {"tab_id": tab_id, "panel": "bottom-up", "title": "Mine", "origin": "user",
            "steps": [{"step_id": "keep", "tool": "msconvert", "params": {}}],
            "edges": [], "positions": {}, "runs": [], "selection": [], **extra}


async def _seed_user_tab(adapter: AgentAdapter, **extra: Any) -> None:
    doc = {"schema_version": 3, "active_tab_id": "tab-user",
           "panel_active": {"top-down": None, "bottom-up": "tab-user"},
           "tabs": [_user_tab(**extra)], "updated_at": "2026-10-03T00:00:00+00:00"}
    await adapter._jm._store.save_graph_doc(TID, doc)


@pytest.mark.asyncio
async def test_t5_a_tab_the_user_creates_during_the_write_survives(adapter: AgentAdapter) -> None:
    """N2: the agent read the document, planned, and wrote it whole; a tab the user
    created in between was deleted by that write."""
    await _seed_user_tab(adapter)
    log = _race_once(adapter, lambda d: d["tabs"].append(_user_tab("tab-new")))

    env = await _edit(adapter, [{"op": "add_step", "step_id": "c", "tool": "msconvert"}])

    assert env["ok"] is True, env
    doc = await _doc(adapter)
    ids = {t["tab_id"] for t in doc["tabs"]}
    assert "tab-new" in ids and "tab-user" in ids, (ids, log)
    agent_tab = next(t for t in doc["tabs"] if t["tab_id"] == env["data"]["tab_id"])
    assert [s["step_id"] for s in agent_tab["steps"]] == ["c"]
    # P5-W3: the premise is the target tab alone, so a new tab elsewhere is no conflict
    assert not any(e.startswith("agent-write failed") for e in log), log
    assert sum(e == "agent-write ok" for e in log) == 1, log


async def _seed_completed_step(
    adapter: AgentAdapter, tab_id: str, step_id: str, *, params: dict[str, Any] | None = None,
) -> None:
    store = adapter._jm._store
    await seed_thread(store, TID, adapter._workspace_root)
    await store.ensure_lineage_root(f"root-{step_id}", "/data/a.raw", thread_id=TID)
    await store.insert_node(NodeFact(
        node_id=f"node-{step_id}", root_id=f"root-{step_id}", parent_node_id=None,
        job_group_id=f"grp-{step_id}", tool="msconvert", status="COMPLETED",
        params=dict(params or {}),
        output_files=("/out/a.mzML",), finished_at="2026-11-26T00:00:00Z",
        metadata={
            "workflow_step_id": step_id, "tab_id": tab_id, "panel": "bottom-up",
            "execution": {"facts": {"spectra": {"count": 10}}},
        },
    ))


@pytest.mark.asyncio
async def test_t6_save_template_runs_once_and_only_after_the_document_is_written(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from topdown_agent.runtime.presets import store as presets_store

    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    await _seed_user_tab(adapter)
    await _seed_completed_step(adapter, "tab-user", "keep")
    log = _race_once(adapter, lambda d: d["tabs"].append(_user_tab("tab-new")))
    real_issue = presets_store.issue_preset
    calls: list[str] = []

    def counting_issue(*a: Any, **k: Any):
        calls.append(log[-1] if log else "before-any-write")
        return real_issue(*a, **k)

    monkeypatch.setattr(presets_store, "issue_preset", counting_issue)

    env = await _edit(adapter, [
        {"op": "save_template", "template_id": "t6-chain"},
    ], tab_id="tab-user", title="T6")

    assert env["ok"] is True, env
    assert len(calls) == 1, calls
    assert calls[0] == "agent-write ok", (calls, log)
    record = next(a for a in env["data"]["applied"] if a["op"] == "save_template")
    assert record["path"] and Path(record["path"]).exists()


@pytest.mark.asyncio
async def test_t6c_save_template_after_set_params_is_refused(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1: modifying step params after a completed run invalidates workflow evidence."""
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    await _seed_user_tab(adapter)
    await _seed_completed_step(adapter, "tab-user", "keep")
    before = await _doc(adapter)
    env = await _edit(adapter, [
        {"op": "set_params", "step_id": "keep", "params": {"precision": 32}},
        {"op": "save_template", "template_id": "t6c-modified"},
    ], tab_id="tab-user")
    assert env["ok"] is False and env["error_code"] == "INVALID_OP", env
    assert "EVIDENCE_NOT_ELIGIBLE" in env["message"]
    assert await _doc(adapter) == before


@pytest.mark.asyncio
async def test_t6b_a_template_that_would_be_refused_leaves_the_document_alone(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All or nothing survives moving save_template behind the write: an id that
    already exists is refused while planning."""
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    await _seed_user_tab(adapter)
    await _seed_completed_step(adapter, "tab-user", "keep")
    first = await _edit(adapter, [{"op": "save_template", "template_id": "t6b"}], tab_id="tab-user")
    assert first["ok"] is True, first
    before = await _doc(adapter)
    env = await _edit(adapter, [{"op": "add_step", "step_id": "d", "tool": "msconvert"},
                                {"op": "save_template", "template_id": "t6b"}], tab_id="tab-user")
    assert env["ok"] is False and env["error_code"] == "INVALID_OP", env
    assert await _doc(adapter) == before


@pytest.mark.asyncio
async def test_t7_a_replay_that_no_longer_holds_is_invalid_op_with_the_current_doc(
    adapter: AgentAdapter,
) -> None:
    await _seed_user_tab(adapter)

    def user_closes_the_tab(d: dict) -> None:
        next(t for t in d["tabs"] if t["tab_id"] == "tab-user")["closed_at"] = CLOSED

    _race_once(adapter, user_closes_the_tab)
    env = await _edit(adapter, [{"op": "add_step", "step_id": "z", "tool": "msconvert"}],
                      tab_id="tab-user")

    assert env["ok"] is False and env["error_code"] == "INVALID_OP", env
    assert env["data"]["replayed"] is True
    assert env["data"]["current_doc"]["tabs"] == []          # the closed tab is not listed
    doc = await _doc(adapter)
    assert next(t for t in doc["tabs"] if t["tab_id"] == "tab-user")["closed_at"] == CLOSED
    assert [s["step_id"] for s in next(
        t for t in doc["tabs"] if t["tab_id"] == "tab-user")["steps"]] == ["keep"]


@pytest.mark.asyncio
async def test_t7b_a_step_the_user_deleted_makes_the_replay_invalid(adapter: AgentAdapter) -> None:
    await _seed_user_tab(adapter)

    def user_deletes_the_step(d: dict) -> None:
        next(t for t in d["tabs"] if t["tab_id"] == "tab-user")["steps"] = []

    _race_once(adapter, user_deletes_the_step)
    env = await _edit(adapter, [{"op": "set_params", "step_id": "keep", "params": {"a": 1}}],
                      tab_id="tab-user")
    assert env["ok"] is False and env["error_code"] == "INVALID_OP", env
    assert env["data"]["current_doc"]["tabs"][0]["steps"] == []


@pytest.mark.asyncio
async def test_t7c_a_closed_tab_cannot_be_edited_and_is_not_the_working_tab(
    adapter: AgentAdapter,
) -> None:
    await _seed_user_tab(adapter, closed_at=CLOSED)
    env = await _edit(adapter, [{"op": "add_step", "step_id": "z", "tool": "msconvert"}],
                      tab_id="tab-user")
    assert env["ok"] is False and env["error_code"] == "INVALID_OP", env

    doc = await _doc(adapter)
    doc["agent_tab_id"] = "tab-user"                # the remembered working tab got closed
    doc["tabs"][0]["origin"] = "agent"
    await adapter._jm._store.save_graph_doc(TID, doc)
    ok = await _edit(adapter, [{"op": "add_step", "step_id": "z", "tool": "msconvert"}])
    assert ok["ok"] is True and ok["data"]["tab_id"] != "tab-user", ok
    closed = next(t for t in (await _doc(adapter))["tabs"] if t["tab_id"] == "tab-user")
    assert closed["closed_at"] == CLOSED and [s["step_id"] for s in closed["steps"]] == ["keep"]


@pytest.mark.asyncio
async def test_a_replay_under_an_approval_that_does_not_cover_it_is_refused(
    adapter: AgentAdapter,
) -> None:
    """remove_step is gated. If, while it is applied, a step the approval never saw
    appears on the tab, replaying would run under the old approval: refuse."""
    await _seed_user_tab(adapter)
    seen = await _edit(adapter, [{"op": "add_step", "step_id": "gone", "tool": "msconvert"}],
                       tab_id="tab-user")
    assert seen["ok"] is True, seen

    def user_adds_a_step(d: dict) -> None:
        next(t for t in d["tabs"] if t["tab_id"] == "tab-user")["steps"].append(
            {"step_id": "surprise", "tool": "topfd", "params": {}})

    _race_once(adapter, user_adds_a_step)
    env = await _edit(adapter, [{"op": "remove_step", "step_id": "gone"}], tab_id="tab-user")

    assert env["ok"] is False and env["error_code"] == "REAPPROVAL_REQUIRED", env
    doc = await _doc(adapter)
    assert "gone" in [s["step_id"] for s in next(
        t for t in doc["tabs"] if t["tab_id"] == "tab-user")["steps"]]   # nothing was written


@pytest.mark.asyncio
async def test_a_replay_that_adds_nothing_keeps_the_original_approval(adapter: AgentAdapter) -> None:
    await _seed_user_tab(adapter)
    await _edit(adapter, [{"op": "add_step", "step_id": "gone", "tool": "msconvert"}],
                tab_id="tab-user")
    _race_once(adapter, lambda d: d["tabs"].append(_user_tab("tab-other")))
    env = await _edit(adapter, [{"op": "remove_step", "step_id": "gone"}], tab_id="tab-user")
    assert env["ok"] is True, env
    assert "tab-other" in {t["tab_id"] for t in (await _doc(adapter))["tabs"]}


@pytest.mark.asyncio
async def test_t8_an_edit_without_a_tab_id_does_not_move_the_users_active_tab(
    adapter: AgentAdapter,
) -> None:
    """N6: opening the agent's working tab also switched the document's
    active_tab_id and the panel's active tab to it."""
    await _seed_user_tab(adapter)
    before = await _doc(adapter)

    env = await _edit(adapter, [{"op": "add_step", "step_id": "c", "tool": "msconvert"}])

    assert env["ok"] is True, env
    doc = await _doc(adapter)
    assert doc["active_tab_id"] == before["active_tab_id"] == "tab-user"
    assert doc["panel_active"] == before["panel_active"]
    assert doc["agent_tab_id"] == env["data"]["tab_id"] != "tab-user"   # still recorded there


@pytest.mark.asyncio
async def test_a_document_that_keeps_moving_gives_up_with_a_retryable_error(
    adapter: AgentAdapter,
) -> None:
    store = adapter._jm._store
    real = store.save_graph_doc

    async def always_loses(thread_id: str, doc: dict, **kw: Any):
        cur = await store.get_graph_doc(thread_id)
        if cur is not None:
            next(t for t in cur["tabs"] if t["tab_id"] == "tab-user")["title"] += "!"
            await real(thread_id, cur)              # somebody changes the target tab every time
        return await real(thread_id, doc, **kw)

    await _seed_user_tab(adapter)
    store.save_graph_doc = always_loses  # type: ignore[method-assign]
    env = await _edit(adapter, [{"op": "add_step", "step_id": "c", "tool": "msconvert"}], tab_id="tab-user")
    assert env["ok"] is False and env["error_code"] == "WORKFLOW_BUSY" and env["retryable"], env
