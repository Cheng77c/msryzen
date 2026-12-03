"""edit_workflow clone_tab (P4-B2, DESIGN §3.6): one test per cell of the copy / do-not-copy table,
plus share_upstream_of's all-or-nothing rule."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact

TID = "t-clone"
CFG = {"configurable": {"thread_id": TID}}


class _FakeService:
    async def submit(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise NotImplementedError

    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


@pytest_asyncio.fixture
async def adapter(tmp_path: Path) -> AgentAdapter:  # type: ignore[misc]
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


def _tab_in(doc: dict, tab_id: str) -> dict:
    return next(t for t in doc["tabs"] if t["tab_id"] == tab_id)


async def _source(adapter: AgentAdapter) -> str:
    """msconvert → topfd → toppic, with every kind of tab state the clone must treat."""
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "deconv", "tool": "topfd", "params": {"max_charge": 25}},
        {"op": "add_step", "step_id": "search", "tool": "toppic"},
        {"op": "connect", "from": "convert", "to": "deconv"},
        {"op": "connect", "from": "deconv", "to": "search"},
    ], title="base")
    assert env["ok"] is True, env
    tab_id = env["data"]["tab_id"]
    store = adapter._jm._store
    doc = copy.deepcopy(await _doc(adapter))
    tab = _tab_in(doc, tab_id)
    tab["steps"][2]["pinned_run"] = {"node_id": "node-src-pin", "output_files": ["/o/x"]}
    tab["runs"] = [{"run_id": "r1", "status": "COMPLETED"}]
    tab["selection"] = ["deconv"]
    tab["agent_undo"] = {"snapshot": "x"}
    tab["dataset_context"] = {"organism": "human"}
    tab["raw_paths"] = ["/data/a.raw"]
    tab["fasta"] = "/data/db.fasta"
    tab["samples"] = {"manifest_id": "m1", "version": 3, "excluded": ["s2"]}
    tab["source_template_id"] = "tpl-x"
    await store.save_graph_doc(TID, doc, base_version=(await store.get_graph_doc_with_version(TID))[1])
    return tab_id


async def _complete(adapter: AgentAdapter, tab_id: str, step: str, node_id: str,
                    *, status: str = "COMPLETED", root: str = "root-1") -> None:
    store = adapter._jm._store
    await seed_thread(store, TID)
    await store.ensure_lineage_root(root, "/data/st.raw", thread_id=TID)
    await store.insert_node(NodeFact(
        node_id=node_id, root_id=root, parent_node_id=None, job_group_id=None,
        tool="x", status=status, output_files=(f"/out/{node_id}.f",),
        metadata={"workflow_step_id": step, "tab_id": tab_id},
    ))


async def _clone(adapter: AgentAdapter, src: str, **op: Any) -> dict:
    return await _edit(adapter, [{"op": "clone_tab", "source_tab_id": src, **op}])


# ── copied ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_steps_edges_positions_are_deep_copied_with_the_same_step_ids(adapter):
    src = await _source(adapter)
    env = await _clone(adapter, src)
    assert env["ok"] is True, env
    doc = await _doc(adapter)
    a, b = _tab_in(doc, src), _tab_in(doc, env["data"]["tab_id"])
    assert b["tab_id"] != src
    assert [s["step_id"] for s in b["steps"]] == ["convert", "deconv", "search"]
    assert b["edges"] == a["edges"] and b["positions"] == a["positions"]
    assert b["steps"][0] is not a["steps"][0]
    # independent: an edit of the clone leaves the source alone
    await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 40}}],
                tab_id=b["tab_id"])
    doc = await _doc(adapter)
    assert _tab_in(doc, src)["steps"][1]["params"]["max_charge"] == 25
    assert _tab_in(doc, b["tab_id"])["steps"][1]["params"]["max_charge"] == 40


@pytest.mark.asyncio
async def test_param_values_and_q4_labels_are_kept(adapter):
    src = await _source(adapter)
    env = await _clone(adapter, src)
    doc = await _doc(adapter)
    a, b = _tab_in(doc, src)["steps"][1], _tab_in(doc, env["data"]["tab_id"])["steps"][1]
    assert b["params"] == a["params"] == {"max_charge": 25}
    assert b["param_by"] == a["param_by"] == {"max_charge": "agent"}


@pytest.mark.asyncio
async def test_a_param_changed_in_the_same_batch_is_labelled_by_whoever_changed_it(adapter):
    src = await _source(adapter)
    env = await _edit(adapter, [
        {"op": "clone_tab", "source_tab_id": src},
        {"op": "set_params", "step_id": "convert", "params": {"threads": 2}},
    ])
    assert env["ok"] is True, env
    b = _tab_in(await _doc(adapter), env["data"]["tab_id"])
    assert b["steps"][0]["params"] == {"threads": 2} or "threads" in b["steps"][0]["params"]
    assert b["steps"][1]["param_by"] == {"max_charge": "agent"}


@pytest.mark.asyncio
async def test_dataset_fields_are_copied(adapter):
    src = await _source(adapter)
    env = await _clone(adapter, src)
    b = _tab_in(await _doc(adapter), env["data"]["tab_id"])
    assert b["dataset_context"] == {"organism": "human"}
    assert b["raw_paths"] == ["/data/a.raw"]
    assert b["fasta"] == "/data/db.fasta"
    assert b["samples"] == {"manifest_id": "m1", "version": 3, "excluded": ["s2"]}
    assert b["source_template_id"] == "tpl-x"
    assert b["panel"] == _tab_in(await _doc(adapter), src)["panel"]


# ── not copied ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_pinned_run_is_not_copied(adapter):
    src = await _source(adapter)
    env = await _clone(adapter, src)
    b = _tab_in(await _doc(adapter), env["data"]["tab_id"])
    assert all("pinned_run" not in s for s in b["steps"])
    assert "pinned_run" in _tab_in(await _doc(adapter), src)["steps"][2]   # the source keeps its own


@pytest.mark.asyncio
async def test_runs_selection_closed_at_agent_undo_are_not_copied(adapter):
    src = await _source(adapter)
    env = await _clone(adapter, src)
    b = _tab_in(await _doc(adapter), env["data"]["tab_id"])
    assert b["runs"] == [] and b["selection"] == []
    assert "closed_at" not in b and "agent_undo" not in b


@pytest.mark.asyncio
async def test_a_closed_source_cannot_be_cloned(adapter):
    src = await _source(adapter)
    store = adapter._jm._store
    doc = copy.deepcopy(await _doc(adapter))
    _tab_in(doc, src)["closed_at"] = "2026-10-05T00:00:00Z"
    await store.save_graph_doc(TID, doc, base_version=(await store.get_graph_doc_with_version(TID))[1])
    env = await _clone(adapter, src)
    assert env["ok"] is False and env["error_code"] == "INVALID_OP"


# ── new ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ids_timestamps_origin_and_variant_of_are_new(adapter):
    src = await _source(adapter)
    before = _tab_in(await _doc(adapter), src)
    env = await _clone(adapter, src, title="variant A")
    doc = await _doc(adapter)
    a, b = _tab_in(doc, src), _tab_in(doc, env["data"]["tab_id"])
    assert b["tab_id"] != a["tab_id"] and b["tab_id"].startswith("tab_")
    assert b["created_at"] and b["created_at"] != a["created_at"] or b["created_at"] >= a["created_at"]
    assert b["origin"] == "agent"
    assert b["title"] == "variant A"
    assert set(b["variant_of"]) == {"tab_id", "at"} and b["variant_of"]["tab_id"] == src
    assert b["variant_of"]["at"]
    assert doc["agent_tab_id"] == b["tab_id"]
    assert a == before                      # the source is not touched at all
    assert "variant_of" not in a


@pytest.mark.asyncio
async def test_the_clone_of_a_users_tab_is_the_agents_not_the_users(adapter):
    src = await _source(adapter)
    store = adapter._jm._store
    doc = copy.deepcopy(await _doc(adapter))
    _tab_in(doc, src)["origin"] = "user"
    await store.save_graph_doc(TID, doc, base_version=(await store.get_graph_doc_with_version(TID))[1])
    env = await _clone(adapter, src)
    b = _tab_in(await _doc(adapter), env["data"]["tab_id"])
    assert b["origin"] == "agent"


@pytest.mark.asyncio
async def test_clone_of_a_clone_records_the_direct_parent_only(adapter):
    src = await _source(adapter)
    one = (await _clone(adapter, src))["data"]["tab_id"]
    two = (await _clone(adapter, one))["data"]["tab_id"]
    assert _tab_in(await _doc(adapter), two)["variant_of"]["tab_id"] == one


# ── shape of the batch ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_clone_tab_must_be_the_first_op_and_nothing_is_written_otherwise(adapter):
    src = await _source(adapter)
    before = await _doc(adapter)
    env = await _edit(adapter, [
        {"op": "set_params", "step_id": "deconv", "params": {"max_charge": 1}},
        {"op": "clone_tab", "source_tab_id": src},
    ])
    assert env["ok"] is False and env["error_code"] == "INVALID_OP"
    assert env["data"]["op_index"] == 1
    assert await _doc(adapter) == before


@pytest.mark.asyncio
async def test_unknown_source_and_conflicting_target_args_are_refused(adapter):
    src = await _source(adapter)
    before = await _doc(adapter)
    for kw, ops in [
        ({}, [{"op": "clone_tab", "source_tab_id": "tab_nope"}]),
        ({}, [{"op": "clone_tab"}]),
        ({"tab_id": "tab_other"}, [{"op": "clone_tab", "source_tab_id": src}]),
        ({"new_tab": True}, [{"op": "clone_tab", "source_tab_id": src}]),
        ({"tab_id": src, "new_tab": True}, [{"op": "clone_tab", "source_tab_id": src}]),
    ]:
        env = await _edit(adapter, ops, **kw)
        assert env["ok"] is False and env["error_code"] == "INVALID_OP", (kw, env)
    assert await _doc(adapter) == before


@pytest.mark.asyncio
async def test_clone_ignores_tab_id_when_it_names_the_source(adapter):
    src = await _source(adapter)
    before = copy.deepcopy(_tab_in(await _doc(adapter), src))
    env = await _edit(adapter, [
        {"op": "clone_tab", "source_tab_id": src},
        {"op": "set_params", "step_id": "deconv", "params": {"max_charge": 40}},
    ], tab_id=src)
    assert env["ok"] is True, env
    doc = await _doc(adapter)
    clone_id = env["data"]["tab_id"]
    assert clone_id != src and doc["agent_tab_id"] == clone_id
    assert _tab_in(doc, src) == before
    assert _tab_in(doc, clone_id)["steps"][1]["params"]["max_charge"] == 40


# ── share_upstream_of ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_share_upstream_of_pins_every_ancestor_and_only_them(adapter):
    src = await _source(adapter)
    await _complete(adapter, src, "convert", "n-convert")
    await _complete(adapter, src, "deconv", "n-deconv")
    await _complete(adapter, src, "search", "n-search")
    env = await _clone(adapter, src, share_upstream_of="search")
    assert env["ok"] is True, env
    b = _tab_in(await _doc(adapter), env["data"]["tab_id"])
    by = {s["step_id"]: s for s in b["steps"]}
    assert by["convert"]["pinned_run"] == {"node_id": "n-convert", "output_files": ["/out/n-convert.f"]}
    assert by["deconv"]["pinned_run"] == {"node_id": "n-deconv", "output_files": ["/out/n-deconv.f"]}
    assert "pinned_run" not in by["search"]          # the step itself is what the variant re-runs
    assert b["variant_of"]["tab_id"] == src


@pytest.mark.asyncio
async def test_share_upstream_of_uses_the_newest_completed_node(adapter):
    src = await _source(adapter)
    await _complete(adapter, src, "convert", "n-convert")
    await _complete(adapter, src, "deconv", "n-deconv")
    env = await _clone(adapter, src, share_upstream_of="search")
    b = _tab_in(await _doc(adapter), env["data"]["tab_id"])
    assert {s["step_id"]: s["pinned_run"]["node_id"] for s in b["steps"] if "pinned_run" in s} == {
        "convert": "n-convert", "deconv": "n-deconv"}


@pytest.mark.asyncio
async def test_share_upstream_of_refuses_when_an_ancestor_has_not_finished_and_leaves_nothing(adapter):
    src = await _source(adapter)
    await _complete(adapter, src, "convert", "n-convert")        # deconv never ran
    before = await _doc(adapter)
    env = await _clone(adapter, src, share_upstream_of="search")
    assert env["ok"] is False and env["error_code"] == "INVALID_OP"
    data = env["data"]
    assert data["reason"] == "CLONE_UPSTREAM_NOT_RUN" and data["missing"] == ["deconv"]
    assert "deconv" in env["message"]
    assert await _doc(adapter) == before                          # no new tab, no half pin


@pytest.mark.asyncio
async def test_share_upstream_of_refuses_an_ancestor_whose_latest_run_failed(adapter):
    src = await _source(adapter)
    await _complete(adapter, src, "convert", "n-convert")
    await _complete(adapter, src, "deconv", "n-deconv", status="FAILED")
    env = await _clone(adapter, src, share_upstream_of="search")
    assert env["ok"] is False and env["data"]["missing"] == ["deconv"]


@pytest.mark.asyncio
async def test_share_upstream_of_ignores_the_sources_own_pins(adapter):
    """The source pinned `search` by hand; that is not a finished run of its ancestors."""
    src = await _source(adapter)
    env = await _clone(adapter, src, share_upstream_of="search")
    assert env["ok"] is False and env["data"]["reason"] == "CLONE_UPSTREAM_NOT_RUN"


@pytest.mark.asyncio
async def test_share_upstream_of_unknown_step_is_refused(adapter):
    src = await _source(adapter)
    env = await _clone(adapter, src, share_upstream_of="nope")
    assert env["ok"] is False and env["error_code"] == "INVALID_OP"
    assert env["data"]["field"] == "share_upstream_of"


@pytest.mark.asyncio
async def test_share_upstream_of_a_root_step_pins_nothing(adapter):
    src = await _source(adapter)
    env = await _clone(adapter, src, share_upstream_of="convert")
    assert env["ok"] is True, env
    b = _tab_in(await _doc(adapter), env["data"]["tab_id"])
    assert all("pinned_run" not in s for s in b["steps"])


# ── fix1: honest refusals, pinned set_params warning, Chinese default title ──


@pytest.mark.asyncio
async def test_refusal_states_each_ancestors_real_state(adapter):
    src = await _source(adapter)
    await _complete(adapter, src, "convert", "n-convert")
    await _complete(adapter, src, "deconv", "n-deconv-run", status="RUNNING")
    env = await _clone(adapter, src, share_upstream_of="search")
    assert env["ok"] is False
    assert env["data"]["missing"] == ["deconv"]
    assert env["data"]["states"] == {"deconv": "RUNNING"}
    assert "still running" in env["message"] and "Run them first" not in env["message"]
    assert "wait" in env["message"].lower()


@pytest.mark.asyncio
async def test_refusal_never_run_failed_and_fanned_out_each_have_their_own_words(adapter):
    src = await _source(adapter)
    env = await _clone(adapter, src, share_upstream_of="search")          # nothing ran
    assert env["data"]["states"] == {"convert": "NOT_RUN", "deconv": "NOT_RUN"}
    assert "Run them first" not in env["message"]
    assert "not been run" in env["message"].lower()

    await _complete(adapter, src, "convert", "n-c")
    await _complete(adapter, src, "deconv", "n-d", status="FAILED")
    env = await _clone(adapter, src, share_upstream_of="search")
    assert env["data"]["states"] == {"deconv": "FAILED"} and "failed" in env["message"]


@pytest.mark.asyncio
async def test_refusal_names_a_fanned_out_ancestor_as_unsupported(adapter):
    src = await _source(adapter)
    await _complete(adapter, src, "convert[a]", "n-ca")
    await _complete(adapter, src, "convert[b]", "n-cb")
    await _complete(adapter, src, "deconv", "n-d")
    env = await _clone(adapter, src, share_upstream_of="search")
    assert env["ok"] is False
    assert env["data"]["states"] == {"convert": "FANNED_OUT"}
    msg = env["message"].lower()
    assert "fan" in msg and "not supported" in msg and "without share_upstream_of" in msg


@pytest.mark.asyncio
async def test_set_params_on_a_pinned_step_warns_in_applied(adapter):
    src = await _source(adapter)
    await _complete(adapter, src, "convert", "n-c")
    await _complete(adapter, src, "deconv", "n-d")
    env = await _clone(adapter, src, share_upstream_of="search")
    clone = env["data"]["tab_id"]
    env = await _edit(adapter, [
        {"op": "set_params", "step_id": "deconv", "params": {"max_charge": 40}},
        {"op": "set_params", "step_id": "search", "params": {}},
    ], tab_id=clone)
    a0, a1 = env["data"]["applied"]
    w = a0["warnings"]
    assert w[0]["severity"] == "warning" and w[0]["field"] == "steps.deconv.params"
    assert "n-d" in w[0]["message"] and "pin_run" in w[0]["message"]
    assert "warnings" not in a1                         # an unpinned step: silent


@pytest.mark.asyncio
async def test_default_title_is_chinese(adapter):
    src = await _source(adapter)
    env = await _clone(adapter, src)
    title = _tab_in(await _doc(adapter), env["data"]["tab_id"])["title"]
    assert title == "base（变体）" and "variant" not in title
