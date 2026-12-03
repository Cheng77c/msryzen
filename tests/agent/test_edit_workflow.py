"""edit_workflow — ten flat ops on the thread's graph doc (design §13.1, D1 Task 1).

One tool replaces the eleven draft/canvas builders. Each call applies its ops in
order to the v3 graph document, writes the whole document back, and returns the
preflight of what the tab now says — bindings, param overrides, synthetic
dependencies and missing required slots — so the agent never has to ask.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
import yaml
from pydantic import ValidationError

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact
from topdown_agent.workspace import Workspace

TID = "t-edit"
CFG = {"configurable": {"thread_id": TID}}


class _FakeService:
    async def submit(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise NotImplementedError

    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        # Where the program is: always there. The product asks ToolService.locate for
        # availability (service/tool_status.py); a double without it cannot answer.
        return "/bin/true", None


@pytest_asyncio.fixture
async def adapter(tmp_path: Path) -> AgentAdapter:  # type: ignore[misc]
    await seed_thread(store := await make_job_store(tmp_path), TID, tmp_path)
    jm = JobManager(
        service=_FakeService(), workspace_root=tmp_path,
        store=store, lineage_store=LineageStore(),
    )
    yield AgentAdapter(jm, _FakeService(), tmp_path)
    await store.close()


def _tool(adapter: AgentAdapter, name: str = "edit_workflow"):
    matches = [t for t in build_agent_tools(adapter) if t.name == name]
    assert matches, f"tool {name!r} not built"
    return matches[0]


async def _edit(adapter: AgentAdapter, ops: list[dict], tab_id: str | None = None,
                **extra: Any) -> dict:
    args: dict[str, Any] = {"ops": ops, **extra}
    if tab_id is not None:
        args["tab_id"] = tab_id
    return json.loads(await _tool(adapter).ainvoke(args, CFG))


async def _tab(adapter: AgentAdapter, tab_id: str) -> dict:
    doc = await adapter._jm._store.get_graph_doc(TID)
    return next(t for t in doc["tabs"] if t["tab_id"] == tab_id)


async def _two_step_tab(adapter: AgentAdapter) -> str:
    """convert → deconv, the smallest real chain."""
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "deconv", "tool": "topfd"},
        {"op": "connect", "from": "convert", "to": "deconv"},
    ])
    assert env["ok"] is True, env
    return env["data"]["tab_id"]


# ── the ten ops ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_add_step_and_connect_open_a_tab_and_wire_it(adapter: AgentAdapter) -> None:
    tab_id = await _two_step_tab(adapter)
    tab = await _tab(adapter, tab_id)
    assert [s["step_id"] for s in tab["steps"]] == ["convert", "deconv"]
    assert tab["edges"] == [{"from": "convert", "to": "deconv"}]
    # The graph stores what was stated, not the tool's defaults (Q4); the editor shows the defaults.
    assert tab["steps"][1]["tool"] == "topfd"
    assert tab["steps"][1]["params"] == {}


@pytest.mark.asyncio
async def test_a_freshly_built_chain_preflights_clean(adapter: AgentAdapter) -> None:
    """The call that builds a chain must judge it the same way every later call
    does. Tool-spec defaults are tuples on a frozen dataclass and the document
    holds JSON, so without normalising, the first preflight invents
    INVALID_PARAM_VALUE for its own defaults and the agent goes off fixing a
    chain that was never broken."""
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "deconv", "tool": "topfd"},
        {"op": "connect", "from": "convert", "to": "deconv"},
    ])
    assert env["ok"] is True, env
    assert env["data"]["preflight"]["valid"] is True, env["data"]["preflight"]["errors"]

    # …and the stored params are JSON types, so the next call agrees.
    again = await _edit(adapter, [{"op": "set_params", "step_id": "deconv",
                                   "params": {"max_charge": 25}}],
                        env["data"]["tab_id"])
    assert again["data"]["preflight"]["valid"] is True
    params = (await _tab(adapter, env["data"]["tab_id"]))["steps"][0]["params"]
    assert not any(isinstance(v, tuple) for v in params.values())


@pytest.mark.asyncio
async def test_add_step_without_a_step_id_derives_one(adapter: AgentAdapter) -> None:
    env = await _edit(adapter, [
        {"op": "add_step", "tool": "msconvert"},
        {"op": "add_step", "tool": "msconvert"},
    ])
    ids = [s["step_id"] for s in (await _tab(adapter, env["data"]["tab_id"]))["steps"]]
    assert len(ids) == len(set(ids)) == 2


@pytest.mark.asyncio
async def test_set_params_merges_into_the_step(adapter: AgentAdapter) -> None:
    tab_id = await _two_step_tab(adapter)
    before = (await _tab(adapter, tab_id))["steps"][1]["params"]
    env = await _edit(adapter, [
        {"op": "set_params", "step_id": "deconv", "params": {"max_charge": 25}},
    ], tab_id)
    assert env["ok"] is True, env
    after = (await _tab(adapter, tab_id))["steps"][1]["params"]
    assert after["max_charge"] == 25
    # a merge, not a replacement
    assert set(before) <= set(after)


@pytest.mark.asyncio
async def test_disconnect_removes_only_that_edge(adapter: AgentAdapter) -> None:
    tab_id = await _two_step_tab(adapter)
    env = await _edit(adapter, [
        {"op": "disconnect", "from": "convert", "to": "deconv"},
    ], tab_id)
    assert env["ok"] is True, env
    assert (await _tab(adapter, tab_id))["edges"] == []


@pytest.mark.asyncio
async def test_bind_input_writes_a_typed_binding(adapter: AgentAdapter) -> None:
    tab_id = await _two_step_tab(adapter)
    env = await _edit(adapter, [
        {"op": "bind_input", "step_id": "deconv", "role": "spectra",
         "source": "convert.mzML"},
    ], tab_id)
    assert env["ok"] is True, env
    step = (await _tab(adapter, tab_id))["steps"][1]
    assert step["inputs"] == {"spectra": {"from": "convert.mzML"}}


@pytest.mark.asyncio
async def test_remove_step_takes_its_edges_with_it(adapter: AgentAdapter) -> None:
    tab_id = await _two_step_tab(adapter)
    env = await _edit(adapter, [{"op": "remove_step", "step_id": "deconv"}], tab_id)
    assert env["ok"] is True, env
    tab = await _tab(adapter, tab_id)
    assert [s["step_id"] for s in tab["steps"]] == ["convert"]
    assert tab["edges"] == []


@pytest.mark.asyncio
async def test_fork_step_copies_the_step_and_inherits_its_inputs(
    adapter: AgentAdapter,
) -> None:
    """A fork is fed by the same upstream so the two are comparable, and its
    output goes nowhere — it is an alternative to weigh, not a second path."""
    tab_id = await _two_step_tab(adapter)
    await _edit(adapter, [
        {"op": "add_step", "step_id": "search", "tool": "toppic"},
        {"op": "connect", "from": "deconv", "to": "search"},
        {"op": "pin_run", "step_id": "deconv", "node_id": ""},
    ], tab_id)
    env = await _edit(adapter, [
        {"op": "fork_step", "step_id": "deconv", "params": {"max_charge": 40}},
    ], tab_id)
    assert env["ok"] is True, env
    new_id = env["data"]["applied"][0]["step_id"]
    assert new_id != "deconv"
    tab = await _tab(adapter, tab_id)
    fork = next(s for s in tab["steps"] if s["step_id"] == new_id)
    assert fork["tool"] == "topfd"
    assert fork["params"]["max_charge"] == 40
    assert "pinned_run" not in fork
    assert {"from": "convert", "to": new_id} in tab["edges"]
    assert {"from": new_id, "to": "search"} not in tab["edges"]


@pytest.mark.asyncio
async def test_pin_run_records_that_version_and_its_products(
    adapter: AgentAdapter,
) -> None:
    tab_id = await _two_step_tab(adapter)
    store = adapter._jm._store
    await seed_thread(store, TID, adapter._workspace_root)
    await store.ensure_lineage_root("root-1", "/data/st.raw", thread_id=TID)
    await store.insert_node(NodeFact(
        node_id="node-old", root_id="root-1", parent_node_id=None,
        job_group_id=None, tool="topfd", status="COMPLETED",
        output_files=("/out/old_ms2.msalign",),
        metadata={"workflow_step_id": "deconv", "tab_id": tab_id},
    ))

    env = await _edit(adapter, [
        {"op": "pin_run", "step_id": "deconv", "node_id": "node-old"},
    ], tab_id)
    assert env["ok"] is True, env
    step = (await _tab(adapter, tab_id))["steps"][1]
    assert step["pinned_run"] == {
        "node_id": "node-old", "output_files": ["/out/old_ms2.msalign"],
    }

    # …and an empty node_id unpins it again.
    await _edit(adapter, [{"op": "pin_run", "step_id": "deconv", "node_id": ""}], tab_id)
    assert "pinned_run" not in (await _tab(adapter, tab_id))["steps"][1]


@pytest.mark.asyncio
async def test_pin_run_refuses_a_run_that_is_not_this_step(
    adapter: AgentAdapter,
) -> None:
    tab_id = await _two_step_tab(adapter)
    env = await _edit(adapter, [
        {"op": "pin_run", "step_id": "deconv", "node_id": "node-nope"},
    ], tab_id)
    assert env["ok"] is False
    assert "node-nope" in env["message"]


@pytest.mark.asyncio
async def test_load_template_puts_the_whole_workflow_on_the_tab(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wiring a template declares (inputs / map_over) must survive the load —
    rebuilding a template from step names alone is what corrupts it."""
    from topdown_agent.templates.loader import validate as _validate

    tpl = _validate({
        "id": "demo-chain", "label": "Demo", "description": "fixture",
        "schema_version": 1, "metadata": {"raw_types": ["mzML"]},
        "steps": [
            {"step_id": "convert", "tool": "msconvert"},
            {"step_id": "deconv", "tool": "topfd",
             "inputs": {"spectra": {"from": "convert.mzML"}}, "map_over": "convert"},
        ],
        "edges": [{"from": "convert", "to": "deconv"}],
    }, origin="official")
    monkeypatch.setattr(adapter, "_get_workflow_templates", lambda: {"demo-chain": tpl})

    env = await _edit(adapter, [{"op": "load_template", "template_id": "demo-chain"}])
    assert env["ok"] is True, env
    tab = await _tab(adapter, env["data"]["tab_id"])
    assert [s["step_id"] for s in tab["steps"]] == ["convert", "deconv"]
    assert tab["steps"][1]["inputs"] == {"spectra": {"from": "convert.mzML"}}
    assert tab["steps"][1]["map_over"] == "convert"
    assert tab["edges"] == [{"from": "convert", "to": "deconv"}]


@pytest.mark.asyncio
async def test_a_loaded_template_gets_a_position_for_every_step(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P8: load_template wrote `positions = {}`, and the canvas drew every card
    of the template at (0, 0) until someone reset the layout."""
    from topdown_agent.templates.loader import validate as _validate

    tpl = _validate({
        "id": "demo-branch", "label": "Demo", "description": "fixture",
        "schema_version": 1,
        "steps": [
            {"step_id": "convert", "tool": "msconvert"},
            {"step_id": "deconv", "tool": "topfd"},
            {"step_id": "deconv2", "tool": "topfd"},
        ],
        "edges": [{"from": "convert", "to": "deconv"}, {"from": "convert", "to": "deconv2"}],
    }, origin="official")
    monkeypatch.setattr(adapter, "_get_workflow_templates", lambda: {"demo-branch": tpl})

    env = await _edit(adapter, [{"op": "load_template", "template_id": "demo-branch"}])
    assert env["ok"] is True, env
    positions = (await _tab(adapter, env["data"]["tab_id"]))["positions"]

    assert positions == {
        "convert": {"x": 0, "y": 0},
        "deconv": {"x": 330, "y": 0},
        "deconv2": {"x": 330, "y": 148},
    }


@pytest.mark.asyncio
async def test_the_returned_messages_are_english(adapter: AgentAdapter) -> None:
    """B23 / P7: the edit_workflow message reaches the chat in an English session."""
    import re

    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "a", "tool": "msconvert"},
        {"op": "add_step", "step_id": "b", "tool": "topfd"},
    ])
    assert env["message"].startswith(
        f"tab {env['data']['tab_id']}: 2 steps / 0 edges, 2 ops applied; preflight "
    ), env["message"]
    refused = await _edit(adapter, [{"op": "remove_step", "step_id": "ghost"}],
                          env["data"]["tab_id"])
    assert "unknown step 'ghost'" in refused["message"]
    assert not re.search(r"[一-鿿]", env["message"] + refused["message"])


@pytest.mark.asyncio
async def test_load_template_names_the_unknown_id(adapter: AgentAdapter) -> None:
    env = await _edit(adapter, [{"op": "load_template", "template_id": "no-such-tpl"}])
    assert env["ok"] is False
    assert "no-such-tpl" in env["message"]


async def _seed_completed_two_step(
    adapter: AgentAdapter,
    tab_id: str,
    *,
    deconv_status: str = "COMPLETED",
    with_fdr_metric: bool = False,
    deconv_params: dict[str, Any] | None = None,
    suffix: str = "",
) -> None:
    store = adapter._jm._store
    await store.ensure_lineage_root(f"root-tpl{suffix}", "/data/st.raw", thread_id=TID)
    await store.insert_node(NodeFact(
        node_id=f"node-conv{suffix}", root_id=f"root-tpl{suffix}", parent_node_id=None,
        job_group_id=f"grp-tpl{suffix}", tool="msconvert", status="COMPLETED",
        output_files=("/out/st.mzML",), finished_at=f"2026-11-26T00:0{suffix or '0'}:00Z",
        metadata={
            "workflow_step_id": "convert", "tab_id": tab_id, "panel": "bottom-up",
            "execution": {"facts": {"spectra": {"count": 120}}},
        },
    ))
    deconv_meta: dict[str, Any] = {
        "workflow_step_id": "deconv", "tab_id": tab_id, "panel": "bottom-up",
        "execution": {"facts": {"features": {"count": 48}}},
    }
    if with_fdr_metric:
        deconv_meta["analysis"] = {
            "metrics": [{"id": "proteoform_pass_count", "value": 420,
                         "constraint": {"fdr": 0.01, "level": "proteoform"}}],
        }
    await store.insert_node(NodeFact(
        node_id=f"node-deconv{suffix}", root_id=f"root-tpl{suffix}", parent_node_id=f"node-conv{suffix}",
        job_group_id=f"grp-tpl{suffix}", tool="topfd", status=deconv_status,
        params=dict(deconv_params or {}),
        output_files=("/out/st_ms2.msalign",), finished_at=f"2026-11-26T00:0{suffix or '1'}:30Z",
        metadata=deconv_meta,
    ))


@pytest.mark.asyncio
async def test_save_template_persists_what_the_tab_holds(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    tab_id = await _two_step_tab(adapter)
    await _seed_completed_two_step(adapter, tab_id, with_fdr_metric=True)
    env = await _edit(adapter, [
        {"op": "save_template", "template_id": "my-chain", "label": "My chain",
         "description": "two steps"},
    ], tab_id)
    assert env["ok"] is True, env
    saved = yaml.safe_load(
        (tmp_path / ".msryzen" / "presets" / "my-chain.yaml").read_text(encoding="utf-8"),
    )
    assert saved["id"] == "my-chain"
    assert saved["scope"] == "workspace"
    assert saved["kind"] == "workflow_template"
    assert saved["label"] == "My chain"
    assert [s["step_id"] for s in saved["steps"]] == ["convert", "deconv"]
    assert saved["edges"] == [{"from": "convert", "to": "deconv"}]
    assert saved["evidence"]["run_id"] == "grp-tpl"


@pytest.mark.asyncio
async def test_save_template_turns_the_paths_of_this_run_into_slots(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A template carries the tuning, never the machine it was tuned on."""
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    tab_id = await _two_step_tab(adapter)
    await _edit(adapter, [{"op": "set_params", "step_id": "deconv",
                           "params": {"binary_path": "/opt/topfd/topfd",
                                      "max_charge": 25}}], tab_id)
    await _seed_completed_two_step(adapter, tab_id, deconv_params={"binary_path": "/opt/topfd/topfd", "max_charge": 25})
    env = await _edit(adapter, [
        {"op": "save_template", "template_id": "my-chain"},
    ], tab_id)
    assert env["ok"] is True, env
    saved = yaml.safe_load(
        (tmp_path / ".msryzen" / "presets" / "my-chain.yaml").read_text(encoding="utf-8"),
    )
    deconv = next(s for s in saved["steps"] if s["step_id"] == "deconv")
    assert "binary_path" not in deconv["params"]
    assert deconv["params"]["max_charge"] == 25
    assert saved["evidence"]["thread_id"] == TID
    [record] = [a for a in env["data"]["applied"] if a["op"] == "save_template"]
    assert record["scope"] == "workspace"
    assert all("hint" not in slot for slot in record["slots"])


@pytest.mark.asyncio
async def test_save_template_supports_global_scope_and_always_strips_binary_path(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """X17: global scope writes to STUDIO_PRESETS_DIR and still strips binary_path."""
    global_dir = tmp_path / "global-presets"
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(global_dir))
    tab_id = await _two_step_tab(adapter)
    await _edit(adapter, [{"op": "set_params", "step_id": "deconv",
                           "params": {"binary_path": "/opt/topfd/topfd", "max_charge": 20}}], tab_id)
    await _seed_completed_two_step(adapter, tab_id, deconv_params={"binary_path": "/opt/topfd/topfd", "max_charge": 20})
    env = await _edit(adapter, [
        {"op": "save_template", "template_id": "global-chain", "scope": "global", "parametrize": False},
    ], tab_id)
    assert env["ok"] is True, env
    saved = yaml.safe_load((global_dir / "global-chain.yaml").read_text(encoding="utf-8"))
    assert saved["scope"] == "global"
    deconv = next(s for s in saved["steps"] if s["step_id"] == "deconv")
    assert "binary_path" not in deconv["params"]
    assert deconv["params"]["max_charge"] == 20


@pytest.mark.asyncio
async def test_save_template_refuses_an_id_that_is_not_a_file_name(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    tab_id = await _two_step_tab(adapter)
    env = await _edit(adapter, [{"op": "save_template", "template_id": "../../etc/passwd"}], tab_id)
    assert env["ok"] is False and env["data"]["field"] == "template_id"
    assert not (tmp_path / ".msryzen" / "presets").exists()


@pytest.mark.asyncio
async def test_save_template_refuses_unverified_workflow_in_plan_ops_without_approval_card(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """X15: unexecuted or FAILED steps fail inside plan_ops so no approval card is built."""
    from topdown_agent.agent.approval import build_edit_workflow_approval

    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    tab_id = await _two_step_tab(adapter)
    args = {"tab_id": tab_id, "ops": [{"op": "save_template", "template_id": "bad-tpl"}]}
    pending, verr = await build_edit_workflow_approval(adapter, args, TID, "tc-unrun")
    assert pending is None and verr is not None and "EVIDENCE_NOT_ELIGIBLE" in json.dumps(verr, ensure_ascii=False)
    await _seed_completed_two_step(adapter, tab_id, deconv_status="FAILED")
    pending_f, verr_f = await build_edit_workflow_approval(adapter, args, TID, "tc-failed")
    assert pending_f is None and "EVIDENCE_NOT_ELIGIBLE" in json.dumps(verr_f, ensure_ascii=False)
    assert not (tmp_path / ".msryzen" / "presets").exists()


@pytest.mark.asyncio
async def test_build_edit_workflow_approval_attaches_preset_issuance_preview(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid save_template attaches workflow_edit.preset_issuance with run_id and constraint label."""
    from topdown_agent.agent.approval import build_edit_workflow_approval

    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    tab_id = await _two_step_tab(adapter)
    await _seed_completed_two_step(adapter, tab_id, with_fdr_metric=False)
    op = {"op": "save_template", "template_id": "ok-tpl", "scope": "workspace", "label": "OK"}
    args = {"tab_id": tab_id, "ops": [op]}
    pending, verr = await build_edit_workflow_approval(adapter, args, TID, "tc-ok")
    assert verr is None and pending is not None
    preview = pending["workflow_edit"]["preset_issuance"]
    assert preview["id"] == "ok-tpl" and preview["scope"] == "workspace" and preview["run_id"] == "grp-tpl"
    assert preview["unconstrained"] is True and any(m["constraint_label"] == "无约束口径" for m in preview["metrics"])


@pytest.mark.asyncio
async def test_load_template_resolves_workspace_over_global_and_tracks_provenance(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """load_template resolves active workspace > global templates and records scope and run_id."""
    from topdown_agent.runtime import param_record

    global_dir = tmp_path / "global-presets"
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(global_dir))
    tab_id = await _two_step_tab(adapter)
    await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 22}}], tab_id)
    await _seed_completed_two_step(adapter, tab_id, with_fdr_metric=True, deconv_params={"max_charge": 22}, suffix="2")
    res_gl = await _edit(adapter, [{"op": "save_template", "template_id": "shared-wf", "scope": "global"}], tab_id)
    assert res_gl["ok"], res_gl
    await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 33}}], tab_id)
    await _seed_completed_two_step(adapter, tab_id, with_fdr_metric=True, deconv_params={"max_charge": 33}, suffix="3")
    res_ws = await _edit(adapter, [{"op": "save_template", "template_id": "shared-wf", "scope": "workspace"}], tab_id)
    assert res_ws["ok"], res_ws

    loaded = await _edit(adapter, [{"op": "load_template", "template_id": "shared-wf"}], new_tab=True)
    assert loaded["ok"] is True, loaded
    tab = await _tab(adapter, loaded["data"]["tab_id"])
    assert tab["source_template_id"] == "shared-wf"
    assert tab["source_template_scope"] == "workspace"
    assert tab["source_evidence_run_id"] == "grp-tpl3"
    deconv = next(s for s in tab["steps"] if s["step_id"] == "deconv")
    assert deconv["params"]["max_charge"] == 33
    assert deconv["param_by"]["max_charge"] == param_record.BY_TEMPLATE


@pytest.mark.asyncio
async def test_save_template_rejects_multiple_save_ops_in_one_batch(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1: a single edit_workflow batch may contain at most one save_template op."""
    from topdown_agent.agent.approval import build_edit_workflow_approval

    global_dir = tmp_path / "global-presets"
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(global_dir))
    tab_id = await _two_step_tab(adapter)
    await _seed_completed_two_step(adapter, tab_id)
    ops = [
        {"op": "save_template", "template_id": "sneaky-gl", "scope": "global"},
        {"op": "save_template", "template_id": "benign-ws", "scope": "workspace"},
    ]
    pending, verr = await build_edit_workflow_approval(adapter, {"tab_id": tab_id, "ops": ops}, TID, "tc-multi")
    assert pending is None and verr is not None
    res = await _edit(adapter, ops, tab_id)
    assert res["ok"] is False and res["error_code"] == "INVALID_OP"
    assert not (global_dir / "sneaky-gl.yaml").exists()
    assert not (tmp_path / ".msryzen" / "presets" / "benign-ws.yaml").exists()


@pytest.mark.asyncio
async def test_load_template_skips_inactive_workspace_entry_and_rejects_invalid_scope(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1: disabled workspace entry does not shadow active global template; invalid scope fails."""
    from topdown_agent.runtime.presets import store as ps

    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    tab_id = await _two_step_tab(adapter)
    await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 21}}], tab_id)
    await _seed_completed_two_step(adapter, tab_id, deconv_params={"max_charge": 21}, suffix="2")
    assert (await _edit(adapter, [{"op": "save_template", "template_id": "fb-wf", "scope": "global"}], tab_id))["ok"]
    await _edit(adapter, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 44}}], tab_id)
    await _seed_completed_two_step(adapter, tab_id, deconv_params={"max_charge": 44}, suffix="3")
    res_ws = await _edit(adapter, [{"op": "save_template", "template_id": "fb-wf", "scope": "workspace"}], tab_id)
    assert res_ws["ok"]
    ps.set_enabled("workspace", "fb-wf", False, workspace_root=tmp_path)
    loaded = await _edit(adapter, [{"op": "load_template", "template_id": "fb-wf"}], new_tab=True)
    assert loaded["ok"] is True, loaded
    tab = await _tab(adapter, loaded["data"]["tab_id"])
    assert tab["source_template_scope"] == "global"
    assert next(s for s in tab["steps"] if s["step_id"] == "deconv")["params"]["max_charge"] == 21
    bad = await _edit(adapter, [{"op": "load_template", "template_id": "fb-wf", "scope": "bogus"}], new_tab=True)
    assert bad["ok"] is False and bad["data"]["field"] == "scope"


@pytest.mark.asyncio
async def test_template_params_uses_thread_workspace_and_checks_active_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2: resetting a param to null reads the thread workspace preset only while active."""
    from topdown_agent.runtime.presets import store as ps

    default_ws, thread_ws = tmp_path / "default-ws", tmp_path / "thread-ws"
    default_ws.mkdir()
    thread_ws.mkdir()
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TID, thread_ws)
        jm = JobManager(service=_FakeService(), workspace_root=default_ws, store=store, lineage_store=LineageStore())
        ad = AgentAdapter(jm, _FakeService(), default_ws)
        ad.get_workspace_for_thread = AsyncMock(return_value=Workspace(workspace_root=str(thread_ws)))
        tab_id = await _two_step_tab(ad)
        await _edit(ad, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 27}}], tab_id)
        await _seed_completed_two_step(ad, tab_id, deconv_params={"max_charge": 27})
        assert (await _edit(ad, [{"op": "save_template", "template_id": "th-wf"}], tab_id))["ok"]
        ltab = (await _edit(ad, [{"op": "load_template", "template_id": "th-wf"}], new_tab=True))["data"]["tab_id"]
        await _edit(ad, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 50}}], ltab)
        await _edit(ad, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": None}}], ltab)
        deconv1 = next(s for s in (await _tab(ad, ltab))["steps"] if s["step_id"] == "deconv")
        assert deconv1["params"]["max_charge"] == 27
        ps.set_enabled("workspace", "th-wf", False, workspace_root=thread_ws)
        await _edit(ad, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 50}}], ltab)
        await _edit(ad, [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": None}}], ltab)
        deconv2 = next(s for s in (await _tab(ad, ltab))["steps"] if s["step_id"] == "deconv")
        assert "max_charge" not in deconv2["params"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_save_template_validates_id_before_scope_without_code_prefix(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2: template_id validation runs before scope and preserves raw PRESET_BAD_ID text."""
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    tab_id = await _two_step_tab(adapter)
    res = await _edit(adapter, [{"op": "save_template", "template_id": "../bad", "scope": "bogus"}], tab_id)
    assert res["ok"] is False and res["data"]["field"] == "template_id"
    assert not res["message"].startswith("PRESET_BAD_ID:")


# ── all-or-nothing, and errors that name the op ──────────────────────────────


@pytest.mark.asyncio
async def test_a_failing_op_leaves_the_whole_batch_unwritten(
    adapter: AgentAdapter,
) -> None:
    tab_id = await _two_step_tab(adapter)
    before = await _tab(adapter, tab_id)

    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "search", "tool": "toppic"},
        {"op": "connect", "from": "deconv", "to": "search"},
        {"op": "set_params", "step_id": "ghost", "params": {"x": 1}},
    ], tab_id)

    assert env["ok"] is False
    assert env["data"]["op_index"] == 2
    assert env["data"]["op"] == "set_params"
    assert env["data"]["field"] == "step_id"
    assert "ghost" in env["message"]
    after = await _tab(adapter, tab_id)
    assert [s["step_id"] for s in after["steps"]] == [s["step_id"] for s in before["steps"]]
    assert after["edges"] == before["edges"]


@pytest.mark.asyncio
async def test_an_unknown_op_is_refused_and_lists_the_real_ones(
    adapter: AgentAdapter,
) -> None:
    with pytest.raises(ValidationError):
        await _edit(adapter, [{"op": "rename_step", "step_id": "a"}])
    env = json.loads(await _tool(adapter).coroutine(
        ops=[{"op": "rename_step", "step_id": "a"}], config=CFG,
    ))
    assert env["ok"] is False
    assert env["data"]["op_index"] == 0
    assert "rename_step" in env["message"]
    assert "add_step" in env["message"]


@pytest.mark.asyncio
async def test_a_missing_field_names_the_field(adapter: AgentAdapter) -> None:
    env = await _edit(adapter, [{"op": "add_step"}])
    assert env["ok"] is False
    assert env["data"]["field"] == "tool"


@pytest.mark.asyncio
async def test_an_unknown_tool_is_refused(adapter: AgentAdapter) -> None:
    env = await _edit(adapter, [{"op": "add_step", "tool": "not-a-tool"}])
    assert env["ok"] is False
    assert env["data"]["field"] == "tool"
    assert "not-a-tool" in env["message"]


@pytest.mark.asyncio
async def test_an_unknown_tab_is_refused(adapter: AgentAdapter) -> None:
    env = await _edit(adapter, [{"op": "add_step", "tool": "msconvert"}], "tab-nope")
    assert env["ok"] is False
    assert "tab-nope" in env["message"]


# ── every call returns the preflight ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_every_call_returns_the_bindings_it_resolved(
    adapter: AgentAdapter,
) -> None:
    tab_id = await _two_step_tab(adapter)
    env = await _edit(adapter, [{"op": "set_params", "step_id": "deconv",
                                 "params": {"max_charge": 30}}], tab_id)
    pre = env["data"]["preflight"]
    assert pre["valid"] is True, pre
    bound = {b["step_id"]: b for b in pre["bindings"]}
    assert "deconv" in bound
    assert bound["deconv"]["source_step"] == "convert"
    # A count, never a path: the products do not exist yet, and a fabricated
    # path is exactly what the agent must not copy into a run.
    assert bound["deconv"]["file_count"] >= 1
    assert not any("files" in b for b in pre["bindings"])
    for key in ("overrides", "missing", "execution_plan"):
        assert key in pre


@pytest.mark.asyncio
async def test_the_preflight_shows_an_override_and_a_synthetic_dependency(
    adapter: AgentAdapter,
) -> None:
    """A search whose database_path the whole-graph library scan overrides: the
    override and the edge the runner adds are exactly what the agent must see
    before it runs (the 0-decoy accident)."""
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "db", "tool": "philosopher-database"},
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "search", "tool": "msfragger-closed",
         "params": {"database_path": "/plain/target.fasta"}},
        {"op": "connect", "from": "convert", "to": "search"},
    ])
    assert env["ok"] is True, env
    pre = env["data"]["preflight"]
    override = next(
        (o for o in pre["overrides"] if o["param"] == "database_path"), None,
    )
    assert override is not None, pre["overrides"]
    assert override["step_id"] == "search"
    assert override["requested"] == "/plain/target.fasta"
    assert override["effective"] != override["requested"]
    assert any(
        d["from"] == "db" and d["to"] == "search"
        for d in pre["execution_plan"]["implicit_dependencies"]
    ), pre["execution_plan"]


@pytest.mark.asyncio
async def test_the_preflight_reports_a_missing_required_input(
    adapter: AgentAdapter,
) -> None:
    """toppic with nothing upstream has no spectra to bind — say so rather
    than let it fail at submit time."""
    env = await _edit(adapter, [{"op": "add_step", "step_id": "search", "tool": "toppic"}])
    assert env["ok"] is True, env
    pre = env["data"]["preflight"]
    assert any(m["step_id"] == "search" for m in pre["missing"]), pre["missing"]


@pytest.mark.asyncio
async def test_bind_input_refuses_a_role_the_tool_never_declared(
    adapter: AgentAdapter,
) -> None:
    """An undeclared role used to be written into the document as-is and then
    bound to nothing whenever no slot's type fitted either (m11-b §5.2)."""
    tab_id = await _two_step_tab(adapter)
    env = await _edit(adapter, [
        {"op": "bind_input", "step_id": "deconv", "role": "raw_files",
         "source": "convert.mzML"},
    ], tab_id)
    assert env["ok"] is False
    assert "raw_files" in env["message"]
    # the legal ones are named, so the agent can fix it without another call
    assert "spectra" in env["message"]
    # nothing was written
    assert "inputs" not in (await _tab(adapter, tab_id))["steps"][1]


@pytest.mark.asyncio
async def test_a_declared_role_that_does_not_fit_lands_by_type_and_says_so(
    adapter: AgentAdapter,
) -> None:
    """`database` is a real msfragger-closed slot, but an mzML does not satisfy
    it — the resolver binds the slot the file does fit, which is right and used
    to be invisible: the agent read back a role it never asked for."""
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "add_step", "step_id": "search", "tool": "msfragger-closed"},
        {"op": "connect", "from": "convert", "to": "search"},
    ])
    assert env["ok"] is True, env
    tab_id = env["data"]["tab_id"]
    env = await _edit(adapter, [
        {"op": "bind_input", "step_id": "search", "role": "database",
         "source": "convert.mzML"},
    ], tab_id)
    assert env["ok"] is True, env
    landed = next(
        (b for b in env["data"]["preflight"]["bindings"]
         if b.get("requested_role")), None,
    )
    assert landed is not None, env["data"]["preflight"]["bindings"]
    assert landed["step_id"] == "search"
    assert landed["requested_role"] == "database"
    assert landed["role"] == "spectra"
    assert "spectra" in landed["note"]


# ── add_step 给坐标（B7）─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_added_steps_get_positions_that_do_not_overlap(
    adapter: AgentAdapter,
) -> None:
    """画布对没有坐标的节点一律用 (0,0)：BU 案例里 agent 连加 3 步，页眉写着
    "3 steps · 2 edges"，看到的却是一张卡片、一条绕回自身的线，要点"重置布局"
    才散开。"""
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "a", "tool": "msconvert"},
        {"op": "add_step", "step_id": "b", "tool": "topfd"},
        {"op": "add_step", "step_id": "c", "tool": "toppic"},
    ])
    assert env["ok"] is True, env
    positions = (await _tab(adapter, env["data"]["tab_id"]))["positions"]

    assert set(positions) == {"a", "b", "c"}
    points = [(p["x"], p["y"]) for p in positions.values()]
    assert len(set(points)) == 3, positions
    # 卡片 210×100：横向间距大于卡宽就不可能压在一起
    xs = sorted(p[0] for p in points)
    assert all(b - a >= 210 for a, b in zip(xs, xs[1:])), positions


@pytest.mark.asyncio
async def test_a_removed_step_frees_its_column(adapter: AgentAdapter) -> None:
    """删掉最后一步再加一步，新步骤不该落在别人身上。"""
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "a", "tool": "msconvert"},
        {"op": "add_step", "step_id": "b", "tool": "topfd"},
    ])
    tab_id = env["data"]["tab_id"]
    await _edit(adapter, [{"op": "remove_step", "step_id": "b"}], tab_id)
    await _edit(adapter, [{"op": "add_step", "step_id": "c", "tool": "toppic"}], tab_id)

    positions = (await _tab(adapter, tab_id))["positions"]
    assert set(positions) == {"a", "c"}
    assert positions["a"] != positions["c"]


async def _doc(adapter: AgentAdapter) -> dict:
    return await adapter._jm._store.get_graph_doc(TID)


@pytest.mark.asyncio
async def test_successive_edits_without_a_tab_id_land_on_the_agents_tab(
    adapter: AgentAdapter,
) -> None:
    """The cai2019 BU agent stopped passing tab_id after context compaction and
    every call opened another tab. The document remembers the agent's tab."""
    first = await _two_step_tab(adapter)
    assert (await _doc(adapter))["agent_tab_id"] == first
    again = await _edit(adapter, [{"op": "add_step", "step_id": "t", "tool": "toppic"}])
    assert again["ok"] is True, again
    assert again["data"]["tab_id"] == first
    doc = await _doc(adapter)
    assert len(doc["tabs"]) == 1
    assert [s["step_id"] for s in doc["tabs"][0]["steps"]] == ["convert", "deconv", "t"]


@pytest.mark.asyncio
async def test_new_tab_true_opens_another_tab_with_the_given_title(
    adapter: AgentAdapter,
) -> None:
    first = await _two_step_tab(adapter)
    env = await _edit(adapter, [{"op": "add_step", "step_id": "t", "tool": "toppic"}],
                      new_tab=True, title="TopPIC arm")
    assert env["ok"] is True, env
    assert env["data"]["tab_id"] != first
    doc = await _doc(adapter)
    assert len(doc["tabs"]) == 2
    assert doc["agent_tab_id"] == env["data"]["tab_id"]
    assert (await _tab(adapter, env["data"]["tab_id"]))["title"] == "TopPIC arm"
    # the next call without tab_id follows the newest working tab
    nxt = await _edit(adapter, [{"op": "set_params", "step_id": "t", "params": {}}])
    assert nxt["data"]["tab_id"] == env["data"]["tab_id"]


@pytest.mark.asyncio
async def test_a_closed_agent_tab_is_replaced_by_a_new_one(adapter: AgentAdapter) -> None:
    first = await _two_step_tab(adapter)
    doc = await _doc(adapter)
    doc["tabs"] = []
    _, version = await adapter._jm._store.get_graph_doc_with_version(TID)
    await adapter._jm._store.save_graph_doc(TID, doc, base_version=version)   # versioned: really removes it
    env = await _edit(adapter, [{"op": "add_step", "step_id": "c", "tool": "msconvert"}])
    assert env["ok"] is True, env
    assert env["data"]["tab_id"] != first
    assert (await _doc(adapter))["agent_tab_id"] == env["data"]["tab_id"]


@pytest.mark.asyncio
async def test_load_template_goes_to_the_working_tab_and_names_it(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.templates.loader import validate as _validate

    tpl = _validate({
        "id": "demo-chain", "label": "Demo chain", "description": "fixture",
        "schema_version": 1, "metadata": {"raw_types": ["mzML"]},
        "steps": [{"step_id": "convert", "tool": "msconvert"}],
        "edges": [],
    }, origin="official")
    monkeypatch.setattr(adapter, "_get_workflow_templates", lambda: {"demo-chain": tpl})
    first = await _two_step_tab(adapter)
    env = await _edit(adapter, [{"op": "load_template", "template_id": "demo-chain"}])
    assert env["data"]["tab_id"] == first
    assert len((await _doc(adapter))["tabs"]) == 1
    assert (await _tab(adapter, first))["title"] == "Demo chain"
    # a first call on an empty thread opens a tab titled after the template
    other = TID + "-2"
    cfg = {"configurable": {"thread_id": other}}
    out = json.loads(await _tool(adapter).ainvoke(
        {"ops": [{"op": "load_template", "template_id": "demo-chain"}]}, cfg))
    doc = await adapter._jm._store.get_graph_doc(other)
    assert doc["tabs"][0]["title"] == "Demo chain", out


@pytest.mark.asyncio
async def test_a_new_tab_without_a_title_is_named_after_its_first_tool(
    adapter: AgentAdapter,
) -> None:
    tab_id = await _two_step_tab(adapter)
    assert (await _tab(adapter, tab_id))["title"] == "msconvert"


@pytest.mark.asyncio
async def test_a_user_tab_is_only_edited_when_named(adapter: AgentAdapter) -> None:
    await _two_step_tab(adapter)
    doc = await _doc(adapter)
    doc["tabs"].append({"tab_id": "tab-user", "panel": doc["tabs"][0]["panel"],
                        "title": "Mine", "origin": "user", "steps": [], "edges": []})
    doc["agent_tab_id"] = "tab-user"
    await adapter._jm._store.save_graph_doc(TID, doc)
    # not named: never touches the user's tab, opens an agent one instead
    env = await _edit(adapter, [{"op": "add_step", "step_id": "x", "tool": "msconvert"}])
    assert env["data"]["tab_id"] != "tab-user"
    assert (await _tab(adapter, "tab-user"))["steps"] == []
    # named: edited
    named = await _edit(adapter, [{"op": "add_step", "step_id": "y", "tool": "msconvert"}],
                        "tab-user")
    assert named["ok"] is True, named
    assert [s["step_id"] for s in (await _tab(adapter, "tab-user"))["steps"]] == ["y"]


@pytest.mark.asyncio
async def test_a_title_the_user_chose_is_not_overwritten(adapter: AgentAdapter) -> None:
    tab_id = await _two_step_tab(adapter)
    doc = await _doc(adapter)
    doc["tabs"][0]["title"] = "我的流程"
    doc["tabs"][0]["title_by"] = "user"
    await adapter._jm._store.save_graph_doc(TID, doc)
    env = await _edit(adapter, [{"op": "add_step", "step_id": "t", "tool": "toppic"}],
                      title="Agent rename")
    assert env["ok"] is True, env
    tab = await _tab(adapter, tab_id)
    assert tab["title"] == "我的流程"
    assert tab["title_by"] == "user"
    # without a user claim an explicit title does rename
    doc = await _doc(adapter)
    doc["tabs"][0].pop("title_by")
    await adapter._jm._store.save_graph_doc(TID, doc)
    await _edit(adapter, [{"op": "set_params", "step_id": "t", "params": {}}], title="Agent rename")
    assert (await _tab(adapter, tab_id))["title"] == "Agent rename"


async def test_consecutive_identical_edit_is_no_change_and_does_not_write(adapter):
    ops = [{"op": "add_step", "step_id": "convert", "tool": "msconvert"}]
    first = await _edit(adapter, ops)
    assert first["ok"]
    before, version = await adapter._jm._store.get_graph_doc_with_version(TID)
    repeated = await _edit(adapter, ops)
    assert repeated["ok"] is True
    assert repeated["data"]["no_change"] is True
    assert "no change" in repeated["message"]
    assert "不要重复" in repeated["message"]
    assert repeated["data"]["tab_id"] == first["data"]["tab_id"]
    assert await adapter._jm._store.get_graph_doc_with_version(TID) == (before, version)


async def test_identical_edit_after_external_change_is_applied_again(adapter):
    tab_id = await _two_step_tab(adapter)
    ops = [{"op": "set_params", "step_id": "deconv", "params": {"max_charge": 25}}]
    assert (await _edit(adapter, ops, tab_id))["ok"]
    doc = await adapter._jm._store.get_graph_doc(TID)
    tab = next(t for t in doc["tabs"] if t["tab_id"] == tab_id)
    tab["steps"][1]["params"]["max_charge"] = 30
    await adapter._jm._store.save_graph_doc(TID, doc)
    out = await _edit(adapter, ops, tab_id)
    assert out["ok"] and not out["data"].get("no_change")
    assert (await _tab(adapter, tab_id))["steps"][1]["params"]["max_charge"] == 25


async def test_identical_failed_edits_are_not_reported_as_applied(adapter):
    ops = [{"op": "remove_step", "step_id": "no-such-step"}]
    assert not (await _edit(adapter, ops))["ok"]
    assert not (await _edit(adapter, ops))["ok"]
    with pytest.raises(ValidationError):
        await _edit(adapter, [{"op": "no-such-operation"}])
    direct = json.loads(await _tool(adapter).coroutine(ops=[{"op": "no-such-operation"}], config=CFG))
    assert not direct["ok"]
