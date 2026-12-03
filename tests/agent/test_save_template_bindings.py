"""L11-S6e: save_template is refused before any approval card when the run's bindings differ from the canvas."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.agent import test_edit_workflow as ew
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.approval import build_edit_workflow_approval
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.presets import store as ps

binding_adapter = ew.adapter


async def _seed_run(adapter: AgentAdapter, tab_id: str, recorded_bindings: dict) -> None:
    store = adapter._jm._store
    await store.ensure_lineage_root("root-sb", "/data/st.raw", thread_id=ew.TID)
    base = {"tab_id": tab_id, "panel": "bottom-up"}
    await store.insert_node(NodeFact(
        node_id="node-conv", root_id="root-sb", parent_node_id=None, job_group_id="grp-sb", tool="msconvert",
        status="COMPLETED", output_files=("/out/st.mzML",), finished_at="2026-11-26T00:00:00Z",
        metadata={"workflow_step_id": "convert", **base, "input_bindings": {},
                  "execution": {"facts": {"spectra": {"count": 120}}}}))
    await store.insert_node(NodeFact(
        node_id="node-deconv", root_id="root-sb", parent_node_id="node-conv", job_group_id="grp-sb", tool="topfd",
        status="COMPLETED", output_files=("/out/st_ms2.msalign",), finished_at="2026-11-26T00:01:00Z",
        metadata={"workflow_step_id": "deconv", **base, "input_bindings": recorded_bindings,
                  "execution": {"facts": {"features": {"count": 48}}}}))


_BOUND = {"spectra": {"from": "convert"}}


async def _bound_tab(adapter: AgentAdapter) -> str:
    tab_id = await ew._two_step_tab(adapter)
    env = await ew._edit(adapter, [{"op": "bind_input", "step_id": "deconv", "role": "spectra",
                                    "source": "convert"}], tab_id)
    assert env["ok"] is True, env
    return tab_id


@pytest.mark.asyncio
async def test_save_template_refused_before_the_approval_card_when_bindings_differ(
        binding_adapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    tab_id = await _bound_tab(binding_adapter)
    await _seed_run(binding_adapter, tab_id, {"spectra": {"from": "workflow.raw"}})
    args = {"tab_id": tab_id, "ops": [{"op": "save_template", "template_id": "drifted"}]}
    pending, verr = await build_edit_workflow_approval(binding_adapter, args, ew.TID, "tc-drift")
    assert pending is None and "EVIDENCE_NOT_ELIGIBLE" in json.dumps(verr, ensure_ascii=False)
    env = await ew._edit(binding_adapter, args["ops"], tab_id)
    assert env["ok"] is False and "EVIDENCE_NOT_ELIGIBLE" in json.dumps(env, ensure_ascii=False)
    assert ps.list_presets(workspace_root=tmp_path) == []
    assert not (tmp_path / ".msryzen" / "presets").exists()


@pytest.mark.asyncio
async def test_save_template_with_matching_bindings_still_builds_the_approval_card(
        binding_adapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    tab_id = await _bound_tab(binding_adapter)
    await _seed_run(binding_adapter, tab_id, _BOUND)
    args = {"tab_id": tab_id, "ops": [{"op": "save_template", "template_id": "steady"}]}
    pending, verr = await build_edit_workflow_approval(binding_adapter, args, ew.TID, "tc-steady")
    assert verr is None and pending is not None
