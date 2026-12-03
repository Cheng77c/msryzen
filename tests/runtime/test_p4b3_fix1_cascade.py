"""P4-B3 fix round 1 (DEC-112 items 3 and 4): a variant's run does not hang under the tab it
borrowed from. A step reused through a pin on ANOTHER tab's node leaves only a reference
(metadata.pinned_from); deleting the source tab's node (with its directory) cannot reach the variant;
and the drift a variant's reuse found is not written onto the source tab's node."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.draft_manager import DraftManager
from topdown_agent.runtime.models import NodeFact
from tests.runtime.test_dag_runner import (  # noqa: F401  (fixtures)
    InputBinding, _ConvertService, _Edge, _isolated_out, _result, _Step, _Template, fake_svc, manager, store,
)
from topdown_agent.runtime.thread_store import locate, realpaths
from tests.helpers.state import seed_thread


async def _source_node(store, tmp_path: Path) -> Path:
    src_dir = tmp_path / "source-tab" / "search"
    src_dir.mkdir(parents=True)
    (src_dir / "a.pepXML").write_text("x")
    await seed_thread(store, "t")
    await store.ensure_lineage_root("root-s", "/d/a.mzML", thread_id="t")
    await store.insert_node(NodeFact(
        node_id="node-search", root_id="root-s", parent_node_id=None, job_group_id=None,
        tool="msfragger-closed", status="COMPLETED", output_dir=str(src_dir),
        output_files=(str(src_dir / "a.pepXML"),), metadata={"tab_id": "tab-src"}))
    return src_dir


def _template() -> _Template:
    return _Template(
        id="t", steps=[_Step("search", "msfragger-closed"),
                       _Step("validate", "peptideprophet", inputs=(InputBinding("psms", "search"),))],
        edges=[_Edge("search", "validate")])


async def _variant_run(manager, fake_svc, tmp_path, src_dir: Path, tab: str):
    await seed_thread(manager.job_store, "t")
    fake_svc.set("peptideprophet", _result("peptideprophet", outs=("/out/interact-a.pep.xml",)))
    return await submit_workflow(
        manager, template=_template(), raw_files=["/d/a.mzML"], fasta_path="/d/db.fasta",
        output_root=tmp_path / f"run-{tab}", thread_id="t", tab_id=tab,
        reused={"search": {"node_id": "node-search", "source": "pinned",
                           "output_files": [str(src_dir / "a.pepXML")]}})


@pytest.mark.asyncio
async def test_3_a_variant_step_does_not_hang_under_the_source_tabs_node(
        manager, fake_svc, store, tmp_path) -> None:
    src_dir = await _source_node(store, tmp_path)
    ref = await _variant_run(manager, fake_svc, tmp_path, src_dir, "tab-var")
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    node = await store.get_node(ref.head_node_id)
    assert node.parent_node_id != "node-search" and "node-search" not in node.parent_node_ids
    assert node.metadata["pinned_from"] == ["node-search"], "the reference is kept"
    assert node.metadata["tab_id"] == "tab-var"


@pytest.mark.asyncio
async def test_3_deleting_the_source_nodes_leaves_the_variants_nodes_and_directories(
        manager, fake_svc, store, tmp_path) -> None:
    src_dir = await _source_node(store, tmp_path)
    ref = await _variant_run(manager, fake_svc, tmp_path, src_dir, "tab-var")
    node = await store.get_node(ref.head_node_id)
    own = Path(node.output_dir)
    own.mkdir(parents=True, exist_ok=True)
    (own / "result.txt").write_text("kept")
    report = await DraftManager(store=store, job_manager=manager).delete_node("node-search", cascade=True)
    assert report.deleted == ["node-search"], report.deleted
    assert await store.get_node(ref.head_node_id) is not None
    assert (own / "result.txt").read_text() == "kept"
    assert not src_dir.exists(), "the source node's own directory goes, as before"


@pytest.mark.asyncio
async def test_3_the_same_tab_cascade_is_as_it_was(manager, fake_svc, store, tmp_path) -> None:
    src_dir = await _source_node(store, tmp_path)
    ref = await _variant_run(manager, fake_svc, tmp_path, src_dir, "tab-src")
    node = await store.get_node(ref.head_node_id)
    assert node.parent_node_id == "node-search" and "pinned_from" not in node.metadata
    deleted = await store.delete_node_cascade("node-search")
    assert ref.head_node_id in deleted and "node-search" in deleted


@pytest.mark.asyncio
async def test_4_a_variants_reuse_drift_is_not_written_on_the_source_tabs_node(
        manager, fake_svc, store, tmp_path) -> None:
    from topdown_agent.agent.adapter import AgentAdapter

    src_dir = await _source_node(store, tmp_path)
    adapter = AgentAdapter(manager, fake_svc, tmp_path)
    drift = [{"node_id": "node-search", "code": "params_changed", "message": "m", "param": "p"}]
    reused = {"search": {"node_id": "node-search", "source": "pinned"}}
    # the source tab's own earlier mark stays; the variant's run (another tab) neither adds nor clears
    await store.set_reuse_drift_marks({"node-search": [{"code": "own", "message": "x", "run_id": "r0"}]})
    await adapter._mark_reuse_drift(reused, drift, "run-var", tab_id="tab-var")
    marks = (await store.get_node("node-search")).metadata["stale_reasons"]
    assert [m["code"] for m in marks] == ["own"], marks
    await adapter._mark_reuse_drift(reused, [], "run-var", tab_id="tab-var")
    assert "stale_reasons" in (await store.get_node("node-search")).metadata
    # the source tab's own run reusing it decides, as before
    await adapter._mark_reuse_drift(reused, drift, "run-src", tab_id="tab-src")
    marks = (await store.get_node("node-search")).metadata["stale_reasons"]
    assert [m["code"] for m in marks] == ["params_changed"], marks


# ── fix round 2: the auto-reuse alias link does not cross a tab either ───────


async def _alias_world(store, tmp_path: Path, var_tab: str | None, src_tab: str | None = "tab-src"):
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from tests.runtime.test_dag_runner import _ConvertService

    raw = tmp_path / "a.raw"
    raw.write_text("a")
    svc = _ConvertService()
    svc.set("msfragger-closed", _result("msfragger-closed", outs=("/out/psm.tsv",)))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    await seed_thread(store, "t1")

    def tpl(p):
        return _Template(id="t", steps=[_Step("convert", "msconvert"),
                                        _Step("search", "msfragger-closed", params=p)],
                         edges=[_Edge("convert", "search")])
    src = await submit_workflow(jm, template=tpl({}), raw_files=[str(raw)], fasta_path="/db.fasta",
                                output_root=tmp_path / "r-src", thread_id="t1", tab_id=src_tab)
    await asyncio.sleep(0.02)
    var = await submit_workflow(jm, template=tpl({"x": 2}), raw_files=[str(raw)], fasta_path="/db.fasta",
                                output_root=tmp_path / "r-var", thread_id="t1", tab_id=var_tab)
    assert var.steps[0].reused, "precondition: the second convert is an auto-reuse alias"
    return jm, src, var


@pytest.mark.asyncio
async def test_alias_in_another_tab_survives_with_everything_under_it(store, tmp_path) -> None:
    jm, src, var = await _alias_world(store, tmp_path, "tab-var")
    alias_id, search_id = var.steps[0].node_id, var.steps[1].node_id
    vdir = tmp_path / "variant-own"        # the fake service gives every node one directory
    reals = await realpaths([str(vdir)])
    for table in ("nodes", "node_runs"):
        async with store.transaction() as db:
            root_id, rel = await locate(db, "t1", str(vdir), reals)
            await db.execute(f"UPDATE {table} SET output_root_id = ?, output_rel = ? WHERE node_id = ?",
                             (root_id, rel, search_id))
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "result.txt").write_text("variant result")
    rep = await DraftManager(store=store, job_manager=jm).delete_node(src.steps[0].node_id, cascade=True)
    assert alias_id not in rep.deleted and search_id not in rep.deleted, rep.deleted
    assert await store.get_node(alias_id) is not None and await store.get_node(search_id) is not None
    assert (vdir / "result.txt").read_text() == "variant result"
    assert src.steps[0].node_id in rep.deleted


@pytest.mark.asyncio
async def test_alias_in_the_same_tab_still_goes_with_its_origin(store, tmp_path) -> None:
    jm, src, var = await _alias_world(store, tmp_path, "tab-src")
    deleted = await store.delete_node_cascade(src.steps[0].node_id)
    assert var.steps[0].node_id in deleted and var.steps[1].node_id in deleted, deleted


@pytest.mark.asyncio
@pytest.mark.parametrize("src_tab,var_tab", [(None, "tab-var"), ("tab-src", None), (None, None)],
                         ids=["source-has-no-tab", "alias-has-no-tab", "neither-has-a-tab"])
async def test_alias_is_kept_when_either_tab_is_unknown(store, tmp_path, src_tab, var_tab) -> None:
    jm, src, var = await _alias_world(store, tmp_path, var_tab, src_tab)
    deleted = await store.delete_node_cascade(src.steps[0].node_id)
    assert src.steps[0].node_id in deleted
    assert var.steps[0].node_id not in deleted and var.steps[1].node_id not in deleted, deleted
    assert await store.get_node(var.steps[0].node_id) is not None
    assert await store.get_node(var.steps[1].node_id) is not None
