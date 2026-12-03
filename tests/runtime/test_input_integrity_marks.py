"""P5-S2: what a run that found its inputs changed leaves in the store (DESIGN §3.3, TABLE.txt 7/8/15/18).

- INPUT_MODIFIED: the upstream node is invalidated (never reused again, `_reuse_source_valid`
  False) and the nodes that read the product are marked stale.
- INPUT_UNCONFIRMED: the upstream node is not reused until its product digests check out
  again; then the mark goes.
- INPUT_MODIFIED_USER: the rest of the run stops.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from topdown_agent.runtime import dag_runner, integrity_marks, run_records
from topdown_agent.runtime import identity as identity_mod
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.models import InputSpec, InputType, NodeFact
from tests.runtime.test_dag_runner import (  # noqa: F401  (fixtures)
    TH, _Edge, _isolated_out, _result, _Step, _Template, fake_svc, manager, store,
)
from tests.helpers.state import seed_thread


async def _upstream(store, tmp_path: Path, *, manifest: bool = False) -> tuple[Path, Path]:
    """A finished search node (with its group's run.json listing it) and one node that read it."""
    group = tmp_path / "g1"
    up = group / "search"
    (up / ".run").mkdir(parents=True)
    product = up / "a.pepXML"
    product.write_text("products")
    (up / ".run" / "result-up1.json").write_text("{}")
    (group / ".run").mkdir()
    (group / ".run" / "run.json").write_text(json.dumps(
        {"job_group_id": "g1", "steps": [{"node_id": "node-up", "status": "COMPLETED"}]}))
    meta: dict = {}
    if manifest:
        meta["execution"] = {"manifest": run_records.write_manifest(
            up, "up1", {"outputs": [{"path": str(product),
                                     "sha256": identity_mod.digest_path(product)[0]}]})}
    await seed_thread(store, "t")
    await seed_thread(store, "t")
    await store.ensure_lineage_root("root-1", "/d/a.mzML", thread_id="t")
    await store.insert_node(NodeFact(
        node_id="node-up", root_id="root-1", parent_node_id=None, job_group_id="g1",
        tool="msfragger-closed", status="COMPLETED", output_dir=str(up),
        output_files=[str(product)], metadata=meta))
    await store.insert_node(NodeFact(
        node_id="node-down", root_id="root-1", parent_node_id="node-up", job_group_id="g1",
        tool="peptideprophet", status="COMPLETED", output_dir=str(group / "validate"),
        inputs=[InputSpec(path=str(product), input_type=InputType.PRIMARY, name="a")],
        output_files=[str(group / "validate" / "interact.pep.xml")]))
    return up, product


def _finding(product: Path, up: Path, status: str = "modified") -> dict:
    entry = {"path": str(product), "origin": "upstream", "node_dir": os.path.realpath(up),
             "before": {"kind": "file", "size": 8, "mtime_ns": 1, "file_id": [1, 2]}}
    if status == "modified":
        entry["after"] = {"kind": "file", "size": 9, "mtime_ns": 2, "file_id": [1, 2]}
    return entry


def _integrity_result(tool: str, code: str, changed=(), unconfirmed=()):
    return replace(_result(tool, status="failed"), error_code=code, error_message=code,
                   metadata={"input_integrity": {"compare": "changed",
                                                 "changed": list(changed),
                                                 "unconfirmed": list(unconfirmed)}})


async def _run_one(manager, fake_svc, tmp_path, product: Path, result) -> None:
    await seed_thread(manager.job_store, "t")
    fake_svc.set("percolator", result)
    await submit_workflow(
        manager, template=_Template(id="t2", steps=[_Step("rescore", "percolator")], edges=[]),
        raw_files=[str(product)], fasta_path=None, output_root=tmp_path / "run2", thread_id="t")


# ---- 7: an upstream product rewritten --------------------------------------------------

@pytest.mark.asyncio
async def test_7_upstream_invalidated_reuse_refused_and_readers_stale(manager, fake_svc, store, tmp_path):
    up, product = await _upstream(store, tmp_path)
    assert await manager._reuse_source_valid({"node_id": "node-up"}) is True
    await _run_one(manager, fake_svc, tmp_path, product,
                   _integrity_result("percolator", "INPUT_MODIFIED", changed=[_finding(product, up)]))
    node = await store.get_node("node-up")
    inv = node.metadata["invalidated"]
    assert inv["reason"] == "INPUT_MODIFIED" and inv["before"]["size"] == 8 and inv["after"]["size"] == 9
    assert inv["run"]
    assert await manager._reuse_source_valid({"node_id": "node-up"}) is False
    assert await integrity_marks.reuse_refusal(store, node)
    down = await store.get_node("node-down")
    codes = [r.get("code") for r in down.metadata.get("stale_reasons") or ()]
    assert codes == ["INPUT_MODIFIED"]
    assert "a.pepXML" in down.metadata["stale_reasons"][0]["message"]


@pytest.mark.asyncio
async def test_7_the_workflow_does_not_reuse_an_invalidated_node(manager, store, tmp_path, monkeypatch):
    up, product = await _upstream(store, tmp_path)
    monkeypatch.setattr(dag_runner, "same_identity", lambda a, b: True)
    monkeypatch.setattr(dag_runner, "_still_valid", lambda *a: True)

    async def intact(jm, node):
        return True
    monkeypatch.setattr(dag_runner, "_products_intact", intact)

    class _Spec:
        reuse_blocked_by_params = ()
    args = (manager, "t", "msfragger-closed", _Spec(), {}, [], {"key": "k"})
    assert (await dag_runner._reusable_run(*args)).node_id == "node-up"
    await store.mark_integrity({"node-up": {"reason": "INPUT_MODIFIED", "run": "r"}}, {})
    assert await dag_runner._reusable_run(*args) is None


@pytest.mark.asyncio
async def test_7_a_new_completion_of_the_node_clears_its_marks(manager, store, tmp_path):
    await _upstream(store, tmp_path)
    await store.mark_integrity({"node-up": {"reason": "INPUT_MODIFIED", "run": "r"}},
                               {"node-up": [{"code": "INPUT_UNCONFIRMED", "message": "m", "run_id": "r"},
                                            {"code": "PARAM_DRIFT", "message": "kept"}]})
    # the node runs again (in place) and completes: its products are new, the marks were about the old ones
    assert await store.finalize_node("node-up", _result("msfragger-closed"))
    meta = (await store.get_node("node-up")).metadata
    assert "invalidated" not in meta
    assert [r["code"] for r in meta.get("stale_reasons") or ()] == ["PARAM_DRIFT"]


# ---- 8: unconfirmed -------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("digests_hold", [True, False])
async def test_8_unconfirmed_upstream_needs_its_digests_before_reuse(
        manager, fake_svc, store, tmp_path, digests_hold):
    up, product = await _upstream(store, tmp_path, manifest=True)
    await _run_one(manager, fake_svc, tmp_path, product,
                   _integrity_result("percolator", "INPUT_UNCONFIRMED",
                                     unconfirmed=[_finding(product, up, "unconfirmed")]))
    node = await store.get_node("node-up")
    assert [r["code"] for r in node.metadata["stale_reasons"]] == ["INPUT_UNCONFIRMED"]
    assert "invalidated" not in node.metadata
    if not digests_hold:
        product.write_text("changed")
    refusal = await integrity_marks.reuse_refusal(store, node)
    if digests_hold:
        assert refusal is None
        assert not (await store.get_node("node-up")).metadata.get("stale_reasons"), "verified: mark cleared"
    else:
        assert refusal
        assert await manager._reuse_source_valid({"node_id": "node-up"}) is False


@pytest.mark.asyncio
async def test_8_unconfirmed_without_a_manifest_is_never_reused(manager, fake_svc, store, tmp_path):
    up, product = await _upstream(store, tmp_path, manifest=False)
    await _run_one(manager, fake_svc, tmp_path, product,
                   _integrity_result("percolator", "INPUT_UNCONFIRMED",
                                     unconfirmed=[_finding(product, up, "unconfirmed")]))
    assert await integrity_marks.reuse_refusal(store, await store.get_node("node-up"))


# ---- 15: user data rewritten stops the rest of the run --------------------------------

@pytest.mark.asyncio
async def test_15_user_data_rewritten_skips_every_step_not_yet_started(manager, fake_svc, tmp_path):
    user = {"path": "/d/a.raw", "origin": "user", "node_dir": None,
            "before": {"kind": "file", "size": 1, "mtime_ns": 1, "file_id": [1, 1]},
            "after": {"kind": "file", "size": 2, "mtime_ns": 2, "file_id": [1, 1]}}
    fake_svc.set("topfd", replace(_integrity_result("topfd", "INPUT_MODIFIED_USER", changed=[user])))
    fake_svc.set("msconvert", _result("msconvert", outs=("/out/a.mzML",)))
    fake_svc.set("flashdeconv", _result("flashdeconv", outs=("/out/a.tsv",)))
    template = _Template(
        id="branches",
        # step ids sort the deconvolution first: the other branch has not started when it fails
        steps=[_Step("a_deconv", "topfd"), _Step("search", "toppic"),
               _Step("b_convert", "msconvert"), _Step("fd", "flashdeconv")],
        edges=[_Edge("a_deconv", "search"), _Edge("b_convert", "fd")])
    ref = await submit_workflow(manager, template=template, raw_files=["/data/a.raw"],
                                fasta_path=None, output_root=tmp_path, thread_id=TH)
    status = {s.step_id: s.status for s in ref.steps}
    assert status == {"a_deconv": "FAILED", "search": "SKIPPED", "b_convert": "SKIPPED", "fd": "SKIPPED"}
    assert [c["tool"] for c in fake_svc.calls] == ["topfd"]
    skipped = {s.step_id: s.error for s in ref.steps if s.status == "SKIPPED"}
    assert all("改写" in (e or "") for e in skipped.values()), skipped


@pytest.mark.asyncio
async def test_15_an_upstream_rewrite_only_skips_its_dependents(manager, fake_svc, tmp_path):
    fake_svc.set("topfd", _integrity_result("topfd", "INPUT_MODIFIED"))
    fake_svc.set("msconvert", _result("msconvert", outs=("/out/a.mzML",)))
    fake_svc.set("flashdeconv", _result("flashdeconv", outs=("/out/a.tsv",)))
    template = _Template(
        id="branches",
        steps=[_Step("a_deconv", "topfd"), _Step("search", "toppic"),
               _Step("b_convert", "msconvert"), _Step("fd", "flashdeconv")],
        edges=[_Edge("a_deconv", "search"), _Edge("b_convert", "fd")])
    ref = await submit_workflow(manager, template=template, raw_files=["/data/a.raw"],
                                fasta_path=None, output_root=tmp_path, thread_id=TH)
    status = {s.step_id: s.status for s in ref.steps}
    assert status == {"a_deconv": "FAILED", "search": "SKIPPED", "b_convert": "COMPLETED", "fd": "COMPLETED"}


# ---- 18: bad marks never crash a reuse decision ---------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("meta", [{"invalidated": "yes"}, {"stale_reasons": "bad"},
                                  {"stale_reasons": [None, 3, {"code": "INPUT_UNCONFIRMED"}]}])
async def test_18_damaged_marks_read_as_not_reusable_without_raising(store, tmp_path, meta):
    await seed_thread(store, "t")
    await store.ensure_lineage_root("root-1", "/d/a.mzML", thread_id="t")
    await store.insert_node(NodeFact(node_id="n", root_id="root-1", parent_node_id=None, job_group_id=None,
                                     tool="x", status="COMPLETED", output_dir=str(tmp_path), metadata=meta))
    node = await store.get_node("n")
    if meta.get("stale_reasons") == "bad":
        assert await integrity_marks.reuse_refusal(store, node) is None   # no integrity mark at all
    else:
        assert await integrity_marks.reuse_refusal(store, node)


# ---- 7: a scoped rerun does not hand on an invalidated step's products --------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("marked", [False, True])
async def test_7_a_scoped_rerun_runs_an_invalidated_reused_step_again(manager, fake_svc, store, tmp_path, marked):
    up, product = await _upstream(store, tmp_path)
    if marked:
        await store.mark_integrity({"node-up": {"reason": "INPUT_MODIFIED", "run": "r"}}, {})
    fake_svc.set("msfragger-closed", _result("msfragger-closed", outs=(str(product),)))
    fake_svc.set("peptideprophet", _result("peptideprophet", outs=("/out/interact-a.pep.xml",)))
    template = _Template(id="t", steps=[_Step("search", "msfragger-closed"), _Step("validate", "peptideprophet")],
                         edges=[_Edge("search", "validate")])
    ref = await submit_workflow(
        manager, template=template, raw_files=["/d/a.mzML"], fasta_path="/d/db.fasta",
        output_root=tmp_path / "rerun", thread_id="t",
        reused={"search": {"node_id": "node-up", "source": "latest", "output_files": [str(product)]}})
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    ran = [c["tool"] for c in fake_svc.calls]
    assert ("msfragger-closed" in ran) is marked


@pytest.mark.asyncio
async def test_15_the_other_shards_of_the_step_do_not_start(manager, fake_svc, tmp_path):
    """The same tool on the user's other files: once one shard rewrote its file, no other starts."""
    user = {"path": "/data/a.mzML", "origin": "user", "node_dir": None,
            "before": {"kind": "file", "size": 1, "mtime_ns": 1, "file_id": [1, 1]},
            "after": {"kind": "file", "size": 2, "mtime_ns": 2, "file_id": [1, 1]}}
    fake_svc.set("diaumpire", _integrity_result("diaumpire", "INPUT_MODIFIED_USER", changed=[user]))
    ref = await submit_workflow(
        manager, template=_Template(id="fan", steps=[_Step("umpire", "diaumpire")], edges=[]),
        raw_files=["/data/a.mzML", "/data/b.mzML", "/data/c.mzML"], fasta_path=None, output_root=tmp_path, thread_id=TH)
    status = {s.step_id: s.status for s in ref.steps}
    assert status == {"umpire[a]": "FAILED", "umpire[b]": "SKIPPED", "umpire[c]": "SKIPPED"}
    assert len(fake_svc.calls) == 1


# ---- no file IO on the event loop (CONSTRAINTS §13) ---------------------------------------
# langgraph dev's blockbuster lets os.stat / realpath / open through from these modules (tried),
# so it cannot be the check: every function here that touches the disk records the thread.

@pytest.mark.asyncio
async def test_marks_and_reuse_checks_touch_the_disk_only_off_the_loop(manager, store, tmp_path, monkeypatch):
    import threading
    up, product = await _upstream(store, tmp_path, manifest=True)
    current = await store.get_node("node-down")
    loop_thread = threading.get_ident()
    seen: list[bool] = []

    def recording(fn):
        def wrapped(*a, **k):
            seen.append(threading.get_ident() == loop_thread)
            return fn(*a, **k)
        return wrapped
    monkeypatch.setattr(integrity_marks, "_real", recording(integrity_marks._real))
    monkeypatch.setattr(run_records, "read_manifest", recording(run_records.read_manifest))
    monkeypatch.setattr(identity_mod, "outputs_match_manifest", recording(identity_mod.outputs_match_manifest))
    result = _integrity_result("percolator", "INPUT_MODIFIED", changed=[_finding(product, up)])
    await integrity_marks.apply(store, current, result)
    assert "invalidated" in (await store.get_node("node-up")).metadata
    up_node = await store.get_node("node-up")
    # an unconfirmed node with a manifest: the digests are read and checked
    assert await integrity_marks.reuse_refusal(store, replace(up_node, metadata={
        "execution": up_node.metadata["execution"],
        "stale_reasons": [{"code": "INPUT_UNCONFIRMED", "message": "m"}]})) is None
    assert len(seen) >= 4 and not any(seen), seen


# ---- review fix 1 (REVIEW-A/B P1): DEC-083 drift marking must not wipe integrity reasons ----

@pytest.mark.asyncio
@pytest.mark.parametrize("drift", [None, [{"code": "PARAM_DRIFT", "message": "p", "run_id": "r2"}]])
async def test_drift_marking_keeps_the_integrity_reasons(manager, fake_svc, store, tmp_path, drift):
    """adapter._mark_reuse_drift runs before the workflow: clearing (None) or replacing the
    drift reasons of a reused node must leave INPUT_UNCONFIRMED there, so the scoped rerun
    still refuses the unverified upstream (review-A/test_reviewA_drift_wipe.py)."""
    up, product = await _upstream(store, tmp_path)          # no manifest: never verifiable
    await store.mark_integrity({}, {"node-up": [{"code": "INPUT_UNCONFIRMED", "run_id": "r", "message": "m"}]})
    await store.set_reuse_drift_marks({"node-up": drift})
    codes = [r["code"] for r in (await store.get_node("node-up")).metadata.get("stale_reasons") or ()]
    assert "INPUT_UNCONFIRMED" in codes
    assert ("PARAM_DRIFT" in codes) is bool(drift)
    fake_svc.set("msfragger-closed", _result("msfragger-closed", outs=(str(product),)))
    fake_svc.set("peptideprophet", _result("peptideprophet", outs=("/out/interact-a.pep.xml",)))
    template = _Template(id="t", steps=[_Step("search", "msfragger-closed"), _Step("validate", "peptideprophet")],
                         edges=[_Edge("search", "validate")])
    await submit_workflow(
        manager, template=template, raw_files=["/d/a.mzML"], fasta_path="/d/db.fasta",
        output_root=tmp_path / "rerun", thread_id="t",
        reused={"search": {"node_id": "node-up", "source": "latest", "output_files": [str(product)]}})
    assert "msfragger-closed" in [c["tool"] for c in fake_svc.calls], "unconfirmed upstream reused"
