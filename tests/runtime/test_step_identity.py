"""P2-M2: step identity v2 (G2-3) and the run manifest behind the RO-Crate (G2-6)."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from topdown_agent.runtime import identity as ident
from topdown_agent.runtime import provenance, run_records
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.specs import TOOL_SPECS
from tests.runtime.test_dag_runner import (  # noqa: F401  (store is a fixture)
    LineageStore, _ConvertService, _convert_twice, _reran, _result, _SlowService, _Step,
    _Template, store,
)
from tests.helpers.state import seed_thread


# ── G2-3 ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_changed_spec_default_is_not_reused(store: JobStore, tmp_path: Path, monkeypatch):
    """The old fingerprint hashed the parameters as given, so changing what an
    unset parameter defaults to still hit the earlier run."""
    spec = TOOL_SPECS["msconvert"]

    def change_default(ref, raw: Path) -> None:
        defs = dict(spec.param_defs)
        name = next(n for n, d in defs.items() if d.default is not None and d.type == "bool")
        defs[name] = replace(defs[name], default=not defs[name].default)
        monkeypatch.setitem(TOOL_SPECS, "msconvert", replace(spec, param_defs=defs))

    assert _reran(await _convert_twice(store, tmp_path, change_default))


@pytest.mark.asyncio
async def test_an_unchanged_default_is_still_reused(store: JobStore, tmp_path: Path):
    assert not _reran(await _convert_twice(store, tmp_path, lambda ref, raw: None))


@pytest.mark.asyncio
async def test_a_run_with_an_unknown_identity_is_not_reused(store: JobStore, tmp_path: Path):
    """A node from before step identity (NULL) or one whose digest was unknown."""
    svc = await _convert_twice_forgetting(store, tmp_path)
    assert _reran(svc)


async def _convert_twice_forgetting(store: JobStore, tmp_path: Path) -> _ConvertService:
    await seed_thread(store, "t1")
    raw = tmp_path / "a.raw"
    raw.write_text("a")
    svc = _ConvertService()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    template = _Template(id="t", steps=[_Step("convert", "msconvert")], edges=[])
    await submit_workflow(jm, template=template, raw_files=[str(raw)], fasta_path=None,
                          output_root=tmp_path / "r1", thread_id="t1")
    async with store.transaction() as db:
        cur = await db.execute("SELECT count(*) FROM nodes WHERE identity IS NOT NULL")
        assert (await cur.fetchone())[0] >= 1
        await db.execute("UPDATE nodes SET identity = NULL")
    svc.calls.clear()
    await submit_workflow(jm, template=template, raw_files=[str(raw)], fasta_path=None,
                          output_root=tmp_path / "r2", thread_id="t1")
    return svc


@pytest.mark.asyncio
async def test_an_input_whose_content_cannot_be_digested_is_not_reused(
    store: JobStore, tmp_path: Path, monkeypatch,
):
    def blind(ref, raw: Path) -> None:
        monkeypatch.setattr(ident, "digest_path", lambda p: None)

    assert _reran(await _convert_twice(store, tmp_path, blind))


@pytest.mark.asyncio
async def test_force_rerun_runs_again_and_does_not_wait(store: JobStore, tmp_path: Path):
    await seed_thread(store, "t1")
    raw = tmp_path / "a.mzML"
    raw.write_text("x")
    (tmp_path / "a_Q1.mzML").write_text("q1")
    svc = _SlowService()
    svc.set("diaumpire", _result("diaumpire", outs=(str(tmp_path / "a_Q1.mzML"),)))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    template = _Template(id="t-fly", steps=[_Step("umpire", "diaumpire")], edges=[])

    async def run(i: int, after_first_started: bool, reuse: bool):
        while after_first_started and not svc.calls:
            await asyncio.sleep(0.01)
        return await submit_workflow(jm, template=template, raw_files=[str(raw)],
                                     fasta_path=None, output_root=tmp_path / f"r{i}",
                                     thread_id="t1", reuse=reuse)

    first, second = await asyncio.gather(run(1, False, True), run(2, True, False))
    assert first.ok and second.ok
    assert len([c for c in svc.calls if c["tool"] == "diaumpire"]) == 2
    assert [s.reused for s in second.steps] == [False]
    third = await run(3, False, False)
    assert [s.reused for s in third.steps] == [False]


def test_identity_covers_role_and_path_and_content(tmp_path: Path):
    spec = TOOL_SPECS["msconvert"]
    a = tmp_path / "a.raw"
    a.write_text("1")
    mk = lambda path, role="a": ident.build_identity(  # noqa: E731
        spec, {}, [InputSpec(path=str(path), input_type=InputType.PRIMARY, name=role)])
    base = mk(a)
    assert base["key"] and mk(a)["key"] == base["key"]
    assert mk(a, "b")["key"] != base["key"]                    # role
    b = tmp_path / "b.raw"
    b.write_text("1")
    assert mk(b)["key"] != base["key"]                         # concrete path
    a.write_text("2")
    assert mk(a)["key"] != base["key"]                         # content
    gone = ident.build_identity(spec, {}, [InputSpec(
        path=str(tmp_path / "none"), input_type=InputType.PRIMARY, name="a")])
    assert gone["key"] is None and not ident.same_identity(gone, gone)


# ── G2-6 ──────────────────────────────────────────────────────────────────────

def _node_with_manifest(tmp_path: Path, *, manifest: bool) -> Path:
    node = tmp_path / "node"
    (node / ".run").mkdir(parents=True)
    raw, out = tmp_path / "in.raw", node / "out.tsv"
    raw.write_text("input")
    out.write_text("result")
    execution = {"binary": "", "inputs": [str(raw)], "params_effective": {},
                 "observation": {"outputs": [
                     {"path": str(out), "exists": True, "kind": "file"}]}}
    if manifest:
        execution["manifest"] = run_records.write_manifest(
            node, "r1", ident.build_manifest("r1", "", [str(raw)], execution["observation"]["outputs"]))
    run_records.write_execution(node, execution)
    run_records.write_status(node, {"status": "COMPLETED", "tool": "t", "node_id": "n1"})
    return node


def _hashes(crate: dict) -> dict[str, str | None]:
    return {e["@id"]: e.get("sha256") for e in crate["@graph"] if "sha256" in e or e.get("runtimeCollected") is False}


def test_a_rebuilt_crate_states_the_hashes_taken_at_run_time(tmp_path: Path):
    node = _node_with_manifest(tmp_path, manifest=True)
    before = _hashes(provenance.build_node_crate(node))
    manifest = json.loads((node / ".run" / "manifest-r1.json").read_text())
    runtime = {Path(e["path"]).name: e["sha256"] for k in ("inputs", "outputs") for e in manifest[k]}
    assert set(runtime) == {"in.raw", "out.tsv"} and all(runtime.values())
    # Files rewritten after the run: the crate still states the run-time digests.
    (tmp_path / "in.raw").write_text("tampered")
    (node / "out.tsv").write_text("tampered")
    after = _hashes(provenance.build_node_crate(node))
    assert after == before
    assert sorted(v for v in after.values()) == sorted(runtime.values())


def test_a_run_without_a_manifest_is_marked_not_collected(tmp_path: Path):
    node = _node_with_manifest(tmp_path, manifest=False)
    crate = provenance.build_node_crate(node)
    files = [e for e in crate["@graph"] if e.get("@type") == "File"]
    assert files and all("sha256" not in e and e["runtimeCollected"] is False for e in files)


# ── force_rerun reaches the runner from /dag/submit ───────────────────────────

from tests.agent.test_dag_oneshot_and_sync import (  # noqa: E402,F401  (adapter is a fixture)
    TestOneshotForwardResume as _Oneshot, adapter,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("force,reuse", [(False, True), (True, False)])
async def test_force_rerun_is_handed_to_the_runner(adapter, store, monkeypatch, force, reuse):
    await _Oneshot._setup_tab_with_completed_A(store, "thr-f", "tab-f")
    _Oneshot._patch_capture(monkeypatch)
    seen: dict = {}

    async def spy(*args, **kwargs):
        seen.update(kwargs)
        from unittest.mock import MagicMock
        ref = MagicMock()
        ref.failed_at, ref.steps = None, []
        return ref

    monkeypatch.setattr("topdown_agent.runtime.dag_runner.submit_workflow", spy)
    _ref, task = await adapter.submit_dag_oneshot(
        steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
        idempotency_key=None, thread_id="thr-f", panel="bottom-up", tab_id="tab-f",
        target_step_id="B", scope="forward", force_rerun=force)
    await task
    assert seen["reuse"] is reuse


def test_dag_submit_body_takes_force_rerun_defaulting_to_false():
    from topdown_agent.api.dag import SubmitDagBody
    assert SubmitDagBody(thread_id="t").force_rerun is False
    assert SubmitDagBody(thread_id="t", force_rerun=True).force_rerun is True
