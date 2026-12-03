"""P2-M2 fix round 1: the identity records what really runs, digests notice a rewrite,
roles carry the binding, scope reuse warns, products are checked, the crate keeps
different digests apart, and the tests that were blind to a wait now see it."""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import pytest

from topdown_agent.runtime import identity as ident
from topdown_agent.runtime import provenance, run_records
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType, _utcnow
from topdown_agent.service.models import ToolBinaryConfig, ToolResult, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from tests.runtime.test_dag_runner import (  # noqa: F401  (store is a fixture)
    _FakeRunHandle, _Step, _Template, store,
)
from tests.helpers.state import seed_thread

_STUB = """#!/usr/bin/env python3
import pathlib, sys
inp = pathlib.Path(sys.argv[-1]); out = pathlib.Path.cwd(); stem = inp.stem
for k in ("ms1", "ms2"):
    (out / f"{stem}_{k}.msalign").write_text("BEGIN IONS\\nTITLE=BUILD\\nEND IONS\\n")
    (out / f"{stem}_{k}.feature").write_text("header\\nBUILD\\n")
print("Processing spectrum scan 1 ... 100.0%", flush=True)
"""


def _stub(path: Path, build: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_STUB.replace("BUILD", build))
    path.chmod(0o755)
    return path


def _svc(binary: Path, **cfg) -> ToolService:
    return ToolService(ToolServiceConfig(
        binaries={"topfd": ToolBinaryConfig(binary=str(binary), version="1.8.1", **cfg)},
        heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0))


_TPL = _Template(id="t-deconv", steps=[_Step("deconv", "topfd")], edges=[])


async def _run(jm, tmp_path, mzml, n):
    await seed_thread(jm.job_store, "t1")
    ref = await submit_workflow(jm, template=_TPL, raw_files=[str(mzml)], fasta_path=None,
                                output_root=tmp_path / f"r{n}", thread_id="t1")
    return ref.steps[0]


async def _first(store, tmp_path, binary: Path, **cfg):
    mzml = tmp_path / "sample.mzML"
    mzml.write_text("<mzML/>")
    jm = JobManager(service=_svc(binary, **cfg), workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    step = await _run(jm, tmp_path, mzml, 1)
    assert step.status == "COMPLETED" and not step.reused
    await asyncio.sleep(0.05)
    return jm, mzml, step


# ── 1: the identity records the program that really runs ──────────────────────

@pytest.mark.asyncio
async def test_a_configured_binary_switched_to_another_build_is_not_reused(store, tmp_path):
    v1, v2 = _stub(tmp_path / "v1" / "topfd", "v1"), _stub(tmp_path / "v2" / "topfd", "v2")
    jm, mzml, _ = await _first(store, tmp_path, v1)
    jm._service = _svc(v2)
    again = await _run(jm, tmp_path, mzml, 2)
    assert not again.reused
    assert "TITLE=v2" in Path([p for p in again.output_files if p.endswith("_ms1.msalign")][0]).read_text()


@pytest.mark.asyncio
async def test_a_configured_parameter_changed_is_not_reused(store, tmp_path):
    v1 = _stub(tmp_path / "v1" / "topfd", "v1")
    jm, mzml, _ = await _first(store, tmp_path, v1, params={"mass_error_tolerance": "0.02"})
    jm._service = _svc(v1, params={"mass_error_tolerance": "0.03"})
    assert not (await _run(jm, tmp_path, mzml, 2)).reused


@pytest.mark.asyncio
async def test_an_unchanged_configuration_is_still_reused(store, tmp_path):
    v1 = _stub(tmp_path / "v1" / "topfd", "v1")
    jm, mzml, _ = await _first(store, tmp_path, v1)
    assert (await _run(jm, tmp_path, mzml, 2)).reused


# ── 2 / 3: digests notice a rewrite; they are kept across restarts ────────────

@pytest.mark.asyncio
async def test_a_binary_rewritten_to_the_same_size_with_its_mtime_kept_is_not_reused(store, tmp_path):
    v1 = _stub(tmp_path / "v1" / "topfd", "v1")
    jm, mzml, _ = await _first(store, tmp_path, v1)
    st = v1.stat()
    v1.write_text(v1.read_text().replace("v1", "v2"))       # same size
    os.utime(v1, ns=(st.st_atime_ns, st.st_mtime_ns))        # mtime kept
    assert not (await _run(jm, tmp_path, mzml, 2)).reused


def test_a_same_size_rewrite_with_the_mtime_kept_is_told_by_a_fresh_cache(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"aaaa")
    cache = ident.DigestCache()
    before = ident.digest_path(f, cache)
    st = f.stat()
    time.sleep(0.05)       # ctime ticks are coarse: a rewrite is never the same tick
    f.write_bytes(b"bbbb")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert ident.digest_path(f, cache)[0] != before[0]       # same cache object: still told apart


def test_a_digest_is_read_once_across_restarts(tmp_path, monkeypatch):
    f = tmp_path / "big.mzML"
    f.write_bytes(b"x" * 100_000)
    db = tmp_path / "digests.sqlite"
    first = ident.digest_path(f, ident.DigestCache(db))
    opened: list[str] = []
    real_open = open

    def counting(path, *a, **k):
        opened.append(str(path))
        return real_open(path, *a, **k)

    monkeypatch.setattr(ident, "open", counting, raising=False)
    again = ident.digest_path(f, ident.DigestCache(db))      # a new process, in effect
    assert again == first and str(f) not in opened


def test_a_rewritten_file_is_hashed_again_from_the_persistent_cache(tmp_path):
    f = tmp_path / "a.raw"
    f.write_bytes(b"1234")
    db = tmp_path / "digests.sqlite"
    first = ident.digest_path(f, ident.DigestCache(db))
    st = f.stat()
    time.sleep(0.05)
    f.write_bytes(b"4321")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert ident.digest_path(f, ident.DigestCache(db))[0] != first[0]


# ── 4: the role carries the binding ───────────────────────────────────────────

def test_the_same_file_bound_another_way_is_another_input(tmp_path):
    spec = TOOL_SPECS["msconvert"]
    a = tmp_path / "a.raw"
    a.write_text("1")

    def key(**kw):
        return ident.build_identity(spec, {}, [InputSpec(
            path=str(a), input_type=InputType.PRIMARY, name="a", **kw)])["key"]

    base = key()
    assert key(staged_as="b.raw") != base
    assert key(source_output_name="psm") != base
    assert key(format="mzML") != base
    two = ident.build_identity(spec, {}, [
        InputSpec(path=str(a), input_type=InputType.PRIMARY, name="a"),
        InputSpec(path=str(a), input_type=InputType.PRIMARY, name="a")])["key"]
    assert two != base


# ── 5: scope reuse compares the stored identity and warns ─────────────────────

@pytest.mark.asyncio
async def test_a_scoped_run_warns_when_the_reused_upstream_rests_on_an_old_default(
    store, tmp_path, monkeypatch,
):
    from dataclasses import replace
    from unittest.mock import MagicMock
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.runtime.models import NodeFact
    from tests.agent.test_dag_oneshot_and_sync import TestOneshotForwardResume as H

    spec = TOOL_SPECS["msconvert"]
    old = ident.build_identity(spec, {}, [], ident.Runtime("msconvert", None, spec.version))
    await H._setup_tab_with_completed_A(store, "thr-w", "tab-w")
    async with store.transaction() as db:
        await db.execute("UPDATE nodes SET identity = ? WHERE node_id = 'nodeA'", (json.dumps(old),))
    defs = dict(spec.param_defs)
    name = next(n for n, d in defs.items() if d.default is not None and d.type == "bool")
    defs[name] = replace(defs[name], default=not defs[name].default)
    monkeypatch.setitem(TOOL_SPECS, "msconvert", replace(spec, param_defs=defs))

    jm = MagicMock()
    jm._store = store
    svc = MagicMock()
    svc.locate = lambda s: ("/bin/true", None)
    svc.config.binaries = {}
    adapter = AgentAdapter(jm, svc, tmp_path / "ws")
    captured = H._patch_capture(monkeypatch)
    _ref, task = await adapter.submit_dag_oneshot(
        steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
        idempotency_key=None, thread_id="thr-w", panel="bottom-up", tab_id="tab-w",
        target_step_id="B", scope="forward")
    await task
    assert captured["reused"] and "A" in captured["reused"]            # reused as chosen
    row = await store.get_run(job_group_id=_ref["job_group_id"])
    snap = await store.get_run_plan(row["run_id"])
    warned = [w["message"] for w in snap.get("warnings") or [] if w.get("code") == "REUSE_MISMATCH"]
    assert any("step A" in w and name in w for w in warned), warned
    drift = snap.get("reuse_drift") or []
    assert [(d["step_id"], d["code"], d["param"]) for d in drift] == [("A", "defaults_changed", name)]
    # The planning behind the preflight result gives the same, structured.
    steps = [{"step_id": "A", "tool": "msconvert", "params": {}},
             {"step_id": "B", "tool": "topfd", "params": {}},
             {"step_id": "C", "tool": "toppic", "params": {}}]
    edges = [{"from": "A", "to": "B"}, {"from": "B", "to": "C"}]
    from topdown_agent.service import registry
    w, d = [], []
    await adapter._plan_scoped_run(
        steps, edges, thread_id="thr-w", panel="bottom-up", tab_id="tab-w",
        target_step_id="B", scope="forward", seed_overrides=None,
        specs=registry.view(None).tools, warnings=w, drift=d)
    assert [(x["step_id"], x["code"]) for x in d] == [("A", "defaults_changed")] and w


# ── 6: products are checked against the manifest before a reuse ───────────────

@pytest.mark.asyncio
async def test_a_product_rewritten_to_the_same_size_with_its_mtime_kept_is_not_reused(store, tmp_path):
    v1 = _stub(tmp_path / "v1" / "topfd", "v1")
    jm, mzml, first = await _first(store, tmp_path, v1)
    target = Path([p for p in first.output_files if p.endswith("_ms1.msalign")][0])
    st = target.stat()
    target.write_text(target.read_text().replace("v1", "XX"))
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert not (await _run(jm, tmp_path, mzml, 2)).reused


# ── 7: a crate keeps different digests of one path apart ──────────────────────

def _node(base, step_id, node_id, tool, binary_sha, out_sha):
    d = base / step_id
    (d / ".run").mkdir(parents=True)
    shared = str(base / "shared.out")
    run_records.write_json_atomic(d / ".run" / "manifest-r.json", {
        "schema": 1, "run_id": "r", "binary": {"path": "/bin/x", "sha256": binary_sha, "size": 1},
        "inputs": [], "outputs": [{"path": shared, "sha256": out_sha, "size": 1, "kind": "file"}]})
    run_records.write_json_atomic(d / ".run" / "execution.json", {
        "binary": "/bin/x", "inputs": [], "params_effective": {}, "manifest": ".run/manifest-r.json",
        "observation": {"outputs": [{"path": shared, "exists": True, "kind": "file"}]}})
    run_records.write_json_atomic(d / ".run" / "status.json", {"status": "COMPLETED", "tool": tool, "node_id": node_id})
    return d


def test_one_path_with_two_digests_and_one_tool_with_two_builds_are_distinct_entities(tmp_path):
    base = tmp_path / "wf"
    s1 = _node(base, "s1", "n1", "alpha", "b" * 64, "1" * 64)
    s2 = _node(base, "s2", "n2", "alpha", "c" * 64, "2" * 64)
    run_records.write_json_atomic(base / ".run" / "run.json", {
        "job_group_id": "g", "template_id": "wf", "steps": [
            {"step_id": "s1", "tool": "alpha", "status": "COMPLETED", "node_id": "n1", "output_dir": str(s1)},
            {"step_id": "s2", "tool": "alpha", "status": "COMPLETED", "node_id": "n2", "output_dir": str(s2)}]})
    crate = provenance.build_crate(base)
    graph = crate["@graph"]
    by_id = {e["@id"]: e for e in graph}
    actions = [e for e in graph if e.get("@type") == "CreateAction"]
    digests = {by_id[a["result"][0]["@id"]]["sha256"] for a in actions}
    builds = {by_id[a["instrument"]["@id"]]["sha256"] for a in actions}
    assert digests == {"1" * 64, "2" * 64} and builds == {"b" * 64, "c" * 64}
    assert len({a["result"][0]["@id"] for a in actions}) == 2
    assert len({a["instrument"]["@id"] for a in actions}) == 2


# ── 8: the gates that were blind ──────────────────────────────────────────────

_EXT = {"msconvert": ".mzML", "topfd": "_ms2.msalign", "diaumpire": "_Q1.mzML"}


class _TimedFake:
    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.calls: list[dict] = []

    async def submit(self, tool, input_specs, output_dir, params=None):
        t0 = time.monotonic()
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        outs = []
        for s in input_specs:
            o = Path(output_dir) / (Path(s.path).name.split(".", 1)[0] + _EXT.get(tool, ".out"))
            o.write_text(f"{tool} of {s.path}")
            outs.append(str(o))
        self.calls.append({"t0": t0, "t1": t0 + self.delay, "out_dir": str(output_dir)})
        now = _utcnow()
        h = _FakeRunHandle(ToolResult(
            tool=tool, run_id=f"r-{len(self.calls)}", status="completed",
            output_dir=str(output_dir), output_files=tuple(outs), params_used={},
            exit_code=0, started_at=now, finished_at=now, duration_seconds=self.delay))
        h._done.clear()
        asyncio.get_running_loop().call_later(self.delay, h._done.set)
        return h


async def _two(store, tmp_path, monkeypatch, second_reuse):
    await seed_thread(store, "t1")
    from topdown_agent.runtime import resource_gate
    monkeypatch.setattr(resource_gate, "GATE", resource_gate.ResourceGate(cpus=64))
    raw = tmp_path / "a.mzML"
    raw.write_text("x")
    fake = _TimedFake(2.0)
    jm = JobManager(service=fake, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    tpl = _Template(id="t-fly", steps=[_Step("umpire", "diaumpire")], edges=[])

    async def run(i, reuse, after_first):
        while after_first and not fake.calls:
            await asyncio.sleep(0.01)
        t = time.monotonic()
        ref = await submit_workflow(jm, template=tpl, raw_files=[str(raw)], fasta_path=None,
                                    output_root=tmp_path / f"r{i}", thread_id="t1", reuse=reuse)
        return ref, t

    (a, _), (b, b_sub) = await asyncio.gather(run(1, True, False), run(2, second_reuse, True))
    return fake, b, b_sub


@pytest.mark.asyncio
async def test_a_forced_run_starts_its_tool_before_the_old_run_ends(store, tmp_path, monkeypatch):
    fake, b, b_sub = await _two(store, tmp_path, monkeypatch, second_reuse=False)
    A, B = fake.calls
    assert B["t0"] < A["t1"] and A["out_dir"] != B["out_dir"] and not b.steps[0].reused


@pytest.mark.asyncio
async def test_the_same_probe_sees_an_unforced_run_wait(store, tmp_path, monkeypatch):
    """The control: without force the second run waits for the first and reuses it."""
    fake, b, _ = await _two(store, tmp_path, monkeypatch, second_reuse=True)
    assert len(fake.calls) == 1 and b.steps[0].reused


@pytest.mark.asyncio
async def test_a_run_whose_inputs_cannot_be_digested_from_the_start_is_not_reused(
    store, tmp_path, monkeypatch,
):
    """The input exists and the first run completes; only its digest is never
    obtainable. Two identical submissions: the second must not reuse the first."""
    from tests.runtime.test_dag_runner import _convert_twice, _reran
    monkeypatch.setattr(ident, "digest_path", lambda p, *a, **k: None)
    assert _reran(await _convert_twice(store, tmp_path, lambda r, raw: None))


# ── the manifest is written after the result record ───────────────────────────

@pytest.mark.asyncio
async def test_the_manifest_is_written_after_the_result_record(store, tmp_path):
    v1 = _stub(tmp_path / "v1" / "topfd", "v1")
    _, _, step = await _first(store, tmp_path, v1)
    run = Path(step.output_dir) / ".run"
    result = next(run.glob("result-*.json"))
    manifest = next(run.glob("manifest-*.json"))
    assert manifest.stat().st_mtime_ns >= result.stat().st_mtime_ns


def test_a_run_that_died_before_its_manifest_is_marked_not_collected(tmp_path):
    from tests.runtime.test_provenance import make_two_step_run
    base = make_two_step_run(tmp_path)
    for m in base.rglob("manifest-*.json"):
        m.unlink()
    crate = provenance.build_crate(base)
    files = [e for e in crate["@graph"] if e.get("@type") == "File"]
    assert files and all(e.get("runtimeCollected") is False and "sha256" not in e for e in files)


# ── resource parameters are no part of the identity (DEC-077) ─────────────────

@pytest.mark.asyncio
async def test_a_run_that_only_changes_the_thread_count_is_still_reused(store, tmp_path):
    await seed_thread(store, "t1")
    v1 = _stub(tmp_path / "v1" / "topfd", "v1")
    mzml = tmp_path / "sample.mzML"
    mzml.write_text("<mzML/>")
    jm = JobManager(service=_svc(v1), workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())

    async def run(n, threads):
        ref = await submit_workflow(
            jm, template=_TPL, raw_files=[str(mzml)], fasta_path=None,
            output_root=tmp_path / f"r{n}", thread_id="t1",
            overrides={"deconv": {"threads": threads}})
        return ref.steps[0]

    first = await run(1, 1)
    assert first.status == "COMPLETED" and not first.reused
    await asyncio.sleep(0.05)
    assert (await run(2, 3)).reused


def test_the_resource_parameters_are_listed_once(tmp_path):
    from topdown_agent.runtime import resource_gate
    assert resource_gate._THREAD_PARAMS is ident.THREAD_PARAMS
    spec = TOOL_SPECS["topfd"]
    a = ident.effective_params(spec, {"threads": 1, "ram_gb": 2})
    assert "threads" not in a and "ram_gb" not in a


# ── structured drift for the canvas's "stale" mark (DEC-078) ──────────────────

def test_drift_codes():
    base = {"schema": 3, "version": "1", "params": {"a": 1, "b": 1}, "binary": {"sha256": "x"},
            "launcher": None}
    cur = {**base, "params": {"a": 2, "b": 2}, "binary": {"sha256": "y"}, "version": "2"}
    got = {(d["code"], d.get("param")) for d in ident.drift(base, cur, explicit={"a"})}
    assert got == {("params_changed", "a"), ("defaults_changed", "b"),
                   ("binary_changed", None), ("version_changed", None)}
    assert ident.drift(base, base) == []
