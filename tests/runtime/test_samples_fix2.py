"""P3-A2 fix2: the shapes opus's deep review (phase3/a2/review/opus-exp) found going wrong silently.

Real ToolService / JobManager / dag_runner / binding / `_prepare_inputs`; only the tool executables
are the stubs of the A2 rig (tests/runtime/test_samples_pairing.py)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.runtime.test_samples_pairing import TH, Rig, _files, _run
from topdown_agent.runtime import samples as sample_mod
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.runtime.sharding import run_stem
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.specs import TOOL_SPECS



@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


def _no_completed_run_reuse(monkeypatch) -> None:
    """Only the explicitly reused shards may be taken over: these runs belong to a registered
    conversation, so the thread-scoped reuse of completed runs would answer first."""
    for tool in ("msconvert", "topfd"):
        monkeypatch.setitem(TOOL_SPECS, tool, replace(TOOL_SPECS[tool], reuse_completed_runs=False))


def _ss(pairs: dict[str, str], version: int = 1) -> SampleSet:
    return SampleSet.build(list(pairs), list(pairs.values()), manifest_id="sm-f2", version=version)


def _by(ref):
    return {s.step_id: s for s in ref.steps}


def _umpire_like(inputs, out):
    return [("copy", f"{run_stem(Path(p).name)}_Q{q}.mzML", str(p))
            for p in inputs if Path(p).suffix.lower() == ".raw" for q in (1, 2, 3)]


# 1 — several products of one sample into a single-valued slot (design 3.3(4))
@pytest.mark.asyncio
async def test_three_products_of_one_sample_into_one_pin_slot_are_refused(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    monkeypatch.setitem(TOOL_SPECS, "msconvert", rig._stub(TOOL_SPECS["msconvert"], "msconvert", _umpire_like))
    f = _files(tmp_path, {"A.raw": "a", "B.raw": "b"})
    samples = _ss({"A": f["A.raw"], "B": f["B.raw"]})

    def tpl(axis):
        return _Template(id="s1", steps=[_Step("convert", "msconvert", map_over="samples"),
                                         _Step("search", "msfragger-closed"),
                                         _Step("rescore", "percolator", map_over=axis)],
                         edges=[_Edge("convert", "search"), _Edge("search", "rescore")])
    ref = await _run(tmp_path, store, tpl("samples"), samples, list(samples.files.values()))
    by = _by(ref)
    assert not ref.ok and not rig.of("percolator")
    assert all("PAIRING_MULTIPLE" in (by[f"rescore[{k}]"].error or "") for k in ("A", "B")), by
    # the same graph over the products themselves stays right: six shards
    rig.calls.clear()
    ref2 = await _run(tmp_path, store, tpl("convert"), samples, list(samples.files.values()))
    assert ref2.ok and len(rig.of("percolator")) == 6


# 2 — the pairing mode comes from the shard branch, not from a name that happens to match
@pytest.mark.asyncio
async def test_map_over_a_step_with_keys_equal_to_other_rows_stems_stays_by_name(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    f = _files(tmp_path, {f"{n}.raw": f"d-{n}" for n in ("b", "c", "d")})
    samples = _ss({"a": f["b.raw"], "b": f["c.raw"], "c": f["d.raw"]})     # labels shifted one row
    t = _Template(id="s5", steps=[_Step("convert", "msconvert", map_over="samples"),
                                  _Step("search", "msfragger-closed"),
                                  _Step("rescore", "percolator", map_over="convert")],
                  edges=[_Edge("convert", "search"), _Edge("search", "rescore")])
    ref = await _run(tmp_path, store, t, samples, list(samples.files.values()))
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    assert sorted(n for c in rig.of("percolator") for n in c["inputs"]) == ["b.pin", "c.pin", "d.pin"]
    assert not any(s.reused for s in ref.steps if s.step_id.startswith("rescore["))


# 3 — a reused shard must be bound to the same file the manifest now names
@pytest.mark.asyncio
async def test_reused_shards_are_not_trusted_when_the_key_now_names_another_file(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    _no_completed_run_reuse(monkeypatch)
    f = _files(tmp_path, {"a.raw": "data-a", "b.raw": "data-b"})
    t = _Template(id="s2", steps=[_Step("convert", "msconvert", map_over="samples"),
                                  _Step("deconv", "topfd", map_over="samples")],
                  edges=[_Edge("convert", "deconv")])
    v1 = _ss({"A": f["a.raw"], "B": f["b.raw"]}, 1)
    first = await _run(tmp_path, store, t, v1, list(v1.files.values()))
    assert first.ok
    by = _by(first)
    shards = {k: {"node_id": by[f"convert[{k}]"].node_id, "output_files": by[f"convert[{k}]"].output_files}
              for k in ("A", "B")}
    reused = {"convert": {"node_id": shards["A"]["node_id"], "source": "latest",
                          "output_files": [x for s in shards.values() for x in s["output_files"]],
                          "shards": shards}}
    rig.calls.clear()
    v2 = _ss({"A": f["b.raw"], "B": f["a.raw"]}, 2)
    second = await _run(tmp_path, store, t, v2, list(v2.files.values()), reused=reused)
    assert second.ok
    assert {c["shard"]: c["texts"] for c in rig.of("topfd")} == {
        "A": ["<mzML>data-b</mzML>"], "B": ["<mzML>data-a</mzML>"]}


@pytest.mark.asyncio
async def test_reused_shards_with_the_same_binding_are_still_reused(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    _no_completed_run_reuse(monkeypatch)
    f = _files(tmp_path, {"a.raw": "data-a", "b.raw": "data-b"})
    t = _Template(id="s2b", steps=[_Step("convert", "msconvert", map_over="samples"),
                                   _Step("deconv", "topfd", map_over="samples")],
                  edges=[_Edge("convert", "deconv")])
    v1 = _ss({"A": f["a.raw"], "B": f["b.raw"]}, 1)
    first = await _run(tmp_path, store, t, v1, list(v1.files.values()))
    by = _by(first)
    shards = {k: {"node_id": by[f"convert[{k}]"].node_id, "output_files": by[f"convert[{k}]"].output_files}
              for k in ("A", "B")}
    reused = {"convert": {"node_id": shards["A"]["node_id"], "source": "latest",
                          "output_files": [x for s in shards.values() for x in s["output_files"]],
                          "shards": shards}}
    rig.calls.clear()
    second = await _run(tmp_path, store, t, v1, list(v1.files.values()), reused=reused)
    assert second.ok and not rig.of("msconvert") and len(rig.of("topfd")) == 2


# 4 — only the ancestors of a step are scanned for products nobody owns
@pytest.mark.asyncio
async def test_a_combined_file_on_another_branch_does_not_block_the_sample_step(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    monkeypatch.setitem(TOOL_SPECS, "crystalc", rig._stub(
        TOOL_SPECS["crystalc"], "crystalc", lambda inputs, out: [("write", "combined_c.pepXML", "c")]))
    f = _files(tmp_path, {"A.raw": "a", "B.raw": "b"})
    samples = _ss({"A": f["A.raw"], "B": f["B.raw"]})
    t = _Template(id="s3", steps=[_Step("convert", "msconvert", map_over="samples"),
                                  _Step("search", "msfragger-closed"),
                                  _Step("aside", "crystalc"),
                                  _Step("rescore", "percolator", map_over="samples")],
                  edges=[_Edge("convert", "search"), _Edge("search", "aside"), _Edge("convert", "aside"),
                         _Edge("search", "rescore")])
    ref = await _run(tmp_path, store, t, samples, list(samples.files.values()))
    by = _by(ref)
    assert by["rescore[A]"].status == "COMPLETED" and by["rescore[B]"].status == "COMPLETED", by
    assert {c["shard"]: c["inputs"] for c in rig.of("percolator")} == {"A": ["A.pin"], "B": ["B.pin"]}


# 5 — the pairing of an unsharded step is worked out once per step, not once per shard
@pytest.mark.asyncio
async def test_pairing_is_computed_once_per_step(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    calls = []
    real = sample_mod.input_stems
    monkeypatch.setattr(sample_mod, "input_stems", lambda *a, **k: calls.append(1) or real(*a, **k))
    keys = [f"S{i:02d}" for i in range(12)]
    f = _files(tmp_path, {f"{k}.raw": k for k in keys})
    samples = _ss({k: f[f"{k}.raw"] for k in keys})
    t = _Template(id="t5", steps=[_Step("convert", "msconvert", map_over="samples"),
                                  _Step("conv2", "msconvert", {"merge": True}),
                                  _Step("search", "msfragger-closed"),
                                  _Step("rescore", "percolator", map_over="samples")],
                  edges=[_Edge("convert", "conv2"), _Edge("conv2", "search"), _Edge("search", "rescore")])
    ref = await _run(tmp_path, store, t, samples, list(samples.files.values()))
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    assert len(calls) <= 2, f"{len(calls)} pairing computations for 2 unsharded steps and {len(keys)} shards"


# 9 — the shards of `map_over: <step>` remember the sample they came from
@pytest.mark.asyncio
async def test_children_of_a_map_over_step_record_the_ancestor_sample_key(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    monkeypatch.setitem(TOOL_SPECS, "msconvert", rig._stub(TOOL_SPECS["msconvert"], "msconvert", _umpire_like))
    f = _files(tmp_path, {"A.raw": "a", "B.raw": "b"})
    samples = _ss({"A": f["A.raw"], "B": f["B.raw"]})
    t = _Template(id="t9", steps=[_Step("convert", "msconvert", map_over="samples"),
                                  _Step("search", "msfragger-closed"),
                                  _Step("rescore", "percolator", map_over="convert")],
                  edges=[_Edge("convert", "search"), _Edge("search", "rescore")])
    ref = await _run(tmp_path, store, t, samples, list(samples.files.values()))
    assert ref.ok
    by = _by(ref)
    got = {}
    for label in ("rescore[A_Q1]", "rescore[A_Q3]", "rescore[B_Q2]"):
        got[label] = (await store.get_node(by[label].node_id)).metadata.get("sample_key")
    assert got == {"rescore[A_Q1]": "A", "rescore[A_Q3]": "A", "rescore[B_Q2]": "B"}


# 6 — the Wine path guard counts product file stems, not only sample keys
def test_the_path_budget_counts_the_file_stems_of_a_manifest_run() -> None:
    from tests.runtime.test_samples_units import _tpl
    from topdown_agent.service.submit_guard import check_wine_paths, plan_wine_steps
    t = _tpl([{"step_id": "c", "tool": "msconvert", "map_over": "samples"},
              {"step_id": "s", "tool": "msfragger-closed"}], [{"from": "c", "to": "s"}])
    stem = "a_very_long_instrument_file_name_" + "x" * 200
    steps = plan_wine_steps(t, TOOL_SPECS, "/w", [f"/d/{stem}.mzML"], sample_keys=["S1"])
    issues = check_wine_paths(steps)
    assert [i.code for i in issues] == ["PATH_TOO_LONG"]
    assert stem[:20] in issues[0].message


# 7 — plan_hash follows the manifest (design 3.2)
def test_plan_hash_changes_with_the_manifest_and_not_without_one() -> None:
    from topdown_agent.runtime.plan_run import RunPlan
    g = SimpleNamespace(steps=[], edges=[], raw_paths=[], fasta_path=None, abs_raws=["/a.raw"],
                        abs_fasta=None, reused={})

    def h(samples):
        return RunPlan(graph=g, samples=samples).plan_hash()
    base = {"manifest_id": "m", "version": 1, "content_hash": "h1", "excluded": []}
    assert h(base) != h({**base, "content_hash": "h2"})
    assert h(base) != h({**base, "excluded": ["S1"]})
    assert h({}) == RunPlan(graph=g).plan_hash()


# 8 — a manifest's project root is frozen in the database
@pytest.mark.asyncio
async def test_no_writer_can_move_a_manifest_to_another_project(store) -> None:
    import aiosqlite

    from tests.runtime.test_sample_manifest import ROOT, ROWS, _raw
    from topdown_agent.runtime import sample_manifest as sm
    m = await sm.create_manifest(store, project_key=ROOT, name="frozen", rows=ROWS)
    for col, val in (("project_root_id", "w_elsewhere"), ("manifest_id", "sm-other"), ("name", "renamed")):
        with pytest.raises(Exception, match="frozen|immutable|never"):
            await _raw(store, f"UPDATE sample_manifests SET {col} = ? WHERE manifest_id = ?", val, m["manifest_id"])
    await _raw(store, "UPDATE sample_manifests SET archived_at = '2026-01-01' WHERE manifest_id = ?", m["manifest_id"])


# fix3 1 — a reused `map_over: <step>` shard is bound to a sample too: after A/B swap files it is
# another sample's data under its recorded key
def _reuse_of(by, *labels_by_step):
    reused = {}
    for step_id, shard_labels in labels_by_step:
        if not shard_labels:
            reused[step_id] = {"node_id": by[step_id].node_id, "source": "latest",
                               "output_files": by[step_id].output_files}
            continue
        shards = {k: {"node_id": by[f"{step_id}[{k}]"].node_id,
                      "output_files": by[f"{step_id}[{k}]"].output_files} for k in shard_labels}
        reused[step_id] = {"node_id": next(iter(shards.values()))["node_id"], "source": "latest",
                           "output_files": [x for s in shards.values() for x in s["output_files"]],
                           "shards": shards}
    return reused


def _search_then_rescore_by_search():
    return _Template(id="f3a", steps=[_Step("search", "msfragger-closed"),
                                      _Step("rescore", "percolator", map_over="search")],
                     edges=[_Edge("search", "rescore")])


async def _first_run_then_reuse(tmp_path, store, monkeypatch, v2_pairs):
    rig = Rig(tmp_path, monkeypatch)
    f = _files(tmp_path, {"x.mzML": "data-x", "y.mzML": "data-y"})
    t = _search_then_rescore_by_search()
    v1 = _ss({"A": f["x.mzML"], "B": f["y.mzML"]}, 1)
    first = await _run(tmp_path, store, t, v1, list(v1.files.values()))
    by = _by(first)
    assert {k: (await store.get_node(by[f"rescore[{k}]"].node_id)).metadata.get("sample_key")
            for k in ("x", "y")} == {"x": "A", "y": "B"}
    reused = _reuse_of(by, ("search", None), ("rescore", ["x", "y"]))
    rig.calls.clear()
    v2 = _ss({k: f[v] for k, v in v2_pairs.items()}, 2)
    return rig, await _run(tmp_path, store, t, v2, list(v2.files.values()), reused=reused)


@pytest.mark.asyncio
async def test_reused_map_over_step_shards_are_not_trusted_after_the_manifest_swaps_files(tmp_path, store, monkeypatch):
    rig, second = await _first_run_then_reuse(
        tmp_path, store, monkeypatch, {"A": "y.mzML", "B": "x.mzML"})
    # the shard x.pin was recorded for sample A (x.mzML); the manifest now names y.mzML for it, so the
    # shards are not handed on: the step runs again and its products are re-attributed
    assert {"x", "y"} <= {c["shard"] for c in rig.of("percolator")}, [(c["tool"], c["shard"]) for c in rig.calls]


@pytest.mark.asyncio
async def test_reused_map_over_step_shards_with_the_same_binding_are_still_reused(tmp_path, store, monkeypatch):
    rig, second = await _first_run_then_reuse(
        tmp_path, store, monkeypatch, {"A": "x.mzML", "B": "y.mzML"})
    assert second.ok and not rig.calls, [(c["tool"], c["shard"]) for c in rig.calls]


# fix3 2 — PAIRING_MULTIPLE belongs to the slot that is chosen, not to an alternative nobody picks
def test_pairing_multiple_is_not_raised_for_an_unselected_alternative_slot() -> None:
    from tests.service.test_binding import _Step as _BStep
    from tests.service.test_binding import _tpl
    from topdown_agent.service.binding import resolve
    tpl = _tpl([_BStep("far", "msconvert"), _BStep("near", "msconvert"), _BStep("deconv", "topfd")],
               [("far", "near"), ("near", "deconv")])
    produced = {"far": ["/o/far/x.mzXML", "/o/far/y.mzXML"], "near": ["/o/near/a.mzML"]}
    wf = {"raw": [], "fasta": [], "annotation": []}
    step = next(s for s in tpl.steps if s.step_id == "deconv")
    res = resolve(tpl, step, produced, wf, TOOL_SPECS, strict_single=True)
    assert {b["role"]: b["files"] for b in res.bindings}.get("spectra") == ["/o/near/a.mzML"], res
    # the chosen slot still refuses: two .mzML at the nearest ring
    two = {"far": [], "near": ["/o/near/a.mzML", "/o/near/b.mzML"]}
    with pytest.raises(ValueError, match="PAIRING_MULTIPLE"):
        resolve(tpl, step, two, wf, TOOL_SPECS, strict_single=True)
