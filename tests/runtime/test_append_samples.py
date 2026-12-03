"""P3-A5 / G3-3: appending samples to a manifest. v1 (5 samples) has run; v2 adds 2; the tab now
references v2 (same exclusions) and runs again.

DEC-093 P7 reading of the gate: a per-sample step whose inputs did not change runs zero times; the
search that reads every file runs once as a whole; whatever sits below the search and is built from
its products reruns (its inputs moved to the new search run's folder), and that is expected.

Real ToolService / JobManager / dag_runner / binding / `_prepare_inputs` / identity v2 and the real
manifest store; only the tool executables are the stubs of the A2 rig. Nothing here hands the runner
a `reused=` map: the second run finds the first one's products through the step identity."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import pytest_asyncio

from topdown_agent.path_bounds import path_key
from topdown_agent.runtime import sample_manifest as sm
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.specs import TOOL_SPECS
from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.runtime.test_samples_pairing import Rig, _files, _run
from tests.helpers.state import make_job_store, seed_thread

OLD = ["S1", "S2", "S3", "S4", "S5"]
NEW = ["S6", "S7"]
THREAD = "t-append"


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


def _chain(kind: str) -> _Template:
    if kind == "td":        # per-sample all the way
        return _Template(
            id="append-td", steps=[_Step("convert", "msconvert", map_over="samples"),
                                   _Step("deconv", "topfd", map_over="samples")],
            edges=[_Edge("convert", "deconv")])
    # bottom-up: the search reads every file, a per-sample step sits below it
    return _Template(
        id="append-bu",
        steps=[_Step("convert", "msconvert", map_over="samples"),
               _Step("search", "msfragger-closed"),
               _Step("rescore", "percolator", map_over="samples")],
        edges=[_Edge("convert", "search"), _Edge("search", "rescore")])


async def _samples(store, tmp_path: Path, ref: dict) -> SampleSet:
    """The run's sample set from a tab's `samples` reference, built as plan_run builds it."""
    r = await sm.resolve_ref(store, ref)
    root = r["project_path"]
    return SampleSet.build(
        [row["sample_key"] for row in r["enabled_rows"]],
        [sm.absolute_file(row["file"], root) for row in r["enabled_rows"]],
        manifest_id=r["manifest_id"], version=r["version"], content_hash=r["content_hash"])


async def _go(tmp_path, store, ref, kind):
    await seed_thread(store, THREAD)
    samples = await _samples(store, tmp_path, ref)
    out = await _run(tmp_path, store, _chain(kind), samples, list(samples.files.values()), thread_id=THREAD)
    assert out.ok, [(s.step_id, s.status, s.error) for s in out.steps]
    return samples, out


def _rows(f: dict[str, str], keys: list[str]) -> list[dict]:
    return [{"file": f[f"{k}.raw"], "sample_key": k} for k in keys]


async def _scenario(tmp_path, store, monkeypatch, kind: str, *, convert_reuse: bool = True,
                    rebind: str | None = None, excluded: tuple[str, ...] = ("S3",)) -> dict:
    """v1 run, v2 (appended) run. `rebind`: a v1 key that v2 points at a different file instead."""
    await seed_thread(store, THREAD)
    rig = Rig(tmp_path, monkeypatch)
    if not convert_reuse:                       # the mutant of the zero-rerun claim
        monkeypatch.setitem(TOOL_SPECS, "msconvert",
                            dataclasses.replace(TOOL_SPECS["msconvert"], reuse_completed_runs=False))
    f = _files(tmp_path, {f"{k}.raw": k for k in OLD + NEW + ["S2b"]})
    project = path_key(str(tmp_path / "data"))
    m = await sm.create_manifest(store, project_key=project, name="exp", rows=_rows(f, OLD))
    mid = m["manifest_id"]
    ref1 = {"manifest_id": mid, "version": 1, "excluded": list(excluded)}
    s1, first = await _go(tmp_path, store, ref1, kind)
    first_calls = {t: list(rig.of(t)) for t in ("msconvert", "topfd", "msfragger-closed", "percolator")}
    rig.calls.clear()

    rows2 = _rows(f, OLD + NEW)
    if rebind:
        next(r for r in rows2 if r["sample_key"] == rebind)["file"] = f["S2b.raw"]
    v2 = await sm.create_version(store, mid, base_version=1, rows=rows2)
    assert v2["version"] == 2 and v2["created"]
    # the tab moves to v2 and carries its exclusions over (P2)
    s2, second = await _go(tmp_path, store, {**ref1, "version": 2}, kind)
    return {"rig": rig, "s1": s1, "s2": s2, "first": first, "second": second, "first_calls": first_calls}


def _shards(rig: Rig, tool: str) -> list[str]:
    return sorted(c["shard"] for c in rig.of(tool))


def check_append(o: dict, kind: str) -> None:
    """The G3-3 claims, in one place so that the mutants below can be shown to trip them."""
    rig = o["rig"]
    enabled_old = ["S1", "S2", "S4", "S5"]                                  # S3 stayed excluded
    assert list(o["s1"].keys) == enabled_old
    assert list(o["s2"].keys) == enabled_old + NEW                           # new samples default on
    # per-sample steps with unchanged inputs: zero calls for the old ones, the new ones run
    assert _shards(rig, "msconvert") == sorted(NEW), _shards(rig, "msconvert")
    if kind == "td":
        assert _shards(rig, "topfd") == sorted(NEW), _shards(rig, "topfd")
        assert not rig.of("msfragger-closed") and not rig.of("percolator")
    else:
        # the search reads every file: one whole-step rerun, over all six enabled files
        (search,) = rig.of("msfragger-closed")
        assert sorted(n for n in search["staged"] if n.endswith(".mzML")) == sorted(
            f"{k}.mzML" for k in enabled_old + NEW)
        # below the search: each sample's percolator reruns (its inputs moved to the new search
        # folder), each with its own .pin, the old samples' included
        assert _shards(rig, "percolator") == sorted(enabled_old + NEW)
        for c in rig.of("percolator"):
            assert c["inputs"] == [f"{c['shard'].split('__')[-1]}.pin"], c
        assert not rig.of("topfd")
    # nothing of the excluded sample, ever
    assert not [c for t in ("msconvert", "topfd", "percolator") for c in rig.of(t) if c["shard"] == "S3"]
    # the old samples' shard folders kept their names: the reused node of v1 is v2's step node
    by1 = {s.step_id: s for s in o["first"].steps}
    by2 = {s.step_id: s for s in o["second"].steps}
    for k in enabled_old:
        assert by2[f"convert[{k}]"].reused, k
        assert kind != "td" or by2[f"deconv[{k}]"].reused, k
        assert by2[f"convert[{k}]"].output_dir == by1[f"convert[{k}]"].output_dir
    for k in NEW:
        assert not by2[f"convert[{k}]"].reused
    assert kind == "td" or not by2["search"].reused


KINDS = ["td", "bu"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_appended_samples_run_alone_and_the_search_and_its_downstream_rerun(
        tmp_path, store, monkeypatch, kind):
    o = await _scenario(tmp_path, store, monkeypatch, kind)
    # v1 itself ran the four enabled samples once each (the search once as a whole)
    assert sorted(c["shard"] for c in o["first_calls"]["msconvert"]) == ["S1", "S2", "S4", "S5"]
    assert len(o["first_calls"]["msfragger-closed"]) == (1 if kind == "bu" else 0)
    check_append(o, kind)


# ── ⑰: each claim must be able to fail ──────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_the_zero_rerun_claim_fails_when_a_per_sample_step_reruns_unchanged_inputs(
        tmp_path, store, monkeypatch, kind):
    o = await _scenario(tmp_path, store, monkeypatch, kind, convert_reuse=False)
    with pytest.raises(AssertionError):
        check_append(o, kind)
    assert _shards(o["rig"], "msconvert") == ["S1", "S2", "S4", "S5", "S6", "S7"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", KINDS)
async def test_a_known_key_given_another_file_is_not_reused(tmp_path, store, monkeypatch, kind):
    o = await _scenario(tmp_path, store, monkeypatch, kind, rebind="S2")
    rig = o["rig"]
    # S2 now names a different file (other content): converted again, with the new bytes; the
    # others stay reused
    assert _shards(rig, "msconvert") == ["S2", "S6", "S7"], _shards(rig, "msconvert")
    assert {c["shard"]: c["texts"] for c in rig.of("msconvert")}["S2"] == ["<mzML>S2b</mzML>"]
    if kind == "td":
        assert {c["shard"]: c["texts"] for c in rig.of("topfd")}["S2"] == ["<mzML>S2b</mzML>"]
    with pytest.raises(AssertionError):                    # and the plain-append claim does not hold
        check_append(o, kind)


@pytest.mark.asyncio
async def test_the_search_claim_fails_when_it_does_not_read_the_new_files(tmp_path, store, monkeypatch):
    o = await _scenario(tmp_path, store, monkeypatch, "bu")
    (search,) = o["rig"].of("msfragger-closed")
    search["staged"] = [n for n in search["staged"] if n not in ("S6.mzML", "S7.mzML")]
    with pytest.raises(AssertionError):
        check_append(o, "bu")
