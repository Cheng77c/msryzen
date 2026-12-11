"""P3-A4 / G3-2: a run with a manifest in which a few samples fail stops for a decision, and the
second pass of the same run either leaves them out or runs only them again.

Real ToolService / JobManager / dag_runner / binding / ``_prepare_inputs`` (the A2 rig); only the
tool executables are stubs and record what the real binder handed them."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.platform_layer import proc
from topdown_agent.runtime import decision, run_table
from topdown_agent.runtime.decision_seed import load_seed
from topdown_agent.service import toolsandbox
from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from topdown_agent.runtime.store import JobStore
from tests.runtime.test_samples_pairing import Rig, _files, _manifest, _mzml, _run
import pytest_asyncio
from tests.helpers.state import make_job_store, seed_thread

TH = "t-test"


@pytest.fixture(autouse=True)
def _fast_stub_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run stub shell commands directly without spawning a Python supervisor per shard."""
    monkeypatch.setattr(proc, "_supervised_platform", lambda: False)
    monkeypatch.setattr(toolsandbox, "should_sandbox", lambda _spec: (False, "stub"))


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()

GROUP = "g-a4"


def _agg_template() -> _Template:
    return _Template(id="a4", steps=[_Step("convert", "msconvert", map_over="samples"),
                                     _Step("search", "msfragger-closed")],
                     edges=[_Edge("convert", "search")])


def _setup(tmp_path, n: int, bad: set[str]):
    keys = [f"S{i:03d}" for i in range(n)]
    f = _files(tmp_path, {f"{k}.raw": k for k in keys})
    for k in bad:
        Path(f[f"{k}.raw"]).write_text("<mzML>trunc")     # the runner's completeness check fails it
    samples = _manifest({k: f[f"{k}.raw"] for k in keys})
    return keys, f, samples


def _offer(ref) -> dict | None:
    return decision.needs_decision(
        statuses=[s.status for s in ref.steps], shard_failures=ref.shard_failures,
        other_failures=ref.other_failures, sharded_ok=ref.sharded_ok,
        skipped_steps=ref.skipped_for_partial)


async def _second(tmp_path, store, template, samples, action, exclude, offered, **kw):
    manifest = json.loads((tmp_path / "out" / next((tmp_path / "out").iterdir()).name
                           / ".run" / "run.json").read_text())
    seed = await load_seed(store, GROUP, offered, action=action, excluded=exclude, pass_no=2,
                           manifest=manifest)
    return await _run(tmp_path, store, template, samples, list(samples.files.values()),
                      job_group_id=GROUP, resume=seed, **kw), manifest


@pytest.mark.asyncio
async def test_g3_2_120_samples_3_fail_wait_then_exclusion_gives_the_aggregate_117_inputs(
    tmp_path, store, monkeypatch,
) -> None:
    rig = Rig(tmp_path, monkeypatch)
    bad = {"S007", "S050", "S111"}
    keys, f, samples = _setup(tmp_path, 120, bad)
    first = await _run(tmp_path, store, _agg_template(), samples, list(samples.files.values()),
                       job_group_id=GROUP)
    offer = _offer(first)
    assert offer is not None, "3 of 120 failed: the run must stop for a decision, not end FAILED"
    assert {x["sample_key"] for x in offer["failed"]} == bad
    assert offer["skipped_steps"] == ["search"] and offer["options"] == [
        "retry_failed", "exclude_and_continue"]
    assert not rig.of("msfragger-closed"), "the aggregate must not run on a partial batch"
    converts_before = len(rig.of("msconvert"))
    assert converts_before == 120

    second, prior = await _second(tmp_path, store, _agg_template(), samples,
                                  "exclude_and_continue", sorted(bad), offer)
    assert second.ok and _offer(second) is None
    (call,) = rig.of("msfragger-closed")
    mz = [n for n in call["inputs"] if n.endswith(".mzML")]
    assert len(mz) == 117 and not any(b in n for n in mz for b in bad), mz[:5]
    assert len(rig.of("msconvert")) == converts_before, "nothing finished may run again"
    # run.json is continued, the failed entries stay and say they were excluded
    final = json.loads((tmp_path / "out" / next((tmp_path / "out").iterdir()).name
                        / ".run" / "run.json").read_text())
    assert [p["action"] for p in final["passes"]] == ["exclude_and_continue"]
    ex = {e["step_id"] for e in final["steps"] if e.get("excluded")}
    assert ex == {f"convert[{k}]" for k in bad}
    assert next(e for e in final["steps"] if e["step_id"] == "search")["status"] == "COMPLETED"
    assert len([e for e in final["steps"] if e["step_id"].startswith("convert[")]) == 120


@pytest.mark.asyncio
async def test_retry_failed_runs_only_the_failed_shards_and_then_the_aggregate_gets_all(
    tmp_path, store, monkeypatch,
) -> None:
    rig = Rig(tmp_path, monkeypatch)
    bad = {"S002", "S005"}
    keys, f, samples = _setup(tmp_path, 8, bad)
    first = await _run(tmp_path, store, _agg_template(), samples, list(samples.files.values()),
                       job_group_id=GROUP)
    offer = _offer(first)
    assert offer is not None
    for k in bad:                                            # the cause is gone
        Path(f[f"{k}.raw"]).write_text(_mzml(k))
    rig.calls.clear()
    second, _ = await _second(tmp_path, store, _agg_template(), samples, "retry_failed", [], offer)
    assert second.ok and _offer(second) is None
    assert sorted(c["shard"] for c in rig.of("msconvert")) == sorted(bad), \
        "a failure is not cached: exactly the failed shards run again"
    (call,) = rig.of("msfragger-closed")
    assert len([n for n in call["inputs"] if n.endswith(".mzML")]) == 8


@pytest.mark.asyncio
async def test_retry_that_fails_again_offers_again_and_keeps_what_finished(
    tmp_path, store, monkeypatch,
) -> None:
    rig = Rig(tmp_path, monkeypatch)
    keys, f, samples = _setup(tmp_path, 6, {"S001"})
    first = await _run(tmp_path, store, _agg_template(), samples, list(samples.files.values()),
                       job_group_id=GROUP)
    offer = _offer(first)
    rig.calls.clear()
    second, _ = await _second(tmp_path, store, _agg_template(), samples, "retry_failed", [], offer)
    assert [c["shard"] for c in rig.of("msconvert")] == ["S001"] and not rig.of("msfragger-closed")
    again = _offer(second)
    assert again is not None and [x["sample_key"] for x in again["failed"]] == ["S001"]
    assert second.sharded_ok["convert"] == 6 - 1, "the shards of the first pass count as finished"


@pytest.mark.asyncio
async def test_all_shards_failed_is_failed_not_a_decision(tmp_path, store, monkeypatch) -> None:
    Rig(tmp_path, monkeypatch)
    keys, f, samples = _setup(tmp_path, 3, set(_k for _k in ("S000", "S001", "S002")))
    ref = await _run(tmp_path, store, _agg_template(), samples, list(samples.files.values()),
                     job_group_id=GROUP)
    assert _offer(ref) is None and not ref.ok


def test_needs_decision_table_rows() -> None:
    fail = [{"step_id": "c", "label": "c[A]", "sample_key": "A"}]
    base = dict(statuses=["COMPLETED", "FAILED"], shard_failures=fail, other_failures=[],
                sharded_ok={"c": 2}, skipped_steps=["agg"])
    assert decision.needs_decision(**base)["options"] == ["retry_failed", "exclude_and_continue"]
    assert decision.needs_decision(**{**base, "statuses": ["FAILED", "CANCELLED"]}) is None
    assert decision.needs_decision(**{**base, "other_failures": ["db"]}) is None
    assert decision.needs_decision(**{**base, "shard_failures": []}) is None
    assert decision.needs_decision(**{**base, "sharded_ok": {}}) is None
    assert decision.needs_decision(**{**base, "shard_failures": [{**fail[0], "sample_key": None}]})["options"] == ["retry_failed"]
    assert decision.needs_decision(**{**base, "skipped_steps": []})["skipped_steps"] == []


@pytest.mark.asyncio
async def test_a_per_sample_step_behind_a_failed_shard_gets_the_missing_sample_after_a_retry(
    tmp_path, store, monkeypatch,
) -> None:
    """convert[S1] fails, so convert2 ran on the other samples only (marked ``partial_batch``) and
    the aggregate was not run. After the retry, convert2 must run the sample it missed: it is not
    a finished step to be taken over as it stands."""
    rig = Rig(tmp_path, monkeypatch)
    keys, f, samples = _setup(tmp_path, 4, {"S001"})
    t = _Template(id="a4b", steps=[_Step("convert", "msconvert", map_over="samples"),
                                   _Step("convert2", "msconvert", map_over="samples"),
                                   _Step("search", "msfragger-closed")],
                  edges=[_Edge("convert", "convert2"), _Edge("convert2", "search")])
    first = await _run(tmp_path, store, t, samples, list(samples.files.values()), job_group_id=GROUP)
    offer = _offer(first)
    assert offer is not None and offer["skipped_steps"] == ["search"]
    assert len(rig.of("msconvert")) == 7          # four through convert, the three that finished through convert2
    Path(f["S001.raw"]).write_text(_mzml("S001"))
    rig.calls.clear()
    second, _ = await _second(tmp_path, store, t, samples, "retry_failed", [], offer)
    assert second.ok and _offer(second) is None
    assert sorted(n for c in rig.of("msconvert") for n in c["inputs"]) == ["S001.mzML", "S001.raw"], \
        "convert[S001] again, and convert2 for the sample it missed; nothing else"
    (call,) = rig.of("msfragger-closed")
    assert len([n for n in call["inputs"] if n.endswith(".mzML")]) == 4
