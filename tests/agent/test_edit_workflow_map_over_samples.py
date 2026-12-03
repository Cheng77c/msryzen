"""P3-B1b: ``set_map_over`` accepts ``samples`` once the tab references a sample list.

B1a refused the reserved axis (A2 had not landed). Now the rule is A2's: the tab must point at a
manifest version that can be resolved (``set_samples``); a version still waiting for the user's
confirmation is accepted at edit time with a note, as in the preflight (it is only refused when
the run is submitted). The edited tab then goes through the real ``submit_workflow`` with the
manifest's rows and shards by ``sample_key``."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.agent.test_edit_workflow import _edit, _tab, adapter  # noqa: F401  (fixture)
from tests.runtime.test_samples_pairing import Rig, _files, _run, store  # noqa: F401  (fixtures)
from topdown_agent.runtime import sample_manifest as sm
from topdown_agent.runtime.samples import SampleSet

CHAIN = [
    {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
    {"op": "add_step", "step_id": "search", "tool": "msfragger-closed"},
    {"op": "add_step", "step_id": "rescore", "tool": "percolator"},
    {"op": "connect", "from": "convert", "to": "search"},
    {"op": "connect", "from": "search", "to": "rescore"},
]
SET = {"op": "set_map_over", "step_id": "rescore", "map_over": "samples"}
KEYS = ["HeLa.rep1", "HeLa.rep2", "A1"]


async def _manifest(adapter, files: dict[str, str], *, confirm: bool) -> dict:  # noqa: F811
    from topdown_agent.path_bounds import path_key
    rows = [{"sample_key": k, "file": f} for k, f in files.items()]
    rec = await sm.propose(adapter._jm._store, project_key=path_key(Path(adapter._workspace_root).resolve()),
                           name="cohort", rows=rows)
    if confirm:
        await sm.decide(adapter._jm._store, rec["manifest_id"], rec["version"], to=sm.CONFIRMED, actor="user")
    return rec


async def _tab_with_list(adapter, files, *, confirm=True, excluded=()):  # noqa: F811
    rec = await _manifest(adapter, files, confirm=confirm)
    env = await _edit(adapter, [*CHAIN, {"op": "set_samples", "manifest_id": rec["manifest_id"],
                                         "version": rec["version"], "excluded": list(excluded)}])
    assert env["ok"] is True, env
    return env["data"]["tab_id"], rec


@pytest.mark.asyncio
async def test_a_tab_without_a_sample_list_is_refused_in_writing_and_nothing_is_written(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, CHAIN)
    tab_id = env["data"]["tab_id"]
    before = await _tab(adapter, tab_id)
    env = await _edit(adapter, [SET], tab_id)
    assert env["ok"] is False and env["error_code"] == "INVALID_OP", env
    assert env["data"]["op"] == "set_map_over" and env["data"]["reason"] == "SAMPLES_REQUIRED", env
    assert "样本清单" in env["message"] and "set_samples" in env["message"], env["message"]
    assert await _tab(adapter, tab_id) == before


@pytest.mark.asyncio
async def test_a_tab_that_references_a_confirmed_list_takes_samples_and_null_clears_it(adapter, tmp_path) -> None:  # noqa: F811
    f = _files(tmp_path, {f"{k}.raw": k for k in KEYS})
    tab_id, _ = await _tab_with_list(adapter, {k: f[f"{k}.raw"] for k in KEYS})
    env = await _edit(adapter, [SET], tab_id)
    assert env["ok"] is True, env
    assert env["data"]["applied"] == [{"op": "set_map_over", "step_id": "rescore", "map_over": "samples"}]
    step = next(s for s in (await _tab(adapter, tab_id))["steps"] if s["step_id"] == "rescore")
    assert step["map_over"] == "samples"
    assert not [e for e in env["data"]["preflight"]["errors"] if "map_over" in e["field"] + e["message"]]
    env = await _edit(adapter, [{**SET, "map_over": None}], tab_id)
    assert env["ok"] is True
    step = next(s for s in (await _tab(adapter, tab_id))["steps"] if s["step_id"] == "rescore")
    assert "map_over" not in step


@pytest.mark.asyncio
async def test_the_list_may_be_set_in_the_same_call_before_or_after_the_axis(adapter, tmp_path) -> None:  # noqa: F811
    f = _files(tmp_path, {f"{k}.raw": k for k in KEYS})
    rec = await _manifest(adapter, {k: f[f"{k}.raw"] for k in KEYS}, confirm=True)
    ops = [*CHAIN, {"op": "set_samples", "manifest_id": rec["manifest_id"], "version": rec["version"]}, SET]
    assert (await _edit(adapter, ops))["ok"] is True
    # the other order: judged on the end state of the batch (R1-AGENT9), so it is accepted too
    env = await _edit(adapter, [*CHAIN, SET, ops[-2]], new_tab=True)
    assert env["ok"] is True, env


@pytest.mark.asyncio
async def test_a_version_still_waiting_for_the_user_is_accepted_with_a_note(adapter, tmp_path) -> None:  # noqa: F811
    # same rule as the preflight: a warning when editing, refused only when the run is submitted
    f = _files(tmp_path, {f"{k}.raw": k for k in KEYS})
    tab_id, _ = await _tab_with_list(adapter, {k: f[f"{k}.raw"] for k in KEYS}, confirm=False)
    env = await _edit(adapter, [SET], tab_id)
    assert env["ok"] is True, env
    assert "尚未由用户确认" in env["data"]["applied"][0]["note"], env["data"]["applied"]


@pytest.mark.asyncio
async def test_a_reference_that_can_no_longer_be_resolved_is_refused(adapter, tmp_path) -> None:  # noqa: F811
    f = _files(tmp_path, {f"{k}.raw": k for k in KEYS})
    tab_id, rec = await _tab_with_list(adapter, {k: f[f"{k}.raw"] for k in KEYS}, confirm=False)
    await sm.decide(adapter._jm._store, rec["manifest_id"], rec["version"], to=sm.DISCARDED, actor="user")
    before = await _tab(adapter, tab_id)
    env = await _edit(adapter, [SET], tab_id)
    assert env["ok"] is False and env["data"]["reason"] == "SAMPLES_REF_INVALID", env
    assert await _tab(adapter, tab_id) == before


@pytest.mark.asyncio
async def test_the_edited_tab_runs_once_per_sample_of_the_list(adapter, tmp_path, store, monkeypatch) -> None:  # noqa: F811
    from tests.runtime.test_dag_runner import _Edge, _Step, _Template
    f = _files(tmp_path, {f"{k}.raw": k for k in KEYS})
    tab_id, rec = await _tab_with_list(adapter, {k: f[f"{k}.raw"] for k in KEYS}, excluded=["A1"])
    env = await _edit(adapter, [SET, {**SET, "step_id": "convert"}], tab_id)
    assert env["ok"] is True, env
    tab = await _tab(adapter, tab_id)
    resolved = await sm.resolve_ref(adapter._jm._store, tab["samples"])
    files = [sm.absolute_file(r["file"], resolved["project_path"]) for r in resolved["enabled_rows"]]
    keys = [r["sample_key"] for r in resolved["enabled_rows"]]
    samples = SampleSet.build(keys, files, manifest_id=rec["manifest_id"], version=rec["version"])
    template = _Template(id="b1b", steps=[_Step(s["step_id"], s["tool"], map_over=s.get("map_over"))
                                          for s in tab["steps"]],
                         edges=[_Edge(e["from"], e["to"]) for e in tab["edges"]])
    rig = Rig(tmp_path, monkeypatch)
    ref = await _run(tmp_path, store, template, samples, files)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    # one shard per enabled sample, named by its key (dots kept); the excluded one never ran
    assert [s.step_id for s in ref.steps if s.step_id.startswith("rescore[")] == [
        "rescore[HeLa.rep1]", "rescore[HeLa.rep2]"]
    assert {c["shard"]: c["inputs"] for c in rig.of("percolator")} == {
        "HeLa.rep1": ["HeLa.rep1.pin"], "HeLa.rep2": ["HeLa.rep2.pin"]}
    assert len(rig.of("msconvert")) == 2
