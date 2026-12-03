"""P3-A3 fix2 (cx round 2): the derived annotation cache goes with the conversation; a reused run
is judged against what the manifest gives NOW; an unreadable cache file is the step's written
failure, not an exception out of the workflow."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.runtime.test_samples_aggregate import LFQ, PLEXES, TMT, _set
from tests.runtime.test_samples_aggregate_fix1 import TH, _two_plex_runs, store  # noqa: F401 -- fixtures by name
from tests.runtime.test_session_delete import A, B, FakeLG, _Client, env, rows_of, seed, services  # noqa: F401 -- fixtures by name
from tests.runtime.test_session_delete import store as dstore
from topdown_agent.runtime import deletion_gate
from topdown_agent.runtime import sample_derive as sd
from topdown_agent.runtime import session_delete as sdel
from topdown_agent.workspace import layout

# ── 1. deleting the conversation deletes its derived annotation cache ──────────────────────

def _cache(proj: Path, thread_id: str) -> Path:
    f = layout.samples_cache_dir(proj, thread_id) / "0123456789abcdef.txt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("ch1\tx\n")
    return f


@pytest.mark.asyncio
async def test_deleting_a_conversation_removes_its_annotation_cache(env, dstore):
    a, b = seed(env, A, tag="a"), seed(env, B, tag="b")
    mine = _cache(a["proj"], A)
    theirs = _cache(b["proj"], B)
    out = await sdel.delete(services(dstore, client=_Client(FakeLG())), A)
    assert out.status == "deleted"
    assert not mine.exists() and not mine.parent.exists()
    assert not layout.thread_state_dir(a["proj"], A).exists()
    assert theirs.read_text() == "ch1\tx\n"             # another conversation's cache stays
    assert not deletion_gate.is_deleting(A)


@pytest.mark.asyncio
async def test_closing_a_tab_keeps_the_cache_it_is_listed_only_for_deletion(env, dstore):
    from topdown_agent.runtime import session_data as sdata
    a = seed(env, A, tag="a")
    f = _cache(a["proj"], A)
    inv = await sdata.collect(dstore, A)
    assert str(layout.thread_state_dir(a["proj"], A)) in [i.path for i in inv.items if i.root_kind == "thread_state"]
    assert f.exists()                                   # collecting reads only


# ── 2. a reused run must match the manifest's current derivation ───────────────────────────

def _regrouped():
    rows = [dict(r, experiment=r["experiment"] + "X") for r in TMT]
    return _set(rows, PLEXES)


def _recorded(samples):
    return sd.derive("ionquant", {"perform_isoquant": True}, samples, Path("/run/a/.samples")).params


ISO = {"perform_isoquant": True}


def test_a_regrouped_manifest_makes_the_recorded_ionquant_stale():
    rec = _recorded(_set(TMT, PLEXES))
    assert sd.stale_keys("ionquant", ISO, rec, _set(TMT, PLEXES)) == []           # same manifest, another folder
    assert sd.stale_keys("ionquant", ISO, rec, _regrouped()) == ["annotation_by_group"]


def test_a_regrouped_manifest_makes_the_recorded_report_stale():
    old = sd.derive("philosopher-report", {}, _set(LFQ), Path(".")).params
    new = _set([dict(r, experiment="z") for r in LFQ])
    assert sd.stale_keys("philosopher-report", {}, old, _set(LFQ)) == []
    assert sd.stale_keys("philosopher-report", {}, old, new) == ["experiments"]


def test_stale_judges_only_what_the_system_derived():
    rec = {"experiments": ["mine=*"]}
    assert sd.stale_keys("philosopher-report", {"experiments": ["mine=*"]}, rec, _set(LFQ)) == []   # the user's
    assert sd.stale_keys("philosopher-report", {"experiments": []}, rec, _set(LFQ)) == []
    assert sd.stale_keys("ionquant", ISO, {}, _set(LFQ)) == []                  # nothing derivable
    assert sd.stale_keys("msfragger-closed", {}, {}, _set(LFQ)) == []
    assert sd.stale_keys("tmtintegrator", {"annotation_file": "/my.txt"}, {"annotation_file": "/my.txt"},
                         _regrouped()) == []


def test_a_run_made_before_the_manifest_gave_groups_is_stale_too():
    assert sd.stale_keys("philosopher-report", {}, {}, _set(LFQ)) == ["experiments"]


def _adapter():
    from topdown_agent.agent.adapter import AgentAdapter
    return AgentAdapter.__new__(AgentAdapter)


def _node(tool, params, system_keys):
    return SimpleNamespace(
        tool=tool, params=params, started_at=None, inputs=[], parent_node_ids=[], node_id="n1",
        metadata={"param_record": {"overrides": [
            {"k": k, "reason": "BOUND_INPUT", "by": "system"} for k in system_keys]}})


class _Store:
    def __init__(self, node):
        self.node = node

    async def get_node(self, _id):
        return self.node


async def _mismatches(samples, tool="philosopher-report", params=None, recorded=None):
    from topdown_agent.service.specs import TOOL_SPECS
    spec = TOOL_SPECS[tool]
    node = _node(tool, recorded, ["experiments"])
    step = {"step_id": "report", "tool": tool, "params": params or {}}
    return await _adapter()._run_mismatches(
        "n1", "report", {"report": step}, set(), {tool: spec}, _Store(node), {}, samples)


@pytest.mark.asyncio
async def test_the_scoped_rerun_check_refuses_a_report_made_for_the_old_groups():
    old = sd.derive("philosopher-report", {}, _set(LFQ), Path(".")).params
    new = _set([dict(r, experiment="z") for r in LFQ])
    assert await _mismatches(_set(LFQ), recorded=dict(old)) == []                  # unchanged: reusable
    got = await _mismatches(new, recorded=dict(old))
    assert len(got) == 1 and "experiments" in got[0] and "sample manifest" in got[0]
    assert await _mismatches(None, recorded=dict(old)) == []                      # no manifest: as before


@pytest.mark.asyncio
async def test_the_run_reruns_a_reused_step_whose_groups_changed(tmp_path, store, monkeypatch):
    """dag_runner's own check, for a reuse that did not come through the adapter's gate"""
    from topdown_agent.runtime import dag_runner
    runs = []
    real = dag_runner.submit_workflow

    async def spy(*a, **kw):
        runs.append(await real(*a, **kw))
        return runs[-1]
    monkeypatch.setattr(dag_runner, "submit_workflow", spy)
    await _two_plex_runs(tmp_path, store, monkeypatch, runs=1)
    first = {s.step_id: s for s in runs[0].steps}
    assert first["report"].status == "COMPLETED"
    # a second run offers the first run's report as reused, with a manifest regrouped meanwhile
    seen = await _two_plex_runs(tmp_path, store, monkeypatch, runs=1, samples=_regrouped_files(tmp_path),
                                reused={"report": {"node_id": first["report"].node_id,
                                                   "output_files": list(first["report"].output_files),
                                                   "source": "latest"}})
    second = {s.step_id: s for s in runs[1].steps}
    assert not second["report"].reused and second["report"].status == "COMPLETED"
    assert any("plex1X_1" in e for e in seen[-1]["annotation_by_group"])


def _regrouped_files(tmp_path):
    from tests.runtime.test_samples_aggregate import _files
    from topdown_agent.runtime.samples import SampleSet
    f = _files(tmp_path, {"p1.raw": "1", "p2.raw": "2"})
    rows = [dict(r, experiment=r["experiment"] + "X", file=f[f"{r['sample_key']}.raw"]) for r in TMT]
    return SampleSet.build([r["sample_key"] for r in rows], [r["file"] for r in rows], rows=rows,
                           plexes=PLEXES, manifest_id="sm", version=2)


# ── 3. an unreadable cache file is a written failure of that step ──────────────────────────

def test_a_cache_file_that_reads_back_as_non_text_is_an_oserror(tmp_path, monkeypatch):
    import os

    from topdown_agent.service import beneath_io
    real = beneath_io._OS_REPLACE
    calls = 0

    def spoil(src, dst, **kwargs):
        nonlocal calls
        calls += 1
        real(src, dst, **kwargs)
        with os.fdopen(os.open(dst, os.O_WRONLY | os.O_TRUNC, dir_fd=kwargs.get("dst_dir_fd")), "wb") as fh:
            fh.write(b"\xff\xfe\x00bad")
    monkeypatch.setattr(beneath_io, "_OS_REPLACE", spoil)
    d = sd.derive("ionquant", ISO, _set(TMT, PLEXES), tmp_path)
    with pytest.raises(OSError, match="does not hold"):
        sd.write_files(d.files)
    assert calls >= 1


@pytest.mark.asyncio
async def test_the_workflow_survives_an_unreadable_cache_file(tmp_path, store, monkeypatch):
    import os

    from topdown_agent.runtime import dag_runner
    from topdown_agent.service import beneath_io
    runs = []
    real_submit, real_replace = dag_runner.submit_workflow, beneath_io._OS_REPLACE
    spoiled = 0

    async def spy(*a, **kw):
        runs.append(await real_submit(*a, **kw))
        return runs[-1]
    monkeypatch.setattr(dag_runner, "submit_workflow", spy)

    def spoil(src, dst, **kwargs):
        nonlocal spoiled
        real_replace(src, dst, **kwargs)
        if str(dst).endswith(".txt"):
            spoiled += 1
            with os.fdopen(os.open(dst, os.O_WRONLY | os.O_TRUNC, dir_fd=kwargs.get("dst_dir_fd")), "wb") as fh:
                fh.write(b"\xff\xfe\x00bad")
    monkeypatch.setattr(beneath_io, "_OS_REPLACE", spoil)
    await _two_plex_runs(tmp_path, store, monkeypatch)
    quant = {s.step_id: s for s in runs[0].steps}["quant"]
    assert spoiled >= 1
    assert quant.status == "SUBMIT_FAILED" and "does not hold" in quant.error


# ── the preflight takes the run's custom-groups rule (verifier M5) ─────────────────────────

def _iso_chain(report_params):
    from tests.runtime.test_samples_aggregate_fix1 import _template
    return _template([{"step_id": "report", "tool": "philosopher-report", "params": report_params},
                      {"step_id": "quant", "tool": "ionquant", "params": {"perform_isoquant": True}}],
                     [{"from": "report", "to": "quant"}])


def test_the_preflight_applies_the_custom_groups_rule_like_the_run():
    from topdown_agent.templates import semantic_preflight as sp
    seen = []
    real = sd.derive

    def spy(tool, params, samples, ann_dir, *, custom_groups=False, per_run=False):
        seen.append((tool, custom_groups))
        return real(tool, params, samples, ann_dir, custom_groups=custom_groups, per_run=per_run)
    import unittest.mock as um
    for params, want in (({"experiments": ["all=*"]}, True), ({}, False)):
        seen.clear()
        with um.patch.object(sd, "derive", spy):
            sp.preflight_template(_iso_chain(params), has_samples=True, samples=_set(TMT, PLEXES),
                                  raw_paths=["a.raw"], dataset_context={"labeling": "TMT"}, submitting=True)
        assert ("ionquant", want) in seen, (params, seen)
