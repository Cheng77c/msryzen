"""P3-A3 fix1 (cx round 1): preflight and run share one derivation; an annotation file named in
`annotation_by_group` is part of a step's identity; the derived annotation files live in a stable
content-addressed cache; the conflict rules are one table (see sample_derive's docstring)."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.runtime.test_samples_aggregate import (  # noqa: F401  reason: pytest fixtures and helpers imported by name
    FASTA,
    INTERACT,
    PLEXES,
    TH,
    TMT,
    Rig,
    _files,
    _row,
    _set,
    store,
)
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


def _template(steps, edges):
    return validate({"id": "fix1", "label": "fix1", "description": "t", "steps": steps, "edges": edges},
                    origin="user")


def _codes(report):
    return {e.code for e in report.errors}


LFQ = [_row("a1", "expA", "1"), _row("a2", "expA", "1"), _row("b1", "expB", "1")]


# ── 1. preflight takes the same derivation as the run ──────────────────────────────────────

def _tmt_chain():
    return _template(
        [{"step_id": "report", "tool": "philosopher-report"},
         {"step_id": "isoquant", "tool": "ionquant", "params": {"perform_isoquant": True}},
         {"step_id": "quant", "tool": "tmtintegrator"}],
        [{"from": "report", "to": "isoquant"}, {"from": "isoquant", "to": "quant"}],
    )


def test_the_manifests_annotation_satisfies_the_annotation_checks(tmp_path):
    kw = dict(raw_paths=["a.raw"], dataset_context={"labeling": "TMT"}, submitting=True)
    without = preflight_template(_tmt_chain(), **kw)
    assert "MISSING_ANNOTATION" in _codes(without)                       # the control: nothing supplies it
    with_manifest = preflight_template(_tmt_chain(), has_samples=True, samples=_set(TMT, PLEXES), **kw)
    got = [(e.code, e.field) for e in with_manifest.errors if "annotation" in e.field]
    assert got == []


def _combined(experiments):
    p = {} if experiments is None else {"experiments": experiments}
    return _template([{"step_id": "search", "tool": "msfragger-closed"},
                      {"step_id": "validate", "tool": "peptideprophet", "params": {"combine": True}},
                      {"step_id": "report", "tool": "philosopher-report", "params": p}],
                     [{"from": "search", "to": "validate"}, {"from": "validate", "to": "report"}])


@pytest.mark.parametrize("experiments,refused", [(None, True), ([], False), (["*"], True)])
def test_derived_experiments_meet_the_per_run_psm_check(experiments, refused):
    report = preflight_template(_combined(experiments), has_samples=True, samples=_set(LFQ))
    assert ("EXPERIMENTS_NEED_PER_RUN_PSMS" in _codes(report)) is refused


# ── 2. the file a `group=path` entry names is part of the identity ─────────────────────────


# ── 3. derived files: one stable, content-addressed place ──────────────────────────────────


@pytest.mark.asyncio
async def test_two_runs_of_one_manifest_hand_ionquant_the_same_annotation(tmp_path, store, monkeypatch):
    seen = await _two_plex_runs(tmp_path, store, monkeypatch, runs=2)
    assert seen[0]["annotation_by_group"] == seen[1]["annotation_by_group"]
    assert all(Path(e.split("=", 1)[1]).is_file() for e in seen[0]["annotation_by_group"])


async def _two_plex_runs(tmp_path, store, monkeypatch, *, runs=1, report_params=None, samples=None, reused=None):
    from topdown_agent.runtime.dag_runner import submit_workflow
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService

    rig = Rig(tmp_path, monkeypatch, pep_style="plain")
    seen: list[dict] = []

    monkeypatch.setitem(TOOL_SPECS, "peptideprophet", rig._stub(
        TOOL_SPECS["peptideprophet"], "peptideprophet", lambda inputs, out: [
            ("write", f"interact-{Path(p).stem}.pep.xml", INTERACT)
            for p in inputs if str(p).endswith(".pepXML")]))

    def stub(tool):
        def build(params, inputs, out):
            if "__td_preview__" in str(out):
                return ["/bin/true"]
            if tool == "ionquant":
                seen.append(dict(params))
            return ["/bin/sh", "-c", f"cd '{out}' && printf 'Peptide\\n' > psm.tsv"]
        monkeypatch.setitem(TOOL_SPECS, tool, dataclasses.replace(
            TOOL_SPECS[tool], build_command=build))
    stub("philosopher-report")
    stub("ionquant")
    f = _files(tmp_path, {"p1.raw": "1", "p2.raw": "2"})
    rows = [dict(r, file=f[f"{r['sample_key']}.raw"]) for r in TMT]
    sset = samples or SampleSet.build([r["sample_key"] for r in rows], [r["file"] for r in rows], rows=rows,
                                      plexes=PLEXES, manifest_id="sm", version=1)
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", map_over="samples"), _Step("search", "msfragger-closed"),
                       _Step("validate", "peptideprophet", {"combine": False}),
                       _Step("report", "philosopher-report", params=report_params or {}),
                       _Step("quant", "ionquant", params={"perform_isoquant": True})],
        edges=[_Edge("convert", "search"), _Edge("search", "validate"), _Edge("validate", "report"),
               _Edge("report", "quant"), _Edge("convert", "quant")])
    cfg = ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary="/bin/true", launcher="", version=None)
        for t in ("msconvert", "msfragger-closed", "peptideprophet", "philosopher-report", "ionquant")})
    jm = JobManager(service=ToolService(cfg), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    fasta = tmp_path / "db.fasta"
    fasta.write_text(FASTA)
    for _ in range(runs):
        await submit_workflow(jm, template=template, raw_files=list(sset.files.values()),
                              fasta_path=str(fasta), output_root=tmp_path / "out", samples=sset,
                              **({"reused": reused} if reused else {}), thread_id=TH)
    return seen


# ── 4. the conflict rules, one test per combination ────────────────────────────────────────
# experiments        absent -> derived | present (even []) -> the user's, nothing derived
# annotation_by_group absent -> derived | present (even []) -> the user's
# annotation_file    non-empty -> the user's; ionquant derives nothing | empty/absent -> derived
# custom groups      a report step of the run has `experiments` -> the group names are not the
#                    manifest's: ionquant derives nothing

ISO = {"perform_isoquant": True}


@pytest.mark.asyncio
async def test_rule_a_custom_experiments_param_in_the_run_stops_ionquant_deriving(tmp_path, store, monkeypatch):
    seen = await _two_plex_runs(tmp_path, store, monkeypatch, report_params={"experiments": ["all=*"]})
    assert seen and not seen[0]["annotation_by_group"]


# ── non-blocking: an explicit table gets the cross-plex name check too ─────────────────────


# ── a scoped rerun of a manifest-driven tab is not refused for the parameters the manifest derived ──
