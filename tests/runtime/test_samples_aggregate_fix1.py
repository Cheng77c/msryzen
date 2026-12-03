"""P3-A3 fix1 (cx round 1): preflight and run share one derivation; an annotation file named in
`annotation_by_group` is part of a step's identity; the derived annotation files live in a stable
content-addressed cache; the conflict rules are one table (see sample_derive's docstring)."""
from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pytest

from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.runtime.test_samples_aggregate import (  # noqa: F401  reason: pytest fixtures and helpers imported by name
    FASTA,
    PLEXES,
    TH,
    TMT,
    Rig,
    _files,
    _row,
    _set,
    store,
)
from topdown_agent.runtime import sample_derive as sd
from topdown_agent.runtime.identity import build_identity, effective_params
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service import checks
from topdown_agent.service.models import InputError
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
    return _template([{"step_id": "report", "tool": "philosopher-report"},
                      {"step_id": "quant", "tool": "tmtintegrator"}], [{"from": "report", "to": "quant"}])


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

def _identity(entries):
    return build_identity(TOOL_SPECS["ionquant"], {"perform_isoquant": True, "annotation_by_group": entries}, [])


def test_changing_an_annotation_file_in_place_changes_the_identity(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("ch1\tx\n")
    one = _identity([f"g1={f}"])
    f.write_text("ch1\ty\n")
    two = _identity([f"g1={f}"])
    assert one["key"] and two["key"] and one["key"] != two["key"]
    assert any(i["role"] == ["param", "annotation_by_group"] and i["ref"] == str(f) for i in two["inputs"])


def test_an_empty_annotation_by_group_is_not_part_of_the_identity():
    """so every IonQuant result cached before the parameter existed stays reusable"""
    assert "annotation_by_group" not in effective_params(TOOL_SPECS["ionquant"], {"perform_isoquant": True})
    assert "annotation_by_group" not in effective_params(TOOL_SPECS["ionquant"], {"annotation_by_group": []})
    assert "annotation_by_group" in effective_params(TOOL_SPECS["ionquant"], {"annotation_by_group": ["g=/x"]})


# ── 3. derived files: one stable, content-addressed place ──────────────────────────────────

def _text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def test_a_derived_annotation_is_named_after_its_content(tmp_path):
    d = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path)
    for path, text in d.files.items():
        assert path.parent == tmp_path and path.name == f"{_text_hash(text)}.txt"


def test_the_same_manifest_derives_the_same_parameters_and_another_one_does_not(tmp_path):
    a = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path)
    b = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path)
    renamed = {k: dict(v, samples={**v["samples"], "ch1": f"other_{k}"}) for k, v in PLEXES.items()}
    c = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, renamed), tmp_path)
    assert a.params == b.params and a.params != c.params


def test_writing_is_atomic_and_repairs_a_damaged_file(tmp_path):
    d = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path / "c")
    sd.write_files(d.files)
    (path, text), *_ = d.files.items()
    assert path.read_text() == text and [p.name for p in path.parent.iterdir() if p.suffix != ".txt"] == []
    path.write_text("damaged")                      # same name, wrong content
    sd.write_files(d.files)
    assert path.read_text() == text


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

    Rig(tmp_path, monkeypatch)
    seen: list[dict] = []

    def stub(tool):
        def build(params, inputs, out):
            if "__td_preview__" in str(out):
                return ["/bin/true"]
            if tool == "ionquant":
                seen.append(dict(params))
            return ["/bin/sh", "-c", f"cd '{out}' && printf 'Peptide\\n' > psm.tsv"]
        monkeypatch.setitem(TOOL_SPECS, tool, dataclasses.replace(
            TOOL_SPECS[tool], build_command=build,
                hooks={**TOOL_SPECS[tool].hooks, "validate_inputs": lambda *a: None}))
    stub("philosopher-report")
    stub("ionquant")
    f = _files(tmp_path, {"p1.raw": "1", "p2.raw": "2"})
    rows = [dict(r, file=f[f"{r['sample_key']}.raw"]) for r in TMT]
    sset = samples or SampleSet.build([r["sample_key"] for r in rows], [r["file"] for r in rows], rows=rows,
                                      plexes=PLEXES, manifest_id="sm", version=1)
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", map_over="samples"), _Step("search", "msfragger-closed"),
                       _Step("report", "philosopher-report", params=report_params or {}),
                       _Step("quant", "ionquant", params={"perform_isoquant": True})],
        edges=[_Edge("convert", "search"), _Edge("search", "report"), _Edge("report", "quant"),
               _Edge("convert", "quant")])
    cfg = ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary="/bin/true", launcher="", version=None)
        for t in ("msconvert", "msfragger-closed", "philosopher-report", "ionquant")})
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


def test_rule_experiments_absent_is_derived_and_present_is_not(tmp_path):
    s = _set(LFQ)
    assert "experiments" in sd.derive("philosopher-report", {}, s, tmp_path).params
    for mine in ([], ["x=a*"]):
        assert sd.derive("philosopher-report", {"experiments": mine}, s, tmp_path).params == {}


def test_rule_annotation_by_group_present_even_empty_is_the_users(tmp_path):
    for mine in ([], ["g=/x.txt"]):
        assert sd.derive("ionquant", {**ISO, "annotation_by_group": mine}, _set(TMT, PLEXES), tmp_path).params == {}


def test_rule_a_set_annotation_file_beats_the_manifest_for_ionquant(tmp_path):
    assert sd.derive("ionquant", {**ISO, "annotation_file": "/my.txt"}, _set(TMT, PLEXES), tmp_path).params == {}
    assert "annotation_by_group" in sd.derive("ionquant", {**ISO, "annotation_file": ""}, _set(TMT, PLEXES), tmp_path).params


def test_rule_custom_report_groups_stop_ionquant_naming_groups_after_the_manifest(tmp_path):
    d = sd.derive("ionquant", ISO, _set(TMT, PLEXES), tmp_path, custom_groups=True)
    assert d.params == {} and d.files == {}


def test_rule_tmtintegrator_gets_an_annotation_file_unless_one_is_set(tmp_path):
    got = sd.derive("tmtintegrator", {}, _set(TMT, PLEXES), tmp_path)
    (first, *_), = [list(got.files)]
    assert got.params == {"annotation_file": str(first)}
    assert sd.derive("tmtintegrator", {"annotation_file": "/my.txt"}, _set(TMT, PLEXES), tmp_path).params == {}
    # the group names do not matter to it: custom groups leave it alone
    assert "annotation_file" in sd.derive("tmtintegrator", {}, _set(TMT, PLEXES), tmp_path, custom_groups=True).params


@pytest.mark.asyncio
async def test_rule_a_custom_experiments_param_in_the_run_stops_ionquant_deriving(tmp_path, store, monkeypatch):
    seen = await _two_plex_runs(tmp_path, store, monkeypatch, report_params={"experiments": ["all=*"]})
    assert seen and not seen[0]["annotation_by_group"]


# ── non-blocking: an explicit table gets the cross-plex name check too ─────────────────────

def test_an_explicit_annotation_by_group_is_checked_for_names_repeated_across_files(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("ch1\tctl\n")
    b.write_text("ch1\tctl\n")
    mz, psm1, psm2 = tmp_path / "x.mzML", tmp_path / "g1" / "psm.tsv", tmp_path / "g2" / "psm.tsv"
    mz.write_text("<mzML/>")
    for p in (psm1, psm2):
        p.parent.mkdir()
        p.write_text("Peptide\n")
    params = {n: pd.default for n, pd in TOOL_SPECS["ionquant"].param_defs.items() if pd.default is not None}
    params.update(ISO, annotation_by_group=[f"g1={a}", f"g2={b}"])
    with pytest.raises(InputError, match="ctl"):
        checks.validate_inputs(TOOL_SPECS["ionquant"], (mz, psm1, psm2), params)


# ── a scoped rerun of a manifest-driven tab is not refused for the parameters the manifest derived ──

def test_a_parameter_the_manifest_derived_is_not_an_edit_of_the_canvas():
    from topdown_agent.agent.adapter import _param_changes
    spec = TOOL_SPECS["philosopher-report"]
    ran = {"experiments": ["g=a"], "psm_fdr": 0.01}
    assert _param_changes({}, ran, spec, {"experiments"}) == []
    # the canvas setting it itself, or a run whose record does not say the system injected it: an edit
    assert _param_changes({"experiments": []}, ran, spec, {"experiments"}) != []
    assert [k for k, _, _ in _param_changes({}, ran, spec)] == ["experiments"]
