"""P3-A3: the aggregating steps are driven by the manifest (design 4.1-4.3, DEC-093).

Formats are those of FragPipe 24's own dry-run (evidence: phase3/a3/fp-dryrun):
group directory = ``<experiment>_<bioreplicate>`` (``<experiment>`` when the bioreplicate is
empty), IonQuant's isobaric pass takes one ``--annotation <group>/psm.tsv=<file>`` per group,
and FragPipe refuses annotation sample names that repeat across plexes."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.runtime.test_samples_pairing import FASTA, INTERACT, TH, Rig, _files, store  # noqa: F401  (fixture)
from topdown_agent.runtime import sample_derive as sd
from topdown_agent.runtime.samples import SampleSet


def _row(key, exp=None, rep=None, plex=None):
    return {"sample_key": key, "file": f"/d/{key}.mzML", "experiment": exp, "bio_rep": rep,
            "plex": plex}


def _set(rows, plexes=None) -> SampleSet:
    return SampleSet.build([r["sample_key"] for r in rows], [r["file"] for r in rows],
                           rows=rows, plexes=plexes or {})


def _plex(ref="ch10", names=None, n=10, brand="TMT"):
    ch = [f"ch{i}" for i in range(1, n + 1)]
    return {"brand": brand, "channels": ch, "reference": ref,
            "samples": names if names is not None else {c: f"s_{c}" for c in ch[:-1]}}


LFQ = [_row("a1", "expA", "1"), _row("a2", "expA", "1"), _row("b1", "expB", "1")]


# ── philosopher-report experiments (P9, P10) ────────────────────────────────────────────────


def test_other_tools_get_nothing(tmp_path):
    assert sd.derive("msfragger-closed", {}, _set(LFQ), tmp_path).params == {}


# ── IonQuant annotation per group (N15) ─────────────────────────────────────────────────────

TMT = [_row("p1", "plex1", "1", "P1"), _row("p2", "plex2", "1", "P2")]
PLEXES = {"P1": _plex(names={f"ch{i}": f"p1_s{i}" for i in range(1, 10)}),
          "P2": _plex(names={f"ch{i}": f"p2_s{i}" for i in range(1, 10)})}


# ── same plex spec within one run (P11, run-time backstop) ──────────────────────────────────

@pytest.mark.parametrize("tool", ["ionquant", "tmtintegrator"])
def test_plexes_of_different_spec_are_refused_at_run_time(tmp_path, tool):
    mixed = {"P1": _plex(n=10), "P2": _plex(ref="ch16", n=16)}
    with pytest.raises(sd.DeriveError, match="PLEX_SPEC_MISMATCH"):
        sd.derive(tool, {"perform_isoquant": True}, _set(TMT, mixed), tmp_path)


# ── the IonQuant command ────────────────────────────────────────────────────────────────────


# ── through the real run path ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_report_step_is_handed_the_experiments_the_manifest_derives(tmp_path, store, monkeypatch):
    from topdown_agent.runtime.dag_runner import submit_workflow
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService
    from topdown_agent.service.specs import TOOL_SPECS

    rig = Rig(tmp_path, monkeypatch, pep_style="plain")
    seen: list[dict] = []

    monkeypatch.setitem(TOOL_SPECS, "peptideprophet", rig._stub(
        TOOL_SPECS["peptideprophet"], "peptideprophet", lambda inputs, out: [
            ("write", f"interact-{Path(p).stem}.pep.xml", INTERACT)
            for p in inputs if str(p).endswith(".pepXML")]))

    def build(params, inputs, out):
        if "__td_preview__" not in str(out):
            seen.append(dict(params))
        return ["/bin/true"]
    monkeypatch.setitem(TOOL_SPECS, "philosopher-report", dataclasses.replace(
        TOOL_SPECS["philosopher-report"], build_command=build))
    f = _files(tmp_path, {f"{k}.raw": k for k in ("a1", "a2", "b1")})
    rows = [dict(_row(k, e, "1"), file=f[f"{k}.raw"]) for k, e in (("a1", "expA"), ("a2", "expA"), ("b1", "expB"))]
    samples = SampleSet.build([r["sample_key"] for r in rows], [r["file"] for r in rows], rows=rows,
                              manifest_id="sm", version=1)
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", map_over="samples"),
                       _Step("search", "msfragger-closed"),
                       _Step("validate", "peptideprophet", {"combine": False}),
                       _Step("report", "philosopher-report")],
        edges=[_Edge("convert", "search"), _Edge("search", "validate"), _Edge("validate", "report")])
    cfg = ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary="/bin/true", launcher="", version=None)
        for t in ("msconvert", "msfragger-closed", "peptideprophet", "philosopher-report")})
    jm = JobManager(service=ToolService(cfg), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    fasta = tmp_path / "db.fasta"
    fasta.write_text(FASTA)
    await submit_workflow(jm, template=template, raw_files=list(samples.files.values()), fasta_path=str(fasta),
                          output_root=tmp_path / "out", samples=samples, thread_id=TH)
    assert seen and seen[0]["experiments"] == ["expA_1=a1", "expA_1=a2", "expB_1=b1"]


# ── our commands against FragPipe's own dry-run of the same manifest ────────────────────────
# fixtures: tests/runtime/fixtures/fp_dryrun (copied from phase3/a3/fp-dryrun, FragPipe 24.0)

FIX = Path(__file__).parent / "fixtures" / "fp_dryrun"


def _fp_groups(case: str) -> dict[str, list[str]]:
    """{group: [file stem]} as FragPipe printed it."""
    out: dict[str, list[str]] = {}
    for line in (FIX / f"{case}.groups.txt").read_text().splitlines():
        line = line.strip()
        if line.startswith("Experiment/Group:"):
            cur = out.setdefault(line.split(":", 1)[1].strip(), [])
        elif line.startswith("- "):
            cur.append(Path(line[2:].split("\t")[0]).stem)
    return out


def _fp_psm_dirs(case: str) -> list[str]:
    return [ln.split("\t")[1].split("/")[0] for ln in (FIX / f"{case}.filelist_ionquant.txt").read_text()
            .splitlines() if ln.startswith("--psm")]


@pytest.mark.asyncio
async def test_the_run_writes_each_plexs_annotation_and_hands_ionquant_the_table(tmp_path, store, monkeypatch):
    from topdown_agent.runtime.dag_runner import submit_workflow
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService
    from topdown_agent.service.specs import TOOL_SPECS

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
            seen.append({"tool": tool, **params})
            return ["/bin/sh", "-c", f"cd '{out}' && printf 'Peptide\\n' > psm.tsv"]
        monkeypatch.setitem(TOOL_SPECS, tool, dataclasses.replace(
            TOOL_SPECS[tool], build_command=build))
    stub("philosopher-report")
    stub("ionquant")
    f = _files(tmp_path, {"p1.raw": "1", "p2.raw": "2"})
    rows = [dict(r, file=f[f"{r['sample_key']}.raw"]) for r in TMT]
    samples = SampleSet.build([r["sample_key"] for r in rows], [r["file"] for r in rows], rows=rows,
                              plexes=PLEXES, manifest_id="sm", version=1)
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", map_over="samples"), _Step("search", "msfragger-closed"),
                       _Step("validate", "peptideprophet", {"combine": False}),
                       _Step("report", "philosopher-report"),
                       _Step("quant", "ionquant", params={"perform_isoquant": True})],
        edges=[_Edge("convert", "search"), _Edge("search", "validate"), _Edge("validate", "report"),
               _Edge("report", "quant"), _Edge("convert", "quant")])
    cfg = ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary="/bin/true", launcher="", version=None)
        for t in ("msconvert", "msfragger-closed", "peptideprophet", "philosopher-report", "ionquant")})
    jm = JobManager(service=ToolService(cfg), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    fasta = tmp_path / "db.fasta"
    fasta.write_text(FASTA)
    await submit_workflow(jm, template=template, raw_files=list(samples.files.values()), fasta_path=str(fasta),
                          output_root=tmp_path / "out", samples=samples, thread_id=TH)
    (quant,) = [c for c in seen if c["tool"] == "ionquant"]
    groups = dict(e.split("=", 1) for e in quant["annotation_by_group"])
    assert sorted(groups) == ["plex1_1", "plex2_1"]
    assert Path(groups["plex1_1"]).read_text().splitlines()[0] == "ch1\tp1_s1"
    assert Path(groups["plex2_1"]).read_text().splitlines()[0] == "ch1\tp2_s1"
