"""P3-A3: the aggregating steps are driven by the manifest (design 4.1-4.3, DEC-093).

Formats are those of FragPipe 24's own dry-run (evidence: phase3/a3/fp-dryrun):
group directory = ``<experiment>_<bioreplicate>`` (``<experiment>`` when the bioreplicate is
empty), IonQuant's isobaric pass takes one ``--annotation <group>/psm.tsv=<file>`` per group,
and FragPipe refuses annotation sample names that repeat across plexes."""
from __future__ import annotations

import dataclasses
import shlex
from pathlib import Path

import pytest

from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.runtime.test_samples_pairing import FASTA, TH, Rig, _files, store  # noqa: F401  (fixture)
from tests.service._plans import chain
from topdown_agent.runtime import sample_derive as sd
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS, _report_experiments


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

def test_experiments_come_from_experiment_and_bioreplicate(tmp_path):
    d = sd.derive("philosopher-report", {}, _set(LFQ), tmp_path)
    assert d.params == {"experiments": ["expA_1=a1", "expA_1=a2", "expB_1=b1"]}
    # ... and the report's own grouping turns that into FragPipe's two group directories
    pep = [Path(f"interact-{k}.pep.xml") for k in ("a1", "a2", "b1")]
    assert sorted(_report_experiments(pep, d.params["experiments"])) == ["expA_1", "expB_1"]


def test_an_empty_bioreplicate_names_the_group_by_experiment_alone(tmp_path):
    rows = [_row("a1", "expA"), _row("a2", "expA"), _row("b1", "expB")]
    assert sd.derive("philosopher-report", {}, _set(rows), tmp_path).params["experiments"] == [
        "expA=a1", "expA=a2", "expB=b1"]


def test_no_experiment_column_keeps_one_experiment(tmp_path):
    rows = [_row("a1"), _row("a2")]
    assert sd.derive("philosopher-report", {}, _set(rows), tmp_path).params == {}


def test_the_users_own_experiments_win(tmp_path):
    mine = {"experiments": ["all=*"]}
    assert sd.derive("philosopher-report", mine, _set(LFQ), tmp_path).params == {}


def test_a_partly_empty_experiment_column_is_refused_at_run_time_too(tmp_path):
    rows = [_row("a1", "expA"), _row("b1")]
    with pytest.raises(sd.DeriveError, match="EXPERIMENT_PARTIAL"):
        sd.derive("philosopher-report", {}, _set(rows), tmp_path)


def test_other_tools_get_nothing(tmp_path):
    assert sd.derive("msfragger-closed", {}, _set(LFQ), tmp_path).params == {}


# ── IonQuant annotation per group (N15) ─────────────────────────────────────────────────────

TMT = [_row("p1", "plex1", "1", "P1"), _row("p2", "plex2", "1", "P2")]
PLEXES = {"P1": _plex(names={f"ch{i}": f"p1_s{i}" for i in range(1, 10)}),
          "P2": _plex(names={f"ch{i}": f"p2_s{i}" for i in range(1, 10)})}


def test_each_plex_gets_its_own_annotation_and_each_group_points_at_it(tmp_path):
    d = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path)
    (p1, t1), (p2, t2) = d.files.items()
    assert d.params == {"annotation_by_group": [f"plex1_1={p1}", f"plex2_1={p2}"]}
    assert t1.splitlines()[0] == "ch1\tp1_s1"
    assert t2.splitlines()[0] == "ch1\tp2_s1"
    # the reference channel has no name in the plex: a name no other plex can share
    assert t1.splitlines()[9].split("\t") == ["ch10", "P1_ch10"]
    assert len(t1.splitlines()) == 10


def test_ms1_runs_get_no_annotation(tmp_path):
    assert sd.derive("ionquant", {"perform_isoquant": False}, _set(TMT, PLEXES), tmp_path).params == {}


def test_the_users_own_annotation_by_group_wins(tmp_path):
    mine = {"perform_isoquant": True, "annotation_by_group": ["plex1_1=/x.txt"]}
    assert sd.derive("ionquant", mine, _set(TMT, PLEXES), tmp_path).params == {}


def test_names_repeated_across_plexes_are_refused_as_fragpipe_does(tmp_path):
    same = {"P1": _plex(names={"ch1": "ctl"}), "P2": _plex(names={"ch1": "ctl"})}
    with pytest.raises(sd.DeriveError, match="ctl"):
        sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, same), tmp_path)


# ── same plex spec within one run (P11, run-time backstop) ──────────────────────────────────

@pytest.mark.parametrize("tool", ["ionquant", "tmtintegrator"])
def test_plexes_of_different_spec_are_refused_at_run_time(tmp_path, tool):
    mixed = {"P1": _plex(n=10), "P2": _plex(ref="ch16", n=16)}
    with pytest.raises(sd.DeriveError, match="PLEX_SPEC_MISMATCH"):
        sd.derive(tool, {"perform_isoquant": True}, _set(TMT, mixed), tmp_path)


# ── the IonQuant command ────────────────────────────────────────────────────────────────────

def _params(**over) -> dict:
    base = {n: pd.default for n, pd in TOOL_SPECS["ionquant"].param_defs.items() if pd.default is not None}
    base.update({"perform_isoquant": True, "isotype": "TMT-10"}, **over)
    return base


def _psms(tmp_path, *groups):
    out = []
    for g in groups:
        p = tmp_path / "rep" / g / "psm.tsv"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("Peptide\n")
        out.append(p)
    return out


def test_ionquant_repeats_annotation_once_per_group(tmp_path):
    a1, a2 = tmp_path / "A1.txt", tmp_path / "A2.txt"
    for a in (a1, a2):
        a.write_text("ch1\ts\n")
    psms = _psms(tmp_path, "plex1_1", "plex2_1")
    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>")
    cmd = chain(TOOL_SPECS["ionquant"].build_command(
        _params(annotation_by_group=[f"plex1_1={a1}", f"plex2_1={a2}"]), (mz, *psms), tmp_path / "out"))
    assert cmd.count("--annotation") == 2
    # the group is the directory the report wrote, whatever the staged copy is called
    assert f"{tmp_path / 'out' / 'plex1_1' / 'psm.tsv'}={a1}" in cmd
    assert f"{tmp_path / 'out' / 'plex2_1' / 'psm.tsv'}={a2}" in cmd


def test_a_single_group_is_found_before_it_is_staged_under_the_output_folder(tmp_path):
    a1 = tmp_path / "A1.txt"
    a1.write_text("ch1\ts\n")
    (psm,) = _psms(tmp_path, "plex1_1")
    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>")
    cmd = chain(TOOL_SPECS["ionquant"].build_command(
        _params(annotation_by_group=[f"plex1_1={a1}"]), (mz, psm), tmp_path / "out"))
    assert f"{tmp_path / 'out' / 'psm.tsv'}={a1}" in cmd


def test_a_group_without_annotation_is_refused_by_name_not_given_another_groups(tmp_path):
    a1 = tmp_path / "A1.txt"
    a1.write_text("ch1\ts\n")
    psms = _psms(tmp_path, "plex1_1", "plex2_1")
    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>")
    with pytest.raises(InputError, match="plex2_1"):
        TOOL_SPECS["ionquant"].build_command(_params(annotation_by_group=[f"plex1_1={a1}"]), (mz, *psms),
                                             tmp_path / "out")


def test_the_single_annotation_file_still_covers_groups_the_table_lacks(tmp_path):
    a1, one = tmp_path / "A1.txt", tmp_path / "one.txt"
    for a in (a1, one):
        a.write_text("ch1\ts\n")
    psms = _psms(tmp_path, "plex1_1", "plex2_1")
    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>")
    cmd = chain(TOOL_SPECS["ionquant"].build_command(
        _params(annotation_by_group=[f"plex1_1={a1}"], annotation_file=str(one)), (mz, *psms), tmp_path / "out"))
    assert f"{tmp_path / 'out' / 'plex2_1' / 'psm.tsv'}={one}" in cmd
    assert f"{tmp_path / 'out' / 'plex1_1' / 'psm.tsv'}={a1}" in cmd


# ── through the real run path ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_report_step_is_handed_the_experiments_the_manifest_derives(tmp_path, store, monkeypatch):
    from topdown_agent.runtime.dag_runner import submit_workflow
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService
    from topdown_agent.service.specs import TOOL_SPECS

    Rig(tmp_path, monkeypatch)
    seen: list[dict] = []

    def build(params, inputs, out):
        if "__td_preview__" not in str(out):
            seen.append(dict(params))
        return ["/bin/true"]
    monkeypatch.setitem(TOOL_SPECS, "philosopher-report", dataclasses.replace(
        TOOL_SPECS["philosopher-report"], build_command=build,
            hooks={**TOOL_SPECS["philosopher-report"].hooks, "validate_inputs": lambda *a: None}))
    f = _files(tmp_path, {f"{k}.raw": k for k in ("a1", "a2", "b1")})
    rows = [dict(_row(k, e, "1"), file=f[f"{k}.raw"]) for k, e in (("a1", "expA"), ("a2", "expA"), ("b1", "expB"))]
    samples = SampleSet.build([r["sample_key"] for r in rows], [r["file"] for r in rows], rows=rows,
                              manifest_id="sm", version=1)
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", map_over="samples"),
                       _Step("search", "msfragger-closed"), _Step("report", "philosopher-report")],
        edges=[_Edge("convert", "search"), _Edge("search", "report")])
    cfg = ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary="/bin/true", launcher="", version=None)
        for t in ("msconvert", "msfragger-closed", "philosopher-report")})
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


@pytest.mark.parametrize("case,rep", [("lfq-rep", "1"), ("lfq-norep", None)])
def test_our_groups_are_the_directories_fragpipe_made(case, rep, tmp_path):
    fp = _fp_groups(case)
    rows = [_row(k, e, rep) for e, ks in (("expA", ("a1", "a2")), ("expB", ("b1",))) for k in ks]
    entries = sd.derive("philosopher-report", {}, _set(rows), tmp_path).params["experiments"]
    ours = _report_experiments([Path(f"interact-{r['sample_key']}.pep.xml") for r in rows], entries)
    assert {g: [p.name.split("-")[1].split(".")[0] for p in ps] for g, ps in ours.items()} == fp
    assert list(ours) == _fp_psm_dirs(case)          # the psm.tsv directories IonQuant is given


def test_our_isobaric_annotation_arguments_have_fragpipes_shape(tmp_path):
    fp_args = (FIX / "tmt-refu.annotation_args.txt").read_text().split()
    fp_pairs = [a.split("=", 1) for a in fp_args if a != "--annotation"]
    fp_shape = [(Path(psm).parent.name, Path(ann).parent.name) for psm, ann in fp_pairs]
    assert fp_shape == [("plex1_1", "plex1"), ("plex2_1", "plex2")]          # group -> its own plex file
    d = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path / "ann")
    for path, text in d.files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    psms = []
    for g in _fp_psm_dirs("tmt-refu"):
        p = tmp_path / "rep" / g / "psm.tsv"
        p.parent.mkdir(parents=True)
        p.write_text("Peptide\n")
        psms.append(p)
    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>")
    cmd = shlex.split(chain(TOOL_SPECS["ionquant"].build_command(_params(**d.params), (mz, *psms), tmp_path / "out")))
    ours = [cmd[i + 1].split("=", 1) for i, a in enumerate(cmd) if a == "--annotation"]
    assert [Path(psm).parent.name for psm, ann in ours] == ["plex1_1", "plex2_1"]
    assert [Path(ann) for _, ann in ours] == list(d.files)
    assert len(ours) == len(fp_pairs) == 2 and ours[0][1] != ours[1][1]       # one file per plex, repeated flag


@pytest.mark.asyncio
async def test_the_run_writes_each_plexs_annotation_and_hands_ionquant_the_table(tmp_path, store, monkeypatch):
    from topdown_agent.runtime.dag_runner import submit_workflow
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService
    from topdown_agent.service.specs import TOOL_SPECS

    Rig(tmp_path, monkeypatch)
    seen: list[dict] = []

    def stub(tool):
        def build(params, inputs, out):
            if "__td_preview__" in str(out):
                return ["/bin/true"]
            seen.append({"tool": tool, **params})
            return ["/bin/sh", "-c", f"cd '{out}' && printf 'Peptide\\n' > psm.tsv"]
        monkeypatch.setitem(TOOL_SPECS, tool, dataclasses.replace(
            TOOL_SPECS[tool], build_command=build,
                hooks={**TOOL_SPECS[tool].hooks, "validate_inputs": lambda *a: None}))
    stub("philosopher-report")
    stub("ionquant")
    f = _files(tmp_path, {"p1.raw": "1", "p2.raw": "2"})
    rows = [dict(r, file=f[f"{r['sample_key']}.raw"]) for r in TMT]
    samples = SampleSet.build([r["sample_key"] for r in rows], [r["file"] for r in rows], rows=rows,
                              plexes=PLEXES, manifest_id="sm", version=1)
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", map_over="samples"), _Step("search", "msfragger-closed"),
                       _Step("report", "philosopher-report"),
                       _Step("quant", "ionquant", params={"perform_isoquant": True})],
        edges=[_Edge("convert", "search"), _Edge("search", "report"), _Edge("report", "quant"),
               _Edge("convert", "quant")])
    cfg = ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary="/bin/true", launcher="", version=None)
        for t in ("msconvert", "msfragger-closed", "philosopher-report", "ionquant")})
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
