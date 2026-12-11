"""P3-A2 / G3-1: a run with a sample manifest shards by sample_key and pairs by provenance.

The real ToolService, JobManager, dag_runner, binding and `_prepare_inputs` run; only the
executable of each tool is replaced (the real spec stays, with its staging flags), and the stub
records what the real binder handed it. Without a manifest nothing here is reachable
(test_input_protection_shards keeps the first-dot rules)."""
from __future__ import annotations

import dataclasses
import shlex
from pathlib import Path

import pytest
import pytest_asyncio

from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.runtime.sharding import run_stem
from topdown_agent.runtime.store import JobStore
from topdown_agent.service import staging
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.helpers.state import make_job_store, seed_thread

TH = "t-test"

FASTA = ">sp|P1|A\nPEPTIDEK\n>rev_sp|P1|A\nKEDITPEP\n"

# What PeptideProphet writes when it scored something: its own check fails a run
# whose interact file holds no peptideprophet_result.
INTERACT = '<msms_pipeline_analysis><peptideprophet_result probability="0.99"/></msms_pipeline_analysis>'


class Rig:
    """Stub tools and a record of what each execution was handed."""

    def __init__(self, tmp_path: Path, monkeypatch, *, pep_style: str = "interact") -> None:
        self.tmp_path = tmp_path
        self.pep_style = pep_style
        self.calls: list[dict] = []
        monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
        for tool, produce in (("msconvert", self._convert), ("msfragger-closed", self._search),
                              ("percolator", self._rescore), ("crystalc", self._crystalc),
                              ("topfd", self._topfd)):
            monkeypatch.setitem(TOOL_SPECS, tool, self._stub(TOOL_SPECS[tool], tool, produce))

    def _stub(self, real, tool, produce):
        def build(params, inputs, output_root):
            if "__td_preview__" in str(output_root):      # the service previews the command first
                return ["/bin/true"]
            out_dir = Path(output_root)
            sources = [staging.staged_source(out_dir, Path(p)) or p for p in inputs]
            names = [Path(p).name for p in inputs]
            shard = next((part.split("__", 1)[1] for part in out_dir.parts if "__" in part
                          and part.split("__", 1)[0] in ("rescore", "ptm", "deconv", "convert")), None)
            self.calls.append({"tool": tool, "shard": shard, "inputs": names,
                               "paths": [str(p) for p in inputs],
                               "sources": [str(s) for s in sources],
                               "texts": [Path(p).read_text() for p in inputs if Path(p).is_file()
                                         and Path(p).suffix.lower() in (".raw", ".mzml")],
                               "staged": sorted(q.name for q in out_dir.iterdir())})
            # products are written by the program while it runs (an earlier file would not count)
            lines = [f"cd {shlex.quote(str(output_root))}"]
            for kind, name, body in produce(list(inputs), Path(output_root)):
                lines.append(f"cp {shlex.quote(body)} {shlex.quote(name)}" if kind == "copy"
                             else f"printf %s {shlex.quote(body)} > {shlex.quote(name)}")
            return ["/bin/sh", "-c", "\n".join(lines)]
        return dataclasses.replace(real, build_command=build)

    def of(self, tool: str) -> list[dict]:
        return [c for c in self.calls if c["tool"] == tool]

    # stubs: the products are named after the run, as the real tools do
    def _convert(self, inputs, out):
        return [("copy", f"{run_stem(Path(p).name)}.mzML", str(p))
                for p in inputs if Path(p).suffix.lower() == ".raw"] + [
                ("copy", f"{run_stem(Path(p).name)}_2.mzML", str(p))
                for p in inputs if Path(p).suffix.lower() == ".mzml"]

    def _search(self, inputs, out):
        made = [("write", "fragger.params", "p")]
        for p in inputs:
            if Path(p).suffix == ".mzML":
                stem = run_stem(Path(p).name)
                pep = f"interact-{stem}.pepXML" if self.pep_style == "interact" else f"{stem}.pepXML"
                made += [("write", f"{stem}.pin", "pin"), ("write", pep, "pep")]
        return made

    def _rescore(self, inputs, out):
        return [("write", n, "x") for n in
                ("target_psms.tsv", "decoy_psms.tsv", "target_proteins.tsv", "decoy_proteins.tsv")]

    def _crystalc(self, inputs, out):
        return [("write", f"{Path(p).stem}_c.pepXML", "c") for p in inputs if Path(p).suffix == ".pepXML"]

    def _topfd(self, inputs, out):
        mz = next(Path(p) for p in inputs if Path(p).suffix == ".mzML")
        return [("copy", f"{mz.stem}_ms2.msalign", str(mz)), ("write", f"{mz.stem}_ms1.feature", "f"),
                ("write", f"{mz.stem}_ms2.feature", "f")]


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


def _mzml(content: str) -> str:
    return f'<?xml version="1.0"?><mzML>{content}</mzML>'


def _files(tmp_path: Path, rel_to_content: dict[str, str]) -> dict[str, str]:
    out = {}
    for rel, content in rel_to_content.items():
        p = tmp_path / "data" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_mzml(content))                 # valid XML + complete mzML document
        out[rel] = str(p)
    return out


async def _run(tmp_path, store, template, samples: SampleSet | None, raws: list[str], **kw):
    cfg = ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary="/bin/true", launcher="", version=None)
        for t in TOOL_SPECS})
    jm = JobManager(service=ToolService(cfg), workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    fasta = tmp_path / "db.fasta"
    fasta.write_text(FASTA)
    return await submit_workflow(
        jm, template=template, raw_files=raws, fasta_path=str(fasta),
        output_root=tmp_path / "out", **({"samples": samples} if samples else {}),
        **{"thread_id": TH, **kw})


def _manifest(pairs: dict[str, str]) -> SampleSet:
    return SampleSet.build(list(pairs), list(pairs.values()), manifest_id="sm-test", version=1)


def _chain() -> _Template:
    return _Template(
        id="samples-chain",
        steps=[_Step("convert", "msconvert", map_over="samples"),
               _Step("search", "msfragger-closed"),
               _Step("rescore", "percolator", map_over="samples"),
               _Step("ptm", "crystalc", map_over="samples")],
        edges=[_Edge("convert", "search"), _Edge("search", "rescore"), _Edge("search", "ptm"),
               _Edge("convert", "ptm")])


KEYS = ["HeLa.rep1", "HeLa.rep2", "HeLa.rep3", "A1", "A10"]


@pytest.mark.asyncio
@pytest.mark.parametrize("pep_style", ["interact", "plain"])
async def test_each_sample_gets_only_its_own_products(tmp_path, store, monkeypatch, pep_style):
    rig = Rig(tmp_path, monkeypatch, pep_style=pep_style)
    f = _files(tmp_path, {f"{k}.raw": k for k in KEYS})
    samples = _manifest({k: f[f"{k}.raw"] for k in KEYS})
    ref = await _run(tmp_path, store, _chain(), samples, list(samples.files.values()))
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    # the shards are the manifest's keys, dots and all, in manifest order
    assert [s.step_id for s in ref.steps if s.step_id.startswith("rescore[")] == [
        f"rescore[{k}]" for k in KEYS]
    # the search read every converted file at once; the real staging put them all in its folder
    (search,) = rig.of("msfragger-closed")
    assert sorted(n for n in search["staged"] if n.endswith(".mzML")) == sorted(f"{k}.mzML" for k in KEYS)
    # percolator: exactly its own .pin ("A10.pin" is not A1's)
    for c in rig.of("percolator"):
        assert c["inputs"] == [f"{c['shard'].split('__')[-1]}.pin"], c
    assert len(rig.of("percolator")) == len(KEYS)
    # crystalc: its own pepXML (also when it is named interact-<run>) and its own spectrum
    pep = (lambda k: f"interact-{k}.pepXML") if pep_style == "interact" else (lambda k: f"{k}.pepXML")
    got = {c["shard"]: sorted(n for n in c["inputs"] if n != "db.fasta") for c in rig.of("crystalc")}
    assert got == {k: sorted([pep(k), f"{k}.mzML"]) for k in KEYS}


@pytest.mark.asyncio
async def test_two_files_with_one_name_in_two_folders_are_two_samples(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    f = _files(tmp_path, {"a/x.raw": "from-a", "b/x.raw": "from-b"})
    samples = _manifest({"a_x": f["a/x.raw"], "b_x": f["b/x.raw"]})
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", map_over="samples"),
                       _Step("deconv", "topfd", map_over="samples")],
        edges=[_Edge("convert", "deconv")])
    ref = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    # each folder's x.raw went to its own shard, and each deconvolution read its own sample's x.mzML
    assert {c["shard"]: c["texts"][0] for c in rig.of("msconvert")} == {
        "a_x": _mzml("from-a"), "b_x": _mzml("from-b")}
    assert {c["shard"]: c["texts"][0] for c in rig.of("topfd")} == {
        "a_x": _mzml("from-a"), "b_x": _mzml("from-b")}


@pytest.mark.asyncio
async def test_a_step_that_reads_every_file_still_refuses_two_files_with_one_name(
        tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch)
    f = _files(tmp_path, {"a/x.raw": "from-a", "b/x.raw": "from-b"})
    samples = _manifest({"a_x": f["a/x.raw"], "b_x": f["b/x.raw"]})
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", map_over="samples"),
                       _Step("search", "msfragger-closed")], edges=[_Edge("convert", "search")])
    ref = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    by = {s.step_id: s for s in ref.steps}
    assert not ref.ok and by["search"].status in ("SUBMIT_FAILED", "FAILED"), by["search"]
    assert "x.mzML" in (by["search"].error or "") and not rig.of("msfragger-closed")


# ── P3-A2 fix1: three silent mixes found by the first review ────────────────────────────────

@pytest.mark.asyncio
async def test_map_over_a_step_id_with_dotted_sample_names_gives_each_its_own_shard(
        tmp_path, store, monkeypatch):
    """Review 1 found `map_over: <step>` sharding by the first dot (HeLa.rep1/HeLa.rep2 became one
    shard `HeLa`, rep2 dropped with the run COMPLETED). FIX-Q: the shard key is the full main name,
    so both are processed, each in its own shard."""
    from topdown_agent.templates.semantic_preflight import preflight_template
    rig = Rig(tmp_path, monkeypatch)
    f = _files(tmp_path, {"HeLa.rep1.raw": "r1", "HeLa.rep2.raw": "r2"})
    samples = _manifest({"HeLa.rep1": f["HeLa.rep1.raw"], "HeLa.rep2": f["HeLa.rep2.raw"]})
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", map_over="samples"),
                       _Step("search", "msfragger-closed"),
                       _Step("rescore", "percolator", map_over="convert")],
        edges=[_Edge("convert", "search"), _Edge("search", "rescore")])
    raws = list(samples.files.values())
    # preflight (real template object is the loader's; the stub carries the same fields)
    from tests.runtime.test_samples_units import _tpl
    t = _tpl([{"step_id": "c", "tool": "msconvert", "map_over": "samples"},
              {"step_id": "s", "tool": "msfragger-closed"},
              {"step_id": "r", "tool": "percolator", "map_over": "c"}],
             [{"from": "c", "to": "s"}, {"from": "s", "to": "r"}])
    codes = [e.code for e in preflight_template(
        t, raw_paths=["/d/HeLa.rep1.mzML", "/d/HeLa.rep2.mzML"], submitting=True, has_samples=True,
        fasta_path="/d/db.fasta").errors]
    assert "SHARD_KEY_CLASH" not in codes
    ref = await _run(tmp_path, store, template, samples, raws)
    by = {s.step_id: s for s in ref.steps}
    assert ref.ok, [(x.step_id, x.status, x.error) for x in ref.steps]
    assert len(rig.of("percolator")) == 2


@pytest.mark.asyncio
async def test_custom_sample_key_with_an_unsharded_step_before_the_search_pairs_by_provenance(
        tmp_path, store, monkeypatch):
    """Review 2: keys N07/N08 differ from the file stems; convert (unsharded) -> search ->
    rescore[samples]. Each rescore must get its own .pin, never the first sample's."""
    rig = Rig(tmp_path, monkeypatch)
    f = _files(tmp_path, {"sampleN07.raw": "a", "sampleN08.raw": "b"})
    samples = _manifest({"N07": f["sampleN07.raw"], "N08": f["sampleN08.raw"]})
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", {"merge": True}), _Step("search", "msfragger-closed"),
                       _Step("rescore", "percolator", map_over="samples")],
        edges=[_Edge("convert", "search"), _Edge("search", "rescore")])
    ref = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    got = {c["shard"]: c["inputs"] for c in rig.of("percolator")}
    assert got == {"N07": ["sampleN07.pin"], "N08": ["sampleN08.pin"]}, got


@pytest.mark.asyncio
async def test_products_nobody_owns_are_refused_not_handed_to_every_sample(
        tmp_path, store, monkeypatch):
    """Review 2, §3.3(4): when the producer's products cannot be tied to any sample (the stub
    names them after a merged run), the per-run step is refused with PAIRING_UNMATCHED."""
    rig = Rig(tmp_path, monkeypatch)
    monkeypatch.setitem(TOOL_SPECS, "msfragger-closed", rig._stub(
        TOOL_SPECS["msfragger-closed"], "msfragger-closed",
        lambda inputs, out: [("write", "all.pin", "pin"), ("write", "all.pepXML", "pep")]))
    f = _files(tmp_path, {"sampleN07.raw": "a", "sampleN08.raw": "b"})
    samples = _manifest({"N07": f["sampleN07.raw"], "N08": f["sampleN08.raw"]})
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", {"merge": True}), _Step("search", "msfragger-closed"),
                       _Step("rescore", "percolator", map_over="samples")],
        edges=[_Edge("convert", "search"), _Edge("search", "rescore")])
    ref = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    by = {s.step_id: s for s in ref.steps}
    assert not ref.ok and not rig.of("percolator")
    assert all("PAIRING_UNMATCHED" in (by[f"rescore[{k}]"].error or "") for k in ("N07", "N08")), by


@pytest.mark.asyncio
async def test_a_failed_sample_shard_costs_only_that_sample_downstream(tmp_path, store, monkeypatch):
    """Review 3: convert[A2] fails; the next `map_over: samples` step runs A1 and A3 and only
    A2 is absent (it was SKIPPED as a whole step before)."""
    rig = Rig(tmp_path, monkeypatch)
    f = _files(tmp_path, {f"{k}.raw": k for k in ("A1", "A2", "A3")})
    Path(f["A2.raw"]).write_text("<mzML>trunc")           # the runner's completeness check fails it
    samples = _manifest({k: f[f"{k}.raw"] for k in ("A1", "A2", "A3")})
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", map_over="samples"),
                       _Step("convert2", "msconvert", map_over="samples")],
        edges=[_Edge("convert", "convert2")])
    ref = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    by = {s.step_id: s for s in ref.steps}
    assert by["convert[A2]"].status != "COMPLETED", by["convert[A2]"]
    assert by.get("convert2[A1]") is not None and by["convert2[A1]"].status == "COMPLETED", by
    assert by["convert2[A3]"].status == "COMPLETED" and "convert2[A2]" not in by


@pytest.mark.asyncio
async def test_reused_unsharded_steps_pair_by_what_their_earlier_run_read(tmp_path, store, monkeypatch):
    """Review 2, reuse half: convert and search come in as reused (no inputs known to the runner);
    their recorded `resolved_inputs` say whose products they are."""
    rig = Rig(tmp_path, monkeypatch)
    f = _files(tmp_path, {"sampleN07.raw": "a", "sampleN08.raw": "b"})
    samples = _manifest({"N07": f["sampleN07.raw"], "N08": f["sampleN08.raw"]})
    template = _Template(
        id="t", steps=[_Step("convert", "msconvert", {"merge": True}), _Step("search", "msfragger-closed"),
                       _Step("rescore", "percolator", map_over="samples")],
        edges=[_Edge("convert", "search"), _Edge("search", "rescore")])
    first = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    assert first.ok, [(s.step_id, s.status, s.error) for s in first.steps]
    by = {s.step_id: s for s in first.steps}
    reused = {sid: {"node_id": by[sid].node_id, "output_files": by[sid].output_files, "source": "pinned"}
              for sid in ("convert", "search")}
    rig.calls.clear()
    second = await _run(tmp_path, store, template, samples, list(samples.files.values()), reused=reused)
    assert second.ok, [(s.step_id, s.status, s.error) for s in second.steps]
    assert not rig.of("msconvert") and not rig.of("msfragger-closed")
    assert {c["shard"]: c["inputs"] for c in rig.of("percolator")} == {
        "N07": ["sampleN07.pin"], "N08": ["sampleN08.pin"]}
