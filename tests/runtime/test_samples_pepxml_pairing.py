"""Sample ownership across the search and PeptideProphet naming conventions."""
from pathlib import Path, PureWindowsPath

import pytest

from topdown_agent.runtime import samples as sample_mod
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service.specs import TOOL_SPECS
from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.runtime.test_samples_pairing import INTERACT, Rig, _files, _run, store


@pytest.mark.parametrize("windows", [False, True], ids=["posix", "windows"])
@pytest.mark.parametrize("source_name,product_name", [
    ("{run}.pepXML", "interact-{run}.pep.xml"),
    ("interact-{run}.pep.xml", "interact-{run}.mod.pep.xml"),
])
def test_search_and_validation_products_keep_their_sample(monkeypatch, windows,
                                                        source_name, product_name):
    path = PureWindowsPath if windows else Path
    if windows:
        monkeypatch.setattr(sample_mod, "Path", PureWindowsPath)
    root = path("C:/Users/14175/OneDrive/文档/Topdown-e2e/run" if windows else "/data/run")
    keys = ("N07", "N08")
    runs = ("sampleA_rank1", "sampleA_rank2")
    raws = [str(root / "数据" / f"{run}.mzML") for run in runs]
    manifest = SampleSet.build(keys, raws)
    search = [str(root / "search" / source_name.format(run=run)) for run in runs]
    validated = [str(root / "validate" / product_name.format(run=run.lower())) for run in runs]
    reads = ["\\\\?\\" + raw.replace("C:", "c:", 1) for raw in raws] if windows else raws
    assert [manifest.key_of_file(p) for p in reads] == list(keys)
    stems = sample_mod.input_stems(reads, manifest, {})
    owners = {p: sample_mod.attribute(path(p).name, stems)[1] for p in search}
    assert owners == dict(zip(search, keys))
    stems = sample_mod.input_stems(search, manifest, owners)
    assert sample_mod.unmatched_products(validated, stems) == []
    for key, product in zip(keys, validated):
        assert sample_mod.split_products(validated, stems, key) == ([product], [])


@pytest.mark.asyncio
async def test_lfq_with_peptideprophet_pairs_both_quantification_shards(tmp_path, store, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, pep_style="plain")
    for tool, produce in (
        ("peptideprophet", lambda inputs, out: [
            ("write", f"interact-{Path(p).stem.lower()}.pep.xml", INTERACT)
            for p in inputs if Path(p).suffix.lower() == ".pepxml"]),
        ("philosopher-report", lambda inputs, out: [("write", "psm.tsv", "psms")]),
        ("ionquant", lambda inputs, out: [("write", "combined_protein.tsv", "quantified"),
                                         ("write", "combined_ion.tsv", "ions")]),
    ):
        monkeypatch.setitem(TOOL_SPECS, tool, rig._stub(TOOL_SPECS[tool], tool, produce))
    files = _files(tmp_path, {"sampleA.mzML": "a", "sampleB.mzML": "b"})
    samples = SampleSet.build(("sampleA", "sampleB"), files.values())
    template = _Template(
        id="lfq-peptideprophet", steps=[
            _Step("search", "msfragger-closed"),
            _Step("validate", "peptideprophet", {"combine": False}),
            _Step("report", "philosopher-report"),
            _Step("quant", "ionquant", map_over="samples"),
        ], edges=[_Edge("search", "validate"), _Edge("validate", "report"),
                  _Edge("report", "quant")])
    ref = await _run(tmp_path, store, template, samples, list(samples.files.values()))
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    assert {s.step_id for s in ref.steps if s.tool == "ionquant" and s.status == "COMPLETED"} == {
        "quant[sampleA]", "quant[sampleB]"}
    assert sorted(sorted(n for n in c["inputs"] if n.endswith(".mzML"))
                  for c in rig.of("ionquant")) == [["sampleA.mzML"], ["sampleB.mzML"]]
