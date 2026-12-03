"""Per-experiment report tables keep the owners of their pepXML inputs."""
from pathlib import Path

import pytest

from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service.specs import TOOL_SPECS
from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.runtime.test_samples_pairing import INTERACT, Rig, _files, _run, store


@pytest.mark.parametrize("experiments", [["*"], ["left=A1", "right=A10"], ["pooled=*"]])
async def test_report_tables_follow_experiment_members(tmp_path, store, monkeypatch, experiments):
    from topdown_agent.service.specs import _report_experiments

    rig = Rig(tmp_path, monkeypatch, pep_style="plain")
    monkeypatch.setitem(TOOL_SPECS, "peptideprophet", rig._stub(
        TOOL_SPECS["peptideprophet"], "peptideprophet", lambda inputs, out: [
            ("write", f"interact-{Path(p).stem}.pep.xml", INTERACT)
            for p in inputs if str(p).endswith(".pepXML")]))

    def report(inputs, out):
        groups = _report_experiments([Path(p) for p in inputs if str(p).endswith(".pep.xml")], experiments)
        for group in groups:
            (out / group).mkdir(exist_ok=True)
        return [("write", f"{group}/psm.tsv", group) for group in groups]

    monkeypatch.setitem(TOOL_SPECS, "philosopher-report", rig._stub(
        TOOL_SPECS["philosopher-report"], "philosopher-report", report))
    monkeypatch.setitem(TOOL_SPECS, "ionquant", rig._stub(
        TOOL_SPECS["ionquant"], "ionquant", lambda inputs, out: [("write", "ion.tsv", "ions")]))
    files = _files(tmp_path, {"A1.mzML": "a", "A10.mzML": "b"})
    samples = SampleSet.build(("N07", "N08"), files.values())
    template = _Template(id="report-pair", steps=[
        _Step("search", "msfragger-closed"), _Step("validate", "peptideprophet", {"combine": False}),
        _Step("report", "philosopher-report", {"experiments": experiments}),
        _Step("quant", "ionquant", map_over="samples")],
        edges=[_Edge("search", "validate"), _Edge("validate", "report"), _Edge("report", "quant")])
    ref = await _run(tmp_path, store, template, samples, list(files.values()))
    if experiments == ["pooled=*"]:
        quant = [s for s in ref.steps if s.tool == "ionquant"]
        assert not ref.ok and len(quant) == 2
        assert all(s.status == "SUBMIT_FAILED" and "PAIRING_AMBIGUOUS" in (s.error or "") for s in quant)
        assert not rig.of("ionquant")
    else:
        assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
        got = {Path(raw).stem: [Path(p).parent.name for p in c["sources"] if p.endswith("psm.tsv")]
               for c in rig.of("ionquant") for raw in c["sources"] if raw.endswith(".mzML")}
        groups = ("A1", "A10") if experiments == ["*"] else ("left", "right")
        assert got == {"A1": [groups[0]], "A10": [groups[1]]}
