"""rv25: the shipped LFQ defaults must preserve explicit sample grouping."""
from pathlib import Path
import json

import pytest
import yaml

from topdown_agent.runtime.sample_derive import derive
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service.specs import _report_experiments
from topdown_agent.templates import validate


@pytest.mark.parametrize("name", ["fp-lfq-mbr", "fp-lfq-phospho", "fp-lfq-ubiquitin", "bottomup-lfq"])
def test_lfq_template_keeps_the_manifest_experiment_and_biological_replicate(tmp_path, name):
    template = validate(yaml.safe_load((Path("templates/official") / (("" if name == "bottomup-lfq" else "migrated/") + name + ".yaml")).read_text()))
    report = next(step for step in template.steps if step.tool == "philosopher-report")
    rows = [{"sample_key": key, "experiment": "treated", "bio_rep": "1"} for key in ("fraction1", "fraction2")]
    samples = SampleSet.build([r["sample_key"] for r in rows],
                             [str(tmp_path / (r["sample_key"] + ".mzML")) for r in rows], rows=rows)
    params = dict(report.params)
    params.update(derive("philosopher-report", params, samples, tmp_path / "annotations").params)
    groups = _report_experiments([tmp_path / "interact-fraction1.pep.xml",
                                  tmp_path / "interact-fraction2.pep.xml"], params.get("experiments"))
    print(json.dumps({"template": name, "experiments": params.get("experiments"),
                      "groups": {k: [p.name for p in v] for k, v in (groups or {}).items()}}))
    assert groups is not None and set(groups) == {"treated_1"}, groups
    assert len(groups["treated_1"]) == 2
