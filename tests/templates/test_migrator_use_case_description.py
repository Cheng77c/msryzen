"""L2-F2: the generator reproduces the committed use-case descriptions.

The source FragPipe .workflow files are not in the repo, so build_template cannot be rerun here. The description is
composed by `description_for(source_file, dropped, steps)`; this test feeds it what the committed YAML records
(source file, the dropped msbooster layer, the steps) and requires the committed description back.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("migrator", REPO / "scripts/migrate_fragpipe_workflows.py")
migrator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migrator)

NAMES = ["fp-basic-search", "fp-stellar-dda", "fp-stellar-gpfdia"]


@pytest.mark.parametrize("name", NAMES)
def test_generator_reproduces_committed_description(name):
    doc = yaml.safe_load((REPO / f"templates/official/migrated/{name}.yaml").read_text(encoding="utf-8"))
    source_file = Path(doc["metadata"]["source"]).name
    got = migrator.description_for(source_file, {"msbooster"}, doc["steps"])
    assert got == doc["description"]


def test_other_workflows_keep_the_plain_description():
    got = migrator.description_for("LFQ-MBR.workflow", {"msbooster"}, [])
    assert got.startswith("Migrated from FragPipe 'LFQ-MBR.workflow'.")
    assert "Requires user-supplied target FASTA (the `database` step builds the decoy variant)." in got


@pytest.mark.parametrize("name", NAMES)
def test_generator_serialization_reproduces_committed_file_bytes(name):
    """Header plus body, byte for byte.

    The source .workflow files are not in the repo, so this starts from the committed document (steps, edges and
    metadata as loaded), recomputes the description with `description_for` and serializes it with the generator's
    own `render_template`, the function `main` writes files with. Folding of the description line is therefore the
    serializer's, not hand-made."""
    path = REPO / f"templates/official/migrated/{name}.yaml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["description"] = migrator.description_for(Path(doc["metadata"]["source"]).name, {"msbooster"}, doc["steps"])
    assert migrator.render_template(doc) == path.read_text(encoding="utf-8")


def test_stellar_wording_matches_the_parameters():
    table = yaml.safe_load((REPO / "scripts/fragpipe_template_descriptions.yaml").read_text(encoding="utf-8"))
    dda, gpf = table["Stellar-DDA.workflow"], table["Stellar-GPFDIA.workflow"]
    assert "1 Da" not in dda["zh"] and "1.5 Da" in dda["zh"]  # precursor_mass_lower/upper = -1.5/+1.5
    assert "DDA mode" in gpf["en"] and "quantification" in gpf["en"]  # to_pepxml data_type DDA, no DIA-NN step
