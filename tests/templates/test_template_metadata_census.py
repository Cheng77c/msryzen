"""S4 (PF-52, PF-57): a template's description tells the agent what database and what labelling it needs.

The agent picks a template from its description. `bottomup-lfq` did not say it needs a target+decoy FASTA, so the agent
configured it with a plain FASTA; `fp-tmt16` did not say TMTpro, so "TMTpro 16" ranked another template first. Every
template is classified by what its steps do, and its description must say so:

- a `philosopher-database` step builds the decoys            -> "target FASTA"
- closed MSFragger search with no such step                   -> "target+decoy"
- TopPIC / MSPathFinderT (decoys are made by the tool)        -> "target-only"
- labelled quantification (isotype / *_labels in the steps)   -> the label name and channel count
Only descriptions are checked; steps, parameters and wiring are not touched.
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

TEMPLATES = sorted((REPO / "templates/official").rglob("*.yaml"))


def decoy_phrase(doc: dict) -> str:
    tools = {s["tool"] for s in doc["steps"]}
    if "philosopher-database" in tools:
        return "target FASTA"
    if "msfragger-closed" in tools:
        return "target+decoy"
    if tools & {"toppic", "mspathfindert"}:
        return "target-only"
    raise AssertionError(f"{doc['id']}: no rule says which database this template needs; classify it in decoy_phrase()")


def problems(doc: dict) -> list[str]:
    desc = doc["description"]
    out = []
    want = decoy_phrase(doc)
    if want not in desc:
        out.append(f"description lacks {want!r}")
    label = migrator.label_summary(doc["steps"]).strip()
    if label and label not in desc:
        out.append(f"description lacks the labelling sentence {label!r}")
    return out


def test_there_are_83_templates():
    assert len(TEMPLATES) == 83


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.stem)
def test_description_states_database_and_labelling(path):
    assert problems(yaml.safe_load(path.read_text(encoding="utf-8"))) == []


@pytest.mark.parametrize("stem, phrase", [
    ("fp-tmt16", "TMTpro 16-plex"), ("fp-tmt18-phospho", "TMTpro 18-plex"), ("fp-tmt10", "TMT 10-plex"),
    ("fp-glyco-n-tmt", "TMT 11-plex"), ("fp-itraq4", "iTRAQ 4-plex"), ("fp-silac3", "SILAC 3-plex"),
    ("fp-chemprot-abpp-iadtb-tmt16", "TMTpro 16-plex"),
])
def test_label_templates_name_the_reagent(stem, phrase):
    path = next(p for p in TEMPLATES if p.stem == stem)
    assert phrase in yaml.safe_load(path.read_text(encoding="utf-8"))["description"]


def test_the_check_reports_a_description_that_says_nothing():
    """Rule 17: the check must fail on the shapes it is there for."""
    steps_lfq = [{"step_id": "search", "tool": "msfragger-closed", "params": {}}]
    assert problems({"id": "x", "description": "MSFragger → IonQuant.", "steps": steps_lfq}) == ["description lacks 'target+decoy'"]
    steps_tmt = [{"step_id": "database", "tool": "philosopher-database", "params": {}},
                 {"step_id": "quant", "tool": "ionquant", "params": {"isotype": "TMT-16", "channel_num": 16}}]
    got = problems({"id": "x", "description": "Requires user-supplied target FASTA. Migrated from TMT16.", "steps": steps_tmt})
    assert len(got) == 1 and "TMTpro 16-plex" in got[0]
    with pytest.raises(AssertionError, match="classify it"):
        problems({"id": "x", "description": "d", "steps": [{"step_id": "a", "tool": "diann", "params": {}}]})
