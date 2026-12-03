"""A dataset may only serve isobaric workflows that read the right MS level.

TMT/iTRAQ reporter ions live either in the MS2 scan (HCD-MS2 methods) or in a
separate MS3 scan (SPS-MS3 methods, where MS2 is an ion-trap CID scan used
only for identification).  IonQuant is told which to read via `--isolevel`,
which the template fixes from FragPipe's `tmtintegrator.quant_level`.  Point an
`--isolevel 2` workflow at SPS-MS3 data and IonQuant finds no reporter ions:
the run still exits 0, and the abundance tables come out all but empty.

Measured on the real files (`--isolevel` is the *only* thing changed; same
psm.tsv, same mzML, same everything else):

    fp-tmt16         PXD014369 a13327   isolevel 2 →    2/9628 PSMs quantified
                                        isolevel 3 → 6048/9628
    fp-tmt16-phospho PXD014369 a13313   isolevel 2 →    2/842
                                        isolevel 3 →  842/842

`reporter_ms_level` in datasets.yml records the acquisition, read off each
mzML's filter strings: MS3 scans present *and* the dominant MS2 filter being
`ITMS … @cid` (ion-trap CID cannot carry the reporter region) means the
reporter ions are in MS3.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_YML = REPO_ROOT / "scripts" / "e2e" / "datasets.yml"
TEMPLATES_DIR = REPO_ROOT / "templates" / "official"


def _isolevel_by_workflow() -> dict[str, int]:
    out: dict[str, int] = {}
    for path in TEMPLATES_DIR.rglob("*.yaml"):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        for step in doc.get("steps") or []:
            params = step.get("params") or {}
            if step.get("tool") == "ionquant" and params.get("perform_isoquant"):
                out[doc["id"]] = int(params.get("isolevel", 2))
    return out


def _pairs() -> list[tuple[str, str, int, int]]:
    spec = yaml.safe_load(DATASETS_YML.read_text(encoding="utf-8"))
    isolevel = _isolevel_by_workflow()
    pairs = []
    for entry in spec["datasets"]:
        level = (entry.get("metadata") or {}).get("reporter_ms_level")
        if level is None:
            continue
        for workflow in entry.get("workflows") or []:
            if workflow in isolevel:
                pairs.append((entry["id"], workflow, int(level), isolevel[workflow]))
    return pairs


def test_every_isobaric_dataset_declares_its_reporter_level():
    """Guards the annotation itself: a new TMT dataset must say MS2 or MS3."""
    spec = yaml.safe_load(DATASETS_YML.read_text(encoding="utf-8"))
    isolevel = _isolevel_by_workflow()
    missing = [
        entry["id"] for entry in spec["datasets"]
        if any(w in isolevel for w in (entry.get("workflows") or []))
        and (entry.get("metadata") or {}).get("reporter_ms_level") is None
    ]
    assert not missing, (
        f"isobaric datasets without metadata.reporter_ms_level: {missing} — "
        f"read it off the mzML filter strings before wiring workflows to it"
    )


@pytest.mark.parametrize(
    "dataset_id,workflow,dataset_level,workflow_isolevel",
    _pairs(),
    ids=lambda v: v if isinstance(v, str) else str(v),
)
def test_workflow_isolevel_matches_dataset_acquisition(
    dataset_id: str, workflow: str, dataset_level: int, workflow_isolevel: int
):
    assert workflow_isolevel == dataset_level, (
        f"{dataset_id} is an MS{dataset_level} reporter acquisition but lists "
        f"{workflow}, which quantifies at MS{workflow_isolevel} — IonQuant "
        f"would extract no reporter ions and the abundance tables would be "
        f"empty despite a zero exit code"
    )
