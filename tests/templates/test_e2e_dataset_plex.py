"""An e2e dataset may only claim isobaric workflows its annotation can feed.

`scripts/e2e/run_template_campaign.py` builds one case per (dataset, workflow)
pair straight out of `datasets.yml` and hands the dataset's `annotation` file
to every workflow it lists.  IonQuant's isobaric pass rejects an annotation
whose row count differs from the plex:

    [ERROR] - The annotation file .../annotation.txt does not have the
              number of rows equal to tmt-35

`fp-tmt35` was listed under `pxd077673-tmtpro` (a TMTpro 16-plex dataset) even
after commit 7bcf06a repointed it to `pxd054559-tmt35`; the stale listing is
what the campaign kept running, so the workflow could never pass.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_YML = REPO_ROOT / "scripts" / "e2e" / "datasets.yml"
TEMPLATES_DIR = REPO_ROOT / "templates" / "official"

# Pre-existing plex mismatches, each a separate open defect and each already
# blocked earlier in the chain, so none is exercised today:
#   fp-tmt10-ms3-phospho  — TMT-10 workflow, only dataset is a TMT16 one; the
#                           run dies at percolator-to-pepxml first.
#   fp-glyco-n-tmt        — FragPipe's glyco-N-TMT.workflow is TMT-11 and no
#                           11-plex glyco dataset exists; the run dies at
#                           philosopher report first.
_KNOWN_OPEN = {
    ("pxd022511-chemprot-tmt16", "fp-tmt10-ms3-phospho"),
    ("pxd077673-tmtpro", "fp-glyco-n-tmt"),
    ("pxd054874-glyco-n-tmt", "fp-glyco-n-tmt"),
}


def _channel_num_by_workflow() -> dict[str, int]:
    out: dict[str, int] = {}
    for path in TEMPLATES_DIR.rglob("*.yaml"):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        for step in doc.get("steps") or []:
            if step.get("tool") == "tmtintegrator":
                channels = (step.get("params") or {}).get("channel_num")
                if isinstance(channels, int):
                    out[doc["id"]] = channels
    return out


def _pairs() -> list[tuple[str, str, str, int]]:
    spec = yaml.safe_load(DATASETS_YML.read_text(encoding="utf-8"))
    channels = _channel_num_by_workflow()
    pairs = []
    for entry in spec["datasets"]:
        annotation = entry.get("annotation")
        for workflow in entry.get("workflows") or []:
            if workflow not in channels or not annotation:
                continue
            pairs.append((entry["id"], workflow, annotation, channels[workflow]))
    return pairs


@pytest.mark.parametrize(
    "dataset_id,workflow,annotation,channel_num",
    _pairs(),
    ids=lambda v: v if isinstance(v, str) else str(v),
)
def test_annotation_row_count_matches_the_workflow_plex(
    dataset_id: str, workflow: str, annotation: str, channel_num: int
):
    if (dataset_id, workflow) in _KNOWN_OPEN:
        pytest.skip("known open plex mismatch, tracked separately")
    path = Path(annotation)
    if not path.exists():
        pytest.skip(f"annotation not present on this host: {annotation}")
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == channel_num, (
        f"{dataset_id} lists {workflow} ({channel_num}-plex) but its annotation "
        f"{annotation} has {len(rows)} channels — IonQuant's isobaric pass "
        f"rejects the run"
    )
