"""MS3 reporter quantification reads from MS3, not MS2.

FragPipe's MS3 workflows set `tmtintegrator.quant_level=3` and pass
`--isolevel 3` to IonQuant (verified in the captured dry-run for TMT10-MS3).
The migrator instead read `tmtintegrator.ms_level` / `quantitation.ms_level`
— keys that appear in **no** official workflow — so every template came out
with `isolevel: 2`.

On an SPS-MS3 run the MS2 is a low-resolution ion-trap CID scan with no
reporter ions at all, so extracting at MS2 yields almost nothing while every
step still exits 0:

    fp-tmt10          (MS2 workflow)  abundance_gene: 248 rows
    fp-tmt10-ms3      (MS3 workflow)  abundance_gene:   3 rows
    fp-tmt16-ms3      (MS3 workflow)  abundance_gene:  13 rows
    fp-tmt10-ms3-phospho             abundance_gene:   0 rows
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OFFICIAL = Path("/opt/fragpipe-tools/fragpipe-24.0/workflows")
MIGRATED = REPO_ROOT / "templates" / "official" / "migrated"


def _load_migrator():
    spec = importlib.util.spec_from_file_location(
        "migrate_fragpipe_workflows",
        REPO_ROOT / "scripts" / "migrate_fragpipe_workflows.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


migrator = _load_migrator()


def test_quant_level_three_selects_ms3_extraction():
    params = migrator.map_ionquant({
        "ionquant.run-ionquant": "true",
        "tmtintegrator.run-tmtintegrator": "true",
        "tmtintegrator.channel_num": "TMT-10",
        "tmtintegrator.quant_level": "3",
    })
    assert params["isolevel"] == 3


def test_quant_level_two_stays_on_ms2():
    params = migrator.map_ionquant({
        "ionquant.run-ionquant": "true",
        "tmtintegrator.run-tmtintegrator": "true",
        "tmtintegrator.channel_num": "TMT-10",
        "tmtintegrator.quant_level": "2",
    })
    assert params["isolevel"] == 2


@pytest.mark.skipif(not OFFICIAL.is_dir(), reason="FragPipe install not available")
@pytest.mark.parametrize(
    "path", sorted(MIGRATED.glob("*.yaml")), ids=lambda p: p.stem
)
def test_every_template_matches_its_workflow_quant_level(path: Path):
    """The migrated isolevel must equal the workflow's quant_level."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    quant = next((s for s in doc.get("steps", []) if s.get("tool") == "ionquant"), None)
    if quant is None or "isolevel" not in (quant.get("params") or {}):
        pytest.skip("no isobaric quant step")
    source = (doc.get("metadata") or {}).get("source", "")
    workflow = OFFICIAL / Path(source).name
    if not workflow.is_file():
        pytest.skip(f"hand-maintained template ({source})")
    cfg = migrator.parse_workflow(workflow)
    expected = 3 if cfg.get("tmtintegrator.quant_level", "2").strip() == "3" else 2
    assert quant["params"]["isolevel"] == expected, (
        f"{path.stem}: workflow says quant_level="
        f"{cfg.get('tmtintegrator.quant_level')} but template extracts at MS"
        f"{quant['params']['isolevel']} — on an SPS-MS3 run the MS2 carries no "
        f"reporter ions, so quantification comes back empty while exiting 0"
    )
