"""TMT-Integrator report knobs the migrator silently dropped.

`map_tmtintegrator()` translated 22 of the 34 `tmtintegrator.*` keys the
official workflows write. Four of the missing ones are real settings that
FragPipe puts into its own `tmt-integrator-conf.yml` (captured dry-run truth
in /share/jubao/fp-dryrun/rewds/<workflow>/run/tmt-integrator-conf.yml):

    glyco-N-TMT      glyco_qval: 0.01   use_glycan_composition: true
    TMT10            max_pep_prob_thres: 0.9
    TMT18-Astral     max_pep_prob_thres: 0.9   min_resolution: 45000

and one more reaches IonQuant instead of TMT-Integrator:

    TMT10            ionquant.IonQuant ... --isotol 20.0   (tmtintegrator.tolerance=20)
    TMT18-Astral     ionquant.IonQuant ... --isotol 10.0   (tmtintegrator.tolerance=10)

Dropping them means the glyco-TMT template indexes its site reports by glycan
mass instead of composition and applies no glycan q-value filter at all, every
TMT template loses the "always keep a peptide this confident" threshold, the
Astral template loses its reporter-resolution requirement, and every reporter
extraction runs at IonQuant's built-in 10 ppm instead of FragPipe's 20 ppm.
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


def test_glyco_tmt_keys_are_migrated():
    """glyco-N-TMT's two glycan knobs must survive the translation."""
    params = migrator.map_tmtintegrator({
        "tmtintegrator.channel_num": "TMT-11",
        "tmtintegrator.use_glycan_composition": "true",
        "tmtintegrator.glyco_qval": "0.01",
    })
    assert params["use_glycan_composition"] is True
    assert params["glyco_qval"] == pytest.approx(0.01)


def test_glyco_keys_fall_back_to_spec_defaults():
    params = migrator.map_tmtintegrator({"tmtintegrator.channel_num": "TMT-10"})
    assert params["use_glycan_composition"] is False
    assert params["glyco_qval"] == pytest.approx(-1.0)


def test_max_pep_prob_thres_and_min_resolution_are_migrated():
    params = migrator.map_tmtintegrator({
        "tmtintegrator.channel_num": "TMT-18",
        "tmtintegrator.max_pep_prob_thres": "0.9",
        "tmtintegrator.min_resolution": "45000",
    })
    assert params["max_pep_prob_thres"] == pytest.approx(0.9)
    assert params["min_resolution"] == pytest.approx(45000.0)


def test_reporter_tolerance_reaches_ionquant():
    """FragPipe passes `tmtintegrator.tolerance` to IonQuant as --isotol."""
    params = migrator.map_ionquant({
        "ionquant.run-ionquant": "true",
        "tmtintegrator.run-tmtintegrator": "true",
        "tmtintegrator.channel_num": "TMT-10",
        "tmtintegrator.tolerance": "20",
    })
    assert params["isotol_ppm"] == pytest.approx(20.0)


def test_reporter_tolerance_absent_without_isobaric_quant():
    params = migrator.map_ionquant({
        "ionquant.run-ionquant": "true",
        "tmtintegrator.tolerance": "20",
    })
    assert "isotol_ppm" not in params


# ── whole-repo fidelity gate ────────────────────────────────────────────
_TMTI_KEYS: tuple[tuple[str, str, type], ...] = (
    ("use_glycan_composition", "tmtintegrator.use_glycan_composition", bool),
    ("glyco_qval",             "tmtintegrator.glyco_qval",             float),
    ("max_pep_prob_thres",     "tmtintegrator.max_pep_prob_thres",     float),
    ("min_resolution",         "tmtintegrator.min_resolution",         float),
)


def _workflow_for(doc: dict) -> Path | None:
    source = (doc.get("metadata") or {}).get("source", "")
    workflow = OFFICIAL / Path(source).name
    return workflow if workflow.is_file() else None


@pytest.mark.skipif(not OFFICIAL.is_dir(), reason="FragPipe install not available")
@pytest.mark.parametrize("path", sorted(MIGRATED.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_tmt_template_matches_its_workflow(path: Path):
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    step = next((s for s in doc.get("steps", []) if s.get("tool") == "tmtintegrator"), None)
    if step is None:
        pytest.skip("no TMT-Integrator step")
    workflow = _workflow_for(doc)
    if workflow is None:
        pytest.skip("hand-maintained template")
    cfg = migrator.parse_workflow(workflow)
    params = step.get("params") or {}
    for param, key, caster in _TMTI_KEYS:
        if key not in cfg:
            continue
        raw = cfg[key].strip()
        expected = raw.lower() == "true" if caster is bool else caster(raw)
        assert param in params, f"{path.stem}: {key} dropped by the migrator"
        got = params[param]
        if caster is bool:
            assert got is expected, f"{path.stem}: {param}={got}, workflow says {expected}"
        else:
            assert got == pytest.approx(expected), (
                f"{path.stem}: {param}={got}, workflow says {expected}"
            )


@pytest.mark.skipif(not OFFICIAL.is_dir(), reason="FragPipe install not available")
@pytest.mark.parametrize("path", sorted(MIGRATED.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_isobaric_template_matches_its_reporter_tolerance(path: Path):
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    quant = next((s for s in doc.get("steps", []) if s.get("tool") == "ionquant"), None)
    if quant is None or not (quant.get("params") or {}).get("perform_isoquant"):
        pytest.skip("no isobaric quant step")
    workflow = _workflow_for(doc)
    if workflow is None:
        pytest.skip("hand-maintained template")
    cfg = migrator.parse_workflow(workflow)
    if "tmtintegrator.tolerance" not in cfg:
        pytest.skip("workflow sets no reporter tolerance")
    expected = float(cfg["tmtintegrator.tolerance"])
    assert quant["params"].get("isotol_ppm") == pytest.approx(expected), (
        f"{path.stem}: isotol_ppm={quant['params'].get('isotol_ppm')}, "
        f"FragPipe passes --isotol {expected}"
    )
