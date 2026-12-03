"""TMT-Integrator's site-probability filter — migrated verbatim, defect and all.

`tmtintegrator.min_site_prob` tells TMT-Integrator to keep only PSMs whose
modification site was localized with at least that probability. It reads the
probability out of a per-mod column in psm.tsv named after the mod tag, and
aborts when that column is missing:

    java.lang.IllegalArgumentException: Missing the site localization column.
    Missing 'K:114.04' column. Please check if the column is in the psm tables.

Who writes that column — measured, not assumed:

* **PTMProphet does**, via `philosopher report`. In a K_tmt_or_ubiq run the
  report's psm.tsv carries `K:114.04293`, `K:114.04293 Best Localization`,
  `K:304.20715`, `M:15.9949` — byte-identical to the mod spec on PTMProphet's
  own command line, `… NIONS=b M:15.9949,K:114.04293,K:304.20715 MINPROB=0.5 …`.
* **IonQuant does not.** Replaying FragPipe's *two* IonQuant calls by hand on
  a real K_tmt_plus_ubiq psm.tsv (call 1 `--perform-ms1quant 1
  --perform-isoquant 0`, call 2 `--perform-ms1quant 0 --perform-isoquant 1
  --isotype TMT-16`, both with `--modlist` / `--locprob 0` / `--site-reports 0`)
  exits 0 twice and adds only MS1-tracing and reporter-intensity columns.

FragPipe's `*_tmt_plus_ubiq` workflows ask for `min_site_prob=0.75` while also
setting `ptmprophet.run-ptmprophet=false` and `localize_delta_mass=false`, so
nothing in the chain can write that column. **FragPipe running its own workflow
fails identically** — verified 2026-07-27 by executing `fragpipe --headless` on
TMT16-ubiquitination-K_tmt_plus_ubiq with its own manifest:

    Process 'TmtIntegrator' finished, exit code: 1

Log: /share/jubao/fp-dryrun/realfull/TMT16-ubiquitination-K_tmt_plus_ubiq/run.log

So the value is migrated as-is. Relaxing the threshold on our side would make
the step exit 0 while silently dropping the filtering FragPipe asked for —
hiding an upstream defect behind a green tick.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MIGRATED_DIR = REPO_ROOT / "templates" / "official" / "migrated"


def _load_migrator():
    spec = importlib.util.spec_from_file_location(
        "migrate_fragpipe_workflows",
        REPO_ROOT / "scripts" / "migrate_fragpipe_workflows.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


migrator = _load_migrator()

_PLUS_UBIQ_CFG = {
    "tmtintegrator.channel_num": "TMT-16",
    "tmtintegrator.mod_tag": "K(114.0429)",
    "tmtintegrator.min_site_prob": "0.75",
}


def test_site_probability_threshold_is_migrated_verbatim():
    params = migrator.map_tmtintegrator(_PLUS_UBIQ_CFG)
    assert params["min_site_prob"] == 0.75
    assert params["mod_tag"] == "K(114.0429)"


def test_absent_threshold_defaults_to_no_filtering():
    params = migrator.map_tmtintegrator({"tmtintegrator.channel_num": "TMT-16"})
    assert params["min_site_prob"] == -1.0


@pytest.mark.parametrize(
    "path", sorted(MIGRATED_DIR.glob("*.yaml")), ids=lambda p: p.stem
)
def test_site_probability_filter_implies_a_localization_step(path: Path):
    """Filtering on site probability without a PTMProphet step cannot run to
    completion, for us or for FragPipe. FragPipe's own *_tmt_plus_ubiq workflows
    ship that way (`run-ptmprophet=false`); the migrator adds the step (WINFIX-G3B), so
    every migrated template that filters by site probability carries one."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps = doc.get("steps") or []
    tmt = [s for s in steps if s.get("tool") == "tmtintegrator"]
    if not tmt:
        return
    threshold = (tmt[0].get("params") or {}).get("min_site_prob", -1.0)
    if threshold is None or threshold <= 0:
        return
    assert any(s.get("tool") == "ptmprophet" for s in steps), (
        f"{path.stem}: min_site_prob={threshold} needs the per-mod "
        f"localization column that only PTMProphet writes — TMT-Integrator "
        f"aborts with 'Missing the site localization column'."
    )


@pytest.mark.parametrize("plex", ["TMT-10", "TMT-16"])
def test_the_migrator_adds_the_localization_step_a_plus_ubiq_workflow_lacks(plex):
    cfg = {**_PLUS_UBIQ_CFG, "tmtintegrator.channel_num": plex, "tmtintegrator.run-tmtintegrator": "true"}
    assert migrator._needs_site_localization(cfg)
    assert not migrator._needs_site_localization({**cfg, "tmtintegrator.min_site_prob": "-1"})
    assert not migrator._needs_site_localization({**cfg, "tmtintegrator.mod_tag": "none"})
    assert not migrator._needs_site_localization({**cfg, "tmtintegrator.run-tmtintegrator": "false"})
