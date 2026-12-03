"""PTM-Shepherd tolerances migrated their magnitude but dropped their unit.

`ptmshepherd.peakpicking_width` and `ptmshepherd.precursor_tol` are bare
numbers whose meaning is decided by a *separate* key —
`ptmshepherd.peakpicking_mass_units` / `ptmshepherd.precursor_mass_units`
(0 = Da, 1 = ppm). FragPipe ships two different base configs for exactly this
reason (`shepherd_default_open.config` uses 0/0.002 Da, and
`shepherd_default_offset.config` uses 1/3.0 ppm — both extracted verbatim from
`fragpipe-24.0.jar`).

`map_ptmshepherd()` migrated the magnitudes and never read the unit keys, so
every migrated template inherited the spec defaults
(`peakpicking_mass_units=1`, `precursor_mass_units=0`) regardless of what the
workflow said. That is wrong in both directions:

  * the 9 open-search workflows say `peakpicking_mass_units=0` and we emitted
    1 — `peakpicking_width = 0.002` became 0.002 **ppm** instead of 0.002 Da;
  * the 4 mass-offset workflows say `precursor_mass_units=1` and we emitted
    0 — `precursor_tol = 8.0` became 8 **Da** instead of 8 ppm.

Every step still exits 0, so nothing in the suite noticed. Re-running
PTM-Shepherd 3.0.11 on one identical `psm.tsv` (784 PSMs, fp-tmt10-open)
with only that one key flipped changes the science:

    peakpicking_mass_units = 0 (FragPipe)  ->  picked 54 peaks, 4 survived
    peakpicking_mass_units = 1 (ours)      ->  picked 83 peaks, 3 survived

Same class of bug as `tmtintegrator.quant_level` (see
test_migrator_ms3_quant_level.py): a key that selects how an already-migrated
number is interpreted is just as load-bearing as the number itself.

`run_diagmine_mode` was dropped the same way — `chemprot-PAL` and
`Diagnostic-ion-mining` both set it true, so the template whose entire purpose
is diagnostic-ion mining was migrated with mining switched off.
"""
from __future__ import annotations

import glob
import importlib.util
import re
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


class TestUnitSelectorsAreMigrated:
    def test_offset_workflow_keeps_ppm_units(self):
        """chemprot-PAL: peakpicking 3 ppm, precursor 8 ppm (both units = 1)."""
        params = migrator.map_ptmshepherd({
            "ptmshepherd.peakpicking_mass_units": "1",
            "ptmshepherd.peakpicking_width": "3",
            "ptmshepherd.precursor_mass_units": "1",
            "ptmshepherd.precursor_tol": "8",
        })
        assert params["peakpicking_mass_units"] == 1
        assert params["peakpicking_width"] == 3.0
        assert params["precursor_mass_units"] == 1
        assert params["precursor_tol"] == 8.0

    def test_open_workflow_keeps_dalton_units(self):
        """Open search: peakpicking 0.002 Da, precursor 0.01 Da (units = 0)."""
        params = migrator.map_ptmshepherd({
            "ptmshepherd.peakpicking_mass_units": "0",
            "ptmshepherd.peakpicking_width": "0.002",
            "ptmshepherd.precursor_mass_units": "0",
            "ptmshepherd.precursor_tol": "0.01",
        })
        assert params["peakpicking_mass_units"] == 0
        assert params["precursor_mass_units"] == 0

    def test_absent_units_default_to_daltons(self):
        """FragPipe's own base config is Da; a workflow that omits the key
        must not silently become ppm (the pre-fix spec default)."""
        params = migrator.map_ptmshepherd({})
        assert params["peakpicking_mass_units"] == 0
        assert params["precursor_mass_units"] == 0


class TestIsotopeErrorFollowsTheSearch:
    """There is no `ptmshepherd.isotope_error` key — FragPipe copies the
    search's ladder in. Captured verbatim from a real headless chemprot-PAL
    run (`/share/jubao/ptmshep-work/fptruth/wd/shepherd.config`):

        isotope_error = -1/0/1/2      <- msfragger.isotope_error=-1/0/1/2

    We were emitting the spec default `0`, i.e. "no isotope correction".
    """

    def test_search_ladder_is_carried_into_shepherd(self):
        params = migrator.map_ptmshepherd({"msfragger.isotope_error": "-1/0/1/2"})
        assert params["isotope_error"] == "-1/0/1/2"

    def test_absent_ladder_falls_back_to_zero(self):
        assert migrator.map_ptmshepherd({})["isotope_error"] == "0"


class TestDiagmineIsMigrated:
    def test_diagmine_mode_and_thresholds_carry_over(self):
        params = migrator.map_ptmshepherd({
            "ptmshepherd.run_diagmine_mode": "true",
            "ptmshepherd.diagmine_minPeps": "25",
            "ptmshepherd.diagmine_diagMinFoldChange": "2.0",
            "ptmshepherd.diagmine_fragMinFoldChange": "2.0",
            "ptmshepherd.diagmine_pepMinFoldChange": "2.0",
            "ptmshepherd.diagmine_fragMinSpecDiff": "15",
        })
        assert params["run_diagmine_mode"] is True
        assert params["diagmine_diagMinFoldChange"] == 2.0
        assert params["diagmine_fragMinFoldChange"] == 2.0
        assert params["diagmine_pepMinFoldChange"] == 2.0
        assert params["diagmine_fragMinSpecDiff"] == 15.0

    def test_diagmine_off_by_default(self):
        assert migrator.map_ptmshepherd({})["run_diagmine_mode"] is False


def _official_for(template_path: str) -> Path | None:
    doc = yaml.safe_load(Path(template_path).read_text(encoding="utf-8"))
    src = (doc.get("metadata") or {}).get("source") or ""
    m = re.search(r"([^/]+\.workflow)$", src)
    return (OFFICIAL / m.group(1)) if m and (OFFICIAL / m.group(1)).exists() else None


def _shepherd_steps(doc: dict):
    return [s for s in doc.get("steps", []) if s.get("tool") == "ptmshepherd"]


@pytest.mark.parametrize(
    "path",
    sorted(glob.glob(str(MIGRATED / "*.yaml"))),
    ids=lambda p: Path(p).stem,
)
@pytest.mark.parametrize(
    "key", ["peakpicking_mass_units", "precursor_mass_units", "run_diagmine_mode"]
)
def test_shipped_templates_match_official_workflow(path: str, key: str):
    """End-to-end guard: every shipped template agrees with its source
    workflow on these three keys."""
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    steps = _shepherd_steps(doc)
    if not steps:
        pytest.skip("no ptmshepherd step")
    official = _official_for(path)
    if official is None:
        pytest.skip("source workflow not available")
    raw = dict(
        line.split("=", 1)
        for line in official.read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.startswith("#")
    ).get(f"ptmshepherd.{key}")
    if raw is None:
        pytest.skip(f"workflow does not set {key}")

    want = raw.strip().lower() == "true" if key.startswith("run_") else int(float(raw))
    for step in steps:
        got = (step.get("params") or {}).get(key)
        assert got == want, (
            f"{Path(path).stem}/{step['step_id']}: {key}={got!r} but the "
            f"official workflow says {want!r}"
        )
