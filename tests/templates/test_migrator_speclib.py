"""SpecLibGen (EasyPQP) migration — two defects the .workflow file cannot show.

1. ``--enable_unannotated`` appears in no .workflow key. FragPipe's wrapper
   ``tools/speclib/gen_con_spec_lib.py`` appends it unconditionally (lines
   535 / 552). Without it easypqp aborts on any delta mass it cannot map to
   UniMod — every chemical-probe and glyco library.

2. ``speclibgen.convert-psm=true`` selects a *different easypqp subcommand*.
   The wrapper decides by sniffing ``--decoy_prefix`` in the convert extras
   (line 126): present → ``convertpsm`` (reads psm.tsv), absent → ``convert``
   (reads pepXML). ``--labile_mods`` / ``--max_glycan_q`` exist only on
   ``convertpsm``, which is why every glyco-DIA workflow sets convert-psm.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OFFICIAL = Path("/opt/fragpipe-tools/fragpipe-24.0/workflows")
MIGRATED = REPO_ROOT / "templates" / "official" / "migrated"

pytestmark = pytest.mark.skipif(
    not OFFICIAL.is_dir(), reason="FragPipe install not available"
)


def _load_migrator():
    spec = importlib.util.spec_from_file_location(
        "migrate_fragpipe_workflows",
        REPO_ROOT / "scripts" / "migrate_fragpipe_workflows.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


migrator = _load_migrator()


def _map(workflow: str) -> dict:
    cfg = migrator.parse_workflow(OFFICIAL / workflow)
    return migrator.map_easypqp(cfg)


def _step(template_id: str) -> dict:
    doc = yaml.safe_load((MIGRATED / f"{template_id}.yaml").read_text())
    return next(s for s in doc["steps"] if s["tool"] == "easypqp")


class TestConvertMode:
    @pytest.mark.parametrize("workflow", [
        "glyco-N-DIA.workflow",
        "glyco-O-DIA-HCD.workflow",
        "glyco-O-DIA-OPair.workflow",
    ])
    def test_glyco_dia_takes_the_psm_path(self, workflow: str) -> None:
        assert _map(workflow)["convert_from_psm"] is True

    @pytest.mark.parametrize("workflow", [
        "chemprot-ABPP-diaTOP.workflow",
        "chemprot-ABPP-IADTB-diaPASEF.workflow",
        "Nonspecific-HLA-diaPASEF.workflow",
    ])
    def test_probe_dia_stays_on_the_pepxml_path(self, workflow: str) -> None:
        assert _map(workflow).get("convert_from_psm", False) is False


class TestLabileMods:
    @pytest.mark.parametrize("workflow,expected", [
        ("glyco-N-DIA.workflow", "nglyc+"),       # labile_mode=N-glyco+HexNAc
        ("glyco-O-DIA-HCD.workflow", "oglyc"),    # labile_mode=O-glyco
        ("glyco-O-DIA-OPair.workflow", "oglyc"),
    ])
    def test_labile_mode_translated(self, workflow: str, expected: str) -> None:
        # Truth: the SpecLibGen command line in
        # /share/jubao/fp-dryrun/truth/glyco-*-DIA*.log
        assert _map(workflow)["labile_mods"] == expected

    def test_regular_mode_emits_nothing(self) -> None:
        params = _map("chemprot-ABPP-diaTOP.workflow")  # "Regular (not glyco)"
        assert params.get("labile_mods", "") == ""

    def test_max_glycan_q_only_on_psm_path(self) -> None:
        assert _map("glyco-N-DIA.workflow")["max_glycan_q"] == 0.01
        assert "max_glycan_q" not in _map("chemprot-ABPP-diaTOP.workflow")


class TestMigratedTemplates:
    @pytest.mark.skipif(not MIGRATED.is_dir(), reason="templates not generated")
    @pytest.mark.parametrize("template_id,labile", [
        ("fp-glyco-n-dia", "nglyc+"),
        ("fp-glyco-o-dia-hcd", "oglyc"),
        ("fp-glyco-o-dia-opair", "oglyc"),
    ])
    def test_glyco_dia_templates_carry_the_psm_path(
        self, template_id: str, labile: str
    ) -> None:
        params = _step(template_id)["params"]
        assert params["convert_from_psm"] is True
        assert params["labile_mods"] == labile

    @pytest.mark.skipif(not MIGRATED.is_dir(), reason="templates not generated")
    @pytest.mark.parametrize("template_id", [
        "fp-chemprot-abpp-diatop",
        "fp-chemprot-abpp-iadtb-diapasef",
        "fp-nonspecific-hla-diapasef",
    ])
    def test_probe_templates_stay_on_pepxml(self, template_id: str) -> None:
        params = _step(template_id)["params"]
        assert params.get("convert_from_psm", False) is False
        assert params.get("labile_mods", "") == ""
