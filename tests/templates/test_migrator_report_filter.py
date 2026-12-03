"""FragPipe's `phi-report.filter` is a free-form CLI string.

The migrator used to parse only `--razor --picked --sequential --psm/--pep/--ion
/--prot`, silently dropping `--mapmods` (8 workflows), `--group`, `--minPepLen`
and `--2d` — see docs/fragpipe/TEMPLATE-MIGRATION-AUDIT.md §4.3. `--mapmods`
gates whether PTMProphet's localisations reach the report, so dropping it broke
every percolator+ptmprophet template.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_migrator():
    spec = importlib.util.spec_from_file_location(
        "migrate_fragpipe_workflows", REPO_ROOT / "scripts" / "migrate_fragpipe_workflows.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


migrator = _load_migrator()


def test_mapmods_flag_is_parsed():
    out = migrator.map_philosopher_report(
        {"phi-report.filter": "--sequential --prot 0.01 --mapmods"})
    assert out["map_mods"] is True


def test_mapmods_absent_leaves_it_off():
    out = migrator.map_philosopher_report(
        {"phi-report.filter": "--sequential --picked --prot 0.01"})
    assert out.get("map_mods", False) is False


def test_group_and_min_pep_len_are_parsed():
    out = migrator.map_philosopher_report(
        {"phi-report.filter": "--sequential --prot 1 --group --minPepLen 8"})
    assert out["group_filter"] is True
    assert out["min_pep_len"] == 8


def test_two_dimensional_flag_is_parsed():
    out = migrator.map_philosopher_report(
        {"phi-report.filter": "--picked --prot 0.01 --2d"})
    assert out["two_dimensional"] is True


# ── PTMProphet needs the mzML (regression: b5c3250 dropped convert→localize) ──

def test_ptmprophet_gets_convert_edge_for_mzml():
    """PTMProphet re-reads spectra named in the pepXML, so it needs the mzML.

    Without a convert→localize edge PTMProphet gets only the interact pepXML and
    dies with "cannot read scan" — a real defect that also reproduces in
    production (dag_runner has no PTMProphet-specific ancestor fill). See the
    codex root-cause: the PeptideProphet interact pepXML's base_name points at
    the validator dir, which has no mzML unless we feed convert's output.
    """
    cfg = {
        "database.decoy-tag": "rev_",
        "msfragger.run-msfragger": "true",
        "peptide-prophet.run-peptide-prophet": "true",
        "protein-prophet.run-protein-prophet": "true",
        "ptmprophet.run-ptmprophet": "true",
        "ptmprophet.cmdline": "KEEPOLD STATIC NIONS\\=b STY\\:79.966331 MINPROB\\=0.5",
        "phi-report.run-report": "true",
    }
    tpl = migrator.build_template("fp-x", "X.workflow", cfg,
                                  migrator.enabled_tools(cfg), set())
    edges = {(e["from"], e["to"]) for e in tpl["edges"]}
    assert ("convert", "localize") in edges, \
        "PTMProphet must receive the mzML via a convert→localize edge"
