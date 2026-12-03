"""The builder cases whose old `bash -c` chains and build-time side effects are
recorded in golden.json (by capture.py, run once against master e2062a8b) and
compared with the step plans the builders return now
(tests/service/test_stepplan_equivalence.py).

Stdlib only: capture.py imports it from a checkout of the old code.
"""
from __future__ import annotations

from pathlib import Path

BIN = "/opt/golden/bin/philosopher"

#: case id -> (tool in TOOL_SPECS, param overrides,
#:            input files relative to the case root, extra files to create)
CASES: dict[str, tuple[str, dict, tuple[str, ...], tuple[str, ...]]] = {
    "peptideprophet": ("peptideprophet", {},
                       ("in/r1.pepXML", "in/r1_calibrated.pepXML", "in/db.fasta"), ()),
    "peptideprophet-nocombine": ("peptideprophet", {"combine": False},
                                 ("in/r1.pepXML", "in/r2.pepXML", "in/db.fasta"), ()),
    "ptmprophet-ranks": ("ptmprophet", {},
                         ("val/interact-r1_rank1.pep.xml", "val/interact-r1_rank2.pep.xml",
                          "val/interact-r1_rank3.pep.xml", "in/r1.mzML"), ()),
    "philosopher-report-single": ("philosopher-report", {},
                                  ("val/interact-r1.pep.xml", "db/db.fasta"), ()),
    "philosopher-report-ranks": ("philosopher-report", {},
                                 ("val/interact-r1_rank1.pep.xml", "val/interact-r1_rank2.pep.xml",
                                  "val/interact-r2_rank1.pep.xml", "db/db.fasta"), ()),
    "philosopher-report-experiments": ("philosopher-report",
                                       {"experiments": ["A=r1*", "B=r2*"]},
                                       ("val/interact-r1.pep.xml", "val/interact-r2.pep.xml",
                                        "db/db.fasta"), ()),
    "philosopher-report-noinference": ("philosopher-report", {"inference": False},
                                       ("val/interact-r1.pep.xml", "db/db.fasta"), ()),
    "freequant": ("freequant", {},
                  ("rep/psm.tsv", "spec1/s1.mzML", "spec2/s2.mzML"),
                  ("rep/.meta/meta.bin", "rep/.meta/psm.bin", "rep/.meta/pro.bin")),
    "labelquant": ("labelquant", {"plex": "10", "brand": "tmt"},
                   ("rep/psm.tsv", "spec1/s1.mzML"),
                   ("rep/.meta/meta.bin", "rep/.meta/psm.bin")),
    "ionquant-two-pass": ("ionquant", {"perform_isoquant": True, "ram_gb": 8},
                          ("rep/psm.tsv", "spec/s1.mzML"), ()),
    "opair": ("opair", {}, ("rep/psm.tsv", "rep/s1.tsv", "spec/s1.mzML"), ()),
    "easypqp": ("easypqp", {}, ("val/interact-s1.pep.xml", "spec/s1.mzML", "rep/psm.tsv"),
                ("rep/peptide.tsv",)),
    "easypqp-convertpsm": ("easypqp", {"convert_from_psm": True},
                           ("spec/s1.mzML", "spec/s2.mzML", "rep/psm.tsv"), ()),
    "philosopher-database": ("philosopher-database", {}, ("in/db.fasta",), ()),
    "proteinprophet": ("proteinprophet", {}, ("val/a.pep.xml", "val/b.pep.xml"), ()),
    "abacus": ("abacus", {}, ("e1/psm.tsv", "e2/psm.tsv", "pp/combined.prot.xml"), ()),
    "iprophet": ("iprophet", {}, ("val/a.pep.xml", "val/b.pep.xml"), ()),
}

_CONTENT = {
    ".fasta": ">sp|P1|A\nPEPTIDEK\n>rev_sp|P1|A\nKEDITPEP\n",
    ".tsv": ("Spectrum\tPeptide\tAssigned Modifications\tProtein\n"
             "x.1.1.2\tPEPTIDEK\t\tsp|P1|A\n"),
    ".mzML": '<?xml version="1.0"?>\n<mzML></mzML>\n',
    ".xml": '<?xml version="1.0"?>\n<msms_pipeline_analysis/>\n',
    ".pepXML": '<?xml version="1.0"?>\n<msms_pipeline_analysis/>\n',
}


def materialize(root: Path, case: str) -> tuple[tuple[Path, ...], Path]:
    """Create the case's files under `root`; (inputs, existing output dir)."""
    _tool, _params, inputs, extra = CASES[case]
    for rel in (*inputs, *extra):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_CONTENT.get(p.suffix, "x\n"), encoding="utf-8")
    out = root / "out"
    out.mkdir(parents=True, exist_ok=True)
    return tuple(root / rel for rel in inputs), out


def params_for(spec, case: str) -> dict:
    """The spec's declared defaults, the case's overrides, a fixed binary."""
    _tool, overrides, _inputs, _extra = CASES[case]
    params = {n: pd.default for n, pd in spec.param_defs.items() if pd.default is not None}
    params.update(overrides)
    params["binary_path"] = BIN
    return params
