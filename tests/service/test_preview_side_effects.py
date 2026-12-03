"""D148: the validation preview writes, renames, links and creates nothing and
starts no process — for EVERY registered tool.

The preview (`ToolService.validate`) runs before any approval. Measured on the
first D148 branch (cx review, re-run here before this fix): with the preview
flag set, TMT-Integrator rewrote its INPUT psm.tsv, PTMProphet dropped a
symlink into the pepXML's (input) directory, MSFragger / Crystal-C /
PTM-Shepherd / DIA-Umpire / MSBooster / TMT-I wrote configs, IonQuant copied
its psm.tsv, EasyPQP / O-Pair made directories, and `validate()` itself made a
`mkdtemp` directory.

Each tool is built from default params and a set of inputs in separate
directories (upstream outputs sit in different node directories — the shape
that made PTMProphet link across). The output directory is tried both
existing and absent. The input tree is compared byte for byte afterwards.
"""
from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest

from tests import _trust_doubles
from topdown_agent.service import hookkit
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

from .preview_spy import forbid_side_effects

FASTA = ">sp|P1|A\nPEPTIDEK\n>rev_sp|P1|A\nKEDITPEP\n"
TARGET_FASTA = ">sp|P1|A\nPEPTIDEK\n"
PSM = ("Spectrum\tPeptide\tPeptideProphet Probability\tProtein\n"
       "x.1.1.2\tPEPTIDEK\t0.9\tsp|P1|A\n")
MZML = '<?xml version="1.0" encoding="utf-8"?>\n<mzML></mzML>\n'
FRAGGER = "database_name = db.fasta\nprecursor_mass_lower = -20\nprecursor_mass_upper = 20\n"
MSALIGN = "BEGIN IONS\nID=0\nSCANS=1\nPRECURSOR_MASS=1000.0\n100.0\t1.0\t1\nEND IONS\n"
PEPXML = ('<?xml version="1.0"?>\n<msms_pipeline_analysis><msms_run_summary '
          'base_name="sample"></msms_run_summary></msms_pipeline_analysis>\n')

# Tools whose builder needs a particular set of inputs to get past its own
# input checks; every other tool gets one file per supported extension.
INPUTS: dict[str, list[str]] = {
    "diaumpire": ["sample.mzML"],
    "diann": ["sample.mzML"],
    "easypqp": ["interact-sample.pep.xml", "sample.mzML", "psm.tsv"],
    "ionquant": ["psm.tsv", "sample.mzML"],
    "opair": ["psm.tsv", "sample.mzML"],
    "percolator-to-pepxml": ["target_psms.tsv", "decoy_psms.tsv", "sample.pin",
                             "sample.pepXML", "db.fasta", "sample.mzML"],
    "tmtintegrator": ["psm.tsv"],
    "toppic": ["t/sample_ms2.msalign", "t/sample_ms2.feature", "db.fasta"],
    "ptmprophet": ["interact-sample.pep.xml", "sample.mzML"],
    "abacus": ["e1/psm.tsv", "e2/psm.tsv", "combined.prot.xml"],
    "maxquant": ["sample.raw"],
    "msconvert": ["sample.raw"],
    "mspathfindert": ["sample.pbf", "db.fasta"],
    "pbfgen": ["sample.raw"],
    "promex": ["sample.pbf"],
    "topfd": ["sample.mzML"],
    "percolator": ["sample.pin"],
    "philosopher-database": ["db.fasta"],
    "philosopher-report": ["interact-sample.pep.xml", "db.fasta"],
    "ptmshepherd": ["psm.tsv", "sample.mzML"],
    "freequant": ["psm.tsv", "sample.mzML"],
    "labelquant": ["psm.tsv", "sample.mzML"],
}
PARAMS: dict[str, dict] = {
    "diann": {"fasta_search": True},
    "tmtintegrator": {"annotation_file": "@ann"},
}
# Extra shapes that reach side-effect branches the default one does not.
VARIANTS: list[tuple[str, list[str], dict]] = [
    ("philosopher-report", ["a/interact-a.pep.xml", "b/interact-b.pep.xml", "db.fasta"], {}),
    ("ionquant", ["e1/psm.tsv", "e2/psm.tsv", "sample.mzML"], {}),
    ("opair", ["psm.tsv", "sample.mzML"], {"glyco_db": "HexNAc(1),HexNAc(1)Hex(1)"}),
    ("msbooster", ["sample.pin", "sample.mzML", "fragger.params"], {}),
]


def _content(name: str, *, target_only: bool = False) -> str:
    n = name.lower()
    if n.endswith((".fasta", ".fa", ".fas")):
        return TARGET_FASTA if target_only else FASTA
    if n.endswith(("psm.tsv", "psms.tsv")):
        return PSM
    if n.endswith(("pep.xml", ".pepxml")):
        return PEPXML
    if n.endswith((".mzml", ".mzxml")):
        return MZML
    if n.endswith(".params"):
        return FRAGGER
    if n.endswith(".msalign"):
        return MSALIGN
    return "x\n"


def _materialise(root: Path, tool: str, names: list[str], extra: dict) -> tuple[tuple[Path, ...], dict]:
    spec = TOOL_SPECS[tool]
    target_only = tool == "philosopher-database"
    src = root / "in"
    inputs = []
    for i, name in enumerate(names):
        rel = Path(name)
        d = src / (str(rel.parent) if str(rel.parent) != "." else str(i))
        d.mkdir(parents=True, exist_ok=True)
        p = d / rel.name
        if rel.name.lower().endswith(".d"):
            p.mkdir()
            (p / "analysis.tdf").write_text("x")
        else:
            p.write_text(_content(rel.name, target_only=target_only))
        # Upstream philosopher steps leave a workspace beside their outputs.
        (d / ".meta").mkdir(exist_ok=True)
        inputs.append(p)
    (src / "db.fasta").write_text(TARGET_FASTA if target_only else FASTA)
    (src / "ann.txt").write_text("psm.tsv s1\n")
    params = {n: p.default for n, p in spec.param_defs.items() if p.default is not None}
    params.update(binary_path="/bin/true", run_id="preview")
    for key in ("database_path", "fasta_path", "database", "db_path"):
        if key in spec.param_defs:
            params[key] = str(src / "db.fasta")
    for key, value in {**PARAMS.get(tool, {}), **extra}.items():
        params[key] = str(src / "ann.txt") if value == "@ann" else value
    return tuple(inputs), params


def _snapshot(d: Path) -> dict[str, str]:
    out = {}
    for p in sorted(d.rglob("*")):
        rel = str(p.relative_to(d))
        if p.is_symlink():
            out[rel] = "link:" + str(p.readlink())
        elif p.is_file():
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
        else:
            out[rel] = "dir"
    return out


CASES = ([(t, INPUTS.get(t) or [f"sample{e}" for e in (s.supported_input_extensions or (".mzML",))], {})
          for t, s in sorted(TOOL_SPECS.items())] + VARIANTS)
IDS = [c[0] for c in CASES[:len(TOOL_SPECS)]] + [f"{c[0]}-variant" for c in VARIANTS]


def test_every_registered_tool_is_covered():
    assert {c[0] for c in CASES} == set(TOOL_SPECS)


@pytest.mark.parametrize("output_exists", [False, True], ids=["out-absent", "out-exists"])
@pytest.mark.parametrize("tool,names,extra", CASES, ids=IDS)
def test_build_command_under_preview_touches_nothing(tmp_path, tool, names, extra, output_exists):
    inputs, params = _materialise(tmp_path, tool, names, extra)
    out = tmp_path / "out"
    if output_exists:
        out.mkdir()
    before = _snapshot(tmp_path)
    with hookkit.preview(), forbid_side_effects() as events:
        argv = TOOL_SPECS[tool].build_command(params, inputs, out)
    assert events == []
    assert argv, "the builder must reach its argv for the case to mean anything"
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("tool,names,extra", CASES, ids=IDS)
def test_validate_touches_nothing(tmp_path, tool, names, extra, monkeypatch, tmp_path_factory):
    """The whole preview entry, including what validate() itself used to make."""
    inputs, params = _materialise(tmp_path, tool, names, extra)
    params.pop("binary_path"), params.pop("run_id")
    # The program confirmed, as on a user's Windows machine (§5.1 rule 1). Kept
    # outside tmp_path, whose tree is compared before and after.
    _trust_doubles.confirm(monkeypatch, tmp_path_factory.mktemp("trust"), _trust_doubles.STAND_IN)
    svc = ToolService(ToolServiceConfig(binaries={tool: ToolBinaryConfig(binary=_trust_doubles.STAND_IN)}))
    before = _snapshot(tmp_path)
    with forbid_side_effects() as events:
        result = asyncio.run(svc.validate(tool, [str(p) for p in inputs], params))
    assert events == [], events
    assert _snapshot(tmp_path) == before
    # The fixture is a valid one, so the preview really ran build_command: a
    # spy refusal swallowed by validate() would show up here as an error.
    assert result.valid, [e.message for e in result.errors]
    assert result.command_preview
    assert all("__td_preview__" not in part for part in result.command_preview)
