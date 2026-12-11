"""Deterministic full-coverage guard for FragPipe meta-tools + templates.

- Every BU palette meta-tool (20) builds a command from a correct minimal input
  set (proves the spec wrapper can execute it).
- Every official template (82) validates + topologically sorts (proves it can run).

No LLM, no real subprocesses (philosopher workspace/annotate is mocked), no real
data files — placeholders under tmp satisfy each tool's validate_inputs. Fast,
repeatable, CI-friendly.
"""
from __future__ import annotations


import glob
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from topdown_agent.runtime.dag_runner import _topological_order
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.service.stepplan import StepPlan
from tests.service._plans import main_argvs

BU_TOOLS = frozenset(n for n, s in TOOL_SPECS.items() if "bottom-up" in s.family)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Per-tool minimal input filenames + param overrides (filenames/exts matter:
# each spec's validate_inputs keys on psm.tsv / target_psms.tsv / *.pin etc).
SPECIAL: dict[str, tuple[list[str], dict]] = {
    "msfragger-closed":     (["x.mzML"], {"binary_path": "MSFragger.jar", "database_path": "db.fasta"}),
    "diann":                (["x.mzML"], {"library_path": "LIB"}),       # LIB → tmp lib.tsv (created below)
    "diaumpire":            (["x.mzML"], {}),
    "easypqp":              (["interact.pep.xml", "x.mzML", "psm.tsv"], {}),
    "ionquant":             (["psm.tsv", "x.mzML"], {}),
    "opair":                (["psm.tsv", "x.mzML", "run.tsv"], {}),  # run.tsv = per-run MSFragger results table
    "percolator-to-pepxml": (["x.pin", "x.pepXML", "target_psms.tsv", "decoy_psms.tsv", "x.mzML"], {}),
    "tmtintegrator":        (["psm.tsv"], {"annotation_file": "ANN"}),   # ANN → tmp annotation.txt
    # fasta_path is required (target-only — MaxQuant builds decoys internally);
    # binary_path/launcher_path are runtime-injected, same as msfragger above.
    "maxquant":             (["x.raw"], {"fasta_path": "db.fasta",
                                         "binary_path": "MaxQuantCmd.dll",
                                         "launcher_path": "dotnet"}),
}


def _defaults(spec) -> dict:
    return {n: pd.default for n, pd in spec.param_defs.items() if pd.default is not None}


def _inputs(name: str, spec, tmp: Path) -> tuple[Path, ...]:
    names = SPECIAL[name][0] if name in SPECIAL else [f"placeholder{e}" for e in spec.supported_input_extensions]
    out = []
    for fn in names:
        f = tmp / fn
        f.write_text(">x\nPEPTIDE\n" if fn.endswith((".fasta", ".fas")) else "x\n")
        out.append(f)
    return tuple(out)


@pytest.fixture(autouse=True)
def _no_real_subprocess():
    # philosopher workspace --init / database --annotate run via subprocess in
    # some build_command()s — stub them so we test argv generation, not binaries.
    with patch("subprocess.run") as m:
        yield m


@pytest.mark.parametrize("name", sorted(BU_TOOLS))
def test_meta_tool_build_command(name: str, tmp_path: Path) -> None:
    spec = TOOL_SPECS.get(name)
    assert spec is not None, f"{name} not registered in TOOL_SPECS"
    params = {**_defaults(spec), **(SPECIAL.get(name, ([], {}))[1])}
    if name == "diann":
        lib = tmp_path / "lib.tsv"; lib.write_text("PrecursorMz\tProductMz\n")
        params["library_path"] = str(lib)
    elif name == "tmtintegrator":
        ann = tmp_path / "annotation.txt"; ann.write_text("126 s1\n")
        params["annotation_file"] = str(ann)
    cmd = spec.build_command(params, _inputs(name, spec, tmp_path), tmp_path)
    # An argv, or a step plan (stepplan) whose every step is one.
    argvs = main_argvs(cmd) if isinstance(cmd, StepPlan) else [cmd]
    assert all(isinstance(a, list) and a for a in argvs), f"{name}: build_command returned {cmd!r}"
    assert all(isinstance(x, str) for a in argvs for x in a), f"{name}: non-str argv element"


_TEMPLATES = sorted(glob.glob(str(REPO_ROOT / "templates" / "official" / "**" / "*.yaml"), recursive=True))


def test_templates_found() -> None:
    assert len(_TEMPLATES) >= 82, f"expected ≥82 official templates, got {len(_TEMPLATES)}"


@pytest.mark.parametrize("path", _TEMPLATES, ids=[Path(p).stem for p in _TEMPLATES])
def test_official_template_validates_and_sorts(path: str) -> None:
    tpl = validate(yaml.safe_load(Path(path).read_text()), origin="official")
    order = _topological_order(list(tpl.steps), list(tpl.edges))
    assert order, f"{Path(path).name}: empty topo order"
