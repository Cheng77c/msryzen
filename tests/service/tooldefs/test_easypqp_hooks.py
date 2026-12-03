"""easypqp hooks: what build_command does that a steps declaration cannot.

The argv itself is pinned by the l2b-argv golden (capture_tooldefs.py check); these
tests pin the reasons the builder stays a hook (L2b §3.4): one convert step per mzML,
fed the pepXMLs paired to it by run name, and list params rendered as Python literals.
"""
from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path

import pytest

from topdown_agent.service import hookkit, stepplan
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module

HOOKS = hooks_module("easypqp")
FORBIDDEN_IMPORTS = ("topdown_agent.runtime", "topdown_agent.agent", "topdown_agent.api",
                     "topdown_agent.service.runner", "topdown_agent.service.store",
                     "topdown_agent.service.job_manager")


def _params(**overrides: object) -> dict:
    params = {name: pd.default for name, pd in TOOL_SPECS["easypqp"].param_defs.items()
              if pd.default is not None}
    params.update(overrides)
    return params


def _inputs(src: Path, names: tuple[str, ...]) -> tuple[Path, ...]:
    src.mkdir(exist_ok=True)
    for name in names:
        (src / name).write_text("x\n")
    return tuple(src / name for name in names)


_TWO_RUNS = ("interact-runA_rank1.pep.xml", "interact-runA_rank2.pep.xml", "interact-runB.pep.xml",
             "runA.mzML", "runB_calibrated.mzML", "psm.tsv")


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _value(argv: tuple[str, ...], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_each_mzml_gets_its_own_convert_step_fed_the_pepxmls_paired_by_run_name(tmp_path: Path) -> None:
    src = tmp_path / "src"
    plan = HOOKS.build_command(_params(), _inputs(src, _TWO_RUNS), tmp_path / "out")
    assert isinstance(plan, stepplan.StepPlan)
    assert isinstance(plan.steps[0], stepplan.MakeDir)
    converts = [s.argv for s in plan.steps[1:] if "convert" in s.argv]
    assert [_value(a, "--spectra") for a in converts] == [str(src / "runA.mzML"),
                                                           str(src / "runB_calibrated.mzML")]
    rank_family = [str(src / "interact-runA_rank1.pep.xml"), str(src / "interact-runA_rank2.pep.xml")]
    assert _value(converts[0], "--pepxml") == repr(rank_family)
    assert _value(converts[1], "--pepxml") == str(src / "interact-runB.pep.xml")
    assert len(plan.steps) == 1 + len(converts) + 2       # MakeDir, converts, library, export


def test_mzml_without_a_pepxml_of_its_run_is_refused(tmp_path: Path) -> None:
    names = ("interact-runA.pep.xml", "interact-runB.pep.xml", "runC.mzML", "psm.tsv")
    with pytest.raises(InputError, match="runC.mzML"):
        HOOKS.build_command(_params(), _inputs(tmp_path / "src", names), tmp_path / "out")


def test_list_params_are_passed_as_python_list_literals(tmp_path: Path) -> None:
    names = ("interact.pep.xml", "run.mzML", "psm.tsv")
    plan = HOOKS.build_command(_params(fragment_types=("b", "y", "c"), fragment_charges=("1", "2")),
                               _inputs(tmp_path / "src", names), tmp_path / "out")
    convert = plan.steps[1].argv
    assert _value(convert, "--fragment_types") == "['b', 'y', 'c']"
    assert _value(convert, "--fragment_charges") == "[1, 2]"


@pytest.mark.parametrize("with_peptide", [True, False])
def test_peptide_tsv_is_passed_only_when_it_sits_beside_psm_tsv(tmp_path: Path, with_peptide: bool) -> None:
    names = ("interact.pep.xml", "run.mzML", "psm.tsv")
    inputs = _inputs(tmp_path / "src", names)
    if with_peptide:
        (tmp_path / "src" / "peptide.tsv").write_text("x\n")
    library = HOOKS.build_command(_params(), inputs, tmp_path / "out").steps[-2].argv
    assert ("--peptidetsv" in library) is with_peptide


def test_preview_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "out"
    with hookkit.preview():
        HOOKS.build_command(_params(), _inputs(tmp_path / "src", _TWO_RUNS), out)
    assert not out.exists()


def test_build_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params()
    before = copy.deepcopy(params)
    inputs = _inputs(tmp_path / "src", _TWO_RUNS)
    outside = _tree(tmp_path)
    HOOKS.build_command(params, inputs, tmp_path / "out")
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_hooks_module_imports_no_runtime_layer() -> None:
    tree = ast.parse(inspect.getsource(HOOKS))
    imported = [f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                for a in n.names]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)] == []
