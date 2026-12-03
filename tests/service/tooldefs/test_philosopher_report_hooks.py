"""philosopher-report hooks: what build_command does that a steps declaration cannot.

The plan itself is pinned by the l2b-argv golden (capture_tooldefs.py check); these
tests pin the reasons the builder stays a hook (L2b §3.4): steps and filter flags that
exist only when `inference` is on, a pepXML family staged as one directory, and one
workspace stage per `experiments` group.
"""
from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path

from topdown_agent.service import stepplan
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module

HOOKS = hooks_module("philosopher-report")
FORBIDDEN_IMPORTS = ("topdown_agent.runtime", "topdown_agent.agent", "topdown_agent.api",
                     "topdown_agent.service.runner", "topdown_agent.service.store",
                     "topdown_agent.service.job_manager")


def _params(**overrides: object) -> dict:
    params = {name: pd.default for name, pd in TOOL_SPECS["philosopher-report"].param_defs.items()
              if pd.default is not None}
    params.update(overrides)
    return params


def _inputs(src: Path, *runs: str) -> tuple[Path, ...]:
    src.mkdir()
    fasta = src / "db.fasta"
    fasta.write_text(">rev_P1\nMK\n>P1\nKM\n")
    peps = []
    for run in runs or ("run1",):
        peps.append(src / f"interact-{run}.pep.xml")
        peps[-1].write_text("<msms_pipeline_analysis/>\n")
    return (fasta, *peps)


def _runs(plan: stepplan.StepPlan) -> list[list[str]]:
    return [list(s.argv) for s in plan.steps if isinstance(s, stepplan.Run) and not s.prepare]


def _filter(plan: stepplan.StepPlan) -> list[str]:
    (argv,) = [a for a in _runs(plan) if a[1] == "filter"]
    return argv


def test_inference_on_runs_proteinprophet_and_filters_on_its_protxml(tmp_path: Path) -> None:
    out = tmp_path / "out"
    plan = HOOKS.build_command(_params(inference=True), _inputs(tmp_path / "src"), out)
    assert [a[1] for a in _runs(plan)] == ["database", "proteinprophet", "filter", "report"]
    flt = _filter(plan)
    assert flt[flt.index("--protxml") + 1] == str(out / "combined.prot.xml")
    assert "--prot" in flt and "--razor" in flt


def test_inference_off_drops_proteinprophet_and_every_protein_flag(tmp_path: Path) -> None:
    plan = HOOKS.build_command(_params(inference=False, sequential=True), _inputs(tmp_path / "src"),
                               tmp_path / "out")
    assert [a[1] for a in _runs(plan)] == ["database", "filter", "report"]
    assert not {"--prot", "--protxml", "--razor", "--sequential"} & set(_filter(plan))


def test_single_pepxml_is_filtered_as_a_file(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path / "src")
    plan = HOOKS.build_command(_params(), inputs, tmp_path / "out")
    flt = _filter(plan)
    assert flt[flt.index("--pepxml") + 1] == str(inputs[1])
    assert not [s for s in plan.steps if isinstance(s, stepplan.Link)]


def test_several_pepxmls_are_linked_into_one_filtered_directory(tmp_path: Path) -> None:
    out = tmp_path / "out"
    inputs = _inputs(tmp_path / "src", "run2", "run1")
    plan = HOOKS.build_command(_params(), inputs, out)
    links = [s for s in plan.steps if isinstance(s, stepplan.Link)]
    assert [s.dst for s in links] == [str(out / "pepxml" / f"interact-run{n}.pep.xml") for n in (1, 2)]
    flt = _filter(plan)
    assert flt[flt.index("--pepxml") + 1] == str(out / "pepxml")


def test_each_experiment_group_runs_in_a_workspace_of_its_own(tmp_path: Path) -> None:
    out = tmp_path / "out"
    plan = HOOKS.build_command(_params(experiments=["ctrl=ctrl*", "treat=treat*"]),
                               _inputs(tmp_path / "src", "ctrl1", "treat1"), out)
    made = [s.path for s in plan.steps if isinstance(s, stepplan.MakeDir)]
    assert made == [str(out / e / d) for e in ("ctrl", "treat") for d in ("", "pepxml")]
    for exp in ("ctrl", "treat"):
        exp_runs = [list(s.argv) for s in plan.steps if isinstance(s, stepplan.Run) and s.cwd == str(out / exp)]
        assert [a[1:3] for a in exp_runs[:2]] == [["workspace", "--init"], ["database", "--annotate"]]
        (flt,) = [a for a in exp_runs if a[1] == "filter"]
        assert flt[flt.index("--pepxml") + 1] == str(out / exp / "pepxml")


def test_build_writes_nothing_and_leaves_params_untouched(tmp_path: Path) -> None:
    params = _params(experiments=["ctrl=ctrl*", "treat=treat*"])
    before = copy.deepcopy(params)
    inputs = _inputs(tmp_path / "src", "ctrl1", "treat1")
    HOOKS.build_command(params, inputs, tmp_path / "out")
    assert params == before
    assert not (tmp_path / "out").exists()


def test_hooks_module_imports_no_runtime_layer() -> None:
    tree = ast.parse(inspect.getsource(HOOKS))
    imported = [f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                for a in n.names]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)] == []
