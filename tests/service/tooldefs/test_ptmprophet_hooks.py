"""ptmprophet hooks: what build_command does that a steps declaration cannot.

The argv itself is pinned by the l2b-argv golden (capture_tooldefs.py check); these
tests pin the reasons the builder stays a hook (L2b §3.4): each pepXML is copied into
the node directory with its `base_name` rewritten, the spectra are linked beside it,
and several pepXMLs fan out to one PTMProphet step each.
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

HOOKS = hooks_module("ptmprophet")
FORBIDDEN_IMPORTS = ("topdown_agent.runtime", "topdown_agent.agent", "topdown_agent.api",
                     "topdown_agent.service.runner", "topdown_agent.service.store",
                     "topdown_agent.service.job_manager")


def _params(**overrides: object) -> dict:
    params = {name: pd.default for name, pd in TOOL_SPECS["ptmprophet"].param_defs.items()
              if pd.default is not None}
    params.update(overrides)
    return params


def _pepxml(path: Path, base_name: str) -> Path:
    path.write_text(f'<msms_pipeline_analysis><msms_run_summary base_name="{base_name}">'
                    "</msms_run_summary></msms_pipeline_analysis>\n")
    return path


def _inputs(src: Path, *names: str) -> tuple[Path, ...]:
    src.mkdir()
    mzml = src / "run1.mzML"
    mzml.write_text("<mzML/>")
    peps = [_pepxml(src / n, "/data/raw/run1") for n in names or ("interact.pep.xml",)]
    return (*peps, mzml)


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _out(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir()             # a run's step directory exists; the builder writes only then
    return out


def test_pepxml_copy_points_base_name_at_the_node_directory(tmp_path: Path) -> None:
    out = _out(tmp_path)
    argv = HOOKS.build_command(_params(), _inputs(tmp_path / "src"), out)
    assert f'base_name="{out / "run1"}"' in (out / "interact.pep.xml").read_text()
    assert 'base_name="/data/raw/run1"' in (tmp_path / "src" / "interact.pep.xml").read_text()
    assert argv[-2:] == [str(out / "interact.pep.xml"), str(out / "interact.mod.pep.xml")]


def test_spectra_are_linked_into_the_node_directory(tmp_path: Path) -> None:
    out = _out(tmp_path)
    HOOKS.build_command(_params(), _inputs(tmp_path / "src"), out)
    assert (out / "run1.mzML").samefile(tmp_path / "src" / "run1.mzML")


def test_a_different_file_under_the_spectrum_name_is_refused(tmp_path: Path) -> None:
    out = _out(tmp_path)
    (out / "run1.mzML").write_text("<other/>")
    with pytest.raises(InputError, match="already exists in the step directory"):
        HOOKS.build_command(_params(), _inputs(tmp_path / "src"), out)


def test_several_pepxmls_fan_out_to_one_step_each(tmp_path: Path) -> None:
    out = _out(tmp_path)
    names = ("interact-run1_rank2.pep.xml", "interact-run1_rank1.pep.xml")
    plan = HOOKS.build_command(_params(), _inputs(tmp_path / "src", *names), out)
    assert isinstance(plan, stepplan.StepPlan)
    tails = [list(s.argv[-2:]) for s in plan.steps]
    assert tails == [[str(out / f"interact-run1_rank{n}.pep.xml"), str(out / f"interact-run1_rank{n}.mod.pep.xml")]
                     for n in (1, 2)]
    assert len({s.argv[:-2] for s in plan.steps}) == 1          # same flags for every rank


def test_preview_writes_nothing(tmp_path: Path) -> None:
    out = _out(tmp_path)
    with hookkit.preview():
        argv = HOOKS.build_command(_params(), _inputs(tmp_path / "src"), out)
    assert list(out.iterdir()) == []
    assert argv[-2] == str(out / "interact.pep.xml")


def test_build_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params()
    before = copy.deepcopy(params)
    out = _out(tmp_path)
    inputs = _inputs(tmp_path / "src")
    outside = _tree(tmp_path)
    HOOKS.build_command(params, inputs, out)
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_hooks_module_imports_no_runtime_layer() -> None:
    tree = ast.parse(inspect.getsource(HOOKS))
    imported = [f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                for a in n.names]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)] == []
