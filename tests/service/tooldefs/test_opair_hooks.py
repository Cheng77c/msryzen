"""opair hooks: what build_command does that a steps declaration cannot.

The argv itself is pinned by the l2b-argv golden (capture_tooldefs.py check); these
tests pin the reasons the builder stays a hook (L2b §3.4): files written while
building, and one link + PairScans step per mzML input.
"""
from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path

from topdown_agent.service import hookkit, stepplan
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module

HOOKS = hooks_module("opair")
FORBIDDEN_IMPORTS = ("topdown_agent.runtime", "topdown_agent.agent", "topdown_agent.api",
                     "topdown_agent.service.runner", "topdown_agent.service.store",
                     "topdown_agent.service.job_manager")


def _params(**overrides: object) -> dict:
    params = {name: pd.default for name, pd in TOOL_SPECS["opair"].param_defs.items()
              if pd.default is not None}
    params.update(overrides)
    return params


def _inputs(src: Path, n_mzml: int = 2) -> tuple[Path, ...]:
    src.mkdir()
    (src / "psm.tsv").write_text("Spectrum\tPeptide\n")
    (src / "run0.tsv").write_text("scannum\tpeptide\n")
    mzmls = []
    for i in range(n_mzml):
        mzmls.append(src / f"run{i}.mzML")
        mzmls[-1].write_text("<mzML/>")
    return (src / "psm.tsv", *mzmls, src / "run0.tsv")


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_file_list_names_the_mzml_links_in_the_output_dir(tmp_path: Path) -> None:
    out = tmp_path / "out"
    HOOKS.build_command(_params(), _inputs(tmp_path / "src"), out)
    assert (out / "filelist_opair.txt").read_text() == f"{out / 'run0.mzML'}\n{out / 'run1.mzML'}\n"


def test_inline_glycan_list_is_written_to_a_file_passed_as_g(tmp_path: Path) -> None:
    out = tmp_path / "out"
    plan = HOOKS.build_command(_params(glyco_db="HexNAc(1), HexNAc(1)Hex(1)"), _inputs(tmp_path / "src"), out)
    assert (out / "glyco_db.txt").read_text() == "HexNAc(1)\nHexNAc(1)Hex(1)\n"
    argv = list(plan.main[-1].argv)
    assert argv[argv.index("-g") + 1] == str(out / "glyco_db.txt")


def test_psm_tables_are_copied_not_linked(tmp_path: Path) -> None:
    out = tmp_path / "out"
    HOOKS.build_command(_params(), _inputs(tmp_path / "src"), out)
    for name in ("psm.tsv", "run0.tsv"):
        assert (out / name).is_file() and not (out / name).is_symlink()


def test_each_mzml_gets_a_link_and_a_pairscans_step_before_cmd(tmp_path: Path) -> None:
    out = tmp_path / "out"
    plan = HOOKS.build_command(_params(), _inputs(tmp_path / "src", n_mzml=3), out)
    assert isinstance(plan, stepplan.StepPlan)
    kinds = [type(s).__name__ for s in plan.steps]
    assert kinds == ["Link", "Run"] * 3 + ["Run"]
    links = [s for s in plan.steps if isinstance(s, stepplan.Link)]
    assert [s.dst for s in links] == [str(out / f"run{i}.mzML") for i in range(3)]
    pairs = [s.argv for s in plan.steps if isinstance(s, stepplan.Run)][:-1]
    assert all("org.nesvilab.fragpipe.util.PairScans" in a for a in pairs)
    assert plan.steps[-1].argv[1].endswith("CMD.dll")


def test_preview_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "out"
    with hookkit.preview():
        HOOKS.build_command(_params(glyco_db="HexNAc(1),Hex(1)"), _inputs(tmp_path / "src"), out)
    assert not out.exists()


def test_build_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params(glyco_db="HexNAc(1),Hex(1)")
    before = copy.deepcopy(params)
    inputs = _inputs(tmp_path / "src")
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
