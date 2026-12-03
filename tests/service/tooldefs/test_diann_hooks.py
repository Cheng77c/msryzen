"""diann hooks: what build_command does that a steps declaration cannot.

The argv itself is pinned by the l2b-argv golden (capture_tooldefs.py check); these
tests pin the reasons the builder stays a hook (L2b §3.4): ``--lib`` and ``--fasta``
fall back to matching inputs, every spectra input gets its own ``--f``, and the
``--temp`` directory is created inside the node directory and guarded there.
"""
from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path

import pytest

from topdown_agent.service import hookkit
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module

HOOKS = hooks_module("diann")
FORBIDDEN_IMPORTS = ("topdown_agent.runtime", "topdown_agent.agent", "topdown_agent.api",
                     "topdown_agent.service.runner", "topdown_agent.service.store",
                     "topdown_agent.service.job_manager")


def _params(**overrides: object) -> dict:
    params = {name: pd.default for name, pd in TOOL_SPECS["diann"].param_defs.items()
              if pd.default is not None}
    params.update(overrides)
    return params


def _files(tmp_path: Path, *names: str) -> tuple[Path, ...]:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    for name in names:
        (src / name).write_text("x")
    return tuple(src / name for name in names)


def _values_after(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_library_and_fasta_fall_back_to_matching_inputs(tmp_path: Path) -> None:
    inputs = _files(tmp_path, "a.mzML", "library.tsv", "db.fasta")
    argv = HOOKS.build_command(_params(library_path="", fasta_path=""), inputs, tmp_path / "out")
    assert _values_after(argv, "--lib") == [str(inputs[1])]
    assert _values_after(argv, "--fasta") == [str(inputs[2])]


def test_explicit_library_wins_over_a_library_input(tmp_path: Path) -> None:
    inputs = _files(tmp_path, "a.mzML", "library.tsv", "mine.speclib")
    argv = HOOKS.build_command(_params(library_path=str(inputs[2])), inputs[:2], tmp_path / "out")
    assert _values_after(argv, "--lib") == [str(inputs[2])]


def test_every_spectra_input_gets_its_own_f(tmp_path: Path) -> None:
    inputs = _files(tmp_path, "a.mzML", "b.mzXML", "c.raw", "library.tsv")
    argv = HOOKS.build_command(_params(), inputs, tmp_path / "out")
    assert _values_after(argv, "--f") == [str(p) for p in inputs[:3]]


def test_no_library_and_no_fasta_search_is_an_input_error(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="library_path"):
        HOOKS.build_command(_params(library_path=""), _files(tmp_path, "a.mzML"), tmp_path / "out")


def test_library_free_search_needs_no_library(tmp_path: Path) -> None:
    inputs = _files(tmp_path, "a.mzML", "db.fasta")
    argv = HOOKS.build_command(_params(library_path="", fasta_search=True), inputs, tmp_path / "out")
    assert "--lib" not in argv and "--fasta-search" in argv


def test_temp_dir_is_created_inside_the_node_directory(tmp_path: Path) -> None:
    out = tmp_path / "out"
    argv = HOOKS.build_command(_params(), _files(tmp_path, "a.mzML", "library.tsv"), out)
    assert _values_after(argv, "--temp") == [str(out / "diann_temp")]
    assert (out / "diann_temp").is_dir()


def test_temp_dir_outside_the_node_directory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="temp_dir"):
        HOOKS.build_command(_params(temp_dir="../elsewhere"), _files(tmp_path, "a.mzML", "library.tsv"),
                            tmp_path / "out")


@pytest.mark.parametrize("extra", ["--temp /tmp/x", "--TEMP=/tmp/x", "--cfg other.cfg"])
def test_extra_cmdline_may_not_redirect_temp_or_load_a_cfg(tmp_path: Path, extra: str) -> None:
    with pytest.raises(InputError, match="extra_cmdline"):
        HOOKS.build_command(_params(extra_cmdline=extra), _files(tmp_path, "a.mzML", "library.tsv"),
                            tmp_path / "out")


def test_preview_writes_nothing(tmp_path: Path) -> None:
    inputs = _files(tmp_path, "a.mzML", "library.tsv")
    with hookkit.preview():
        HOOKS.build_command(_params(), inputs, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_build_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params(library_path="")
    before = copy.deepcopy(params)
    inputs = _files(tmp_path, "a.mzML", "library.tsv")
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
