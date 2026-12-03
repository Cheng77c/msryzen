"""msfragger-closed hooks: what build_command does that a declaration cannot.

The argv and fragger.params are pinned by the l2b-argv golden (capture_tooldefs.py check);
these tests pin the reasons the builder stays a hook (L2b §3.4, attack A5): the params file
and a FASTA copy written into the node directory, a heap sized from the rendered params and
handed to the runner, and a database too big for any heap routed through the split wrapper.
"""
from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path

import pytest

from topdown_agent.service import hookkit, limits
from topdown_agent.service import msfragger_memory as mm
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module

HOOKS = hooks_module("msfragger-closed")
JAR = "/opt/fragpipe-tools/msfragger/MSFragger-4.4.jar"
FORBIDDEN_IMPORTS = ("topdown_agent.runtime", "topdown_agent.agent", "topdown_agent.api",
                     "topdown_agent.service.runner", "topdown_agent.service.store",
                     "topdown_agent.service.job_manager")


@pytest.fixture(autouse=True)
def _fixed_memory(roomy_host_memory: None, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(mm, "job_budget_bytes", lambda *a, **k: 48 * 1024**3)
    HOOKS._MSF_PLAN_CACHE.clear()
    limits.take_decision()
    yield
    HOOKS._MSF_PLAN_CACHE.clear()
    limits.take_decision()


def _params(db: Path, **overrides: object) -> dict:
    params = {name: pd.default for name, pd in TOOL_SPECS["msfragger-closed"].param_defs.items()
              if pd.default is not None}
    params.update(database_path=str(db), binary_path=JAR)
    params.update(overrides)
    return params


def _setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    src = tmp_path / "src"
    src.mkdir()
    db = src / "db.fasta"
    db.write_text(">sp|P00001|T1\nMKAAGLLKRPEPTIDESEQKCDEFGHIK\n>rev_sp|P00001|T1\nKIHGFEDCKQESEDITPEPRKLLGAAKM\n")
    mzml = src / "a.mzML"
    mzml.write_text("<mzML/>")
    out = tmp_path / "out"
    out.mkdir()
    return db, mzml, out


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_fragger_params_is_written_and_names_the_fasta_copy(tmp_path: Path) -> None:
    db, mzml, out = _setup(tmp_path)
    argv = HOOKS.build_command(_params(db, threads=3), (mzml,), out)
    assert argv[2:] == ["-jar", JAR, str(out / "fragger.params"), str(mzml)]
    text = (out / "fragger.params").read_text(encoding="utf-8")
    assert f"database_name = {out / 'db.fasta'}" in text.splitlines()
    assert "num_threads = 3" in text.splitlines()


def test_fasta_is_symlinked_into_output_dir(tmp_path: Path) -> None:
    db, mzml, out = _setup(tmp_path)
    HOOKS.build_command(_params(db), (mzml,), out)
    staged = out / "db.fasta"
    assert staged.is_symlink() and staged.samefile(db)
    assert staged.read_bytes() == db.read_bytes()


def test_heap_decision_goes_to_the_runner_and_matches_xmx(tmp_path: Path) -> None:
    db, mzml, out = _setup(tmp_path)
    argv = HOOKS.build_command(_params(db, ram_gb=24), (mzml,), out)
    decision = limits.take_decision()
    assert decision is not None and decision.tool == "msfragger-closed"
    assert decision.requested_gb == 24
    assert argv[1] == f"-Xmx{decision.heap_gb}G"
    assert argv[2:4] == ["-jar", JAR]


def test_database_too_big_for_any_heap_runs_split_without_calibration(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(mm, "estimate_index", lambda settings, fasta: mm.IndexEstimate(
        peptides=155_000_000, modified_peptides=770_000_000, sampled_peptides=1000))
    monkeypatch.setattr(HOOKS, "_msfragger_split_support",
                        lambda java: (("/py/python", "/t/msfragger_pep_split.py", java), ""))
    db, mzml, out = _setup(tmp_path)
    argv = HOOKS.build_command(_params(db, ram_gb=96), (mzml,), out)
    assert argv[:2] == ["/py/python", "/t/msfragger_pep_split.py"]
    assert int(argv[2]) >= 2
    assert argv[3].endswith(" -jar") and "-Xmx96G" not in argv[3]
    lines = (out / "fragger.params").read_text(encoding="utf-8").splitlines()
    assert [ln for ln in lines if ln.startswith("calibrate_mass")] == ["calibrate_mass = 0"]


def test_preview_writes_nothing_and_hands_over_no_heap(tmp_path: Path) -> None:
    db, mzml, out = _setup(tmp_path)
    with hookkit.preview():
        argv = HOOKS.build_command(_params(db), (mzml,), out)
    assert str(out / "fragger.params") in argv
    assert list(out.iterdir()) == []
    assert limits.take_decision() is None


def test_build_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    db, mzml, out = _setup(tmp_path)
    params = _params(db, ram_gb=24)
    before = copy.deepcopy(params)
    outside = _tree(tmp_path)
    HOOKS.build_command(params, (mzml,), out)
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_hooks_module_imports_no_runtime_layer() -> None:
    tree = ast.parse(inspect.getsource(HOOKS))
    imported = [f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                for a in n.names]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)] == []
