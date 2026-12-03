"""ptmshepherd hooks: what build_command does that a steps declaration cannot.

The argv and the config file are pinned by the l2b-argv golden (capture_tooldefs.py
check); these tests pin the reasons the builder stays a hook (L2b §3.4): psm.tsv and its
sibling tables copied in, a source marker and the config file written while building,
and the JVM heap decision handed to the runner.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path

from topdown_agent.service import hookkit, limits
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module
from topdown_agent.workspace import layout

HOOKS = hooks_module("ptmshepherd")
FORBIDDEN_IMPORTS = ("topdown_agent.runtime", "topdown_agent.agent", "topdown_agent.api",
                     "topdown_agent.service.runner", "topdown_agent.service.store",
                     "topdown_agent.service.job_manager")


def _params(**overrides: object) -> dict:
    params = {name: pd.default for name, pd in TOOL_SPECS["ptmshepherd"].param_defs.items()
              if pd.default is not None}
    params.update(overrides)
    return params


def _inputs(tmp_path: Path) -> tuple[Path, ...]:
    src = tmp_path / "report"
    src.mkdir()
    (src / "psm.tsv").write_text("Spectrum\tPeptide\nrun.1.1.2\tPEPTIDE\n")
    (src / "peptide.tsv").write_text("Peptide\nPEPTIDE\n")
    (src / "protein.tsv").write_text("Protein\nP1\n")
    (tmp_path / "spectra").mkdir()
    (tmp_path / "spectra" / "run.mzML").write_text("<mzML/>")
    (tmp_path / "out").mkdir()
    return (src / "psm.tsv", tmp_path / "spectra" / "run.mzML")


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_psm_tsv_and_its_siblings_are_copied_into_output_dir(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    out = tmp_path / "out"
    HOOKS.build_command(_params(), inputs, out)
    for name in ("psm.tsv", "peptide.tsv", "protein.tsv"):
        assert not (out / name).is_symlink()
        assert (out / name).read_bytes() == (tmp_path / "report" / name).read_bytes()
    config = (out / "ptmshepherd_config.txt").read_text()
    assert f"dataset = exp1_1 {out / 'psm.tsv'} {tmp_path / 'spectra'}\n" in config


def test_source_marker_names_the_report_psm_tsv_and_its_hash(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    HOOKS.build_command(_params(), inputs, tmp_path / "out")
    marker = json.loads((tmp_path / "out" / "ptmshepherd_source.txt").read_text())
    report = tmp_path / "report" / "psm.tsv"
    assert marker["abs"] == os.path.realpath(report)
    assert marker["sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()


def test_source_marker_rel_tracks_product_runs_only(tmp_path: Path) -> None:
    new_psm = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1" / "report" / "psm.tsv"
    new_psm.parent.mkdir(parents=True)
    new_psm.write_text("Spectrum\tAssigned Modifications\nr.1.1.2\t\n")
    old_psm = tmp_path / "ws" / "jobs" / "t1" / "report" / "psm.tsv"
    old_psm.parent.mkdir(parents=True)
    old_psm.write_text("Spectrum\tAssigned Modifications\nr.1.1.2\t\n")

    new_marker = json.loads(HOOKS._supersede_marker(new_psm))
    old_marker = json.loads(HOOKS._supersede_marker(old_psm))
    assert new_marker["rel"] == "run1/report/psm.tsv"
    assert old_marker["rel"] is None


def test_glyco_section_is_written_only_in_glyco_mode(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    config = tmp_path / "out" / "ptmshepherd_config.txt"
    HOOKS.build_command(_params(glyco_mode=False), inputs, tmp_path / "out")
    assert "run_glyco_mode = false\n" in config.read_text() and "glyco_fdr" not in config.read_text()
    HOOKS.build_command(_params(glyco_mode=True), inputs, tmp_path / "out")
    assert "run_glyco_mode = true\n" in config.read_text() and "glyco_fdr = " in config.read_text()


def test_heap_decision_is_noted_for_the_runner(tmp_path: Path, roomy_host_memory: None) -> None:
    limits.take_decision()
    argv = HOOKS.build_command(_params(ram_gb=12), _inputs(tmp_path), tmp_path / "out")
    assert "-Xmx12G" in argv
    assert limits.take_decision().heap_gb == 12


def test_preview_writes_nothing_and_notes_no_heap(tmp_path: Path, roomy_host_memory: None) -> None:
    inputs = _inputs(tmp_path)
    limits.take_decision()
    with hookkit.preview():
        HOOKS.build_command(_params(ram_gb=12), inputs, tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []
    assert limits.take_decision() is None


def test_build_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params(glyco_mode=True)
    before = copy.deepcopy(params)
    inputs = _inputs(tmp_path)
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
