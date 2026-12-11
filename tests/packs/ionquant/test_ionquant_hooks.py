"""IonQuant builder contract tests via public ToolSpec entry points."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path

from topdown_agent.service import hookkit, limits
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS

FORBIDDEN_IMPORTS = ("topdown_agent",)
_PSM = "Spectrum\tAssigned Modifications\tK:42.01056\nrun.1.1.2\t5M(15.9949)\t\n"


def _params(tmp_path: Path, **overrides: object) -> dict:
    params = {
        name: pd.default
        for name, pd in TOOL_SPECS["ionquant"].param_defs.items()
        if pd.default is not None
    }
    params["binary_path"] = str(tmp_path / "IonQuant.jar")
    params.update(overrides)
    return params


def _experiment(root: Path, name: str, psm: str = _PSM) -> Path:
    (root / name).mkdir(parents=True)
    (root / name / "psm.tsv").write_text(psm)
    (root / name / "peptide.tsv").write_text("Peptide\n")
    return root / name / "psm.tsv"


def _mzml(root: Path) -> Path:
    (root / "spectra").mkdir()
    (root / "spectra" / "run.mzML").write_text("<mzML/>")
    return root / "spectra" / "run.mzML"


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _value(argv: list[str] | tuple[str, ...], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_single_psm_tsv_and_its_siblings_are_copied_into_output_dir(tmp_path: Path) -> None:
    psm = _experiment(tmp_path / "src", "exp")
    out = tmp_path / "out"
    out.mkdir()
    argv = list(wrapper_exec.dry_run(TOOL_SPECS["ionquant"], _params(tmp_path), (psm, _mzml(tmp_path)), out).inner_argv)
    assert not (out / "psm.tsv").is_symlink() and (out / "psm.tsv").read_text() == _PSM
    assert (out / "peptide.tsv").is_file()
    assert _value(argv, "--psm") == str(out / "psm.tsv")
    assert "--multidir" not in argv


def test_several_experiments_are_staged_in_their_own_subdirs(tmp_path: Path) -> None:
    psms = (_experiment(tmp_path / "src", "A"), _experiment(tmp_path / "src", "B"))
    out = tmp_path / "out"
    out.mkdir()
    argv = list(
        wrapper_exec.dry_run(TOOL_SPECS["ionquant"], _params(tmp_path), (*psms, _mzml(tmp_path)), out).inner_argv,
    )
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--psm"] == [
        str(out / "A" / "psm.tsv"),
        str(out / "B" / "psm.tsv"),
    ]
    assert _value(argv, "--multidir") == str(out)


def test_modlist_is_harvested_from_psm_contents_and_glyco_mass_list(tmp_path: Path) -> None:
    psm = _experiment(tmp_path / "src", "exp")
    glyco = tmp_path / "src" / "glyco_masses_list.txt"
    glyco.write_text("203.07937\n")
    out = tmp_path / "out"
    out.mkdir()
    argv = list(
        wrapper_exec.dry_run(TOOL_SPECS["ionquant"], _params(tmp_path), (psm, _mzml(tmp_path), glyco), out).inner_argv,
    )
    assert (out / "modmasses_ionquant.txt").read_text() == "15.9949\n42.01056\n203.07937\n"
    assert _value(argv, "--modlist") == str(out / "modmasses_ionquant.txt")


def test_report_psm_tsv_superseded_by_a_ptmshepherd_marker_is_dropped(tmp_path: Path) -> None:
    report = _experiment(tmp_path / "src", "report")
    annotated = _experiment(tmp_path / "src", "shepherd", psm=_PSM + "run.1.2.2\t\t\n")
    marker = {
        "rel": None,
        "abs": os.path.realpath(report),
        "sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
    }
    (annotated.parent / "ptmshepherd_source.txt").write_text(json.dumps(marker))
    out = tmp_path / "out"
    out.mkdir()
    argv = list(
        wrapper_exec.dry_run(
            TOOL_SPECS["ionquant"], _params(tmp_path), (report, annotated, _mzml(tmp_path)), out,
        ).inner_argv,
    )
    assert argv.count("--psm") == 1
    assert (out / "psm.tsv").read_bytes() == annotated.read_bytes()


def test_ms1_and_isobaric_quant_run_as_two_passes(tmp_path: Path) -> None:
    psm = _experiment(tmp_path / "src", "exp")
    annotation = tmp_path / "annotation.txt"
    annotation.write_text("126 s1\n")
    out = tmp_path / "out"
    out.mkdir()
    res = wrapper_exec.dry_run(
        TOOL_SPECS["ionquant"],
        _params(tmp_path, perform_isoquant=True, annotation_file=str(annotation)),
        (psm, _mzml(tmp_path)),
        out,
    )
    assert res.kind == "plan"
    ms1, iso = (list(s["run"]) for s in res.steps)
    assert _value(ms1, "--perform-ms1quant") == "1" and _value(ms1, "--perform-isoquant") == "0"
    assert _value(iso, "--perform-ms1quant") == "0" and _value(iso, "--perform-isoquant") == "1"
    assert "--annotation" not in ms1
    assert _value(iso, "--annotation") == f"{out / 'psm.tsv'}={annotation}"


def test_heap_decision_is_noted_for_the_runner(tmp_path: Path, roomy_host_memory: None) -> None:
    out = tmp_path / "out"
    out.mkdir()
    res = wrapper_exec.dry_run(
        TOOL_SPECS["ionquant"],
        _params(tmp_path, ram_gb=12),
        (_experiment(tmp_path / "src", "exp"), _mzml(tmp_path)),
        out,
    )
    assert res.inner_argv[1] == "-Xmx12G"
    assert res.env["MSRYZEN_HEAP_MB"] == str(12 * 1024)


def test_preview_writes_nothing_and_notes_no_heap(tmp_path: Path, roomy_host_memory: None) -> None:
    inputs = (_experiment(tmp_path / "src", "exp"), _mzml(tmp_path))
    limits.take_decision()
    with hookkit.preview():
        TOOL_SPECS["ionquant"].build_command(_params(tmp_path, ram_gb=12), inputs, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert limits.take_decision() is None


def test_build_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params(tmp_path)
    before = copy.deepcopy(params)
    inputs = (_experiment(tmp_path / "src", "A"), _experiment(tmp_path / "src", "B"), _mzml(tmp_path))
    outside = _tree(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    wrapper_exec.dry_run(TOOL_SPECS["ionquant"], params, inputs, out)
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_hooks_module_imports_no_runtime_layer() -> None:
    pack = TOOL_SPECS["ionquant"].pack
    assert pack is not None
    assert not (pack.tool_dir / "hooks.py").exists()
    tree = ast.parse((pack.tool_dir / "scripts" / "run.py").read_text(encoding="utf-8"))
    imported = [
        f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names
    ]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)] == []
