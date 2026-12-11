"""Wrapper execution, mount declarations, and hardened-read security tests for ionquant."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import checks, roots, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.executors import script_support
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["ionquant"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed(tmp_path: Path) -> tuple[Path, Path]:
    rep = tmp_path / "rep"
    rep.mkdir()
    psm = rep / "psm.tsv"
    psm.write_text("Spectrum\tPeptide\tAssigned Modifications\nr1.1.1.2\tPEPTIDEK\t5M(15.9949)\n", encoding="utf-8")
    (rep / "peptide.tsv").write_text("Peptide\nPEPTIDEK\n", encoding="utf-8")
    (rep / "protein.tsv").write_text("Protein\nP1\n", encoding="utf-8")
    spec = tmp_path / "spec"
    spec.mkdir()
    mz = spec / "a.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    return psm, mz


def test_mount_siblings_includes_ptmshepherd_marker(tmp_path: Path) -> None:
    psm, mz = _seed(tmp_path)
    marker = psm.parent / "ptmshepherd_source.txt"
    marker.write_text(json.dumps({"rel": None, "abs": None, "sha256": None}), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    sbx_inputs = wrapper_exec.wrapper_sandbox_inputs(
        TOOL_SPECS["ionquant"], (psm, mz), _defaults({"_workspace_root": str(tmp_path)}), out,
    )
    resolved = {p.resolve() for p in sbx_inputs}
    assert (psm.parent / "peptide.tsv").resolve() in resolved
    assert (psm.parent / "protein.tsv").resolve() in resolved
    assert marker.resolve() in resolved


def test_mount_roots_exposes_fragpipe_root_without_requiring_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fp_root = tmp_path / "fp_root"
    fp_root.mkdir()
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: {"fragpipe": str(fp_root)})
    mounts, mounted_roots = toolsandbox.wrapper_mounted_resources(TOOL_SPECS["ionquant"])
    assert str(fp_root.resolve()) in mounts
    assert mounted_roots == {"fragpipe": str(fp_root)}
    assert TOOL_SPECS["ionquant"].requires_resources == ()


@pytest.mark.parametrize("param_name", ["minisotopes", "minscans", "mztol_ppm", "rttol_min"])
def test_null_numeric_params_report_param_error_via_c1(tmp_path: Path, param_name: str) -> None:
    psm, mz = _seed(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ParamError, match="NoneType"):
        wrapper_exec.dry_run(TOOL_SPECS["ionquant"], _defaults({param_name: None}), (psm, mz), out)


def test_wrapper_two_pass_runs_ms1_then_isoquant(tmp_path: Path) -> None:
    psm, mz = _seed(tmp_path)
    ann = tmp_path / "ann.txt"
    ann.write_text("126 s1\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    log_file = out / "calls.log"
    fake_java = tmp_path / "fake_java.sh"
    fake_java.write_text(
        f"#!/bin/sh\necho \"$@\" >> '{log_file}'\nexit 0\n",
        encoding="utf-8",
    )
    fake_java.chmod(0o755)
    ctx_file = tmp_path / "ctx.json"
    ctx_file.write_text(
        json.dumps({
            "params": _defaults({"perform_isoquant": True, "annotation_file": str(ann)}),
            "all_inputs": [str(psm), str(mz)],
            "output_dir": str(out),
            "binary": str(tmp_path / "IonQuant.jar"),
            "launcher": str(fake_java),
            "roots": {},
            "workspace_root": str(tmp_path),
            "staged_sources": {},
        }),
        encoding="utf-8",
    )
    pack = TOOL_SPECS["ionquant"].pack
    assert pack is not None
    proc = subprocess.run(
        [sys.executable, str(pack.tool_dir / "scripts" / "run.py"), "--context", str(ctx_file)],
        env=script_support.wrapper_script_env(os.environ),
        check=False,
    )
    assert proc.returncode == 0
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "--perform-ms1quant 1 --perform-isoquant 0" in lines[0]
    assert "--annotation" not in lines[0]
    assert "--perform-ms1quant 0 --perform-isoquant 1" in lines[1]
    assert f"--annotation {out / 'psm.tsv'}={ann}" in lines[1]


def test_unique_column_rejects_symlinked_annotation_file(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    psm, mz = _seed(ws)
    outside = tmp_path / "outside.txt"
    outside.write_text("126 secret\n", encoding="utf-8")
    escape_link = ws / "escape_link.txt"
    escape_link.symlink_to(outside)
    with pytest.raises(InputError, match="outside the workspace"):
        checks.validate_inputs(
            TOOL_SPECS["ionquant"],
            (psm, mz),
            _defaults({
                "perform_isoquant": True,
                "annotation_by_group": [f"rep={escape_link}"],
                "_workspace_root": str(ws),
            }),
        )
    inside = ws / "real.txt"
    inside.write_text("126 s1\n", encoding="utf-8")
    inside_link = ws / "inside_link.txt"
    inside_link.symlink_to(inside)
    with pytest.raises(InputError, match="symlink"):
        checks.validate_inputs(
            TOOL_SPECS["ionquant"],
            (psm, mz),
            _defaults({
                "perform_isoquant": True,
                "annotation_by_group": [f"rep={inside_link}"],
                "_workspace_root": str(ws),
            }),
        )


def test_non_regular_glyco_masses_file_is_ignored_without_blocking(tmp_path: Path) -> None:
    psm, mz = _seed(tmp_path)
    fifo = tmp_path / "glyco_masses_list.txt"
    os.mkfifo(fifo)
    out = tmp_path / "out"
    out.mkdir()
    res = wrapper_exec.dry_run(TOOL_SPECS["ionquant"], _defaults(), (psm, mz, fifo), out)
    assert res.kind == "list"
    assert (out / "modmasses_ionquant.txt").read_text(encoding="utf-8") == "15.9949\n"


def test_golden_dry_run_preserves_relative_annotation_without_workspace_root(tmp_path: Path) -> None:
    golden_dir = Path(__file__).resolve().parents[3] / "scripts" / "golden"
    if str(golden_dir) not in sys.path:
        sys.path.insert(0, str(golden_dir))
    spec_mod = importlib.util.spec_from_file_location("_sections", golden_dir / "_sections.py")
    assert spec_mod is not None and spec_mod.loader is not None
    sections = importlib.util.module_from_spec(spec_mod)
    sys.modules["_sections"] = sections
    spec_mod.loader.exec_module(sections)

    case = tmp_path / "case"
    run_dir = case / "ws" / ".msryzen" / "runs" / "t1"
    (run_dir / "rep").mkdir(parents=True)
    (run_dir / "spec").mkdir(parents=True)
    (case / "ws" / "ann").mkdir(parents=True)
    psm = run_dir / "rep" / "psm.tsv"
    psm.write_text("Spectrum\tPeptide\tAssigned Modifications\nr1.1.1.2\tPEPTIDEK\t5M(15.9949)\n", encoding="utf-8")
    mz = run_dir / "spec" / "a.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    (case / "ws" / "ann" / "annotation.txt").write_text("126 s1\n", encoding="utf-8")
    out = case / "out"
    out.mkdir()

    ctx = SimpleNamespace(spec=TOOL_SPECS["ionquant"])
    params = _defaults({
        "perform_isoquant": True,
        "perform_ms1quant": False,
        "annotation_file": "ann/annotation.txt",
        "binary_path": "/opt/golden/bin/IonQuant-1.11.20.jar",
    })
    rec: dict = {}
    sections._run_case_builder(ctx, params, (str(psm), str(mz)), out, rec)
    argv = rec["result"]["steps"][0]["run"]
    idx = argv.index("--annotation")
    assert argv[idx + 1] == f"{out / 'psm.tsv'}=ann/annotation.txt"
