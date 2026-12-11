"""ptmshepherd wrapper tests ported from test_ptmshepherd_hooks.py via public entrypoints."""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import hookkit, roots, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.executors import script_support
from topdown_agent.service.models import ExecutionError, ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.workspace import layout

FORBIDDEN_IMPORTS = ("topdown_agent",)


def _params(**overrides: object) -> dict:
    params = {
        name: pd.default
        for name, pd in TOOL_SPECS["ptmshepherd"].param_defs.items()
        if pd.default is not None
    }
    params.update(overrides)
    return params


def _inputs(tmp_path: Path) -> tuple[Path, ...]:
    src = tmp_path / "report"
    src.mkdir()
    (src / "psm.tsv").write_text("Spectrum\tPeptide\nrun.1.1.2\tPEPTIDE\n", encoding="utf-8")
    (src / "peptide.tsv").write_text("Peptide\nPEPTIDE\n", encoding="utf-8")
    (src / "protein.tsv").write_text("Protein\nP1\n", encoding="utf-8")
    (tmp_path / "spectra").mkdir()
    (tmp_path / "spectra" / "run.mzML").write_text("<mzML/>", encoding="utf-8")
    (tmp_path / "out").mkdir()
    return (src / "psm.tsv", tmp_path / "spectra" / "run.mzML")


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_psm_tsv_and_its_siblings_are_copied_into_output_dir(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    out = tmp_path / "out"
    res = wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _params(), inputs, out)
    for name in ("psm.tsv", "peptide.tsv", "protein.tsv"):
        assert not (out / name).is_symlink()
        assert (out / name).read_bytes() == (tmp_path / "report" / name).read_bytes()
    config = res.files["ptmshepherd_config.txt"]
    assert f"dataset = exp1_1 {out / 'psm.tsv'} {tmp_path / 'spectra'}\n" in config


def test_source_marker_names_the_report_psm_tsv_and_its_hash(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    out = tmp_path / "out"
    wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _params(), inputs, out)
    marker = json.loads((out / "ptmshepherd_source.txt").read_text(encoding="utf-8"))
    report = tmp_path / "report" / "psm.tsv"
    assert marker["abs"] == os.path.realpath(report)
    assert marker["sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()


def test_source_marker_rel_tracks_product_runs_only(tmp_path: Path) -> None:
    new_psm = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1" / "report" / "psm.tsv"
    new_psm.parent.mkdir(parents=True)
    new_psm.write_text("Spectrum\tAssigned Modifications\nr.1.1.2\t\n", encoding="utf-8")
    (tmp_path / "spec").mkdir()
    mz = tmp_path / "spec" / "run.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    new_out = tmp_path / "out_new"
    new_out.mkdir()
    wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _params(), (new_psm, mz), new_out)
    new_marker = json.loads((new_out / "ptmshepherd_source.txt").read_text(encoding="utf-8"))
    assert new_marker["rel"] == "run1/report/psm.tsv"

    old_psm = tmp_path / "ws" / "jobs" / "t1" / "report" / "psm.tsv"
    old_psm.parent.mkdir(parents=True)
    old_psm.write_text("Spectrum\tAssigned Modifications\nr.1.1.2\t\n", encoding="utf-8")
    old_out = tmp_path / "out_old"
    old_out.mkdir()
    wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _params(), (old_psm, mz), old_out)
    old_marker = json.loads((old_out / "ptmshepherd_source.txt").read_text(encoding="utf-8"))
    assert old_marker["rel"] is None


def test_glyco_section_is_written_only_in_glyco_mode(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    out = tmp_path / "out"
    res_off = wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _params(glyco_mode=False), inputs, out)
    cfg_off = res_off.files["ptmshepherd_config.txt"]
    assert "run_glyco_mode = false\n" in cfg_off and "glyco_fdr" not in cfg_off
    res_on = wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _params(glyco_mode=True), inputs, out)
    cfg_on = res_on.files["ptmshepherd_config.txt"]
    assert "run_glyco_mode = true\n" in cfg_on and "glyco_fdr = " in cfg_on


def test_heap_lease_env_propagates_to_xmx(tmp_path: Path, roomy_host_memory: None) -> None:
    res = wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _params(ram_gb=12), _inputs(tmp_path), tmp_path / "out")
    assert "-Xmx12G" in res.inner_argv
    assert res.env["MSRYZEN_HEAP_MB"] == str(12 * 1024)


def test_preview_writes_nothing_and_names_context_file(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    out = tmp_path / "out"
    with hookkit.preview():
        cmd = TOOL_SPECS["ptmshepherd"].build_command(_params(ram_gb=12), inputs, out)
    assert cmd[-2:] == ["--context", str(out / ".msryzen-wrapper-context.json")]
    assert list(out.iterdir()) == []


def test_dry_run_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params(glyco_mode=True)
    before = copy.deepcopy(params)
    inputs = _inputs(tmp_path)
    outside = _tree(tmp_path)
    wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], params, inputs, tmp_path / "out")
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_wrapper_script_imports_no_topdown_agent() -> None:
    pack = TOOL_SPECS["ptmshepherd"].pack
    assert pack is not None
    script_path = pack.tool_dir / "scripts" / "run.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    imported = [
        f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names
    ]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)] == []


@pytest.mark.asyncio
async def test_staged_run_copies_siblings_and_writes_marker_in_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    inputs = _inputs(tmp_path)
    out = tmp_path / "out"
    fake_java = tmp_path / "fake-java.sh"
    fake_java.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, sys\n"
        "cfg = pathlib.Path(sys.argv[-1])\n"
        "out = cfg.parent\n"
        "(out / 'ptm-shepherd-output').mkdir(exist_ok=True)\n"
        "(out / 'ptm-shepherd-output' / 'global.profile.tsv').write_text('PeakApex\\tPSMs\\n79.97\\t3\\n')\n",
        encoding="utf-8",
    )
    fake_java.chmod(0o755)
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await run_tool_process(
        TOOL_SPECS["ptmshepherd"],
        (
            InputSpec(path=str(inputs[0]), input_type=InputType.PRIMARY, name="psms"),
            InputSpec(path=str(inputs[1]), input_type=InputType.PRIMARY, name="spectra"),
        ),
        out,
        {"binary_path": str(fake_java), "launcher_path": str(fake_java), "ram_gb": 4, "run_id": "ptms-sib"},
        cfg,
    )
    assert res.status == "completed", res.error_message
    assert (out / "peptide.tsv").read_bytes() == (tmp_path / "report" / "peptide.tsv").read_bytes()
    assert (out / "protein.tsv").read_bytes() == (tmp_path / "report" / "protein.tsv").read_bytes()
    marker = json.loads((out / "ptmshepherd_source.txt").read_text(encoding="utf-8"))
    assert marker["abs"] == os.path.realpath(inputs[0])


@pytest.mark.parametrize(("link_name", "is_dir"), [("ptmshepherd_config.txt", False), ("spectra", True)])
def test_wrapper_refuses_planted_symlinks_in_output_dir(tmp_path: Path, link_name: str, is_dir: bool) -> None:
    inputs = _inputs(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("SAFE", encoding="utf-8")
    out = tmp_path / "out"
    (out / link_name).symlink_to(outside if is_dir else victim, target_is_directory=is_dir)
    with pytest.raises(ExecutionError, match="symlink"):
        wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _params(), inputs, out)
    assert victim.read_text(encoding="utf-8") == "SAFE"
    assert not (outside / "sub").exists()


@pytest.mark.parametrize("sib_name", ["peptide.tsv", "protein.tsv"])
def test_wrapper_refuses_planted_sibling_symlink_in_output_dir(tmp_path: Path, sib_name: str) -> None:
    inputs = _inputs(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("SAFE", encoding="utf-8")
    out = tmp_path / "out"
    (out / sib_name).symlink_to(victim)
    with pytest.raises(ExecutionError, match="symlink"):
        wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _params(), inputs, out)
    assert victim.read_text(encoding="utf-8") == "SAFE"


def test_wrapper_errors_explicitly_when_mounted_sibling_missing(tmp_path: Path) -> None:
    src = tmp_path / "report"
    src.mkdir()
    psm = src / "psm.tsv"
    psm.write_text("Spectrum\tPeptide\nrun.1.1.2\tPEPTIDE\n", encoding="utf-8")
    mz = tmp_path / "spectra" / "run.mzML"
    mz.parent.mkdir()
    mz.write_text("<mzML/>", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    ctx = {
        "all_inputs": [str(psm), str(mz)],
        "output_dir": str(out),
        "params": _params(),
        "binary": "/bin/true",
        "launcher": "/bin/true",
        "roots": {},
        "staged_sources": {},
        "mounted_siblings": {"psms": [str(src / "peptide.tsv")]},
    }
    ctx_file = tmp_path / "ctx.json"
    ctx_file.write_text(json.dumps(ctx), encoding="utf-8")
    dry_file = tmp_path / "dry.json"
    script_path = TOOL_SPECS["ptmshepherd"].pack.tool_dir / "scripts/run.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--context", str(ctx_file), "--dry-run", str(dry_file)],
        env=script_support.wrapper_script_env(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "peptide.tsv" in proc.stderr


def test_build_java_argv_uses_path_join_and_has_no_pathsep_param(monkeypatch: pytest.MonkeyPatch) -> None:
    script_path = TOOL_SPECS["ptmshepherd"].pack.tool_dir / "scripts/run.py"
    monkeypatch.syspath_prepend(str(script_support.script_io_dir()))
    mod_spec = importlib.util.spec_from_file_location("_ptmshepherd_run_test", script_path)
    assert mod_spec is not None and mod_spec.loader is not None
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    assert "pathsep" not in inspect.signature(mod._build_java_argv).parameters
    assert "pathsep" not in inspect.signature(mod.build_plan).parameters
    monkeypatch.setattr(mod, "Path", PureWindowsPath)
    monkeypatch.setattr(mod.os, "pathsep", ";")
    argv = mod._build_java_argv(
        {"roots": {"fragpipe": r"C:\FragPipe"}, "launcher": "java"},
        {},
        PureWindowsPath(r"C:\out\ptmshepherd_config.txt"),
    )
    cp = argv[argv.index("-cp") + 1]
    assert "/" not in cp
    assert r"C:\FragPipe\fragpipe-24.0\tools\batmass-io-1.36.5.jar" in cp
    assert r"C:\FragPipe\fragpipe-24.0\tools\hipparchus-1.8\hipparchus-core-1.8.jar" in cp


@pytest.mark.asyncio
@pytest.mark.parametrize("link_mode", ["symlink_ws", "symlink_file"])
async def test_staged_run_in_real_bwrap_copies_siblings_and_normalizes_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_mode: str,
) -> None:
    ok, reason = toolsandbox.script_sandbox_status()
    if not ok:
        pytest.skip(f"live bwrap sandbox unavailable: {reason}")
    real_ws = tmp_path / "real_ws"
    report = real_ws / layout.PRODUCT_RUNS_DIR / "r1" / "report"
    report.mkdir(parents=True)
    real_psm = report / "psm.tsv"
    real_psm.write_text("Spectrum\tPeptide\nrun.1.1.2\tPEPTIDE\n", encoding="utf-8")
    (report / "peptide.tsv").write_text("Peptide\nPEPTIDE\n", encoding="utf-8")
    (report / "protein.tsv").write_text("Protein\nP1\n", encoding="utf-8")
    real_mz = real_ws / "spectra" / "run.mzML"
    real_mz.parent.mkdir(parents=True)
    real_mz.write_text("<mzML/>", encoding="utf-8")
    fp_root = tmp_path / "fp_root"
    tools_dir = fp_root / "fragpipe-24.0" / "tools"
    (tools_dir / "hipparchus-1.8").mkdir(parents=True)
    for jar in (
        "ptmshepherd-3.0.11.jar",
        "batmass-io-1.36.5.jar",
        "commons-math3-3.6.1.jar",
        "hipparchus-1.8/hipparchus-core-1.8.jar",
        "hipparchus-1.8/hipparchus-stat-1.8.jar",
    ):
        (tools_dir / jar).write_text("JAR", encoding="utf-8")
    fake_java = fp_root / "fake-java.sh"
    fake_java.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, sys\n"
        "cp = sys.argv[sys.argv.index('-cp') + 1].split(os.pathsep)\n"
        "assert all(pathlib.Path(j).read_text() == 'JAR' for j in cp), cp\n"
        "cfg = pathlib.Path(sys.argv[-1])\n"
        "ds = [ln for ln in cfg.read_text().splitlines() if ln.startswith('dataset = ')][0].split()\n"
        "assert (pathlib.Path(ds[4]) / 'run.mzML').read_text() == '<mzML/>', ds\n"
        "out = cfg.parent\n"
        "(out / 'ptm-shepherd-output').mkdir(exist_ok=True)\n"
        "(out / 'ptm-shepherd-output' / 'global.profile.tsv').write_text('PeakApex\\tPSMs\\n79.97\\t3\\n')\n",
        encoding="utf-8",
    )
    fake_java.chmod(0o755)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(fp_root)]))
    monkeypatch.setattr(
        roots, "configured_roots", lambda r=None: dict(r) if r is not None else {"fragpipe": str(fp_root)},
    )
    if link_mode == "symlink_ws":
        link_ws = tmp_path / "link_ws"
        link_ws.symlink_to(real_ws)
        in_psm = link_ws / layout.PRODUCT_RUNS_DIR / "r1" / "report" / "psm.tsv"
        in_mz = link_ws / "spectra" / "run.mzML"
    else:
        link_dir = tmp_path / "link_dir"
        link_dir.mkdir()
        in_psm = link_dir / "psm.tsv"
        in_psm.symlink_to(real_psm)
        in_mz = real_mz
    out = real_ws / layout.PRODUCT_RUNS_DIR / "r1" / "ptmshepherd"
    out.mkdir(parents=True)
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await run_tool_process(
        TOOL_SPECS["ptmshepherd"],
        (
            InputSpec(path=str(in_psm), input_type=InputType.PRIMARY, name="psms"),
            InputSpec(path=str(in_mz), input_type=InputType.PRIMARY, name="spectra"),
        ),
        out,
        {"binary_path": str(tools_dir / "ptmshepherd-3.0.11.jar"), "launcher_path": str(fake_java), "ram_gb": 4},
        cfg,
    )
    assert res.status == "completed", res.error_message
    assert (out / "peptide.tsv").read_bytes() == (report / "peptide.tsv").read_bytes()
    assert (out / "protein.tsv").read_bytes() == (report / "protein.tsv").read_bytes()
    marker = json.loads((out / "ptmshepherd_source.txt").read_text(encoding="utf-8"))
    assert marker["abs"] == os.path.realpath(real_psm)
    assert marker["rel"] == "r1/report/psm.tsv"
