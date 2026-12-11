"""msfragger-closed wrapper tests ported from test_msfragger_closed_hooks.py via public entrypoints."""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import hookkit, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.executors import script_support
from topdown_agent.service.models import ExecutionError, ParamError, ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS

JAR = "/opt/fragpipe-tools/msfragger/MSFragger-4.4.jar"
FORBIDDEN_IMPORTS = ("topdown_agent",)
_LOADED_WRAPPER: ModuleType | None = None


def load_wrapper_module() -> ModuleType:
    """Import the msfragger-closed wrapper script with script_io and memory_plan on sys.path."""
    global _LOADED_WRAPPER
    if _LOADED_WRAPPER is not None:
        return _LOADED_WRAPPER
    pack = TOOL_SPECS["msfragger-closed"].pack
    assert pack is not None
    script_dir = pack.tool_dir / "scripts"
    for extra in (str(script_support.script_io_dir()), str(script_dir)):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    spec = importlib.util.spec_from_file_location("_msfragger_closed_wrapper_under_test", script_dir / "run.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _LOADED_WRAPPER = mod
    return mod


def _params(db: Path, ws: Path, **overrides: object) -> dict:
    params = {
        name: pd.default
        for name, pd in TOOL_SPECS["msfragger-closed"].param_defs.items()
        if pd.default is not None
    }
    params.update(database_path=str(db), binary_path=JAR, _workspace_root=str(ws))
    params.update(overrides)
    return params


def _setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    src = tmp_path / "src"
    src.mkdir()
    db = src / "db.fasta"
    db.write_text(
        ">sp|P00001|T1\nMKAAGLLKRPEPTIDESEQKCDEFGHIK\n>rev_sp|P00001|T1\nKIHGFEDCKQESEDITPEPRKLLGAAKM\n",
        encoding="utf-8",
    )
    mzml = src / "a.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    return db, mzml, out


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_fragger_params_is_written_and_names_the_fasta_copy(tmp_path: Path, roomy_host_memory: None) -> None:
    db, mzml, out = _setup(tmp_path)
    res = wrapper_exec.dry_run(TOOL_SPECS["msfragger-closed"], _params(db, tmp_path, threads=3), (mzml,), out)
    assert list(res.inner_argv[2:]) == ["-jar", JAR, str(out / "fragger.params"), str(mzml)]
    lines = res.files["fragger.params"].splitlines()
    assert f"database_name = {out / 'db.fasta'}" in lines
    assert "num_threads = 3" in lines


def test_heap_lease_env_propagates_to_xmx(tmp_path: Path, roomy_host_memory: None) -> None:
    db, mzml, out = _setup(tmp_path)
    res = wrapper_exec.dry_run(TOOL_SPECS["msfragger-closed"], _params(db, tmp_path, ram_gb=24), (mzml,), out)
    assert res.env["MSRYZEN_HEAP_MB"] == str(24 * 1024)
    assert res.inner_argv[1] == "-Xmx24G"
    assert list(res.inner_argv[2:4]) == ["-jar", JAR]


def test_database_too_big_for_leased_heap_runs_split_without_calibration(tmp_path: Path) -> None:
    db, mzml, out = _setup(tmp_path)
    big_seq = "A" * 2000
    db.write_text(
        "".join(f">sp|P{i}|T{i}\n{big_seq}\n>rev_sp|P{i}|T{i}\n{big_seq}\n" for i in range(6)),
        encoding="utf-8",
    )
    fp_root = tmp_path / "fp"
    split_py = fp_root / "fragpipe-24.0" / "tools" / "msfragger_pep_split.py"
    split_py.parent.mkdir(parents=True)
    split_py.write_text("# split stub\n", encoding="utf-8")
    mod = load_wrapper_module()
    ctx = {
        "all_inputs": [str(mzml)],
        "output_dir": str(out),
        "params": _params(
            db, tmp_path,
            num_enzyme_termini=0, allowed_missed_cleavage_1=2,
            variable_mods="15.9949 A 3; 42.0106 A 3; 79.9663 A 3",
            max_variable_mods_per_peptide=5,
            calibrate_mass=2,
        ),
        "binary": JAR,
        "launcher": "java",
        "roots": {"fragpipe": str(fp_root)},
        "golden_pins": {"split_tools": ["/pin/python", "/pin/msfragger_pep_split.py"]},
    }
    old_env = os.environ.get("MSRYZEN_HEAP_MB")
    os.environ["MSRYZEN_HEAP_MB"] = str(8 * 1024)
    try:
        argv, text = mod.build_plan(ctx, dry_run=True)
    finally:
        if old_env is None:
            os.environ.pop("MSRYZEN_HEAP_MB", None)
        else:
            os.environ["MSRYZEN_HEAP_MB"] = old_env
    assert argv[:2] == ["/pin/python", "/pin/msfragger_pep_split.py"]
    assert int(argv[2]) >= 2
    assert argv[3] == "java -Xmx8G -jar"
    assert [ln for ln in text.splitlines() if ln.startswith("calibrate_mass")] == ["calibrate_mass = 0"]


def test_infeasible_database_without_split_reports_param_error_via_c1(tmp_path: Path) -> None:
    db, mzml, out = _setup(tmp_path)
    big_seq = "A" * 2000
    db.write_text(
        "".join(f">sp|P{i}|T{i}\n{big_seq}\n>rev_sp|P{i}|T{i}\n{big_seq}\n" for i in range(6)),
        encoding="utf-8",
    )
    ctx = {
        "all_inputs": [str(mzml)],
        "output_dir": str(out),
        "params": _params(
            db, tmp_path,
            num_enzyme_termini=0, allowed_missed_cleavage_1=2,
            variable_mods="15.9949 A 3; 42.0106 A 3; 79.9663 A 3",
            max_variable_mods_per_peptide=5,
        ),
        "binary": JAR,
        "launcher": "java",
        "roots": {"fragpipe": str(tmp_path / "missing_fp")},
        "golden_pins": {},
    }
    ctx_file = tmp_path / "ctx.json"
    ctx_file.write_text(json.dumps(ctx), encoding="utf-8")
    dry_file = tmp_path / "dry.json"
    script_path = TOOL_SPECS["msfragger-closed"].pack.tool_dir / "scripts" / "run.py"
    env = {**script_support.wrapper_script_env(os.environ), "MSRYZEN_HEAP_MB": str(8 * 1024)}
    proc = subprocess.run(
        [sys.executable, str(script_path), "--context", str(ctx_file), "--dry-run", str(dry_file)],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 2
    payload = json.loads(proc.stderr.strip())
    err = payload["error"]
    assert err["type"] == "ParamError"
    assert "cannot run on this machine" in err["message"]
    assert "Split database" in err["message"]


def test_golden_pin_probes_ignored_outside_dry_run(tmp_path: Path) -> None:
    mod = load_wrapper_module()
    ctx = {
        "roots": {"fragpipe": str(tmp_path / "missing_fp")},
        "golden_pins": {"split_tools": ["/pin/python", "/pin/msfragger_pep_split.py"]},
    }
    assert mod._split_support(ctx, "java", dry_run=True)[0] == ("/pin/python", "/pin/msfragger_pep_split.py", "java")
    live_wrapper, live_why = mod._split_support(ctx, "java", dry_run=False)
    assert live_wrapper is None and "msfragger_pep_split.py" in live_why


def test_preview_writes_nothing_and_names_context_file(tmp_path: Path) -> None:
    db, mzml, out = _setup(tmp_path)
    with hookkit.preview():
        cmd = TOOL_SPECS["msfragger-closed"].build_command(_params(db, tmp_path), (mzml,), out)
    assert cmd[-2:] == ["--context", str(out / ".msryzen-wrapper-context.json")]
    assert list(out.iterdir()) == []


def test_dry_run_leaves_params_untouched_and_writes_only_in_output_dir(
    tmp_path: Path, roomy_host_memory: None,
) -> None:
    db, mzml, out = _setup(tmp_path)
    params = _params(db, tmp_path, ram_gb=24)
    before = copy.deepcopy(params)
    outside = _tree(tmp_path)
    wrapper_exec.dry_run(TOOL_SPECS["msfragger-closed"], params, (mzml,), out)
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_wrapper_scripts_import_no_topdown_agent() -> None:
    pack = TOOL_SPECS["msfragger-closed"].pack
    assert pack is not None
    for name in ("run.py", "memory_plan.py"):
        tree = ast.parse((pack.tool_dir / "scripts" / name).read_text(encoding="utf-8"))
        imported = [
            f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names
        ]
        imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        assert [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)] == []


def test_wrapper_refuses_planted_symlink_for_fragger_params(tmp_path: Path, roomy_host_memory: None) -> None:
    db, mzml, out = _setup(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("SAFE", encoding="utf-8")
    (out / "fragger.params").symlink_to(victim)
    with pytest.raises(ExecutionError, match="symlink"):
        wrapper_exec.dry_run(TOOL_SPECS["msfragger-closed"], _params(db, tmp_path), (mzml,), out)
    assert victim.read_text(encoding="utf-8") == "SAFE"


def test_wrapper_invalid_fixed_mods_reports_param_error(tmp_path: Path, roomy_host_memory: None) -> None:
    db, mzml, out = _setup(tmp_path)
    with pytest.raises(ParamError, match="add_"):
        wrapper_exec.dry_run(
            TOOL_SPECS["msfragger-closed"],
            _params(db, tmp_path, fixed_mods="bad_key = 10.0"),
            (mzml,),
            out,
        )


def test_dia_isotope_error_respects_extra_params_and_preserves_normalized_param(
    tmp_path: Path, roomy_host_memory: None,
) -> None:
    """data_type=1 with extra_params='data_type = 0' stays DDA (0/1/2); normalize does not prematurely mutate."""
    from topdown_agent.service.service import ToolService
    spec = TOOL_SPECS["msfragger-closed"]
    svc = ToolService(ToolServiceConfig())
    db, mzml, out = _setup(tmp_path)

    norm_dda, errs = svc._normalize_params(spec, {"data_type": 1, "extra_params": "data_type = 0"})
    assert errs == []
    assert norm_dda["isotope_error"] == "0/1/2"
    res_dda = wrapper_exec.dry_run(
        spec, _params(db, tmp_path, data_type=1, extra_params="data_type = 0"), (mzml,), out,
    )
    assert "isotope_error = 0/1/2" in res_dda.files["fragger.params"]

    norm_kept, errs2 = svc._normalize_params(spec, {"data_type": 1, "extra_params": "isotope_error = 0/1"})
    assert errs2 == []
    assert norm_kept["isotope_error"] == "0/1/2"
    res_kept = wrapper_exec.dry_run(
        spec, _params(db, tmp_path, data_type=1, extra_params="isotope_error = 0/1"), (mzml,), out,
    )
    assert "isotope_error = 0/1" in res_kept.files["fragger.params"]

    norm_dia, errs3 = svc._normalize_params(spec, {"data_type": 1})
    assert errs3 == []
    assert norm_dia["isotope_error"] == "0/1/2"
    res_dia = wrapper_exec.dry_run(spec, _params(db, tmp_path, data_type=1), (mzml,), out)
    assert "isotope_error = 0" in res_dia.files["fragger.params"]


@pytest.mark.asyncio
async def test_staged_run_places_real_database_copy_and_keeps_source_immutable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, roomy_host_memory: None,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    db, mzml, out = _setup(tmp_path)
    orig_bytes = db.read_bytes()
    fake_java = tmp_path / "fake-java.sh"
    fake_java.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, sys\n"
        "params_file = pathlib.Path(sys.argv[sys.argv.index('-jar') + 2])\n"
        "db_line = [ln for ln in params_file.read_text().splitlines() if ln.startswith('database_name = ')][0]\n"
        "staged_db = pathlib.Path(db_line.split(' = ', 1)[1].strip())\n"
        "assert staged_db.parent == params_file.parent and not staged_db.is_symlink()\n"
        "(staged_db.parent / (staged_db.name + '.1.pepindex')).write_text('idx')\n"
        "(params_file.parent / 'a.pepXML').write_text('<msms_pipeline_analysis/>')\n"
        "(params_file.parent / 'a.pin').write_text('SpecId\\n')\n",
        encoding="utf-8",
    )
    fake_java.chmod(0o755)
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await run_tool_process(
        TOOL_SPECS["msfragger-closed"],
        (InputSpec(path=str(mzml), input_type=InputType.PRIMARY, name="spectra"),),
        out,
        {
            "binary_path": JAR,
            "launcher_path": str(fake_java),
            "database_path": str(db),
            "ram_gb": 8,
            "run_id": "msf-staged",
            "_workspace_root": str(tmp_path),
        },
        cfg,
    )
    assert res.status == "completed", res.error_message
    assert db.read_bytes() == orig_bytes
    assert sorted(db.parent.iterdir()) == sorted([db, mzml])
    assert (out / "db.fasta.1.pepindex").is_file()
    assert not (out / "db.fasta").exists()
