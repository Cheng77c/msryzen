"""PTM-Shepherd — open-search PTM frequency / glycan analysis.

The wrapper materializes `ptmshepherd_config.txt` in output_dir (`dataset = exp1_1 <psm.tsv> <mzml_dir>`)
and invokes `java -Xmx<N>G -cp ... edu.umich.andykong.ptmshepherd.PTMShepherd <config>`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import checks, hookkit, submit_guard
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.executors import script_support
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.workspace import layout

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["ptmshepherd"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed_inputs(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    raw.mkdir()
    psm = raw / "psm.tsv"
    psm.write_text("h\n", encoding="utf-8")
    mz = raw / "sample.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    return psm, mz


def _dry_run(params: dict, inputs: tuple[Path, ...], out: Path) -> wrapper_exec.WrapperDryRunResult:
    out.mkdir(exist_ok=True)
    return wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], params, inputs, out)


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "ptmshepherd" in TOOL_SPECS


class TestBuildCommand:
    def test_invokes_java_with_jar(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        res = _dry_run(_defaults(), (psm, mz), tmp_path / "out")
        cmd = list(res.inner_argv)
        assert cmd[0] == "java"
        assert "-cp" in cmd
        assert any("ptmshepherd" in a for a in cmd)

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        res = _dry_run(
            _defaults({"launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"}),
            (psm, mz),
            tmp_path / "out",
        )
        assert res.inner_argv[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_classpath_uses_the_platform_separator(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        ctx_file = tmp_path / "ctx.json"
        dry_file = tmp_path / "dry.json"
        ctx_file.write_text(json.dumps({
            "tool_id": "ptmshepherd",
            "params": _defaults(),
            "all_inputs": [str(psm), str(mz)],
            "output_dir": str(out),
            "binary": "/t/ptmshepherd-3.0.11.jar",
            "launcher": None,
            "roots": {"fragpipe": "/opt/fragpipe-tools"},
        }), encoding="utf-8")
        pack = TOOL_SPECS["ptmshepherd"].pack
        assert pack is not None
        script_path = pack.tool_dir / "scripts" / "run.py"
        code = (
            "import os, runpy, sys\n"
            "os.pathsep = ';'\n"
            f"sys.argv = [{str(script_path)!r}, '--context', {str(ctx_file)!r}, '--dry-run', {str(dry_file)!r}]\n"
            f"runpy.run_path({str(script_path)!r}, run_name='__main__')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=script_support.wrapper_script_env(os.environ),
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, proc.stderr
        cmd = json.loads(dry_file.read_text(encoding="utf-8"))["inner_argv"]
        classpath = cmd[cmd.index("-cp") + 1]
        assert ";" in classpath and ":" not in classpath

    def test_ram_propagates(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        res = _dry_run(_defaults({"ram_gb": 32}), (psm, mz), tmp_path / "out")
        assert "-Xmx32G" in res.inner_argv

    def test_last_arg_is_config_file(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"
        res = _dry_run(_defaults(), (psm, mz), out)
        assert res.inner_argv[-1] == str(out / "ptmshepherd_config.txt")

    def test_config_dataset_line_points_at_inputs(self, tmp_path: Path) -> None:
        """`dataset = exp1_1 <psm.tsv> <mzml_DIR>` — directory, not file."""
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"
        res = _dry_run(_defaults(), (psm, mz), out)
        cfg = res.files["ptmshepherd_config.txt"]
        assert f"dataset = exp1_1 {out / psm.name} {mz.parent}" in cfg

    def test_glyco_mode_propagates(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        res = _dry_run(_defaults({"glyco_mode": True}), (psm, mz), tmp_path / "out")
        cfg = res.files["ptmshepherd_config.txt"]
        assert "run_glyco_mode = true" in cfg

    def test_mass_offsets_propagates(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        res = _dry_run(_defaults({"mass_offsets": "0/-105.0248/-89.0299"}), (psm, mz), tmp_path / "out")
        assert "mass_offsets = 0/-105.0248/-89.0299" in res.files["ptmshepherd_config.txt"]

    def test_iontype_bools_serialize_as_0_or_1(self, tmp_path: Path) -> None:
        """PTMShepherd's config reads iontype_* as 0/1 ints, not true/false."""
        psm, mz = _seed_inputs(tmp_path)
        res = _dry_run(_defaults({"iontype_a": True, "iontype_b": False}), (psm, mz), tmp_path / "out")
        cfg = res.files["ptmshepherd_config.txt"]
        assert "iontype_a = 1" in cfg
        assert "iontype_b = 0" in cfg
        assert "True" not in cfg and "False" not in cfg

    def test_picks_inputs_regardless_of_order(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"
        res = _dry_run(_defaults(), (mz, psm), out)
        assert f"dataset = exp1_1 {out / psm.name} {mz.parent}" in res.files["ptmshepherd_config.txt"]


class TestValidateInputs:
    def test_rejects_missing_psm(self, tmp_path: Path) -> None:
        _, mz = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="psm.tsv"):
            checks.validate_inputs(TOOL_SPECS["ptmshepherd"], (mz,), _defaults())

    def test_rejects_missing_mzml(self, tmp_path: Path) -> None:
        psm, _ = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="mzML"):
            checks.validate_inputs(TOOL_SPECS["ptmshepherd"], (psm,), _defaults())

    def test_rejects_non_psm_tsv(self, tmp_path: Path) -> None:
        _, mz = _seed_inputs(tmp_path)
        stray = mz.parent / "combined_peptide.tsv"
        stray.write_text("h\n", encoding="utf-8")
        with pytest.raises(InputError, match="psm.tsv"):
            checks.validate_inputs(TOOL_SPECS["ptmshepherd"], (stray, mz), _defaults())

    def test_passes_complete_bundle(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["ptmshepherd"], (psm, mz), _defaults())


def _runs_in_separate_dirs(tmp_path: Path, names: list[str]) -> tuple[Path, list[Path]]:
    """One convert node per raw: each mzML in its own directory."""
    psm_dir = tmp_path / "report"
    psm_dir.mkdir()
    psm = psm_dir / "psm.tsv"
    psm.write_text("h\n", encoding="utf-8")
    mzs = []
    for i, n in enumerate(names):
        d = tmp_path / f"convert__{i}"
        d.mkdir()
        mz = d / f"{n}.mzML"
        mz.write_text("<mzML/>", encoding="utf-8")
        mzs.append(mz)
    return psm, mzs


def _dataset_dir(cfg_text: str) -> Path:
    line = next(ln for ln in cfg_text.splitlines() if ln.startswith("dataset = "))
    return Path(line.split(" ", 4)[4])


class TestRunsInSeparateDirectories:
    NAMES = ["s_20%_DDA_#1_x", "s_20%_DDA_#2_x", "s_20%_DDA_#3_x"]

    def test_every_run_is_findable_in_the_dataset_directory(self, tmp_path: Path) -> None:
        psm, mzs = _runs_in_separate_dirs(tmp_path, self.NAMES)
        res = _dry_run(_defaults(), (psm, *mzs), tmp_path / "out")
        d = _dataset_dir(res.files["ptmshepherd_config.txt"])
        assert sorted(p.name for p in d.iterdir() if p.name != ".run") == sorted(m.name for m in mzs)

    def test_staged_spectra_are_not_symlinks_into_other_nodes_but_same_bytes(self, tmp_path: Path) -> None:
        psm, mzs = _runs_in_separate_dirs(tmp_path, self.NAMES)
        res = _dry_run(_defaults(), (psm, *mzs), tmp_path / "out")
        d = _dataset_dir(res.files["ptmshepherd_config.txt"])
        for m in mzs:
            assert (d / m.name).read_text(encoding="utf-8") == m.read_text(encoding="utf-8")
            assert not (d / m.name).is_symlink()
            assert m.exists()

    def test_same_directory_inputs_are_left_where_they_are(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        mz2 = mz.parent / "other.mzML"
        mz2.write_text("<mzML/>", encoding="utf-8")
        out = tmp_path / "out"
        res = _dry_run(_defaults(), (psm, mz, mz2), out)
        assert _dataset_dir(res.files["ptmshepherd_config.txt"]) == mz.parent
        assert not (out / "spectra").exists()

    def test_same_basename_in_two_directories_is_rejected(self, tmp_path: Path) -> None:
        psm, mzs = _runs_in_separate_dirs(tmp_path, ["dup", "dup"])
        with pytest.raises(InputError, match="share the name"):
            _dry_run(_defaults(), (psm, *mzs), tmp_path / "out")

    def test_preview_writes_nothing(self, tmp_path: Path) -> None:
        psm, mzs = _runs_in_separate_dirs(tmp_path, self.NAMES)
        out = tmp_path / "out"
        out.mkdir()
        with hookkit.preview():
            TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, *mzs), out)
        assert not (out / "spectra").exists()
        assert not any(out.iterdir())


class TestPathCharacters:
    def test_percent_and_hash_in_names_reach_the_config_verbatim(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        raw.mkdir()
        psm = raw / "psm.tsv"
        psm.write_text("h\n", encoding="utf-8")
        mz = raw / "s_20%_DDA_#2_&_中文.mzML"
        mz.write_text("<mzML/>", encoding="utf-8")
        res = _dry_run(_defaults(), (psm, mz), tmp_path / "out")
        assert _dataset_dir(res.files["ptmshepherd_config.txt"]) == raw

    def test_space_in_spectra_directory_is_rejected_with_a_rename_hint(self, tmp_path: Path) -> None:
        raw = tmp_path / "my data"
        raw.mkdir()
        psm = raw / "psm.tsv"
        psm.write_text("h\n", encoding="utf-8")
        mz = raw / "a.mzML"
        mz.write_text("<mzML/>", encoding="utf-8")
        with pytest.raises(InputError, match="spaces"):
            _dry_run(_defaults(), (psm, mz), tmp_path / "out")

    def test_space_in_node_directory_is_rejected(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="spaces"):
            _dry_run(_defaults(), (psm, mz), tmp_path / "out dir")


_JAR_ROOT = Path("/opt/fragpipe-tools/fragpipe-24.0/tools")


@pytest.mark.skipif(
    not (_JAR_ROOT / "ptmshepherd-3.0.11.jar").exists() or not __import__("shutil").which("java"),
    reason="needs the FragPipe 24 jar and java",
)
def test_real_jar_finds_every_run_across_directories(tmp_path: Path) -> None:
    names = ["s_20%_DDA_#1_x", "s_20%_DDA_#2_x", "s_20%_DDA_#3_x"]
    psm, mzs = _runs_in_separate_dirs(tmp_path, names)
    head = (
        "Spectrum\tSpectrum File\tPeptide\tModified Peptide\tCharge\tRetention\tObserved Modifications\t"
        "Assigned Modifications\tCalculated Peptide Mass\tDelta Mass\tExpectation\tIntensity\n"
    )
    rows = "".join(
        f"{n}.0000{i}.0000{i}.2\tx\tPEPTIDEK\tPEPTIDEK\t2\t10\t\t\t900.0\t0.0\t0.1\t100\n"
        for i, n in enumerate(names, 1)
    )
    psm.write_text(head + rows, encoding="utf-8")
    out = tmp_path / "out"
    res = _dry_run(_defaults({"ram_gb": 1}), (psm, *mzs), out)
    r = subprocess.run(list(res.inner_argv), cwd=out, capture_output=True, text=True, timeout=120, check=False)
    text = r.stdout + r.stderr
    assert "could not find mzData" not in text, text[-600:]
    assert "Done finding spectral data" in text, text[-600:]


def test_dataset_spectra_dir_not_subject_to_linux_wine_guard() -> None:
    step = SimpleNamespace(step_id="ptm", tool="ptmshepherd", map_over=None, params={})
    tpl = SimpleNamespace(edges=[SimpleNamespace(src="a", dst="ptm")], steps=[step])
    raws = ["/in/" + "x" * 120 + "_1.raw", "/in/" + "y" * 120 + "_2.raw"]
    steps = submit_guard.plan_wine_steps(tpl, TOOL_SPECS, f"/ws/{layout.PRODUCT_RUNS_DIR}/s", raws)
    assert submit_guard.check_wine_paths(steps) == []
