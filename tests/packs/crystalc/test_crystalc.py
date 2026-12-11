"""CrystalC — chimeric / monoisotopic-mass cleanup for MSFragger pepXML.

Migrated from tests/service/test_crystalc.py to assert inner argv, generated
``crystalc.params``, and input validation through public pack entrypoints.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["crystalc"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pep = raw_dir / "sample.pepXML"
    pep.write_text("<msms_pipeline_analysis/>", encoding="utf-8")
    fas = tmp_path / "decoy.fas"
    fas.write_text(">x\nM\n", encoding="utf-8")
    mz = raw_dir / "sample.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    return pep, fas, mz


def _dry_run(params: dict, inputs: tuple[Path, ...], out: Path) -> wrapper_exec.WrapperDryRunResult:
    out.mkdir(exist_ok=True)
    return wrapper_exec.dry_run(TOOL_SPECS["crystalc"], params, inputs, out)


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "crystalc" in TOOL_SPECS


class TestBuildCommand:
    def test_argv_invokes_java_with_crystalc_run(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        res = _dry_run(_defaults(), (pep, fas, mz), tmp_path / "out")
        cmd = list(res.inner_argv)
        assert cmd[0] == "java"
        assert any(a == "crystalc.Run" for a in cmd)
        assert "-cp" in cmd

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        res = _dry_run(
            _defaults({"launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"}),
            (pep, fas, mz),
            tmp_path / "out",
        )
        assert res.inner_argv[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_classpath_uses_the_platform_separator(self, tmp_path: Path) -> None:
        # Windows java expects ';' between classpath entries rather than hardcoded ':'.
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        ctx_file = tmp_path / "ctx.json"
        dry_file = tmp_path / "dry.json"
        ctx_file.write_text(json.dumps({
            "tool_id": "crystalc",
            "params": _defaults(),
            "all_inputs": [str(pep), str(fas), str(mz)],
            "output_dir": str(out),
            "binary": "/t/crystalc.jar",
            "launcher": None,
            "roots": {"fragpipe": "/opt/fragpipe-tools"},
        }), encoding="utf-8")
        script_path = TOOL_SPECS["crystalc"].pack.tool_dir / "scripts" / "run.py"
        code = (
            "import os, runpy, sys\n"
            "os.pathsep = ';'\n"
            f"sys.argv = [{str(script_path)!r}, '--context', {str(ctx_file)!r}, '--dry-run', {str(dry_file)!r}]\n"
            f"runpy.run_path({str(script_path)!r}, run_name='__main__')\n"
        )
        import os

        from topdown_agent.service.executors import script_support

        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=script_support.wrapper_script_env(os.environ),
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, proc.stderr
        cmd = json.loads(dry_file.read_text(encoding="utf-8"))["inner_argv"]
        classpath = cmd[cmd.index("-cp") + 1]
        assert classpath.count(";") == 2 and ":" not in classpath

    def test_xmx_propagates(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        res = _dry_run(_defaults({"ram_gb": 16}), (pep, fas, mz), tmp_path / "out")
        assert "-Xmx16G" in res.inner_argv

    def test_classpath_includes_grppr(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        res = _dry_run(_defaults(), (pep, fas, mz), tmp_path / "out")
        cmd = list(res.inner_argv)
        cp_idx = cmd.index("-cp")
        assert "grppr" in cmd[cp_idx + 1]
        assert "crystalc" in cmd[cp_idx + 1]

    def test_last_arg_is_input_pepxml(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        res = _dry_run(_defaults(), (pep, fas, mz), tmp_path / "out")
        assert res.inner_argv[-1] == str(pep)

    def test_params_file_written(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"
        res = _dry_run(_defaults(), (pep, fas, mz), out)
        # The command runs against a local tempfile copy for NFS safety.
        assert any("crystalc-" in a and a.endswith(".params") for a in res.inner_argv)
        text = res.files["crystalc.params"]
        assert f"fasta = {fas}" in text
        assert f"raw_file_location = {mz.parent}" in text
        assert f"output_location = {out}" in text
        assert "raw_file_extension = mzML" in text
        assert "precursor_charge = 1 6" in text
        assert "isotope_number = 3" in text
        assert "precursor_mass = 20.0" in text
        assert "correct_isotope_error = false" in text

    def test_params_file_picks_inputs_regardless_of_order(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        res = _dry_run(_defaults(), (fas, mz, pep), tmp_path / "out")
        assert res.inner_argv[-1] == str(pep)
        text = res.files["crystalc.params"]
        assert f"fasta = {fas}" in text
        assert f"raw_file_location = {mz.parent}" in text

    def test_correct_isotope_error_flag(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        res = _dry_run(_defaults({"correct_isotope_error": True}), (pep, fas, mz), tmp_path / "out")
        assert "correct_isotope_error = true" in res.files["crystalc.params"]

    def test_charge_range_propagates(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        res = _dry_run(
            _defaults({"precursor_charge_min": 2, "precursor_charge_max": 4}),
            (pep, fas, mz),
            tmp_path / "out",
        )
        assert "precursor_charge = 2 4" in res.files["crystalc.params"]


class TestValidateInputs:
    def test_rejects_missing_pepxml(self, tmp_path: Path) -> None:
        _, fas, mz = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="pepXML"):
            checks.validate_inputs(TOOL_SPECS["crystalc"], (fas, mz), _defaults())

    def test_rejects_missing_fasta(self, tmp_path: Path) -> None:
        pep, _, mz = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="fasta"):
            checks.validate_inputs(TOOL_SPECS["crystalc"], (pep, mz), _defaults())

    def test_rejects_missing_mzml(self, tmp_path: Path) -> None:
        pep, fas, _ = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="mzML"):
            checks.validate_inputs(TOOL_SPECS["crystalc"], (pep, fas), _defaults())

    def test_passes_complete_bundle(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["crystalc"], (pep, fas, mz), _defaults())

    def test_rejects_unsharded_multiple_runs(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        pep2 = pep.with_name("sample2.pepXML")
        pep2.write_text("<xml/>", encoding="utf-8")
        mz2 = mz.with_name("sample2.mzML")
        mz2.write_text("<mzML/>", encoding="utf-8")
        with pytest.raises(InputError, match="single-run"):
            checks.validate_inputs(TOOL_SPECS["crystalc"], (pep, pep2, fas, mz, mz2), _defaults())


class TestValidateMessages:
    """Refusals keep the former hook's wording under the declarative step/rule prefix."""

    @pytest.mark.parametrize(("keep", "missing"), [
        ((1, 2), "['pepXML (from msfragger)']"),
        ((0, 2), "['fasta (decoy DB from philosopher-database)']"),
        ((0, 1), "['mzML (from msconvert)']"),
        ((), "['pepXML (from msfragger)', 'fasta (decoy DB from philosopher-database)', 'mzML (from msconvert)']"),
    ])
    def test_every_missing_kind_is_listed_once(self, keep: tuple[int, ...], missing: str, tmp_path: Path) -> None:
        bundle = _seed_inputs(tmp_path)
        inputs = tuple(bundle[i] for i in keep)
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["crystalc"], inputs, _defaults())
        names = [p.name for p in inputs]
        assert str(exc.value) == (
            f"step 'crystalc' [inputs.required]: crystalc requires {missing} among inputs, got {names}"
        )

    @pytest.mark.parametrize(("extra", "counts"), [("pep", "pepXML=2 mzML=1"), ("mz", "pepXML=1 mzML=2")])
    def test_two_runs_report_both_counts(self, extra: str, counts: str, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        twin = (pep if extra == "pep" else mz).with_name(f"twin{(pep if extra == 'pep' else mz).suffix}")
        twin.write_text("<x/>", encoding="utf-8")
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["crystalc"], (pep, fas, mz, twin), _defaults())
        assert str(exc.value) == (
            "step 'crystalc' [inputs.single_run]: crystalc is single-run: expected exactly one pepXML and one "
            f"mzML after sharding, got {counts}. Add map_over to the crystalc step for multi-run workflows."
        )

    def test_dot_fa_and_dot_pep_xml_bind_by_suffix(self, tmp_path: Path) -> None:
        pep = tmp_path / "r1.pep.xml"
        fa = tmp_path / "db.fa"
        mz = tmp_path / "r1.mzXML"
        for p in (pep, fa, mz):
            p.write_text("<x/>", encoding="utf-8")
        checks.validate_inputs(TOOL_SPECS["crystalc"], (pep, fa, mz), _defaults())
