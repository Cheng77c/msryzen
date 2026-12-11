"""IonQuant spec — multi-input partitioning, OPTIONAL multi-parent, output gather, and declarative rules."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from topdown_agent.service import checks, claiming, roots
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.executors import script_support
from topdown_agent.service.models import (
    InputError,
    MultiParentPolicy,
    ToolError,
)
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _dry(params: dict, inputs: tuple[Path, ...], out: Path) -> wrapper_exec.WrapperDryRunResult:
    out.mkdir(parents=True, exist_ok=True)
    return wrapper_exec.dry_run(TOOL_SPECS["ionquant"], params, inputs, out)


def _dry_argv(params: dict, inputs: tuple[Path, ...], out: Path) -> list[str]:
    return list(_dry(params, inputs, out).inner_argv)


def _load_wrapper_module():
    pack = TOOL_SPECS["ionquant"].pack
    assert pack is not None
    script_dir = str(script_support.script_io_dir())
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    spec = importlib.util.spec_from_file_location("ionquant_wrapper_test", pack.tool_dir / "scripts" / "run.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["ionquant"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _minimal_inputs(tmp_path: Path) -> tuple[Path, Path]:
    mz = tmp_path / "s1" / "sample1.mzML"
    mz.parent.mkdir(exist_ok=True)
    mz.write_text("")
    psm = tmp_path / "phila" / "psm.tsv"
    psm.parent.mkdir(exist_ok=True)
    psm.write_text("Peptide\tScore\n")
    return mz, psm


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "ionquant" in TOOL_SPECS

    def test_multi_parent_optional(self) -> None:
        assert TOOL_SPECS["ionquant"].multi_parent == MultiParentPolicy.OPTIONAL

    def test_supported_extensions(self) -> None:
        for ext in (".mzML", ".mzXML", ".tsv"):
            assert ext in TOOL_SPECS["ionquant"].supported_input_extensions

    def test_required_alt_when_declarative(self) -> None:
        spec = TOOL_SPECS["ionquant"]
        assert claiming.alt_patterns(spec, {"perform_ms1quant": False, "perform_isoquant": True}) == (
            "psm.tsv", "*/psm.tsv",
        )
        assert claiming.alt_patterns(spec, {"perform_ms1quant": True, "perform_isoquant": True}) == ()
        assert claiming.alt_patterns(spec, {}) == ()

    def test_progress_patterns_declarative(self) -> None:
        spec = TOOL_SPECS["ionquant"]
        running = checks.parse_progress(
            spec, "2026-07-27 08:06:25 INFO - Extracting features for exp1_1", {}, "", 12.5,
        )
        assert running is not None
        assert running.status == "running"
        assert running.message == "Extracting features for exp1_1"
        done = checks.parse_progress(spec, "INFO - Done  ", {}, "", 12.5)
        assert done is not None
        assert done.status == "completed"
        assert done.message == "Done"
        assert done.last_log_line == "INFO - Done"
        assert checks.parse_progress(spec, "2026-07-27 08:06:35 DEBUG - Done", {}, "", 12.5) is None
        assert checks.parse_progress(spec, "2026-07-27 08:06:41 [INFO] - Done", {}, "", 12.5) is None


def test_launch_puts_jfreechart_on_the_classpath(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tools = tmp_path / "tools"
    jar_dir = tools / "jars"
    jar_dir.mkdir(parents=True)
    jar = jar_dir / "IonQuant-1.11.20.jar"
    jar.write_text("")
    chart = jar_dir / "jfreechart-1.5.3.jar"
    chart.write_text("")
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(tools)]))
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: {"fragpipe": str(tools)})
    mz, psm = _minimal_inputs(tmp_path)
    cmd = _dry_argv(_defaults({"binary_path": str(jar)}), (mz, psm), tmp_path / "out")
    assert cmd[2:5] == ["-cp", f"{jar}{os.pathsep}{chart}", "ionquant.IonQuant"]


def test_launch_finds_jfreechart_in_a_sibling_fragpipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tools = tmp_path / "tools"
    (tools / "ionquant").mkdir(parents=True)
    (tools / "fragpipe-24.0" / "tools").mkdir(parents=True)
    jar = tools / "ionquant" / "IonQuant-1.11.20.jar"
    jar.write_text("")
    chart = tools / "fragpipe-24.0" / "tools" / "jfreechart-1.5.3.jar"
    chart.write_text("")
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(tools)]))
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: {"fragpipe": str(tools)})
    mz, psm = _minimal_inputs(tmp_path)
    cmd = _dry_argv(_defaults({"binary_path": str(jar)}), (mz, psm), tmp_path / "out")
    assert cmd[2:5] == ["-cp", f"{jar}{os.pathsep}{chart}", "ionquant.IonQuant"]


def test_launch_uses_the_platform_classpath_separator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jar_dir = tmp_path / "jars"
    jar_dir.mkdir()
    jar = jar_dir / "IonQuant.jar"
    jar.write_text("")
    (jar_dir / "jfreechart-1.5.3.jar").write_text("")
    wrapper = _load_wrapper_module()
    monkeypatch.setattr(wrapper.os, "pathsep", ";")
    mz, psm = _minimal_inputs(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    _kind, steps, _ = wrapper.build_plan({
        "params": _defaults(),
        "binary": str(jar),
        "all_inputs": [str(mz), str(psm)],
        "output_dir": str(out),
    })
    cmd = steps[0]["run"]
    assert ";" in cmd[3]


def test_launch_without_jfreechart_keeps_jar(tmp_path: Path) -> None:
    jar = tmp_path / "bin" / "IonQuant.jar"
    jar.parent.mkdir()
    jar.write_text("")
    mz, psm = _minimal_inputs(tmp_path)
    cmd = _dry_argv(_defaults({"binary_path": str(jar)}), (mz, psm), tmp_path / "out")
    assert cmd[2:4] == ["-jar", str(jar)]


class TestBuildCommand:
    def _mk(self, tmp_path: Path) -> tuple[Path, Path]:
        return _minimal_inputs(tmp_path)

    def test_single_sample_argv(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = _dry_argv(_defaults(), (mz, psm), tmp_path)
        assert cmd[0] == "java"
        heap = next(t for t in cmd if t.startswith("-Xmx"))
        assert int(heap.removeprefix("-Xmx").rstrip("Gg")) >= 8
        assert "-jar" in cmd or "ionquant.IonQuant" in cmd
        assert "--specdir" in cmd
        assert str(mz.parent) in cmd
        assert "--psm" in cmd
        assert str(tmp_path / "psm.tsv") in cmd
        assert (tmp_path / "psm.tsv").exists()

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = _dry_argv(
            _defaults({"launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"}), (mz, psm), tmp_path,
        )
        assert cmd[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_dedupes_specdir(self, tmp_path: Path) -> None:
        d = tmp_path / "specs"
        d.mkdir()
        mz1 = d / "a.mzML"
        mz1.write_text("")
        mz2 = d / "b.mzML"
        mz2.write_text("")
        psm = tmp_path / "psm.tsv"
        psm.write_text("")
        cmd = _dry_argv(_defaults(), (mz1, mz2, psm), tmp_path)
        assert sum(1 for c in cmd if c == "--specdir") == 1

    def test_cross_sample_multiple_specdir_and_psm(self, tmp_path: Path) -> None:
        d1 = tmp_path / "s1"
        d2 = tmp_path / "s2"
        d1.mkdir()
        d2.mkdir()
        mz1 = d1 / "a.mzML"
        mz1.write_text("")
        mz2 = d2 / "b.mzML"
        mz2.write_text("")
        p1_dir = tmp_path / "phila"
        p1_dir.mkdir()
        psm1 = p1_dir / "psm.tsv"
        psm1.write_text("")
        p2_dir = tmp_path / "philb"
        p2_dir.mkdir()
        psm2 = p2_dir / "psm.tsv"
        psm2.write_text("")
        cmd = _dry_argv(_defaults(), (mz1, mz2, psm1, psm2), tmp_path)
        assert sum(1 for c in cmd if c == "--specdir") == 2
        assert sum(1 for c in cmd if c == "--psm") == 2

    def test_several_experiments_get_the_cross_experiment_tables(self, tmp_path: Path) -> None:
        mz = tmp_path / "spectra" / "a.mzML"
        mz.parent.mkdir()
        mz.write_text("")
        psms = []
        for experiment in ("day30a", "day59a"):
            psm = tmp_path / "report" / experiment / "psm.tsv"
            psm.parent.mkdir(parents=True)
            psm.write_text("Peptide\n")
            psms.append(psm)
        out = tmp_path / "quant"
        cmd = _dry_argv(_defaults({"mbr": False}), (mz, *psms), out)
        assert cmd[cmd.index("--multidir") + 1] == str(out)
        assert [cmd[i + 1] for i, t in enumerate(cmd) if t == "--psm"] == [
            str(out / "day30a" / "psm.tsv"), str(out / "day59a" / "psm.tsv"),
        ]

    def test_a_single_experiment_without_mbr_passes_no_multidir(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = _dry_argv(_defaults(), (mz, psm), tmp_path)
        assert "--multidir" not in cmd

    def test_threads_and_tolerance_propagate(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = _dry_argv(_defaults({"threads": 16, "mztol_ppm": 5.0}), (mz, psm), tmp_path)
        assert cmd[cmd.index("--threads") + 1] == "16"
        assert cmd[cmd.index("--mztol") + 1] == "5.0"

    def test_mbr_flag(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = _dry_argv(_defaults({"mbr": True}), (mz, psm), tmp_path)
        assert cmd[cmd.index("--mbr") + 1] == "1"

    def test_isoquant_off_skips_isotype(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = _dry_argv(_defaults(), (mz, psm), tmp_path)
        assert "--isotype" not in cmd

    def test_isoquant_on_adds_isotype(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        res = _dry(
            _defaults({"perform_isoquant": True, "isotype": "TMT-16"}), (mz, psm), tmp_path,
        )
        assert res.kind == "plan"
        for step in res.steps:
            assert "--isotype TMT-16" in " ".join(step["run"])

    def test_no_mzml_raises(self, tmp_path: Path) -> None:
        psm = tmp_path / "psm.tsv"
        psm.write_text("")
        with pytest.raises(ToolError, match="mzML"):
            _dry(_defaults(), (psm,), tmp_path)

    def test_no_psm_raises(self, tmp_path: Path) -> None:
        mz = tmp_path / "a.mzML"
        mz.write_text("")
        with pytest.raises(ToolError, match="psm.tsv"):
            _dry(_defaults(), (mz,), tmp_path)


class TestValidateInputs:
    def test_requires_at_least_one_mzml(self, tmp_path: Path) -> None:
        psm = tmp_path / "psm.tsv"
        psm.write_text("")
        with pytest.raises(InputError, match="mzML"):
            checks.validate_inputs(TOOL_SPECS["ionquant"], (psm,), _defaults())

    def test_requires_at_least_one_psm(self, tmp_path: Path) -> None:
        mz = tmp_path / "a.mzML"
        mz.write_text("")
        with pytest.raises(InputError, match="psm.tsv"):
            checks.validate_inputs(TOOL_SPECS["ionquant"], (mz,), _defaults())

    def test_rejects_missing_file(self, tmp_path: Path) -> None:
        mz = tmp_path / "a.mzML"
        mz.write_text("")
        psm_renamed = tmp_path / "psm.tsv"
        with pytest.raises(InputError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["ionquant"], (mz, psm_renamed), _defaults())

    def test_passes_valid_single_sample(self, tmp_path: Path) -> None:
        mz = tmp_path / "a.mzML"
        mz.write_text("")
        psm = tmp_path / "psm.tsv"
        psm.write_text("")
        checks.validate_inputs(TOOL_SPECS["ionquant"], (mz, psm), _defaults())

    def test_passes_valid_cross_sample(self, tmp_path: Path) -> None:
        mz1 = tmp_path / "a.mzML"
        mz1.write_text("")
        mz2 = tmp_path / "b.mzML"
        mz2.write_text("")
        d1 = tmp_path / "p1"
        d1.mkdir()
        psm1 = d1 / "psm.tsv"
        psm1.write_text("")
        d2 = tmp_path / "p2"
        d2.mkdir()
        psm2 = d2 / "psm.tsv"
        psm2.write_text("")
        checks.validate_inputs(TOOL_SPECS["ionquant"], (mz1, mz2, psm1, psm2), _defaults())


class TestIsobaricTwoPass:
    """FragPipe runs IonQuant twice for isobaric workflows to preserve MS1 Intensity."""

    def _mk(self, tmp_path: Path) -> tuple[Path, Path]:
        return _minimal_inputs(tmp_path)

    def _passes(self, res: wrapper_exec.WrapperDryRunResult) -> list[str]:
        assert res.kind == "plan"
        for step in res.steps:
            assert Path(step["run"][0]).name not in ("bash", "sh", "bash.exe")
        return [" ".join(step["run"]) for step in res.steps]

    def _iso_params(self, tmp_path: Path) -> dict:
        annot = tmp_path / "annotation.txt"
        annot.write_text("126\ts1\n")
        return _defaults({
            "perform_ms1quant": True,
            "perform_isoquant": True,
            "isotype": "TMT-16",
            "isolevel": 2,
            "annotation_file": str(annot),
        })

    def test_isobaric_run_is_split_into_two_ionquant_calls(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        first, second = self._passes(
            _dry(self._iso_params(tmp_path), (mz, psm), tmp_path),
        )
        assert "--perform-ms1quant 1" in first and "--perform-isoquant 0" in first
        assert "--perform-ms1quant 0" in second and "--perform-isoquant 1" in second

    def test_annotation_only_goes_to_the_isobaric_pass(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        first, second = self._passes(
            _dry(self._iso_params(tmp_path), (mz, psm), tmp_path),
        )
        assert "--annotation" not in first
        assert "--annotation" in second

    def test_both_passes_share_the_quant_settings(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        first, second = self._passes(
            _dry(self._iso_params(tmp_path), (mz, psm), tmp_path),
        )
        for flag in ("--isotype TMT-16", "--isolevel 2", "--mztol", "--specdir", "--psm"):
            assert flag in first, flag
            assert flag in second, flag

    def test_label_free_run_stays_a_single_call(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        res = _dry(
            _defaults({"perform_ms1quant": True, "perform_isoquant": False}), (mz, psm), tmp_path,
        )
        assert res.kind == "list"
        cmd = list(res.inner_argv)
        assert cmd[0] == "java"
        assert "--perform-ms1quant" in cmd and cmd[cmd.index("--perform-isoquant") + 1] == "0"


class TestModlist:
    def _mk(self, tmp_path: Path, mods: str) -> tuple[Path, Path]:
        mz = tmp_path / "s.mzML"
        mz.write_text("<mzML/>")
        d = tmp_path / "psmdir"
        d.mkdir()
        psm = d / "psm.tsv"
        psm.write_text(f"Peptide\tAssigned Modifications\nPEPK\t{mods}\n")
        return mz, psm

    def _cmd(self, tmp_path: Path, mods: str, **overrides: object) -> str:
        mz, psm = self._mk(tmp_path, mods)
        params = _defaults()
        params.update(binary_path="/opt/x.jar", **overrides)
        res = _dry(params, (mz, psm), tmp_path)
        return " && ".join(" ".join(step["run"]) for step in res.steps)

    def test_lfq_run_passes_modlist(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, "4K(114.04293), 1M(15.9949)", perform_ms1quant=1, perform_isoquant=False)
        assert (tmp_path / "modmasses_ionquant.txt").exists()
        assert "--modlist" in cmd

    def test_isoquant_run_still_passes_modlist(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, "1M(15.9949)", perform_isoquant=True)
        assert "--modlist" in cmd

    def test_no_modifications_means_no_modlist(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, "", perform_ms1quant=1, perform_isoquant=False)
        assert not (tmp_path / "modmasses_ionquant.txt").exists()
        assert "--modlist" not in cmd
