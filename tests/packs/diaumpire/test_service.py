"""DIA-Umpire SE — legacy library-free DIA deconvolution.

Takes 1 raw DIA mzML/mzXML, writes `<stem>_Q[1-3].mzML` pseudo-DDA spectra files
next to the input. The wrapper materializes `diaumpire_se.params` in output_dir
and invokes `java -Xmx<N>G -cp <jar><sep><batmass> dia_umpire_se.DIA_Umpire_SE <mz> <params>`.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["diaumpire"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_mzml(tmp_path: Path) -> Path:
    p = tmp_path / "sample.mzML"
    p.write_text("<mzML/>", encoding="utf-8")
    return p


def _dry_run(
    tmp_path: Path, overrides: dict | None = None, mz: Path | None = None,
) -> tuple[wrapper_exec.WrapperDryRunResult, Path, Path]:
    src = mz if mz is not None else _make_mzml(tmp_path)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    res = wrapper_exec.dry_run(TOOL_SPECS["diaumpire"], _defaults(overrides), (src,), out)
    return res, src, out


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "diaumpire" in TOOL_SPECS


class TestBuildCommand:
    def test_invokes_java_with_jar(self, tmp_path: Path) -> None:
        res, _, _ = _dry_run(tmp_path)
        cmd = list(res.inner_argv)
        assert cmd[0] == "java"
        # invoked via classpath + main class (deps must be on -cp), not -jar
        assert "-cp" in cmd
        assert any("DIA_Umpire_SE" in a for a in cmd)

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        res, _, _ = _dry_run(tmp_path, {"launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"})
        assert res.inner_argv[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_classpath_uses_the_platform_separator(self, tmp_path: Path, monkeypatch) -> None:
        from topdown_agent.service.executors import script_support

        monkeypatch.syspath_prepend(str(script_support.script_io_dir()))
        # The dry run executes on this host only; load the wrapper in-process to see a Windows ";".
        script = TOOL_SPECS["diaumpire"].pack.tool_dir / "scripts" / "run.py"
        loader = importlib.util.spec_from_file_location("diaumpire_wrapper_under_test", script)
        module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(module)
        monkeypatch.setattr(module.os, "pathsep", ";")
        ctx = {"binary": "/t/umpire.jar", "params": {"batmass_jar_path": "/t/batmass.jar"}}
        cmd = module._build_java_argv(ctx, tmp_path / "a.mzML", tmp_path / "p.params", "-Xmx4G")
        assert cmd[cmd.index("-cp") + 1] == "/t/umpire.jar;/t/batmass.jar"

    @pytest.mark.parametrize("heap_args", [[], ["--heap-mb", ""], ["--heap-mb", "lots"], ["--heap-mb", "0"]])
    def test_missing_heap_from_the_platform_fails_closed(self, tmp_path: Path, heap_args: list[str]) -> None:
        mz = _make_mzml(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        ctx = tmp_path / "ctx.json"
        ctx.write_text(json.dumps({
            "all_inputs": [str(mz)], "output_dir": str(out), "binary": "/t/umpire.jar",
            "params": _defaults({"ram_gb": 8, "batmass_jar_path": "/t/batmass.jar"}), "roots": {},
        }), encoding="utf-8")
        plan = tmp_path / "plan.json"
        script = TOOL_SPECS["diaumpire"].pack.tool_dir / "scripts" / "run.py"
        import os

        from topdown_agent.service.executors import script_support

        proc = subprocess.run(
            [sys.executable, str(script), "--context", str(ctx), *heap_args, "--dry-run", str(plan)],
            env=script_support.wrapper_script_env(os.environ),
            capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 1
        assert "MSRYZEN_HEAP_MB" in proc.stderr
        assert not plan.exists()

    def test_ram_propagates(self, tmp_path: Path) -> None:
        res, _, _ = _dry_run(tmp_path, {"ram_gb": 32})
        assert "-Xmx32G" in res.inner_argv
        assert res.env["MSRYZEN_HEAP_MB"] == "32768"

    def test_positional_args_mzml_then_params(self, tmp_path: Path) -> None:
        res, mz, out = _dry_run(tmp_path)
        assert res.inner_argv[-2] == str(mz)
        assert res.inner_argv[-1] == str(out.resolve() / "diaumpire_se.params")

    def test_params_file_content(self, tmp_path: Path) -> None:
        _, _, out = _dry_run(
            tmp_path,
            {
                "threads": 16,
                "MS1PPM": 5.0,
                "MS2PPM": 15.0,
                "RTOverlap": 0.5,
                "BoostComplementaryIon": True,
            },
        )
        cfg = (out / "diaumpire_se.params").read_text(encoding="utf-8")
        assert "Thread = 16" in cfg
        assert "SE.MS1PPM = 5.0" in cfg
        assert "SE.MS2PPM = 15.0" in cfg
        assert "RTOverlap = 0.5" in cfg
        assert "BoostComplementaryIon = true" in cfg
        assert "AdjustFragIntensity = true" in cfg     # default
        assert "ExportPrecursorPeak = false" in cfg    # default

    def test_window_size_is_written_as_an_integer(self, tmp_path: Path) -> None:
        """DIA_Umpire_SE parses WindowSize with Integer.parseInt.

        Rendering the default as `10.0` makes the JVM die with
        NumberFormatException before it reads a single spectrum — FragPipe's
        own umpire-se_default.params writes `WindowSize = 10`.
        """
        _, _, out = _dry_run(tmp_path)
        cfg = (out / "diaumpire_se.params").read_text(encoding="utf-8")
        assert "WindowSize = 10\n" in cfg, cfg

    def test_quality_tier_toggles(self, tmp_path: Path) -> None:
        _, _, out = _dry_run(tmp_path, {"Q1": True, "Q2": False, "Q3": True})
        cfg = (out / "diaumpire_se.params").read_text(encoding="utf-8")
        assert "Q1 = true" in cfg
        assert "Q2 = false" in cfg
        assert "Q3 = true" in cfg


class TestWindowBlock:
    """The V_SWATH window table is a legal part of diaumpire_se.params."""

    BLOCK = "==window setting begin\n350\t395\n394\t426\n==window setting end"

    def _cfg(self, tmp_path: Path, extra: str) -> str:
        _, _, out = _dry_run(tmp_path, {"WindowType": "V_SWATH", "extra_params": extra})
        return (out / "diaumpire_se.params").read_text(encoding="utf-8")

    def test_window_block_is_written_verbatim(self, tmp_path: Path) -> None:
        cfg = self._cfg(tmp_path, self.BLOCK)
        assert "==window setting begin\n350\t395\n394\t426\n==window setting end\n" in cfg
        assert "WindowType = V_SWATH" in cfg

    def test_window_block_beside_ordinary_keys(self, tmp_path: Path) -> None:
        cfg = self._cfg(tmp_path, "RPmax = 30\n" + self.BLOCK)
        assert "RPmax = 30" in cfg and "RPmax = 25" not in cfg
        assert "==window setting begin" in cfg

    @pytest.mark.parametrize("bad", [
        "==window setting begin\n350\t395\nrm -rf /\n==window setting end",   # not a window row
        "==window setting begin\n500\t400\n==window setting end",              # end before start
        "==window setting begin\n350\t395\n",                                  # never closed
        "==window setting begin\n==window setting end",                        # empty table
        "==window setting end",                                                # stray marker
    ])
    def test_malformed_window_block_is_refused(self, tmp_path: Path, bad: str) -> None:
        with pytest.raises(ParamError):
            self._cfg(tmp_path, bad)

    def test_other_empty_keys_still_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ParamError, match="empty key"):
            self._cfg(tmp_path, "= 5")


class TestNullParams:
    @pytest.mark.parametrize(("name", "body"), [
        ("RPmax", "int() argument must be a string, a bytes-like object or a real number, not 'NoneType'"),
        ("CorrThreshold", "float() argument must be a string or a real number, not 'NoneType'"),
    ])
    def test_a_null_numeric_param_is_a_parameter_error_with_the_conversion_text(
        self, tmp_path: Path, name: str, body: str,
    ) -> None:
        with pytest.raises(ParamError) as exc:
            _dry_run(tmp_path, {name: None})
        assert str(exc.value) == body


class TestValidateInputs:
    def test_rejects_zero(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="1 mzML"):
            checks.validate_inputs(TOOL_SPECS["diaumpire"], (), _defaults())

    def test_rejects_two(self, tmp_path: Path) -> None:
        mz1 = _make_mzml(tmp_path)
        mz2 = tmp_path / "second.mzML"
        mz2.write_text("<mzML/>", encoding="utf-8")
        with pytest.raises(InputError, match="got 2"):
            checks.validate_inputs(TOOL_SPECS["diaumpire"], (mz1, mz2), _defaults())

    def test_rejects_non_mzml(self, tmp_path: Path) -> None:
        bad = tmp_path / "x.txt"
        bad.write_text("", encoding="utf-8")
        with pytest.raises(InputError, match="mzML"):
            checks.validate_inputs(TOOL_SPECS["diaumpire"], (bad,), _defaults())

    def test_passes_mzxml(self, tmp_path: Path) -> None:
        p = tmp_path / "raw.mzXML"
        p.write_text("<mzXML/>", encoding="utf-8")
        checks.validate_inputs(TOOL_SPECS["diaumpire"], (p,), _defaults())

    def test_passes_valid(self, tmp_path: Path) -> None:
        mz = _make_mzml(tmp_path)
        checks.validate_inputs(TOOL_SPECS["diaumpire"], (mz,), _defaults())


class TestParseProgress:
    def test_running_and_completed_milestones(self) -> None:
        spec = TOOL_SPECS["diaumpire"]
        running = checks.parse_progress(spec, "  Processing /work/dia.mzML  ", {}, "", 5.0)
        assert running is not None
        assert running.status == "running"
        assert running.message == "Processing /work/dia.mzML"
        done = checks.parse_progress(spec, "2026-10-02 18:53:40,500 INFO  [main] Done", {}, "", 12.5)
        assert done is not None
        assert done.status == "completed"
        assert checks.parse_progress(spec, "2026-10-02 18:53:40,001 INFO  [main] Job done", {}, "", 10.0) is None
