"""O-Pair — O-glycan site-localization via PTMLocalization (cross-platform
.NET Core 6.0 binary invoked through `dotnet CMD.dll`).

Inputs are heterogeneous: psm.tsv (philosopher-report output) + 1..N mzMLs.
The mzML paths are written into a filelist file inside output_dir by the
wrapper script; CMD reads it via -r.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.service import checks
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS

_RUN_PY = Path(__file__).resolve().parents[3] / "packs" / "opair" / "1.0.0" / "tools" / "opair" / "run.py"


def _defaults(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    base: dict[str, Any] = {
        name: pd.default
        for name, pd in TOOL_SPECS["opair"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_inputs(tmp_path: Path, n_mzml: int = 1) -> tuple[Path, ...]:
    psm = tmp_path / "psm.tsv"
    psm.write_text("PSMId\tPeptide\tScore\n", encoding="utf-8")
    runtsv = tmp_path / "run.tsv"  # per-run MSFragger results table
    runtsv.write_text("scannum\tpeptide\n", encoding="utf-8")
    mzmls: list[Path] = []
    for i in range(n_mzml):
        m = tmp_path / f"sample{i}.mzML"
        m.write_text("<mzML/>", encoding="utf-8")
        mzmls.append(m)
    return (psm, *mzmls, runtsv)


def _dry_run(params: dict[str, Any], inputs: tuple[Path, ...], out: Path) -> wrapper_exec.WrapperDryRunResult:
    return wrapper_exec.dry_run(TOOL_SPECS["opair"], params, inputs, out)


def _chain(res: wrapper_exec.WrapperDryRunResult) -> str:
    """Flatten the wrapper dry-run inner step commands into one space-joined string."""
    runs = [step["run"] for step in res.steps if "run" in step]
    for argv in runs:
        assert Path(argv[0]).name not in ("sh", "bash", "cmd", "cmd.exe")
    return " && ".join(" ".join(argv) for argv in runs)


def _main_runs(res: wrapper_exec.WrapperDryRunResult) -> list[list[str]]:
    return [list(step["run"]) for step in res.steps if "run" in step]


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "opair" in TOOL_SPECS


class TestBuildCommand:
    def test_plan_runs_pairscans_then_dotnet(self, tmp_path: Path) -> None:
        rendered = _chain(_dry_run(_defaults(), _make_inputs(tmp_path), tmp_path / "out"))
        assert "PairScans" in rendered
        assert "CMD.dll" in rendered
        # staging + pairing must precede localization
        assert rendered.index("PairScans") < rendered.index("CMD.dll")

    def test_tolerances_propagate(self, tmp_path: Path) -> None:
        rendered = _chain(_dry_run(
            _defaults({"ms1_tol": 25.0, "ms2_tol": 30.0}),
            _make_inputs(tmp_path),
            tmp_path / "out",
        ))
        assert "-c 25.0" in rendered
        assert "-b 30.0" in rendered

    def test_isotope_window_propagates(self, tmp_path: Path) -> None:
        rendered = _chain(_dry_run(
            _defaults({"min_isotope_error": -1, "max_isotope_error": 3}),
            _make_inputs(tmp_path),
            tmp_path / "out",
        ))
        assert "-i -1" in rendered
        assert "-j 3" in rendered

    def test_filelist_points_at_output_symlinks(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        inputs = _make_inputs(tmp_path, n_mzml=2)
        _dry_run(_defaults(), inputs, out)
        flist = out / "filelist_opair.txt"
        assert flist.exists()
        # CMD derives <run>.pairs from the mzML dir, so the list points at the
        # mzML symlinks dropped into output_dir (not the source mzMLs).
        lines = flist.read_text(encoding="utf-8").strip().split("\n")
        assert lines == [str(out.resolve() / "sample0.mzML"), str(out.resolve() / "sample1.mzML")]

    def test_psm_staged_into_output_dir(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        res = _dry_run(_defaults(), _make_inputs(tmp_path), out)
        rendered = _chain(res)
        # psm.tsv is staged into output_dir and -s points at the copy
        assert f"-s {out.resolve() / 'psm.tsv'}" in rendered
        staged = out / "psm.tsv"
        assert staged.is_file() and not staged.is_symlink()
        assert staged.read_text(encoding="utf-8") == (tmp_path / "psm.tsv").read_text(encoding="utf-8")

    def test_perrun_tsv_staged(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        _dry_run(_defaults(), _make_inputs(tmp_path), out)
        staged = out / "run.tsv"
        assert staged.is_file() and not staged.is_symlink()
        assert staged.read_text(encoding="utf-8") == (tmp_path / "run.tsv").read_text(encoding="utf-8")

    def test_outdir_passed_via_o(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        rendered = _chain(_dry_run(_defaults(), _make_inputs(tmp_path), out))
        assert f"-o {out.resolve()}" in rendered

    def test_no_explicit_p_flag(self, tmp_path: Path) -> None:
        # CMD discovers <run>.pairs from the rawfile dir; no -p is passed.
        rendered = _chain(_dry_run(_defaults(), _make_inputs(tmp_path), tmp_path / "out"))
        assert " -p " not in rendered

    def test_oxonium_filter_off_by_default(self, tmp_path: Path) -> None:
        # -m is unique to the oxonium filter and only appears in the final
        # dotnet CMD.dll invocation's argv, so it alone signals filtering is on.
        rendered = _chain(_dry_run(_defaults(), _make_inputs(tmp_path), tmp_path / "out"))
        assert " -m " not in rendered
        assert "OxoniumFilter" not in rendered

    def test_oxonium_filter_default_list(self, tmp_path: Path) -> None:
        rendered = _chain(_dry_run(
            _defaults({"filter_oxonium": True}),
            _make_inputs(tmp_path),
            tmp_path / "out",
        ))
        assert " -f " in rendered
        assert "-m 0.05" in rendered

    def test_oxonium_custom_file(self, tmp_path: Path) -> None:
        custom = tmp_path / "rules.tsv"
        custom.write_text("h\n", encoding="utf-8")
        rendered = _chain(_dry_run(
            _defaults({"filter_oxonium": True, "oxonium_filter_file": str(custom)}),
            _make_inputs(tmp_path),
            tmp_path / "out",
        ))
        assert f"-f {custom}" in rendered

    def test_glycan_residues_and_mods_propagate(self, tmp_path: Path) -> None:
        rendered = _chain(_dry_run(
            _defaults({"glycan_residues_file": "/x/res.txt", "glycan_mods_file": "/x/mods.txt"}),
            _make_inputs(tmp_path),
            tmp_path / "out",
        ))
        assert "-x /x/res.txt" in rendered
        assert "-y /x/mods.txt" in rendered

    def test_threads_propagate(self, tmp_path: Path) -> None:
        rendered = _chain(_dry_run(_defaults({"threads": 8}), _make_inputs(tmp_path), tmp_path / "out"))
        assert "-t 8" in rendered

    def test_uses_launcher_path_as_dotnet_when_set(self, tmp_path: Path) -> None:
        # Windows configuration injects [tools.opair].launcher as launcher_path.
        res = _dry_run(
            _defaults({"launcher_path": r"C:\Topdown\tools\dotnet6\dotnet.exe"}),
            _make_inputs(tmp_path),
            tmp_path / "out",
        )
        dotnet_call = next(argv for argv in _main_runs(res) if any("CMD.dll" in a for a in argv))
        assert dotnet_call[0] == r"C:\Topdown\tools\dotnet6\dotnet.exe"

    def test_uses_java_bin_param_for_pairscans_not_the_dotnet_launcher(self, tmp_path: Path) -> None:
        # PairScans is a separate program (java) from opair's own launcher (dotnet).
        res = _dry_run(
            _defaults({
                "launcher_path": r"C:\Topdown\tools\dotnet6\dotnet.exe",
                "java_bin": r"C:\Topdown\tools\jre\bin\java.exe",
            }),
            _make_inputs(tmp_path),
            tmp_path / "out",
        )
        pairscans_call = next(argv for argv in _main_runs(res) if any("PairScans" in a for a in argv))
        assert pairscans_call[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_pairscans_classpath_uses_the_platform_separator(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from topdown_agent.service.executors import script_support

        monkeypatch.syspath_prepend(str(script_support.script_io_dir()))
        res = _dry_run(_defaults(), _make_inputs(tmp_path), tmp_path / "out")
        pairscans_call = next(argv for argv in _main_runs(res) if any("PairScans" in a for a in argv))
        classpath = pairscans_call[pairscans_call.index("-cp") + 1]
        assert os.pathsep in classpath

        spec_mod = importlib.util.spec_from_file_location("_opair_run_test", _RUN_PY)
        assert spec_mod is not None and spec_mod.loader is not None
        mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(mod)
        win_src = tmp_path / "win"
        win_src.mkdir()
        inputs = _make_inputs(win_src)
        steps = mod.build_plan(
            {
                "params": _defaults(),
                "all_inputs": [str(p) for p in inputs],
                "output_dir": str(tmp_path / "win_out"),
                "binary": "/opt/fragpipe-tools/opair/CMD.dll",
                "launcher": None,
                "roots": {"fragpipe": "/opt/fragpipe-tools", "dotnet": "/opt/dotnet"},
            },
            pathsep=";",
        )
        win_ps = next(s["run"] for s in steps if "run" in s and any("PairScans" in a for a in s["run"]))
        win_cp = win_ps[win_ps.index("-cp") + 1]
        assert ";" in win_cp and ":" not in win_cp


class TestValidateInputs:
    def test_rejects_no_inputs(self) -> None:
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(TOOL_SPECS["opair"], (), _defaults())
        assert str(exc_info.value) == "step 'opair' [inputs.groups.psm]: opair requires psm.tsv + at least one mzML"

    def test_rejects_only_mzml(self, tmp_path: Path) -> None:
        mz = tmp_path / "x.mzML"
        mz.write_text("<mzML/>", encoding="utf-8")
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(TOOL_SPECS["opair"], (mz,), _defaults())
        assert str(exc_info.value) == "step 'opair' [inputs.groups.psm]: opair requires psm.tsv + at least one mzML"

    def test_rejects_only_psm(self, tmp_path: Path) -> None:
        psm = tmp_path / "psm.tsv"
        psm.write_text("h\n", encoding="utf-8")
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(TOOL_SPECS["opair"], (psm,), _defaults())
        assert str(exc_info.value) == "step 'opair' [inputs.groups.spectra]: opair requires psm.tsv + at least one mzML"

    def test_rejects_peptide_only_tsv(self, tmp_path: Path) -> None:
        pep = tmp_path / "peptide.tsv"
        pep.write_text("h\n", encoding="utf-8")
        mz = tmp_path / "x.mzML"
        mz.write_text("<mzML/>", encoding="utf-8")
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(TOOL_SPECS["opair"], (pep, mz), _defaults())
        assert str(exc_info.value) == "step 'opair' [inputs.groups.psm]: opair requires psm.tsv + at least one mzML"

    def test_rejects_missing_psm(self, tmp_path: Path) -> None:
        missing_psm = tmp_path / "psm.tsv"
        mz = tmp_path / "x.mzML"
        mz.write_text("<mzML/>", encoding="utf-8")
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(TOOL_SPECS["opair"], (missing_psm, mz), _defaults())
        assert str(exc_info.value) == f"step 'opair' [inputs.psms.exists]: input does not exist: {missing_psm}"

    def test_rejects_missing_mzml(self, tmp_path: Path) -> None:
        psm = tmp_path / "psm.tsv"
        psm.write_text("h\n", encoding="utf-8")
        missing_mz = tmp_path / "ghost.mzML"
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(TOOL_SPECS["opair"], (psm, missing_mz), _defaults())
        assert str(exc_info.value) == f"step 'opair' [inputs.spectra.exists]: input does not exist: {missing_mz}"

    def test_rejects_missing_mzxml(self, tmp_path: Path) -> None:
        psm = tmp_path / "psm.tsv"
        psm.write_text("h\n", encoding="utf-8")
        missing_mz = tmp_path / "ghost.mzXML"
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(TOOL_SPECS["opair"], (psm, missing_mz), _defaults())
        assert str(exc_info.value) == f"step 'opair' [inputs.spectra_mzxml.exists]: input does not exist: {missing_mz}"

    def test_rejects_missing_perrun_tsv(self, tmp_path: Path) -> None:
        psm = tmp_path / "psm.tsv"
        psm.write_text("h\n", encoding="utf-8")
        mz = tmp_path / "x.mzML"
        mz.write_text("<mzML/>", encoding="utf-8")
        missing_run = tmp_path / "run.tsv"
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(TOOL_SPECS["opair"], (psm, mz, missing_run), _defaults())
        assert str(exc_info.value) == f"step 'opair' [inputs.psms.exists]: input does not exist: {missing_run}"

    def test_ignores_nonexistent_report_tsvs_when_psm_and_mzml_exist(self, tmp_path: Path) -> None:
        psm = tmp_path / "psm.tsv"
        psm.write_text("h\n", encoding="utf-8")
        mz = tmp_path / "x.mzML"
        mz.write_text("<mzML/>", encoding="utf-8")
        report_tsvs = tuple(
            tmp_path / name
            for name in ("peptide.tsv", "protein.tsv", "ion.tsv", "modification.tsv", "combined_ion.tsv")
        )
        checks.validate_inputs(TOOL_SPECS["opair"], (psm, mz, *report_tsvs), _defaults())

    def test_accepts_uppercase_psm_and_mzxml(self, tmp_path: Path) -> None:
        psm = tmp_path / "PSM.TSV"
        psm.write_text("h\n", encoding="utf-8")
        mz = tmp_path / "x.mzXML"
        mz.write_text("<mzML/>", encoding="utf-8")
        checks.validate_inputs(TOOL_SPECS["opair"], (psm, mz), _defaults())

    def test_accepts_missing_perrun_tsv(self, tmp_path: Path) -> None:
        # MSFragger-CLI (vs GUI) emits no per-run .tsv; O-Pair can still
        # localize O-glycans from psm.tsv alone, so this must NOT raise.
        psm = tmp_path / "psm.tsv"
        psm.write_text("h\n", encoding="utf-8")
        mz = tmp_path / "x.mzML"
        mz.write_text("<mzML/>", encoding="utf-8")
        checks.validate_inputs(TOOL_SPECS["opair"], (psm, mz), _defaults())

    def test_passes_full_bundle(self, tmp_path: Path) -> None:
        checks.validate_inputs(TOOL_SPECS["opair"], _make_inputs(tmp_path), _defaults())

    def test_passes_multi_mzml(self, tmp_path: Path) -> None:
        checks.validate_inputs(TOOL_SPECS["opair"], _make_inputs(tmp_path, n_mzml=3), _defaults())
