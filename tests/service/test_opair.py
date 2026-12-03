"""O-Pair — O-glycan site-localization via PTMLocalization (cross-platform
.NET Core 6.0 binary invoked through `dotnet CMD.dll`).

Inputs are heterogeneous: psm.tsv (philosopher-report output) + 1..N mzMLs.
The mzML paths are written into a filelist file inside output_dir at build
time; CMD reads it via -r.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service._plans import assert_no_shell, chain
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["opair"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_inputs(tmp_path: Path, n_mzml: int = 1) -> tuple[Path, ...]:
    psm = tmp_path / "psm.tsv"
    psm.write_text("PSMId\tPeptide\tScore\n")
    runtsv = tmp_path / "run.tsv"  # per-run MSFragger results table
    runtsv.write_text("scannum\tpeptide\n")
    mzmls: list[Path] = []
    for i in range(n_mzml):
        m = tmp_path / f"sample{i}.mzML"
        m.write_text("<mzML/>")
        mzmls.append(m)
    return (psm, *mzmls, runtsv)


def _chain(cmd) -> str:
    """opair build_command returns a step plan (no shell); its programs are
    the staging + PairScans + dotnet CMD pipeline, read here as one line."""
    assert_no_shell(cmd)
    return chain(cmd)


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "opair" in TOOL_SPECS


class TestBuildCommand:
    def test_plan_runs_pairscans_then_dotnet(self, tmp_path: Path) -> None:
        chain = _chain(TOOL_SPECS["opair"].build_command(_defaults(), _make_inputs(tmp_path), tmp_path / "out"))
        assert "PairScans" in chain
        assert "CMD.dll" in chain
        # staging + pairing must precede localization
        assert chain.index("PairScans") < chain.index("CMD.dll")

    def test_tolerances_propagate(self, tmp_path: Path) -> None:
        chain = _chain(TOOL_SPECS["opair"].build_command(
            _defaults({"ms1_tol": 25.0, "ms2_tol": 30.0}), _make_inputs(tmp_path), tmp_path / "out"))
        assert "-c 25.0" in chain
        assert "-b 30.0" in chain

    def test_isotope_window_propagates(self, tmp_path: Path) -> None:
        chain = _chain(TOOL_SPECS["opair"].build_command(
            _defaults({"min_isotope_error": -1, "max_isotope_error": 3}),
            _make_inputs(tmp_path), tmp_path / "out"))
        assert "-i -1" in chain
        assert "-j 3" in chain

    def test_filelist_points_at_output_symlinks(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        inputs = _make_inputs(tmp_path, n_mzml=2)
        TOOL_SPECS["opair"].build_command(_defaults(), inputs, out)
        flist = out / "filelist_opair.txt"
        assert flist.exists()
        # CMD derives <run>.pairs from the mzML dir, so the list points at the
        # mzML symlinks dropped into output_dir (not the source mzMLs).
        lines = flist.read_text().strip().split("\n")
        assert lines == [str(out / "sample0.mzML"), str(out / "sample1.mzML")]

    def test_psm_staged_into_output_dir(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        plan = TOOL_SPECS["opair"].build_command(_defaults(), _make_inputs(tmp_path), out)
        chain = _chain(plan)
        # psm.tsv is staged into output_dir and -s points at the copy
        assert f"-s {out / 'psm.tsv'}" in chain
        # A real, independent copy done in-process (matching the old `cp -f`
        # exactly — a symlink/hardlink would leave both names sharing the
        # same file), not a `cp` subprocess: there is no `cp` on Windows.
        staged = out / "psm.tsv"
        assert staged.is_file() and not staged.is_symlink()
        assert staged.read_text() == (tmp_path / "psm.tsv").read_text()

    def test_perrun_tsv_staged(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        TOOL_SPECS["opair"].build_command(_defaults(), _make_inputs(tmp_path), out)
        staged = out / "run.tsv"
        assert staged.is_file() and not staged.is_symlink()
        assert staged.read_text() == (tmp_path / "run.tsv").read_text()

    def test_outdir_passed_via_o(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        chain = _chain(TOOL_SPECS["opair"].build_command(_defaults(), _make_inputs(tmp_path), out))
        assert f"-o {out}" in chain

    def test_no_explicit_p_flag(self, tmp_path: Path) -> None:
        # CMD discovers <run>.pairs from the rawfile dir; no -p is passed.
        chain = _chain(TOOL_SPECS["opair"].build_command(_defaults(), _make_inputs(tmp_path), tmp_path / "out"))
        assert " -p " not in chain

    def test_oxonium_filter_off_by_default(self, tmp_path: Path) -> None:
        # -m is unique to the oxonium filter and only appears in the final
        # dotnet CMD.dll invocation's argv, so it alone signals filtering is on.
        chain = _chain(TOOL_SPECS["opair"].build_command(_defaults(), _make_inputs(tmp_path), tmp_path / "out"))
        assert " -m " not in chain
        assert "OxoniumFilter" not in chain

    def test_oxonium_filter_default_list(self, tmp_path: Path) -> None:
        chain = _chain(TOOL_SPECS["opair"].build_command(
            _defaults({"filter_oxonium": True}), _make_inputs(tmp_path), tmp_path / "out"))
        assert " -f " in chain
        assert "-m 0.05" in chain

    def test_oxonium_custom_file(self, tmp_path: Path) -> None:
        custom = tmp_path / "rules.tsv"; custom.write_text("h\n")
        chain = _chain(TOOL_SPECS["opair"].build_command(
            _defaults({"filter_oxonium": True, "oxonium_filter_file": str(custom)}),
            _make_inputs(tmp_path), tmp_path / "out"))
        assert f"-f {custom}" in chain

    def test_glycan_residues_and_mods_propagate(self, tmp_path: Path) -> None:
        chain = _chain(TOOL_SPECS["opair"].build_command(
            _defaults({"glycan_residues_file": "/x/res.txt", "glycan_mods_file": "/x/mods.txt"}),
            _make_inputs(tmp_path), tmp_path / "out"))
        assert "-x /x/res.txt" in chain
        assert "-y /x/mods.txt" in chain

    def test_threads_propagate(self, tmp_path: Path) -> None:
        chain = _chain(TOOL_SPECS["opair"].build_command(
            _defaults({"threads": 8}), _make_inputs(tmp_path), tmp_path / "out"))
        assert "-t 8" in chain

    def test_uses_launcher_path_as_dotnet_when_set(self, tmp_path: Path) -> None:
        # desk-S7 (Windows): tool_service.windows.toml's [tools.opair].launcher
        # is dotnet (mirrors maxquant), injected as launcher_path.
        plan = TOOL_SPECS["opair"].build_command(
            _defaults({"launcher_path": r"C:\Topdown\tools\dotnet6\dotnet.exe"}),
            _make_inputs(tmp_path), tmp_path / "out")
        main = [list(s.argv) for s in plan.main]
        dotnet_call = next(argv for argv in main if any("CMD.dll" in a for a in argv))
        assert dotnet_call[0] == r"C:\Topdown\tools\dotnet6\dotnet.exe"

    def test_uses_java_bin_param_for_pairscans_not_the_dotnet_launcher(self, tmp_path: Path) -> None:
        # PairScans is a *separate* program (java) from opair's own launcher
        # (dotnet) — launcher_path must not leak into the java call.
        plan = TOOL_SPECS["opair"].build_command(
            _defaults({
                "launcher_path": r"C:\Topdown\tools\dotnet6\dotnet.exe",
                "java_bin": r"C:\Topdown\tools\jre\bin\java.exe",
            }),
            _make_inputs(tmp_path), tmp_path / "out")
        main = [list(s.argv) for s in plan.main]
        pairscans_call = next(argv for argv in main if any("PairScans" in a for a in argv))
        assert pairscans_call[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_pairscans_classpath_uses_the_platform_separator(self, tmp_path: Path, monkeypatch) -> None:
        from topdown_agent.service import specs
        monkeypatch.setattr(specs.os, "pathsep", ";")
        plan = TOOL_SPECS["opair"].build_command(_defaults(), _make_inputs(tmp_path), tmp_path / "out")
        main = [list(s.argv) for s in plan.main]
        pairscans_call = next(argv for argv in main if any("PairScans" in a for a in argv))
        classpath = pairscans_call[pairscans_call.index("-cp") + 1]
        assert ";" in classpath and ":" not in classpath


class TestValidateInputs:
    def test_rejects_no_inputs(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="psm.tsv"):
            checks.validate_inputs(TOOL_SPECS["opair"], (), _defaults())

    def test_rejects_only_psm(self, tmp_path: Path) -> None:
        psm = tmp_path / "psm.tsv"; psm.write_text("h\n")
        with pytest.raises(InputError, match="at least one mzML"):
            checks.validate_inputs(TOOL_SPECS["opair"], (psm,), _defaults())

    def test_accepts_missing_perrun_tsv(self, tmp_path: Path) -> None:
        # MSFragger-CLI (vs GUI) emits no per-run .tsv; O-Pair can still
        # localize O-glycans from psm.tsv alone, so this must NOT raise.
        psm = tmp_path / "psm.tsv"; psm.write_text("h\n")
        m = tmp_path / "x.mzML"; m.write_text("<mzML/>")
        checks.validate_inputs(TOOL_SPECS["opair"], (psm, m), _defaults())

    def test_passes_full_bundle(self, tmp_path: Path) -> None:
        checks.validate_inputs(TOOL_SPECS["opair"], _make_inputs(tmp_path), _defaults())

    def test_passes_multi_mzml(self, tmp_path: Path) -> None:
        checks.validate_inputs(TOOL_SPECS["opair"], _make_inputs(tmp_path, n_mzml=3), _defaults())


