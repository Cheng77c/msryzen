"""PTM-Shepherd — open-search PTM frequency / glycan analysis.

The spec materializes `ptmshepherd_config.txt` in output_dir at build
time (key = value, `dataset = 01 <psm.tsv> <mzml_dir>` directive points
at upstream artifacts) and invokes `java -jar ptmshepherd.jar <config>`.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks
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
    raw = tmp_path / "raw"; raw.mkdir()
    psm = raw / "psm.tsv"; psm.write_text("h\n")
    mz  = raw / "sample.mzML"; mz.write_text("<mzML/>")
    return psm, mz


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "ptmshepherd" in TOOL_SPECS


class TestBuildCommand:
    def test_invokes_java_with_jar(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, mz), out)
        assert cmd[0] == "java"
        # invoked via classpath + main class (deps on -cp), not -jar
        assert "-cp" in cmd
        assert any("ptmshepherd" in a for a in cmd)

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["ptmshepherd"].build_command(
            _defaults({"launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"}), (psm, mz), out)
        assert cmd[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_classpath_uses_the_platform_separator(self, tmp_path: Path, monkeypatch) -> None:
        from topdown_agent.service import specs
        monkeypatch.setattr(specs.os, "pathsep", ";")
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, mz), out)
        classpath = cmd[cmd.index("-cp") + 1]
        assert ";" in classpath and ":" not in classpath

    def test_ram_propagates(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["ptmshepherd"].build_command(
            _defaults({"ram_gb": 32}), (psm, mz), out,
        )
        assert "-Xmx32G" in cmd

    def test_last_arg_is_config_file(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, mz), out)
        assert cmd[-1] == str(out / "ptmshepherd_config.txt")

    def test_config_dataset_line_points_at_inputs(self, tmp_path: Path) -> None:
        """`dataset = exp1_1 <psm.tsv> <mzml_DIR>` — directory, not file
        (experiment id matches FragPipe's `exp1_1`, not the legacy `01`)."""
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, mz), out)
        cfg = (out / "ptmshepherd_config.txt").read_text()
        assert f"dataset = exp1_1 {out / psm.name} {mz.parent}" in cfg  # P0-2c: 工具拿本节点里的 psm.tsv 副本

    def test_glyco_mode_propagates(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["ptmshepherd"].build_command(
            _defaults({"glyco_mode": True}), (psm, mz), out,
        )
        cfg = (out / "ptmshepherd_config.txt").read_text()
        assert "glyco_mode = true" in cfg

    def test_mass_offsets_propagates(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["ptmshepherd"].build_command(
            _defaults({"mass_offsets": "0/-105.0248/-89.0299"}),
            (psm, mz), out,
        )
        cfg = (out / "ptmshepherd_config.txt").read_text()
        assert "mass_offsets = 0/-105.0248/-89.0299" in cfg

    def test_iontype_bools_serialize_as_0_or_1(self, tmp_path: Path) -> None:
        """PTMShepherd's config reads iontype_* as 0/1 ints, not true/false."""
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["ptmshepherd"].build_command(
            _defaults({"iontype_a": True, "iontype_b": False}),
            (psm, mz), out,
        )
        cfg = (out / "ptmshepherd_config.txt").read_text()
        assert "iontype_a = 1" in cfg
        assert "iontype_b = 0" in cfg
        # Defaults stay 0/1, not python "False"/"True".
        assert "True" not in cfg and "False" not in cfg

    def test_picks_inputs_regardless_of_order(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        # mzML first, psm second.
        TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (mz, psm), out)
        cfg = (out / "ptmshepherd_config.txt").read_text()
        assert f"dataset = exp1_1 {out / psm.name} {mz.parent}" in cfg  # P0-2c: 工具拿本节点里的 psm.tsv 副本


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
        # Regression (M4): only a file literally named psm.tsv fills the role —
        # a stray combined_peptide.tsv must not slip through as "any .tsv".
        _, mz = _seed_inputs(tmp_path)
        stray = mz.parent / "combined_peptide.tsv"; stray.write_text("h\n")
        with pytest.raises(InputError, match="psm.tsv"):
            checks.validate_inputs(TOOL_SPECS["ptmshepherd"], (stray, mz), _defaults())

    def test_passes_complete_bundle(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["ptmshepherd"], (psm, mz), _defaults())




# ---- PATH-SPECIAL: runs spread over several directories, odd characters in names ----

def _runs_in_separate_dirs(tmp_path: Path, names: list[str]) -> tuple[Path, list[Path]]:
    """One convert node per raw: each mzML in its own directory."""
    psm_dir = tmp_path / "report"; psm_dir.mkdir()
    psm = psm_dir / "psm.tsv"; psm.write_text("h\n")
    mzs = []
    for i, n in enumerate(names):
        d = tmp_path / f"convert__{i}"; d.mkdir()
        mz = d / f"{n}.mzML"; mz.write_text("<mzML/>")
        mzs.append(mz)
    return psm, mzs


def _dataset_dir(cfg_text: str) -> Path:
    line = next(l for l in cfg_text.splitlines() if l.startswith("dataset = "))
    return Path(line.split(" ", 4)[4])


class TestRunsInSeparateDirectories:
    NAMES = ["s_20%_DDA_#1_x", "s_20%_DDA_#2_x", "s_20%_DDA_#3_x"]

    def test_every_run_is_findable_in_the_dataset_directory(self, tmp_path: Path) -> None:
        psm, mzs = _runs_in_separate_dirs(tmp_path, self.NAMES)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, *mzs), out)
        d = _dataset_dir((out / "ptmshepherd_config.txt").read_text())
        assert sorted(p.name for p in d.iterdir() if p.name != ".run") == sorted(m.name for m in mzs)

    def test_staged_spectra_are_not_symlinks_into_other_nodes_but_same_bytes(self, tmp_path: Path) -> None:
        psm, mzs = _runs_in_separate_dirs(tmp_path, self.NAMES)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, *mzs), out)
        d = _dataset_dir((out / "ptmshepherd_config.txt").read_text())
        for m in mzs:
            assert (d / m.name).read_text() == m.read_text()
            assert not (d / m.name).is_symlink()
            assert m.exists()                      # upstream product untouched

    def test_same_directory_inputs_are_left_where_they_are(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        mz2 = mz.parent / "other.mzML"; mz2.write_text("<mzML/>")
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, mz, mz2), out)
        assert _dataset_dir((out / "ptmshepherd_config.txt").read_text()) == mz.parent
        assert not (out / "spectra").exists()

    def test_same_basename_in_two_directories_is_rejected(self, tmp_path: Path) -> None:
        psm, mzs = _runs_in_separate_dirs(tmp_path, ["dup", "dup"])
        out = tmp_path / "out"; out.mkdir()
        with pytest.raises(InputError, match="share the name"):
            TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, *mzs), out)

    def test_preview_writes_nothing(self, tmp_path: Path) -> None:
        from topdown_agent.service.hookkit import preview
        psm, mzs = _runs_in_separate_dirs(tmp_path, self.NAMES)
        out = tmp_path / "out"; out.mkdir()
        with preview():
            TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, *mzs), out)
        assert not (out / "spectra").exists()


class TestPathCharacters:
    def test_percent_and_hash_in_names_reach_the_config_verbatim(self, tmp_path: Path) -> None:
        # Not a defect: PTM-Shepherd reads % and # in names fine (verified with the real jar).
        raw = tmp_path / "raw"; raw.mkdir()
        psm = raw / "psm.tsv"; psm.write_text("h\n")
        mz = raw / "s_20%_DDA_#2_&_中文.mzML"; mz.write_text("<mzML/>")
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, mz), out)
        assert _dataset_dir((out / "ptmshepherd_config.txt").read_text()) == raw

    def test_space_in_spectra_directory_is_rejected_with_a_rename_hint(self, tmp_path: Path) -> None:
        raw = tmp_path / "my data"; raw.mkdir()
        psm = raw / "psm.tsv"; psm.write_text("h\n")
        mz = raw / "a.mzML"; mz.write_text("<mzML/>")
        out = tmp_path / "out"; out.mkdir()
        with pytest.raises(InputError, match="spaces"):
            TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, mz), out)

    def test_space_in_node_directory_is_rejected(self, tmp_path: Path) -> None:
        psm, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out dir"; out.mkdir()
        with pytest.raises(InputError, match="spaces"):
            TOOL_SPECS["ptmshepherd"].build_command(_defaults(), (psm, mz), out)


# ---- real PTM-Shepherd jar: the generated config must let it find every run ----

_JAR_ROOT = Path("/opt/fragpipe-tools/fragpipe-24.0/tools")


@pytest.mark.skipif(not (_JAR_ROOT / "ptmshepherd-3.0.11.jar").exists() or not __import__("shutil").which("java"),
                    reason="needs the FragPipe 24 jar and java")
def test_real_jar_finds_every_run_across_directories(tmp_path: Path) -> None:
    import subprocess
    names = ["s_20%_DDA_#1_x", "s_20%_DDA_#2_x", "s_20%_DDA_#3_x"]
    psm, mzs = _runs_in_separate_dirs(tmp_path, names)
    head = ("Spectrum\tSpectrum File\tPeptide\tModified Peptide\tCharge\tRetention\tObserved Modifications\t"
            "Assigned Modifications\tCalculated Peptide Mass\tDelta Mass\tExpectation\tIntensity\n")
    rows = "".join(f"{n}.0000{i}.0000{i}.2\tx\tPEPTIDEK\tPEPTIDEK\t2\t10\t\t\t900.0\t0.0\t0.1\t100\n"
                   for i, n in enumerate(names, 1))
    psm.write_text(head + rows)
    out = tmp_path / "out"; out.mkdir()
    cmd = TOOL_SPECS["ptmshepherd"].build_command(_defaults({"ram_gb": 1}), (psm, *mzs), out)
    r = subprocess.run(cmd, cwd=out, capture_output=True, text=True, timeout=120)
    text = r.stdout + r.stderr
    assert "could not find mzData" not in text, text[-600:]
    assert "Done finding spectral data" in text, text[-600:]


def test_dataset_spectra_dir_not_subject_to_linux_wine_guard() -> None:
    from types import SimpleNamespace

    from topdown_agent.service import submit_guard
    step = SimpleNamespace(step_id="ptm", tool="ptmshepherd", map_over=None, params={})
    tpl = SimpleNamespace(edges=[SimpleNamespace(src="a", dst="ptm")], steps=[step])
    raws = ["/in/" + "x" * 120 + "_1.raw", "/in/" + "y" * 120 + "_2.raw"]
    steps = submit_guard.plan_wine_steps(tpl, TOOL_SPECS, f"/ws/{layout.PRODUCT_RUNS_DIR}/s", raws)
    assert submit_guard.check_wine_paths(steps) == []
