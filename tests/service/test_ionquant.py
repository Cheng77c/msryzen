"""IonQuant spec — multi-input partitioning, OPTIONAL multi-parent, output gather.

First tool to declare MultiParentPolicy.OPTIONAL. Tests cover both the
single-sample (1 mzML + 1 psm.tsv) and cross-sample (N each) shape.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.service._plans import assert_no_shell, chain, main_argvs
from topdown_agent.service.models import (
    InputError,
    MultiParentPolicy,
    ToolError,
)
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module
from topdown_agent.service import checks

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


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "ionquant" in TOOL_SPECS

    def test_multi_parent_optional(self) -> None:
        # First real tool to declare anything other than SINGLE.
        assert TOOL_SPECS["ionquant"].multi_parent == MultiParentPolicy.OPTIONAL

    def test_supported_extensions(self) -> None:
        for ext in (".mzML", ".mzXML", ".tsv"):
            assert ext in TOOL_SPECS["ionquant"].supported_input_extensions


def test_launch_puts_jfreechart_on_the_classpath(tmp_path: Path) -> None:
    # MBR's mixture model needs org.jfree; with -jar a 19-run LFQ died with
    # NoClassDefFoundError after 13 minutes.
    jar = tmp_path / "IonQuant-1.11.20.jar"; jar.write_text("")
    chart = tmp_path / "jfreechart-1.5.3.jar"; chart.write_text("")
    assert hooks_module("ionquant")._ionquant_launch(str(jar)) == ["-cp", f"{jar}{os.pathsep}{chart}",
                                                                   "ionquant.IonQuant"]


def test_launch_finds_jfreechart_in_a_sibling_fragpipe(tmp_path: Path) -> None:
    (tmp_path / "ionquant").mkdir(); (tmp_path / "fragpipe-24.0" / "tools").mkdir(parents=True)
    jar = tmp_path / "ionquant" / "IonQuant-1.11.20.jar"; jar.write_text("")
    chart = tmp_path / "fragpipe-24.0" / "tools" / "jfreechart-1.5.3.jar"; chart.write_text("")
    assert hooks_module("ionquant")._ionquant_launch(str(jar))[1] == f"{jar}{os.pathsep}{chart}"


def test_launch_uses_the_platform_classpath_separator(tmp_path: Path, monkeypatch) -> None:
    # Windows java wants ';' between classpath entries.
    from topdown_agent.service import specs
    jar = tmp_path / "IonQuant.jar"; jar.write_text("")
    (tmp_path / "jfreechart-1.5.3.jar").write_text("")
    monkeypatch.setattr(specs.os, "pathsep", ";")
    assert ";" in hooks_module("ionquant")._ionquant_launch(str(jar))[1]


def test_launch_without_jfreechart_keeps_jar(tmp_path: Path) -> None:
    jar = tmp_path / "bin" / "IonQuant.jar"; jar.parent.mkdir(); jar.write_text("")
    assert hooks_module("ionquant")._ionquant_launch(str(jar)) == ["-jar", str(jar)]


class TestBuildCommand:
    def _mk(self, tmp_path: Path) -> tuple[Path, Path]:
        mz = tmp_path / "s1" / "sample1.mzML"
        mz.parent.mkdir()
        mz.write_text("")
        psm = tmp_path / "phila" / "psm.tsv"
        psm.parent.mkdir()
        psm.write_text("Peptide\tScore\n")
        return mz, psm

    def test_single_sample_argv(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = TOOL_SPECS["ionquant"].build_command(_defaults(), (mz, psm), tmp_path)
        assert cmd[0] == "java"
        # 堆随机型伸缩(见 test_jvm_heap_sizing.py),不再是固定值——
        # 只保证不低于 IonQuant 自己声明的 8 GiB 下限。
        heap = next(t for t in cmd if t.startswith("-Xmx"))
        assert int(heap.removeprefix("-Xmx").rstrip("Gg")) >= 8
        assert "-jar" in cmd or "ionquant.IonQuant" in cmd  # -cp when jfreechart is installed
        assert "--specdir" in cmd
        assert str(mz.parent) in cmd
        assert "--psm" in cmd
        # psm.tsv is staged into output_dir so IonQuant writes its products
        # there instead of mutating the input dir; --psm points at the copy.
        assert str(tmp_path / "psm.tsv") in cmd
        assert (tmp_path / "psm.tsv").exists()

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = TOOL_SPECS["ionquant"].build_command(
            _defaults({"launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"}), (mz, psm), tmp_path)
        assert cmd[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_dedupes_specdir(self, tmp_path: Path) -> None:
        # Two mzMLs in same directory → one --specdir entry.
        d = tmp_path / "specs"
        d.mkdir()
        mz1 = d / "a.mzML"; mz1.write_text("")
        mz2 = d / "b.mzML"; mz2.write_text("")
        psm = tmp_path / "psm.tsv"; psm.write_text("")
        cmd = TOOL_SPECS["ionquant"].build_command(_defaults(), (mz1, mz2, psm), tmp_path)
        specdir_count = sum(1 for c in cmd if c == "--specdir")
        assert specdir_count == 1

    def test_cross_sample_multiple_specdir_and_psm(self, tmp_path: Path) -> None:
        d1 = tmp_path / "s1"; d2 = tmp_path / "s2"
        d1.mkdir(); d2.mkdir()
        mz1 = d1 / "a.mzML"; mz1.write_text("")
        mz2 = d2 / "b.mzML"; mz2.write_text("")
        psm1 = (tmp_path / "phila"); psm1.mkdir(); psm1 = psm1 / "psm.tsv"; psm1.write_text("")
        psm2 = (tmp_path / "philb"); psm2.mkdir(); psm2 = psm2 / "psm.tsv"; psm2.write_text("")
        cmd = TOOL_SPECS["ionquant"].build_command(_defaults(), (mz1, mz2, psm1, psm2), tmp_path)
        assert sum(1 for c in cmd if c == "--specdir") == 2
        assert sum(1 for c in cmd if c == "--psm") == 2

    def test_several_experiments_get_the_cross_experiment_tables(
        self, tmp_path: Path,
    ) -> None:
        """P17: two psm.tsv are two experiments; only --multidir makes IonQuant
        write combined_protein.tsv with a column per experiment, MBR or not."""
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
        cmd = TOOL_SPECS["ionquant"].build_command(_defaults({"mbr": False}), (mz, *psms), out)
        assert cmd[cmd.index("--multidir") + 1] == str(out)
        assert [cmd[i + 1] for i, t in enumerate(cmd) if t == "--psm"] == [
            str(out / "day30a" / "psm.tsv"), str(out / "day59a" / "psm.tsv")]

    def test_a_single_experiment_without_mbr_passes_no_multidir(
        self, tmp_path: Path,
    ) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = TOOL_SPECS["ionquant"].build_command(_defaults(), (mz, psm), tmp_path)
        assert "--multidir" not in cmd

    def test_threads_and_tolerance_propagate(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = TOOL_SPECS["ionquant"].build_command(
            _defaults({"threads": 16, "mztol_ppm": 5.0}), (mz, psm), tmp_path,
        )
        idx = cmd.index("--threads"); assert cmd[idx + 1] == "16"
        idx = cmd.index("--mztol");   assert cmd[idx + 1] == "5.0"

    def test_mbr_flag(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = TOOL_SPECS["ionquant"].build_command(_defaults({"mbr": True}), (mz, psm), tmp_path)
        idx = cmd.index("--mbr"); assert cmd[idx + 1] == "1"

    def test_isoquant_off_skips_isotype(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        cmd = TOOL_SPECS["ionquant"].build_command(_defaults(), (mz, psm), tmp_path)
        assert "--isotype" not in cmd

    def test_isoquant_on_adds_isotype(self, tmp_path: Path) -> None:
        # An isobaric run is emitted as FragPipe's two IonQuant calls, one
        # step each (see TestIsobaricTwoPass).
        mz, psm = self._mk(tmp_path)
        cmd = TOOL_SPECS["ionquant"].build_command(
            _defaults({"perform_isoquant": True, "isotype": "TMT-16"}),
            (mz, psm), tmp_path,
        )
        assert_no_shell(cmd)
        for stage in main_argvs(cmd):
            assert "--isotype TMT-16" in " ".join(stage)

    def test_no_mzml_raises(self, tmp_path: Path) -> None:
        psm = tmp_path / "psm.tsv"; psm.write_text("")
        with pytest.raises(ToolError, match="mzML"):
            TOOL_SPECS["ionquant"].build_command(_defaults(), (psm,), tmp_path)

    def test_no_psm_raises(self, tmp_path: Path) -> None:
        mz = tmp_path / "a.mzML"; mz.write_text("")
        with pytest.raises(ToolError, match="psm.tsv"):
            TOOL_SPECS["ionquant"].build_command(_defaults(), (mz,), tmp_path)


class TestValidateInputs:
    def test_requires_at_least_one_mzml(self, tmp_path: Path) -> None:
        psm = tmp_path / "psm.tsv"; psm.write_text("")
        with pytest.raises(InputError, match="mzML"):
            checks.validate_inputs(TOOL_SPECS["ionquant"], (psm,), _defaults())

    def test_requires_at_least_one_psm(self, tmp_path: Path) -> None:
        mz = tmp_path / "a.mzML"; mz.write_text("")
        with pytest.raises(InputError, match="psm.tsv"):
            checks.validate_inputs(TOOL_SPECS["ionquant"], (mz,), _defaults())

    def test_rejects_missing_file(self, tmp_path: Path) -> None:
        mz = tmp_path / "a.mzML"; mz.write_text("")
        psm = tmp_path / "ghost-psm.tsv"
        # psm.tsv name normalized lowercase matches; just doesn't exist.
        psm_renamed = tmp_path / "psm.tsv"
        # Use the real name pattern but path absent:
        with pytest.raises(InputError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["ionquant"], (mz, psm_renamed), _defaults())

    def test_passes_valid_single_sample(self, tmp_path: Path) -> None:
        mz = tmp_path / "a.mzML"; mz.write_text("")
        psm = tmp_path / "psm.tsv"; psm.write_text("")
        checks.validate_inputs(TOOL_SPECS["ionquant"], (mz, psm), _defaults())  # no raise

    def test_passes_valid_cross_sample(self, tmp_path: Path) -> None:
        mz1 = tmp_path / "a.mzML"; mz1.write_text("")
        mz2 = tmp_path / "b.mzML"; mz2.write_text("")
        d1 = tmp_path / "p1"; d1.mkdir(); psm1 = d1 / "psm.tsv"; psm1.write_text("")
        d2 = tmp_path / "p2"; d2.mkdir(); psm2 = d2 / "psm.tsv"; psm2.write_text("")
        checks.validate_inputs(TOOL_SPECS["ionquant"], (mz1, mz2, psm1, psm2), _defaults())


class TestIsobaricTwoPass:
    """FragPipe runs IonQuant twice for isobaric workflows; so must we.

    Asking one process for both passes
    (`--perform-ms1quant 1 --perform-isoquant 1`) silently discards the MS1
    result — the isobaric pass rewrites psm.tsv with the `Intensity` column
    zeroed.  Measured on PXD014369 with every other flag held identical:

        fused single call          → MS1 Intensity > 0 in     0 / 9628 PSMs
        split into two calls       → MS1 Intensity > 0 in  9067 / 9628 PSMs

    TMT-Integrator reads that column as its reference intensity, so under the
    fused call every TMT run silently fell back to summed MS2 reporter ions
    ("Warning: All MS1 Intensities in .../psm.tsv are 0").
    """

    def _mk(self, tmp_path: Path) -> tuple[Path, Path]:
        mz = tmp_path / "s1" / "sample1.mzML"
        mz.parent.mkdir()
        mz.write_text("")
        psm = tmp_path / "phila" / "psm.tsv"
        psm.parent.mkdir()
        psm.write_text("Peptide\tScore\n")
        return mz, psm

    def _passes(self, cmd) -> list[str]:
        assert_no_shell(cmd)
        return chain(cmd).split(" && ")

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
            TOOL_SPECS["ionquant"].build_command(self._iso_params(tmp_path), (mz, psm), tmp_path)
        )
        assert "--perform-ms1quant 1" in first and "--perform-isoquant 0" in first
        assert "--perform-ms1quant 0" in second and "--perform-isoquant 1" in second

    def test_annotation_only_goes_to_the_isobaric_pass(self, tmp_path: Path) -> None:
        """Matches FragPipe: the MS1 pass carries no --annotation."""
        mz, psm = self._mk(tmp_path)
        first, second = self._passes(
            TOOL_SPECS["ionquant"].build_command(self._iso_params(tmp_path), (mz, psm), tmp_path)
        )
        assert "--annotation" not in first
        assert "--annotation" in second

    def test_both_passes_share_the_quant_settings(self, tmp_path: Path) -> None:
        mz, psm = self._mk(tmp_path)
        first, second = self._passes(
            TOOL_SPECS["ionquant"].build_command(self._iso_params(tmp_path), (mz, psm), tmp_path)
        )
        for flag in ("--isotype TMT-16", "--isolevel 2", "--mztol", "--specdir", "--psm"):
            assert flag in first, flag
            assert flag in second, flag

    def test_label_free_run_stays_a_single_call(self, tmp_path: Path) -> None:
        """Only the isobaric shape needs two passes — LFQ keeps a plain argv."""
        mz, psm = self._mk(tmp_path)
        cmd = TOOL_SPECS["ionquant"].build_command(
            _defaults({"perform_ms1quant": True, "perform_isoquant": False}),
            (mz, psm), tmp_path,
        )
        assert cmd[0] == "java"
        assert "--perform-ms1quant" in cmd and cmd[cmd.index("--perform-isoquant") + 1] == "0"


# ---------------------------------------------------------------------------
# --modlist 必须随 modmasses 文件一起给出
#
# 代码总是在有修饰质量时写出 modmasses_ionquant.txt，却只在
# `perform_isoquant=True` 或存在 glyco 质量表时才把 `--modlist` 加进命令行。
# 最常见的 LFQ 定量场景于是「文件写了、参数不传」。
#
# FragPipe 真值(/share/jubao/fp-dryrun/real/*/run.log)：43 个含 IonQuant 的
# 真实运行里 13 个带 --modlist，规律是**只要跑 MS1 定量就带**，且内容含全部
# 修饰质量(连标准的 oxidation/acetyl/carbamidomethyl 都在)：
#     LFQ-MBR        perform-ms1quant 1 → 15.9949 42.0106 57.02146
#     LFQ-ubiquitin  perform-ms1quant 1 → 15.9949 42.0106 57.02146 114.04293
#     Basic-Search / Labile_phospho     → 根本不生成该文件
#
# 本函数上方的注释已写明后果:不在表里的 PTM 质量会让 IonQuant 以
# "Failed to correct the modification mass" 中止。
#
# 这条差异此前抓不到，因为对等测试把 --modlist 放进了 IGNORED_OPTS——
# 恰恰是本该守住它的那个测试。
# ---------------------------------------------------------------------------


class TestModlist:
    def _mk(self, tmp_path: Path, mods: str):
        mz = tmp_path / "s.mzML"
        mz.write_text("<mzML/>")
        d = tmp_path / "psmdir"
        d.mkdir()
        psm = d / "psm.tsv"
        psm.write_text(f"Peptide\tAssigned Modifications\nPEPK\t{mods}\n")
        return mz, psm

    def _cmd(self, tmp_path: Path, mods: str, **overrides) -> str:
        """返回**拼接后的完整命令文本**。

        同位素标记场景会拆成两次调用、以两步的执行计划返回，
        按拼成一行的文本断言，两种形状一视同仁。
        """
        mz, psm = self._mk(tmp_path, mods)
        params = _defaults()
        params.update(binary_path="/opt/x.jar", **overrides)
        return chain(TOOL_SPECS["ionquant"].build_command(params, (mz, psm), tmp_path))

    def test_lfq_run_passes_modlist(self, tmp_path: Path) -> None:
        """纯 LFQ(perform_isoquant=False)也必须传 --modlist——FragPipe 就是这么做的。"""
        cmd = self._cmd(
            tmp_path, "4K(114.04293), 1M(15.9949)",
            perform_ms1quant=1, perform_isoquant=False,
        )
        assert (tmp_path / "modmasses_ionquant.txt").exists()
        assert "--modlist" in cmd, (
            "modmasses 文件写了却不传 --modlist；"
            "IonQuant 遇到表外的 PTM 质量会 'Failed to correct the modification mass'"
        )

    def test_isoquant_run_still_passes_modlist(self, tmp_path: Path) -> None:
        """同位素标记路径的既有行为不变。"""
        cmd = self._cmd(
            tmp_path, "1M(15.9949)", perform_isoquant=True,
        )
        assert "--modlist" in cmd

    def test_no_modifications_means_no_modlist(self, tmp_path: Path) -> None:
        """没有修饰质量时不生成文件，自然也不传——与 Basic-Search 真值一致。"""
        cmd = self._cmd(tmp_path, "", perform_ms1quant=1, perform_isoquant=False)
        assert not (tmp_path / "modmasses_ionquant.txt").exists()
        assert "--modlist" not in cmd
