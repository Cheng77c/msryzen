"""TMT-Integrator — isobaric cross-experiment quantification.

The spec generates a `tmt-i_config.yml` in output_dir at build time and
invokes `java -Xmx<N>G -jar TMT-Integrator.jar <config> <psm1.tsv>...`.
Tests cover: argv shape, config YAML content, multi-PSM input handling,
annotation-file required-param contract, and lenient output detection.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from topdown_agent.service.models import (
    InputError,
    MultiParentPolicy,
    ParamError,
)
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module
from topdown_agent.service import checks

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["tmtintegrator"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_psm(tmp_path: Path, name: str) -> Path:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)  # supports per-experiment subdirs
    p.write_text("PSMId\tPeptide\nfoo\tFOO\n")
    return p


def _make_annotation(tmp_path: Path) -> Path:
    p = tmp_path / "annotation.txt"
    p.write_text("126\tsample1\n127N\tsample2\n127C\tpool\n")
    return p


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "tmtintegrator" in TOOL_SPECS

    def test_multi_parent_required(self) -> None:
        assert TOOL_SPECS["tmtintegrator"].multi_parent == MultiParentPolicy.REQUIRED


class TestBuildCommand:
    def test_invokes_java_with_jar(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["tmtintegrator"].build_command(
            _defaults({"annotation_file": str(anno)}), (psm,), out,
        )
        assert cmd[0] == "java"
        assert "-jar" in cmd
        assert any("TMT-Integrator" in a for a in cmd)

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["tmtintegrator"].build_command(
            _defaults({"annotation_file": str(anno), "launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"}),
            (psm,), out,
        )
        assert cmd[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_ram_propagates(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["tmtintegrator"].build_command(
            _defaults({"annotation_file": str(anno), "ram_gb": 32}),
            (psm,), out,
        )
        assert "-Xmx32G" in cmd

    def test_config_file_then_psms_positional(self, tmp_path: Path) -> None:
        """Argument order is load-bearing: <config.yml> then <psm.tsv>..."""
        # multi-experiment TMT: each psm.tsv lives in its own experiment dir
        # (TMT-Integrator filters inputs to exactly-named psm.tsv files)
        psm1 = _make_psm(tmp_path, "exp1/psm.tsv")
        psm2 = _make_psm(tmp_path, "exp2/psm.tsv")
        psm3 = _make_psm(tmp_path, "exp3/psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["tmtintegrator"].build_command(
            _defaults({"annotation_file": str(anno)}),
            (psm1, psm2, psm3), out,
        )
        jar_idx = next(i for i, a in enumerate(cmd) if "TMT-Integrator" in a)
        # After -jar <jar> comes config, then psms.
        assert cmd[jar_idx + 1] == str(out / "tmt-i_config.yml")
        assert cmd[jar_idx + 2:] == [str(psm1), str(psm2), str(psm3)]

    def test_config_yaml_content(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["tmtintegrator"].build_command(
            _defaults({
                "annotation_file": str(anno),
                "channel_num": 16,
                "groupby": 1,
                "prot_norm": 1,
                "ref_tag": "bridge",
            }),
            (psm,), out,
        )
        conf = yaml.safe_load((out / "tmt-i_config.yml").read_text())
        tmti = conf["tmtintegrator"]
        assert tmti["channel_num"] == 16
        assert tmti["groupby"] == 1
        assert tmti["prot_norm"] == 1
        assert tmti["ref_tag"] == "bridge"
        assert tmti["output"] == str(out)
        # No `annotation` key: TMT-Integrator 6.2.1's jar contains no such
        # config key (whole-jar string scan → 0 hits), so writing it was a
        # silently-ignored no-op. The channel→sample map reaches the reports
        # via the upstream IonQuant step's --annotation.
        assert "annotation" not in tmti

    def test_config_yaml_defaults(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["tmtintegrator"].build_command(
            _defaults({"annotation_file": str(anno)}), (psm,), out,
        )
        conf = yaml.safe_load((out / "tmt-i_config.yml").read_text())
        tmti = conf["tmtintegrator"]
        assert tmti["channel_num"] == 10
        assert tmti["add_Ref"] == -1
        assert tmti["log2transformed"] is True
        assert tmti["best_psm"] is True
        assert tmti["allow_unlabeled"] is False
        assert tmti["min_pep_prob"] == 0.9

    def test_missing_annotation_rejected(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        out = tmp_path / "out"; out.mkdir()
        with pytest.raises(InputError, match="annotation_file"):
            TOOL_SPECS["tmtintegrator"].build_command(_defaults(), (psm,), out)

    def test_no_psm_inputs_rejected(self, tmp_path: Path) -> None:
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        with pytest.raises(InputError, match="psm.tsv"):
            TOOL_SPECS["tmtintegrator"].build_command(
                _defaults({"annotation_file": str(anno)}), (), out,
            )


class TestValidateInputs:
    def test_accepts_one_psm(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        checks.validate_inputs(TOOL_SPECS["tmtintegrator"], 
            (psm,), _defaults({"annotation_file": str(anno)}),
        )

    def test_accepts_many_psms(self, tmp_path: Path) -> None:
        psms = tuple(_make_psm(tmp_path, f"exp{i}_psm.tsv") for i in range(3))
        anno = _make_annotation(tmp_path)
        checks.validate_inputs(TOOL_SPECS["tmtintegrator"], 
            psms, _defaults({"annotation_file": str(anno)}),
        )

    def test_rejects_empty(self, tmp_path: Path) -> None:
        anno = _make_annotation(tmp_path)
        with pytest.raises(InputError, match="at least one"):
            checks.validate_inputs(TOOL_SPECS["tmtintegrator"], 
                (), _defaults({"annotation_file": str(anno)}),
            )

    def test_rejects_non_tsv(self, tmp_path: Path) -> None:
        bad = tmp_path / "x.txt"; bad.write_text("")
        anno = _make_annotation(tmp_path)
        with pytest.raises(InputError, match="psm.tsv"):
            checks.validate_inputs(TOOL_SPECS["tmtintegrator"], 
                (bad,), _defaults({"annotation_file": str(anno)}),
            )

    def test_rejects_missing_annotation(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        with pytest.raises(ParamError, match="annotation_file"):
            checks.validate_inputs(TOOL_SPECS["tmtintegrator"], (psm,), _defaults())

    def test_rejects_nonexistent_annotation(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        with pytest.raises(ParamError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["tmtintegrator"], 
                (psm,),
                _defaults({"annotation_file": str(tmp_path / "missing.txt")}),
            )

    def test_rejects_malformed_annotation(self, tmp_path: Path) -> None:
        # Regression (M3): a single-column / wrong-format annotation must be
        # caught at submit, not abort TMT-Integrator with an index error at run.
        psm = _make_psm(tmp_path, "psm.tsv")
        bad = tmp_path / "bad_annotation.txt"; bad.write_text("126\n127N\n128\n")
        with pytest.raises(ParamError, match="channel"):
            checks.validate_inputs(TOOL_SPECS["tmtintegrator"], 
                (psm,), _defaults({"annotation_file": str(bad)}),
            )


class TestDefaultLabelMass:
    """The isobaric tag mass must match FragPipe's own workflow files —
    that is the authority the migrated templates were derived from.
    iTRAQ-4: `msfragger.table.fix-mods` in iTRAQ4.workflow / iTRAQ4-phospho.workflow
    pins the K and peptide-N-term static mod at 144.10207 (Unimod
    iTRAQ4plex monoisotopic = 144.102063)."""

    def test_itraq4_matches_fragpipe(self) -> None:
        assert hooks_module("tmtintegrator")._default_label_mass(4) == 144.10207

    def test_tmt_plexes_unchanged(self) -> None:
        assert hooks_module("tmtintegrator")._default_label_mass(10) == 229.16293
        assert hooks_module("tmtintegrator")._default_label_mass(16) == 304.20715
        assert hooks_module("tmtintegrator")._default_label_mass(18) == 304.20715


class TestMinResolutionIsInteger:
    """`min_resolution` must reach the YAML as an int.

    TMT-Integrator 6.1.3's ConfigLoader parses this one key with
    Integer.parseInt, so a float renders the whole config unreadable:

        Error parsing line: min_resolution: 0.0
        java.lang.RuntimeException: Failed to parse YAML file
        Caused by: java.lang.NumberFormatException: For input string: "0.0"

    Observed on a real fp-glyco-n-tmt run — the step aborted before reading a
    single PSM. FragPipe's own tmt-integrator-conf.yml writes `min_resolution: 0`.
    """

    def test_zero_is_written_without_a_decimal_point(self, tmp_path: Path) -> None:
        out = tmp_path / "out"; out.mkdir()
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = tmp_path / "annotation.txt"
        anno.write_text("126\tsample1\n")
        TOOL_SPECS["tmtintegrator"].build_command(
            _defaults({"annotation_file": str(anno), "min_resolution": 0}), (psm,), out
        )
        cfg = (out / "tmt-i_config.yml").read_text()
        assert "min_resolution: 0\n" in cfg, cfg

    def test_astral_resolution_survives(self, tmp_path: Path) -> None:
        out = tmp_path / "out"; out.mkdir()
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = tmp_path / "annotation.txt"
        anno.write_text("126\tsample1\n")
        TOOL_SPECS["tmtintegrator"].build_command(
            _defaults({"annotation_file": str(anno), "min_resolution": 45000}), (psm,), out
        )
        cfg = (out / "tmt-i_config.yml").read_text()
        assert "min_resolution: 45000\n" in cfg, cfg
