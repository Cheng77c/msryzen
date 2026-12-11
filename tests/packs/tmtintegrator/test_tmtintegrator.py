"""TMT-Integrator — isobaric cross-experiment quantification.

Verified through public entrypoints (TOOL_SPECS, wrapper dry-run executor,
checks.validate_inputs, and resource_check.check_annotation).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from topdown_agent.service import checks, resource_check, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import (
    InputError,
    MultiParentPolicy,
    ParamError,
)
from topdown_agent.service.specs import TOOL_SPECS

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
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("PSMId\tPeptide\nfoo\tFOO\n", encoding="utf-8")
    return p


def _make_annotation(tmp_path: Path) -> Path:
    p = tmp_path / "annotation.txt"
    p.write_text("126\tsample1\n127N\tsample2\n127C\tpool\n", encoding="utf-8")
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
        out = tmp_path / "out"
        out.mkdir()
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["tmtintegrator"],
            _defaults({"annotation_file": str(anno)}),
            (psm,),
            out,
        )
        assert dry.inner_argv[0] == "java"
        assert "-jar" in dry.inner_argv
        assert any("TMT-Integrator" in a for a in dry.inner_argv)

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["tmtintegrator"],
            _defaults({"annotation_file": str(anno), "launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"}),
            (psm,),
            out,
        )
        assert dry.inner_argv[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_ram_propagates(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["tmtintegrator"],
            _defaults({"annotation_file": str(anno), "ram_gb": 32}),
            (psm,),
            out,
        )
        assert "-Xmx32G" in dry.inner_argv
        assert dry.env.get("MSRYZEN_HEAP_MB") == "32768"

    def test_config_file_then_psms_positional(self, tmp_path: Path) -> None:
        """Argument order is load-bearing: <config.yml> then <psm.tsv>..."""
        psm1 = _make_psm(tmp_path, "exp1/psm.tsv")
        psm2 = _make_psm(tmp_path, "exp2/psm.tsv")
        psm3 = _make_psm(tmp_path, "exp3/psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["tmtintegrator"],
            _defaults({"annotation_file": str(anno)}),
            (psm1, psm2, psm3),
            out,
        )
        cmd = list(dry.inner_argv)
        jar_idx = next(i for i, a in enumerate(cmd) if "TMT-Integrator" in a)
        assert cmd[jar_idx + 1] == str(out.resolve() / "tmt-i_config.yml")
        assert cmd[jar_idx + 2:] == [str(psm1), str(psm2), str(psm3)]

    def test_config_yaml_content(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        wrapper_exec.dry_run(
            TOOL_SPECS["tmtintegrator"],
            _defaults({
                "annotation_file": str(anno),
                "channel_num": 16,
                "groupby": 1,
                "prot_norm": 1,
                "ref_tag": "bridge",
            }),
            (psm,),
            out,
        )
        conf = yaml.safe_load((out / "tmt-i_config.yml").read_text(encoding="utf-8"))
        tmti = conf["tmtintegrator"]
        assert tmti["channel_num"] == 16
        assert tmti["groupby"] == 1
        assert tmti["prot_norm"] == 1
        assert tmti["ref_tag"] == "bridge"
        assert tmti["output"] == str(out.resolve())
        assert "annotation" not in tmti

    def test_config_yaml_defaults(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        wrapper_exec.dry_run(
            TOOL_SPECS["tmtintegrator"],
            _defaults({"annotation_file": str(anno)}),
            (psm,),
            out,
        )
        conf = yaml.safe_load((out / "tmt-i_config.yml").read_text(encoding="utf-8"))
        tmti = conf["tmtintegrator"]
        assert tmti["channel_num"] == 10
        assert tmti["add_Ref"] == -1
        assert tmti["log2transformed"] is True
        assert tmti["best_psm"] is True
        assert tmti["allow_unlabeled"] is False
        assert tmti["min_pep_prob"] == 0.9

    def test_missing_annotation_rejected(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(InputError) as exc:
            wrapper_exec.dry_run(TOOL_SPECS["tmtintegrator"], _defaults(), (psm,), out)
        assert str(exc.value) == "tmtintegrator requires `annotation_file` param (TMT channel→sample map)"

    def test_no_psm_inputs_rejected(self, tmp_path: Path) -> None:
        anno = _make_annotation(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(InputError) as exc:
            wrapper_exec.dry_run(
                TOOL_SPECS["tmtintegrator"],
                _defaults({"annotation_file": str(anno)}),
                (),
                out,
            )
        assert str(exc.value) == "tmtintegrator requires at least one psm.tsv input"


class TestValidateInputs:
    def test_accepts_one_psm(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        checks.validate_inputs(
            TOOL_SPECS["tmtintegrator"],
            (psm,),
            _defaults({"annotation_file": str(anno)}),
        )

    def test_accepts_many_psms(self, tmp_path: Path) -> None:
        psms = tuple(_make_psm(tmp_path, f"exp{i}_psm.tsv") for i in range(3))
        anno = _make_annotation(tmp_path)
        checks.validate_inputs(
            TOOL_SPECS["tmtintegrator"],
            psms,
            _defaults({"annotation_file": str(anno)}),
        )

    def test_rejects_empty(self, tmp_path: Path) -> None:
        anno = _make_annotation(tmp_path)
        with pytest.raises(InputError, match="at least one"):
            checks.validate_inputs(
                TOOL_SPECS["tmtintegrator"],
                (),
                _defaults({"annotation_file": str(anno)}),
            )

    def test_rejects_non_tsv(self, tmp_path: Path) -> None:
        bad = tmp_path / "x.txt"
        bad.write_text("", encoding="utf-8")
        anno = _make_annotation(tmp_path)
        with pytest.raises(InputError, match="psm.tsv"):
            checks.validate_inputs(
                TOOL_SPECS["tmtintegrator"],
                (bad,),
                _defaults({"annotation_file": str(anno)}),
            )

    def test_rejects_missing_annotation(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        with pytest.raises(ParamError, match="annotation_file"):
            checks.validate_inputs(TOOL_SPECS["tmtintegrator"], (psm,), _defaults())

    def test_rejects_nonexistent_annotation(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        with pytest.raises(InputError, match="annotation_file file not found"):
            checks.validate_inputs(
                TOOL_SPECS["tmtintegrator"],
                (psm,),
                _defaults({"annotation_file": str(tmp_path / "missing.txt")}),
            )

    @staticmethod
    def _malformed(tmp_path: Path) -> tuple[Path, dict]:
        psm = _make_psm(tmp_path, "psm.tsv")
        out = tmp_path / "out"
        out.mkdir()
        bad = out / "bad_annotation.txt"
        bad.write_text("126\n127N\n128\n", encoding="utf-8")
        assert [f for f in resource_check.check_annotation(bad) if f.blocking]
        return psm, _defaults({"annotation_file": str(bad), "_workspace_root": str(tmp_path)})

    _MALFORMED = (
        "annotation_file 'bad_annotation.txt' is not a TMT-Integrator channel→sample map: "
        "expected whitespace-separated `<channel> <sample>` lines (e.g. `126 control`). "
        "A wrong-format file aborts TMT-Integrator with an index error at runtime."
    )

    def test_rejects_malformed_annotation(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # §12 #39: the preview runs no pack script, so the format check moves to the
        # post-approval `run.validate` entry; the wording and ParamError type are unchanged.
        monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
        psm, params = self._malformed(tmp_path)
        checks.validate_inputs(TOOL_SPECS["tmtintegrator"], (psm,), params)
        with pytest.raises(ParamError) as exc:
            wrapper_exec.validate_wrapper_inputs(TOOL_SPECS["tmtintegrator"], (psm,), params)
        assert str(exc.value) == self._MALFORMED

    @pytest.mark.skipif(not toolsandbox.script_sandbox_status()[0], reason="needs the bwrap script sandbox")
    def test_rejects_malformed_annotation_inside_the_sandbox(self, tmp_path: Path) -> None:
        psm, params = self._malformed(tmp_path)
        with pytest.raises(ParamError) as exc:
            wrapper_exec.validate_wrapper_inputs(TOOL_SPECS["tmtintegrator"], (psm,), params)
        assert str(exc.value) == self._MALFORMED

    def test_validate_entry_accepts_a_good_annotation(self, tmp_path: Path) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        before = sorted(p.name for p in tmp_path.rglob("*"))
        wrapper_exec.validate_wrapper_inputs(
            TOOL_SPECS["tmtintegrator"],
            (psm,),
            _defaults({"annotation_file": str(anno), "_workspace_root": str(tmp_path)}),
        )
        assert sorted(p.name for p in tmp_path.rglob("*")) == before


class TestDefaultLabelMass:
    """Isobaric tag mass derived from channel_num matches FragPipe workflows."""

    @pytest.mark.parametrize(
        ("channel_num", "expected"),
        [(4, 144.10207), (10, 229.16293), (16, 304.20715), (18, 304.20715)],
    )
    def test_label_mass_matches_fragpipe(self, tmp_path: Path, channel_num: int, expected: float) -> None:
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = _make_annotation(tmp_path)
        out = tmp_path / f"out_{channel_num}"
        out.mkdir()
        wrapper_exec.dry_run(
            TOOL_SPECS["tmtintegrator"],
            _defaults({"annotation_file": str(anno), "channel_num": channel_num}),
            (psm,),
            out,
        )
        conf = yaml.safe_load((out / "tmt-i_config.yml").read_text(encoding="utf-8"))
        assert conf["tmtintegrator"]["label_masses"] == expected


class TestMinResolutionIsInteger:
    """`min_resolution` must reach the YAML as an integer without a decimal point."""

    def test_zero_is_written_without_a_decimal_point(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = tmp_path / "annotation.txt"
        anno.write_text("126\tsample1\n", encoding="utf-8")
        wrapper_exec.dry_run(
            TOOL_SPECS["tmtintegrator"],
            _defaults({"annotation_file": str(anno), "min_resolution": 0}),
            (psm,),
            out,
        )
        cfg = (out / "tmt-i_config.yml").read_text(encoding="utf-8")
        assert "min_resolution: 0\n" in cfg, cfg

    def test_astral_resolution_survives(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        psm = _make_psm(tmp_path, "psm.tsv")
        anno = tmp_path / "annotation.txt"
        anno.write_text("126\tsample1\n", encoding="utf-8")
        wrapper_exec.dry_run(
            TOOL_SPECS["tmtintegrator"],
            _defaults({"annotation_file": str(anno), "min_resolution": 45000}),
            (psm,),
            out,
        )
        cfg = (out / "tmt-i_config.yml").read_text(encoding="utf-8")
        assert "min_resolution: 45000\n" in cfg, cfg
