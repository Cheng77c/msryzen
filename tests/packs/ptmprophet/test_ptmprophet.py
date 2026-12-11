"""PTMProphet (TPP binary) — argv composition, validation, and base_name localization."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.executors.script import dry_run
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["ptmprophet"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_pep(tmp_path: Path, name: str = "interact-X.pep.xml") -> Path:
    p = tmp_path / name
    p.write_text("<msms_pipeline_analysis/>")
    return p


def _dry_argv(params: dict, inputs: tuple[Path, ...], out: Path) -> list[str]:
    return list(dry_run(TOOL_SPECS["ptmprophet"], params, inputs, out).inner_argv)


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "ptmprophet" in TOOL_SPECS


class TestBuildCommand:
    def test_argv_starts_with_binary(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = _dry_argv(_defaults(), (pep,), tmp_path)
        assert cmd[0].endswith("PTMProphetParser")

    def test_argv_ends_with_input_then_output(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path, "interact-S.pep.xml")
        out = tmp_path / "outdir"
        out.mkdir()
        cmd = _dry_argv(_defaults(), (pep,), out)
        # The tool reads this node's own copy, never the upstream file.
        assert cmd[-2] == str(out / "interact-S.pep.xml")
        assert cmd[-1] == str(out / "interact-S.mod.pep.xml")

    def test_strips_compound_pep_xml_suffix(self, tmp_path: Path) -> None:
        """Stem must strip the compound .pep.xml — naive Path.stem would
        only drop .xml and produce `foo.pep.mod.pep.xml`."""
        pep = _make_pep(tmp_path, "foo.pep.xml")
        out = tmp_path / "outdir"
        out.mkdir()
        cmd = _dry_argv(_defaults(), (pep,), out)
        assert cmd[-1] == str(out / "foo.mod.pep.xml")

    def test_accepts_legacy_pepxml_extension(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path, "raw.pepXML")
        out = tmp_path / "outdir"
        out.mkdir()
        cmd = _dry_argv(_defaults(), (pep,), out)
        assert cmd[-1] == str(out / "raw.mod.pep.xml")

    def test_default_flags_present(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = _dry_argv(_defaults(), (pep,), tmp_path)
        assert "KEEPOLD" in cmd
        assert "STATIC" in cmd
        assert "NOSTACK" not in cmd
        assert "EM=1" in cmd
        assert "NIONS=b" in cmd
        # Default mods string is a single positional arg.
        assert any(
            ":" in token and "MINPROB" not in token and "=" not in token
            for token in cmd
            if "," in token
        )

    def test_minprob_propagates(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = _dry_argv(_defaults({"minprob": 0.7}), (pep,), tmp_path)
        assert "MINPROB=0.7" in cmd

    def test_fragppmtol_propagates(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = _dry_argv(_defaults({"fragppmtol": 20.0}), (pep,), tmp_path)
        # PTMProphet requires FRAGPPMTOL as an integer (serialized via int()).
        assert "FRAGPPMTOL=20" in cmd

    def test_nostack_opt_in(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = _dry_argv(_defaults({"nostack": True}), (pep,), tmp_path)
        assert "NOSTACK" in cmd

    def test_keepold_off(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = _dry_argv(_defaults({"keepold": False}), (pep,), tmp_path)
        assert "KEEPOLD" not in cmd

    def test_static_off_omits_flag(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = _dry_argv(_defaults({"static": False}), (pep,), tmp_path)
        assert "STATIC" not in cmd

    def test_custom_mods_passed_positionally(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = _dry_argv(_defaults({"mods": "K:114.04293,M:15.9949"}), (pep,), tmp_path)
        assert "K:114.04293,M:15.9949" in cmd

    def test_extra_cmdline_split_and_appended(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = _dry_argv(_defaults({"extra_cmdline": "NOUPDATE LABILITY"}), (pep,), tmp_path)
        assert "NOUPDATE" in cmd
        assert "LABILITY" in cmd


class TestValidateInputs:
    def test_accepts_several_pepxmls(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        other = _make_pep(tmp_path, "another.pep.xml")
        checks.validate_inputs(TOOL_SPECS["ptmprophet"], (pep, other), _defaults())

    def test_rejects_no_pepxml(self, tmp_path: Path) -> None:
        mz = tmp_path / "r.mzML"
        mz.write_text("")
        with pytest.raises(InputError, match="at least 1"):
            checks.validate_inputs(TOOL_SPECS["ptmprophet"], (mz,), _defaults())

    def test_rejects_non_pepxml(self, tmp_path: Path) -> None:
        bad = tmp_path / "x.txt"
        bad.write_text("")
        with pytest.raises(InputError, match="pep"):
            checks.validate_inputs(TOOL_SPECS["ptmprophet"], (bad,), _defaults())

    def test_passes_valid(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        checks.validate_inputs(TOOL_SPECS["ptmprophet"], (pep,), _defaults())

    def test_passes_raw_pepXML(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path, "raw.pepXML")
        checks.validate_inputs(TOOL_SPECS["ptmprophet"], (pep,), _defaults())

    def test_missing_pepxml_is_reported_before_an_unmatched_input(self, tmp_path: Path) -> None:
        bad = tmp_path / "psm.tsv"
        bad.write_text("")
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ptmprophet"], (bad,), _defaults())
        assert str(exc.value) == (
            "step 'ptmprophet' [inputs.psms.count]: ptmprophet requires at least 1 .pep.xml input, got 0"
        )

    def test_absent_pepxml_is_reported_before_an_unmatched_input(self, tmp_path: Path) -> None:
        gone = tmp_path / "gone.pep.xml"
        bad = tmp_path / "psm.tsv"
        bad.write_text("")
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ptmprophet"], (gone, bad), _defaults())
        assert str(exc.value) == f"step 'ptmprophet' [inputs.psms.exists]: pepXML does not exist: {gone}"

    def test_unmatched_input_beside_a_good_pepxml_is_refused(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path, "interact-r.pep.xml")
        pep.write_text("<msms_pipeline_analysis></msms_pipeline_analysis>\n")
        bad = tmp_path / "psm.tsv"
        bad.write_text("")
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ptmprophet"], (bad, pep), _defaults())
        assert str(exc.value) == (
            "step 'ptmprophet' [inputs.reject_unmatched]: ptmprophet extra inputs must be mzML/mzXML, got psm.tsv"
        )

    def test_cut_off_pepxml_is_reported_before_an_unmatched_input(self, tmp_path: Path) -> None:
        pep = tmp_path / "interact-r.pep.xml"
        pep.write_text("<msms_pipeline_analysis>\n")
        bad = tmp_path / "psm.tsv"
        bad.write_text("")
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ptmprophet"], (pep, bad), _defaults())
        assert str(exc.value).startswith(
            "step 'ptmprophet' [pepxml.closed]: ptmprophet: interact-r.pep.xml does not end with the closing tag"
        )


class TestTruncatedPepxml:
    """PTMProphet exits 0 on a cut-off pepXML and writes a short .mod.pep.xml;
    the product refuses it before the run, naming the missing closing tag."""

    FULL = (
        '<?xml version="1.0"?>\n<msms_pipeline_analysis date="x">\n'
        '<msms_run_summary base_name="r"><spectrum_query spectrum="a"/>\n'
        "</msms_run_summary>\n</msms_pipeline_analysis>\n"
    )

    def _validate(self, tmp_path: Path, text: str | bytes) -> None:
        pep = tmp_path / "interact-r.pep.xml"
        pep.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
        checks.validate_inputs(TOOL_SPECS["ptmprophet"], (pep,), _defaults())

    def test_a_complete_pepxml_is_accepted(self, tmp_path: Path) -> None:
        self._validate(tmp_path, self.FULL)

    @pytest.mark.parametrize("cut", [
        lambda t: t[: t.index("</msms_run_summary>")],
        lambda t: t[: t.index("<spectrum_query") + 12],
        lambda t: t[: t.index("</msms_pipeline_analysis>") + 10],
        lambda t: "",
        lambda t: t.replace("</msms_pipeline_analysis>", "<!-- </msms_pipeline_analysis> -->"),
    ])
    def test_a_cut_off_pepxml_is_refused(self, tmp_path: Path, cut) -> None:
        with pytest.raises(InputError, match="closing tag"):
            self._validate(tmp_path, cut(self.FULL))

    def test_a_cut_inside_a_multibyte_character_is_refused(self, tmp_path: Path) -> None:
        raw = self.FULL.replace('base_name="r"', 'base_name="样"').encode("utf-8")
        raw = raw[: raw.index("样".encode()) + 1]
        with pytest.raises(InputError, match="closing tag"):
            self._validate(tmp_path, raw)

    def test_a_long_file_is_judged_by_its_tail(self, tmp_path: Path) -> None:
        body = '<spectrum_query spectrum="a"/>\n' * 5000
        full = self.FULL.replace('<spectrum_query spectrum="a"/>\n', body)
        self._validate(tmp_path, full)
        with pytest.raises(InputError, match="closing tag"):
            self._validate(tmp_path, full[:-60])

    def test_crlf_and_trailing_blank_lines_are_fine(self, tmp_path: Path) -> None:
        self._validate(tmp_path, self.FULL.replace("\n", "\r\n") + "\r\n\r\n")


class TestLocalizeBaseName:
    """ptmprophet decides pepXML base_name rewriting from the base_name target, not is_symlink()."""

    @staticmethod
    def _pep_text(base_name: str) -> str:
        return (
            '<?xml version="1.0"?>\n<msms_pipeline_analysis date="x">\n'
            f'<msms_run_summary base_name="{base_name}"><spectrum_query spectrum="a"/>\n'
            "</msms_run_summary>\n</msms_pipeline_analysis>\n"
        )

    def test_localizes_regular_file_in_output_dir_whose_base_name_points_upstream(self, tmp_path: Path) -> None:
        out = tmp_path / "step"
        out.mkdir()
        pep = out / "interact-X.pep.xml"
        pep.write_text(self._pep_text("/upstream/dir/sample"), encoding="utf-8")
        assert not pep.is_symlink()
        dry_run(TOOL_SPECS["ptmprophet"], _defaults(), (pep,), out)
        assert f'base_name="{out / "sample"}"' in pep.read_text(encoding="utf-8")

    def test_localizes_hardlinked_pepxml_without_modifying_upstream(self, tmp_path: Path) -> None:
        up = tmp_path / "upstream"
        up.mkdir()
        src_pep = up / "interact-X.pep.xml"
        src_pep.write_text(self._pep_text("/upstream/sample"), encoding="utf-8")
        out = tmp_path / "step"
        out.mkdir()
        linked = out / "interact-X.pep.xml"
        os.link(src_pep, linked)
        assert not linked.is_symlink()
        dry_run(TOOL_SPECS["ptmprophet"], _defaults(), (linked,), out)
        assert f'base_name="{out / "sample"}"' in linked.read_text(encoding="utf-8")
        assert 'base_name="/upstream/sample"' in src_pep.read_text(encoding="utf-8")

    def test_localizes_readonly_regular_file_in_output_dir(self, tmp_path: Path) -> None:
        out = tmp_path / "step"
        out.mkdir()
        pep = out / "interact-X.pep.xml"
        pep.write_text(self._pep_text("/readonly/dir/sample"), encoding="utf-8")
        pep.chmod(0o444)
        orig_ino = pep.stat().st_ino
        dry_run(TOOL_SPECS["ptmprophet"], _defaults(), (pep,), out)
        assert f'base_name="{out / "sample"}"' in pep.read_text(encoding="utf-8")
        assert pep.stat().st_ino != orig_ino
        assert stat.S_IMODE(os.stat(pep).st_mode) & stat.S_IWUSR

    def test_skips_rewrite_when_base_name_already_points_to_step_dir(self, tmp_path: Path) -> None:
        out = tmp_path / "step"
        out.mkdir()
        pep = out / "interact-X.pep.xml"
        text = self._pep_text(str(out / "sample"))
        pep.write_text(text, encoding="utf-8")
        orig_ino = pep.stat().st_ino
        dry_run(TOOL_SPECS["ptmprophet"], _defaults(), (pep,), out)
        assert pep.stat().st_ino == orig_ino
        assert pep.read_text(encoding="utf-8") == text
