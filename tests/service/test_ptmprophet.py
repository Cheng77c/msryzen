"""PTMProphet (TPP binary) — argv composition and output naming.

PTMProphet uses a legacy KEY=value flag syntax with positional `<mods>`
slot, plus mandatory input/output pepXML paths at the end. Output is
named `<stem>.mod.pep.xml` per the binary's convention. The spec slots
between the validator (peptideprophet/percolator-to-pepxml) and
philosopher-report in PTM-localization workflows.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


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


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "ptmprophet" in TOOL_SPECS


class TestBuildCommand:
    def test_argv_starts_with_binary(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), (pep,), tmp_path)
        assert cmd[0].endswith("PTMProphetParser")

    def test_argv_ends_with_input_then_output(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path, "interact-S.pep.xml")
        out = tmp_path / "outdir"; out.mkdir()
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), (pep,), out)
        # P0-2: the tool reads this node's own copy, never the upstream file.
        assert cmd[-2] == str(out / "interact-S.pep.xml")
        assert cmd[-1] == str(out / "interact-S.mod.pep.xml")

    def test_strips_compound_pep_xml_suffix(self, tmp_path: Path) -> None:
        """Stem must strip the compound .pep.xml — naive Path.stem would
        only drop .xml and produce `foo.pep.mod.pep.xml`."""
        pep = _make_pep(tmp_path, "foo.pep.xml")
        out = tmp_path / "outdir"; out.mkdir()
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), (pep,), out)
        assert cmd[-1] == str(out / "foo.mod.pep.xml")

    def test_accepts_legacy_pepxml_extension(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path, "raw.pepXML")
        out = tmp_path / "outdir"; out.mkdir()
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), (pep,), out)
        assert cmd[-1] == str(out / "raw.mod.pep.xml")

    def test_default_flags_present(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), (pep,), tmp_path)
        assert "KEEPOLD" in cmd
        assert "STATIC" in cmd
        assert "NOSTACK" not in cmd
        assert "EM=1" in cmd
        assert "NIONS=b" in cmd
        # Default mods string is a single positional arg.
        assert any(":" in token and "MINPROB" not in token and "=" not in token
                   for token in cmd if "," in token)

    def test_minprob_propagates(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = TOOL_SPECS["ptmprophet"].build_command(
            _defaults({"minprob": 0.7}), (pep,), tmp_path,
        )
        assert "MINPROB=0.7" in cmd

    def test_fragppmtol_propagates(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = TOOL_SPECS["ptmprophet"].build_command(
            _defaults({"fragppmtol": 20.0}), (pep,), tmp_path,
        )
        # PTMProphet requires FRAGPPMTOL as an integer (serialized via int())
        assert "FRAGPPMTOL=20" in cmd

    def test_nostack_opt_in(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = TOOL_SPECS["ptmprophet"].build_command(
            _defaults({"nostack": True}), (pep,), tmp_path,
        )
        assert "NOSTACK" in cmd

    def test_keepold_off(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = TOOL_SPECS["ptmprophet"].build_command(
            _defaults({"keepold": False}), (pep,), tmp_path,
        )
        assert "KEEPOLD" not in cmd

    def test_static_off_omits_flag(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = TOOL_SPECS["ptmprophet"].build_command(
            _defaults({"static": False}), (pep,), tmp_path,
        )
        assert "STATIC" not in cmd

    def test_custom_mods_passed_positionally(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = TOOL_SPECS["ptmprophet"].build_command(
            _defaults({"mods": "K:114.04293,M:15.9949"}), (pep,), tmp_path,
        )
        assert "K:114.04293,M:15.9949" in cmd

    def test_extra_cmdline_split_and_appended(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        cmd = TOOL_SPECS["ptmprophet"].build_command(
            _defaults({"extra_cmdline": "NOUPDATE LABILITY"}),
            (pep,), tmp_path,
        )
        assert "NOUPDATE" in cmd
        assert "LABILITY" in cmd


class TestValidateInputs:
    def test_accepts_several_pepxmls(self, tmp_path: Path) -> None:
        # Used to demand exactly one, which rejected every top-N>1 DIA
        # localization outright. FragPipe localizes each rank — see
        # tests/service/test_ptmprophet_multirank_fanout.py.
        pep = _make_pep(tmp_path)
        other = _make_pep(tmp_path, "another.pep.xml")
        checks.validate_inputs(TOOL_SPECS["ptmprophet"], (pep, other), _defaults())

    def test_rejects_no_pepxml(self, tmp_path: Path) -> None:
        mz = tmp_path / "r.mzML"; mz.write_text("")
        with pytest.raises(InputError, match="at least 1"):
            checks.validate_inputs(TOOL_SPECS["ptmprophet"], (mz,), _defaults())

    def test_rejects_non_pepxml(self, tmp_path: Path) -> None:
        bad = tmp_path / "x.txt"; bad.write_text("")
        with pytest.raises(InputError, match="pep"):
            checks.validate_inputs(TOOL_SPECS["ptmprophet"], (bad,), _defaults())

    def test_passes_valid(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path)
        checks.validate_inputs(TOOL_SPECS["ptmprophet"], (pep,), _defaults())

    def test_passes_raw_pepXML(self, tmp_path: Path) -> None:
        pep = _make_pep(tmp_path, "raw.pepXML")
        checks.validate_inputs(TOOL_SPECS["ptmprophet"], (pep,), _defaults())




class TestTruncatedPepxml:
    """WINFIX-G3B: PTMProphet exits 0 on a cut-off pepXML and writes a short
    .mod.pep.xml, so the run used to be judged completed (L1 expected_failure).
    The product refuses it before the run, naming the missing closing tag."""

    FULL = ('<?xml version="1.0"?>\n<msms_pipeline_analysis date="x">\n'
            '<msms_run_summary base_name="r"><spectrum_query spectrum="a"/>\n'
            '</msms_run_summary>\n</msms_pipeline_analysis>\n')

    def _validate(self, tmp_path: Path, text: str | bytes) -> None:
        pep = tmp_path / "interact-r.pep.xml"
        pep.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
        checks.validate_inputs(TOOL_SPECS["ptmprophet"], (pep,), _defaults())

    def test_a_complete_pepxml_is_accepted(self, tmp_path: Path) -> None:
        self._validate(tmp_path, self.FULL)

    @pytest.mark.parametrize("cut", [
        lambda t: t[: t.index("</msms_run_summary>")],          # between elements
        lambda t: t[: t.index("<spectrum_query") + 12],         # inside a tag
        lambda t: t[: t.index("</msms_pipeline_analysis>") + 10],  # inside the closing tag
        lambda t: "",                                           # empty
        lambda t: t.replace("</msms_pipeline_analysis>", "<!-- </msms_pipeline_analysis> -->"),
    ])
    def test_a_cut_off_pepxml_is_refused(self, tmp_path: Path, cut) -> None:
        with pytest.raises(InputError, match="closing tag"):
            self._validate(tmp_path, cut(self.FULL))

    def test_a_cut_inside_a_multibyte_character_is_refused(self, tmp_path: Path) -> None:
        raw = (self.FULL.replace('base_name="r"', 'base_name="样"')).encode("utf-8")
        raw = raw[: raw.index("样".encode("utf-8")) + 1]
        with pytest.raises(InputError, match="closing tag"):
            self._validate(tmp_path, raw)

    def test_a_long_file_is_judged_by_its_tail(self, tmp_path: Path) -> None:
        body = '<spectrum_query spectrum="a"/>\n' * 5000
        full = self.FULL.replace("<spectrum_query spectrum=\"a\"/>\n", body)
        self._validate(tmp_path, full)
        with pytest.raises(InputError, match="closing tag"):
            self._validate(tmp_path, full[: -60])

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
        TOOL_SPECS["ptmprophet"].build_command(_defaults(), (pep,), out)
        assert f'base_name="{out / "sample"}"' in pep.read_text(encoding="utf-8")

    def test_localizes_hardlinked_pepxml_without_modifying_upstream(self, tmp_path: Path) -> None:
        import os

        up = tmp_path / "upstream"
        up.mkdir()
        src_pep = up / "interact-X.pep.xml"
        src_pep.write_text(self._pep_text("/upstream/sample"), encoding="utf-8")
        out = tmp_path / "step"
        out.mkdir()
        linked = out / "interact-X.pep.xml"
        os.link(src_pep, linked)
        assert not linked.is_symlink()
        TOOL_SPECS["ptmprophet"].build_command(_defaults(), (linked,), out)
        assert f'base_name="{out / "sample"}"' in linked.read_text(encoding="utf-8")
        assert 'base_name="/upstream/sample"' in src_pep.read_text(encoding="utf-8")

    def test_localizes_readonly_regular_file_in_output_dir(self, tmp_path: Path) -> None:
        import os
        import stat

        out = tmp_path / "step"
        out.mkdir()
        pep = out / "interact-X.pep.xml"
        pep.write_text(self._pep_text("/readonly/dir/sample"), encoding="utf-8")
        pep.chmod(0o444)
        orig_ino = pep.stat().st_ino
        TOOL_SPECS["ptmprophet"].build_command(_defaults(), (pep,), out)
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
        TOOL_SPECS["ptmprophet"].build_command(_defaults(), (pep,), out)
        assert pep.stat().st_ino == orig_ino
        assert pep.read_text(encoding="utf-8") == text
