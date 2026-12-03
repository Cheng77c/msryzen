"""easypqp — DIA-NN spectral library generation from MSFragger DDA results.

Two-phase wrapper: per-mzML `easypqp convert` followed by `easypqp library`
on the consolidated pickles + Philosopher psm.tsv. The spec chains both
phases into one step plan (stepplan) so the JobManager observes one run.

Inputs are positional and heterogeneous:
  inputs[0]    = interact-*.pep.xml (peptideprophet output)
  inputs[1..N] = mzML / mzXML
  inputs[-1]   = psm.tsv (philosopher-report output)
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service._plans import assert_no_shell, chain
from topdown_agent.service import stepplan
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["easypqp"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_inputs(tmp_path: Path, n_mzml: int = 2) -> tuple[Path, ...]:
    pep = tmp_path / "interact-stub.pep.xml"
    pep.write_text("<msms_pipeline_analysis/>")
    mzmls = []
    for i in range(n_mzml):
        m = tmp_path / f"run{i}.mzML"
        m.write_text("<mzML/>")
        mzmls.append(m)
    psm = tmp_path / "psm.tsv"
    psm.write_text("PSMId\tPeptide\n")
    return (pep, *mzmls, psm)


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "easypqp" in TOOL_SPECS


class TestBuildCommand:
    def test_returns_a_step_plan(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path)
        out = tmp_path / "out"
        cmd = TOOL_SPECS["easypqp"].build_command(_defaults(), inputs, out)
        assert_no_shell(cmd)
        assert "easypqp convert" in chain(cmd)
        assert "easypqp library" in chain(cmd)

    def test_convert_runs_per_mzml(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path, n_mzml=3)
        out = tmp_path / "out"
        cmd = TOOL_SPECS["easypqp"].build_command(_defaults(), inputs, out)
        # 3 mzML inputs → 3 `easypqp convert` invocations
        assert chain(cmd).count("easypqp convert") == 3

    def test_pepxml_path_in_every_convert(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path, n_mzml=2)
        out = tmp_path / "out"
        cmd = TOOL_SPECS["easypqp"].build_command(_defaults(), inputs, out)
        # Every convert step gets the same pepXML.
        assert chain(cmd).count(str(inputs[0])) == 2

    def test_library_consumes_psmtsv(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path)
        out = tmp_path / "out"
        cmd = TOOL_SPECS["easypqp"].build_command(_defaults(), inputs, out)
        assert f"--psmtsv {inputs[-1]}" in chain(cmd)

    def test_output_library_tsv_path(self, tmp_path: Path) -> None:
        # library.tsv is written by the FragPipe export that closes the chain,
        # not by `easypqp library` — see tests/service/test_easypqp_lib_export.py.
        inputs = _make_inputs(tmp_path)
        out = tmp_path / "out"
        cmd = TOOL_SPECS["easypqp"].build_command(_defaults(), inputs, out)
        assert f"--out {out / 'easypqp_lib_openswath.tsv'}" in chain(cmd)
        assert str(out / "library.tsv") not in chain(cmd)

    def test_fragment_types_serialized(self, tmp_path: Path) -> None:
        import shlex
        inputs = _make_inputs(tmp_path)
        out = tmp_path / "out"
        cmd = TOOL_SPECS["easypqp"].build_command(
            _defaults({"fragment_types": ("c", "z")}), inputs, out
        )
        # cmd is ["bash","-c","<chained shlex-quoted stages>"]; split it back.
        # easypqp's --fragment_types is a PythonLiteralOption → Python list repr.
        args = shlex.split(chain(cmd))
        assert args[args.index("--fragment_types") + 1] == "['c', 'z']"

    def test_fragment_charges_serialized(self, tmp_path: Path) -> None:
        import shlex
        inputs = _make_inputs(tmp_path)
        out = tmp_path / "out"
        cmd = TOOL_SPECS["easypqp"].build_command(
            _defaults({"fragment_charges": ("1", "2")}), inputs, out
        )
        args = shlex.split(chain(cmd))  # PythonLiteralOption → int list repr
        assert args[args.index("--fragment_charges") + 1] == "[1, 2]"

    def test_lowess_fractions_propagate(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path)
        out = tmp_path / "out"
        cmd = TOOL_SPECS["easypqp"].build_command(
            _defaults({"rt_lowess_fraction": 0.1, "im_lowess_fraction": 0.2}),
            inputs, out,
        )
        assert "--rt_lowess_fraction 0.1" in chain(cmd)
        assert "--im_lowess_fraction 0.2" in chain(cmd)

    def test_specific_losses_toggle(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path)
        out = tmp_path / "out"
        on = TOOL_SPECS["easypqp"].build_command(
            _defaults({"enable_specific_losses": True}), inputs, out
        )
        off = TOOL_SPECS["easypqp"].build_command(
            _defaults({"enable_specific_losses": False}), inputs, out
        )
        assert "--enable_specific_losses" in chain(on)
        assert "--no-enable_specific_losses" in chain(off)

    def test_diannpqp_toggle(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path)
        out = tmp_path / "out"
        cmd_on = TOOL_SPECS["easypqp"].build_command(
            _defaults({"diannpqp": True}), inputs, out
        )
        cmd_off = TOOL_SPECS["easypqp"].build_command(_defaults(), inputs, out)
        assert "--diannpqp" in chain(cmd_on)
        assert "--no-diann-pqp" in chain(cmd_off)

    def test_pickle_dir_created_in_chain(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path)
        out = tmp_path / "out"
        cmd = TOOL_SPECS["easypqp"].build_command(_defaults(), inputs, out)
        # no `mkdir.exe` on Windows: the directory is made in-process, by the plan
        assert stepplan.MakeDir(str(out / "pickles")) in cmd.steps
        assert "mkdir" not in chain(cmd)

    def test_perform_calibrations_propagate(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path)
        out = tmp_path / "out"
        cmd = TOOL_SPECS["easypqp"].build_command(
            _defaults({
                "perform_rt_calibration": False,
                "perform_im_calibration": False,
            }),
            inputs, out,
        )
        assert "--perform_rt_calibration False" in chain(cmd)
        assert "--perform_im_calibration False" in chain(cmd)


class TestValidateInputs:
    def test_rejects_short_bundle(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="pep.xml"):
            checks.validate_inputs(TOOL_SPECS["easypqp"], (), _defaults())

    def test_rejects_two_inputs(self, tmp_path: Path) -> None:
        pep = tmp_path / "interact.pep.xml"; pep.write_text("x")
        mz = tmp_path / "x.mzML"; mz.write_text("x")
        with pytest.raises(InputError):
            checks.validate_inputs(TOOL_SPECS["easypqp"], (pep, mz), _defaults())

    def test_rejects_pepxml_not_interact(self, tmp_path: Path) -> None:
        bad = tmp_path / "search.pin"; bad.write_text("h\n")
        mz = tmp_path / "x.mzML"; mz.write_text("<mzML/>")
        psm = tmp_path / "psm.tsv"; psm.write_text("h\n")
        with pytest.raises(InputError, match="pep.xml"):
            checks.validate_inputs(TOOL_SPECS["easypqp"], (bad, mz, psm), _defaults())

    def test_rejects_last_not_tsv(self, tmp_path: Path) -> None:
        pep = tmp_path / "interact.pep.xml"; pep.write_text("x")
        mz = tmp_path / "x.mzML"; mz.write_text("<mzML/>")
        bad = tmp_path / "wrong.csv"; bad.write_text("h\n")
        with pytest.raises(InputError, match="psm.tsv"):
            checks.validate_inputs(TOOL_SPECS["easypqp"], (pep, mz, bad), _defaults())

    def test_rejects_non_mzml_middle(self, tmp_path: Path) -> None:
        pep = tmp_path / "interact.pep.xml"; pep.write_text("x")
        bad = tmp_path / "x.raw"; bad.write_text("\x00")
        psm = tmp_path / "psm.tsv"; psm.write_text("h\n")
        with pytest.raises(InputError, match="mzML"):
            checks.validate_inputs(TOOL_SPECS["easypqp"], (pep, bad, psm), _defaults())

    def test_passes(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["easypqp"], inputs, _defaults())

    def test_passes_multi_mzml(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path, n_mzml=5)
        checks.validate_inputs(TOOL_SPECS["easypqp"], inputs, _defaults())


class TestEnableUnannotated:
    """FragPipe's SpecLibGen wrapper (gen_con_spec_lib.py:535/552) appends
    ``--enable_unannotated`` unconditionally — the flag exists in no .workflow
    file, so a workflow-driven migration never sets it. Emitting
    ``--no-enable_unannotated`` makes easypqp abort on any delta mass it cannot
    map to UniMod (chemical-probe labels, glycans): "Could not annotate site".
    """

    def test_on_by_default(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path)
        cmd = TOOL_SPECS["easypqp"].build_command(_defaults(), inputs, tmp_path / "out")
        assert "--enable_unannotated" in chain(cmd)
        assert "--no-enable_unannotated" not in chain(cmd)

    def test_can_still_be_turned_off(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path)
        cmd = TOOL_SPECS["easypqp"].build_command(
            _defaults({"enable_unannotated": False}), inputs, tmp_path / "out"
        )
        assert "--no-enable_unannotated" in chain(cmd)


class TestConvertPsmSubcommand:
    """`speclibgen.convert-psm=true` workflows (all glyco DIA ones) go through
    `easypqp convertpsm`, which reads psm.tsv instead of pepXML. `--labile_mods`
    and `--max_glycan_q` exist ONLY on that subcommand."""

    def _psm_cmd(self, tmp_path: Path, overrides: dict | None = None) -> str:
        base = {"convert_from_psm": True}
        base.update(overrides or {})
        inputs = _make_inputs(tmp_path, n_mzml=1)
        return chain(TOOL_SPECS["easypqp"].build_command(
            _defaults(base), inputs, tmp_path / "out"
        ))

    def test_uses_convertpsm(self, tmp_path: Path) -> None:
        chain_ = self._psm_cmd(tmp_path)
        assert "easypqp convertpsm" in chain_
        assert "easypqp convert " not in chain_

    def test_feeds_psm_tsv_not_pepxml(self, tmp_path: Path) -> None:
        import shlex
        inputs = _make_inputs(tmp_path, n_mzml=1)
        chain_ = chain(TOOL_SPECS["easypqp"].build_command(
            _defaults({"convert_from_psm": True}), inputs, tmp_path / "out"
        ))
        args = shlex.split(chain_)
        assert "--pepxml" not in args
        assert args[args.index("--psm") + 1] == str(inputs[-1])

    def test_emits_decoy_prefix(self, tmp_path: Path) -> None:
        # gen_con_spec_lib.py:126 keys the subcommand off `--decoy_prefix`;
        # easypqp itself needs it to flag decoy rows in psm.tsv.
        assert "--decoy_prefix rev_" in self._psm_cmd(tmp_path)

    def test_labile_mods_and_glycan_q(self, tmp_path: Path) -> None:
        chain_ = self._psm_cmd(
            tmp_path, {"labile_mods": "nglyc+", "max_glycan_q": 0.01}
        )
        assert "--labile_mods nglyc+" in chain_
        assert "--max_glycan_q 0.01" in chain_

    def test_labile_mods_omitted_when_empty(self, tmp_path: Path) -> None:
        assert "--labile_mods" not in self._psm_cmd(tmp_path)

    def test_rejects_unknown_labile_mods(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import ParamError
        with pytest.raises(ParamError, match="labile_mods"):
            self._psm_cmd(tmp_path, {"labile_mods": "sialic"})

    def test_glyco_flags_absent_from_pepxml_path(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path, n_mzml=1)
        chain_ = chain(TOOL_SPECS["easypqp"].build_command(
            _defaults({"labile_mods": "oglyc", "max_glycan_q": 0.5}),
            inputs, tmp_path / "out",
        ))
        assert "--labile_mods" not in chain_
        assert "--max_glycan_q" not in chain_
        assert "--decoy_prefix" not in chain_

    def test_library_stage_unchanged(self, tmp_path: Path) -> None:
        inputs = _make_inputs(tmp_path, n_mzml=1)
        chain_ = self._psm_cmd(tmp_path)
        assert f"--psmtsv {inputs[-1]}" in chain_

    def test_inputs_valid_without_pepxml(self, tmp_path: Path) -> None:
        mz = tmp_path / "run.mzML"; mz.write_text("<mzML/>")
        psm = tmp_path / "psm.tsv"; psm.write_text("h\n")
        checks.validate_inputs(TOOL_SPECS["easypqp"], (mz, psm), _defaults({"convert_from_psm": True}))

    def test_inputs_still_need_psm_tsv(self, tmp_path: Path) -> None:
        mz = tmp_path / "run.mzML"; mz.write_text("<mzML/>")
        with pytest.raises(InputError, match="psm.tsv"):
            checks.validate_inputs(TOOL_SPECS["easypqp"], (mz,), _defaults({"convert_from_psm": True}))

    def test_builds_without_pepxml_input(self, tmp_path: Path) -> None:
        mz = tmp_path / "run.mzML"; mz.write_text("<mzML/>")
        psm = tmp_path / "psm.tsv"; psm.write_text("h\n")
        chain_ = chain(TOOL_SPECS["easypqp"].build_command(
            _defaults({"convert_from_psm": True}), (mz, psm), tmp_path / "out"
        ))
        assert "easypqp convertpsm" in chain_
