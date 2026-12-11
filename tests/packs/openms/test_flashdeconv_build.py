"""flashdeconv steps declaration: switch-gated derived outputs and list expansion.

The argv itself is pinned by the l2b-argv golden (capture_tooldefs.py check); these
tests pin the behaviours the declaration must keep: an output flag and its derived
``<stem>_*`` path appear only when a switch param is on, and a list param expands to
one flag followed by every item.
"""
from __future__ import annotations

import copy
from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS

SPEC = TOOL_SPECS["flashdeconv"]


def _params(**overrides: object) -> dict:
    params = {name: pd.default for name, pd in SPEC.param_defs.items()
              if pd.default is not None}
    params.update(overrides)
    return params


def _mzml(tmp_path: Path) -> tuple[Path, ...]:
    (tmp_path / "src").mkdir()
    mzml = tmp_path / "src" / "sample_a.mzML"
    mzml.write_text("<mzML/>")
    return (mzml,)


def _value_after(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else None


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_default_switches_emit_the_topfd_compatible_outputs_only(tmp_path: Path) -> None:
    out = tmp_path / "out"
    argv = SPEC.build_command(_params(), _mzml(tmp_path), out)
    assert _value_after(argv, "-out") == str(out / "sample_a.tsv")
    assert _value_after(argv, "-out_msalign1") == str(out / "sample_a_ms1.msalign")
    assert _value_after(argv, "-out_msalign2") == str(out / "sample_a_ms2.msalign")
    assert _value_after(argv, "-out_feature1") == str(out / "sample_a_ms1.feature")
    assert _value_after(argv, "-out_feature2") == str(out / "sample_a_ms2.feature")
    assert not {"-out_mzml", "-out_spec1", "-out_quant", "-out_annotated_mzml"} & set(argv)


@pytest.mark.parametrize(("switch", "flag", "name"), [
    ("write_deconv_mzml", "-out_mzml", "sample_a_deconv.mzML"),
    ("write_annotated_mzml", "-out_annotated_mzml", "sample_a_annotated.mzML"),
    ("write_spec3", "-out_spec3", "sample_a_spec3.tsv"),
    ("write_quant_tsv", "-out_quant", "sample_a_quant.tsv"),
])
def test_switch_on_adds_its_flag_with_the_derived_path(tmp_path: Path, switch: str, flag: str,
                                                       name: str) -> None:
    out = tmp_path / "out"
    argv = SPEC.build_command(_params(**{switch: True}), _mzml(tmp_path), out)
    assert _value_after(argv, flag) == str(out / name)


def test_switch_off_drops_a_default_output_and_its_path(tmp_path: Path) -> None:
    argv = SPEC.build_command(_params(write_msalign1=False), _mzml(tmp_path), tmp_path / "out")
    assert "-out_msalign1" not in argv
    assert not any(a.endswith("_ms1.msalign") for a in argv)


def test_list_param_expands_to_one_flag_then_every_item(tmp_path: Path) -> None:
    argv = SPEC.build_command(_params(sd_tol=["10.0", "5.0"], sd_min_cos=[]), _mzml(tmp_path),
                               tmp_path / "out")
    i = argv.index("-SD:tol")
    assert argv[i:i + 3] == ["-SD:tol", "10.0", "5.0"]
    assert "-SD:min_cos" not in argv


def test_iq_type_none_is_omitted_and_isotope_correction_is_lowercased(tmp_path: Path) -> None:
    argv = SPEC.build_command(_params(iq_type="none", iq_isotope_correction="True"), _mzml(tmp_path),
                               tmp_path / "out")
    assert "-iq:type" not in argv
    assert _value_after(argv, "-iq:isotope_correction") == "true"


def test_build_writes_nothing_and_leaves_params_untouched(tmp_path: Path) -> None:
    params = _params(sd_tol=["10.0"], write_deconv_mzml=True)
    before = copy.deepcopy(params)
    inputs = _mzml(tmp_path)
    tree = _tree(tmp_path)
    SPEC.build_command(params, inputs, tmp_path / "out")
    assert params == before
    assert _tree(tmp_path) == tree
    assert not (tmp_path / "out").exists()


def test_negative_ion_mode_charges_accepted_by_normalize_and_draft_validation(tmp_path: Path) -> None:
    from topdown_agent.runtime.draft_manager import _validate_params
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.service import ToolService

    neg = {"fd_use_rna_averagine": True, "sd_min_charge": -1, "sd_max_charge": -50}
    normalized, errors = ToolService(ToolServiceConfig())._normalize_params(SPEC, neg)
    assert errors == []
    assert normalized["sd_min_charge"] == -1
    assert normalized["sd_max_charge"] == -50
    _validate_params("flashdeconv", neg)
    argv = SPEC.build_command(_params(**neg), _mzml(tmp_path), tmp_path / "out")
    assert _value_after(argv, "-SD:min_charge") == "-1"
    assert _value_after(argv, "-SD:max_charge") == "-50"

