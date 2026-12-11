"""Declarative tests for toppic: steps build_command, input_rules, param_rules, and no hooks.py."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from topdown_agent.service import checks
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.packs import fields
from topdown_agent.service.specs import TOOL_SPECS

SPEC = TOOL_SPECS["toppic"]
_MSALIGN_BODY = "BEGIN IONS\nID=0\nEND IONS\n"
_FASTA_BODY = ">sp|P1\nACDE\n"
_FEATURE_BODY = "File_name\tID\nst.mzML\t0\n"


def _msalign(path: Path, first_line: str = "#TopFD 1.0", body: str = _MSALIGN_BODY) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{first_line}\n{body}" if first_line else body, encoding="utf-8")
    return path


def _fasta(path: Path, body: str = _FASTA_BODY) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def _feature(path: Path, body: str = _FEATURE_BODY) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def _build(params: dict[str, Any], msalign: Path, out: Path) -> list[str]:
    fasta = msalign.parent / "db.fasta"
    return SPEC.build_command({"binary_path": "toppic", **params}, (fasta, msalign), out)


@pytest.mark.parametrize(
    ("first_line", "extra_line", "forced"),
    [
        ("#FLASHDeconv generated msalign file", "", True),
        ("#TopFD 1.0", "", False),
        ("#TopFD 1.0", "#comment mentioning FLASHDeconv\n", False),
    ],
)
def test_flashdeconv_first_line_only_forces_x_and_updates_params(
    first_line: str, extra_line: str, forced: bool, tmp_path: Path,
) -> None:
    msalign = _msalign(tmp_path / "run_ms2.msalign", first_line, extra_line + _MSALIGN_BODY)
    fasta = _fasta(tmp_path / "db.fasta")
    params: dict[str, Any] = {"binary_path": "toppic", "no_topfd_feature": False}
    cmd = SPEC.build_command(params, (fasta, msalign), tmp_path / "out")
    assert ("-x" in cmd) is forced
    assert params["no_topfd_feature"] is forced


@pytest.mark.parametrize(("value", "written"), [(15.0, "15"), (15.5, "15.5"), (10, "10"), ("5", "5")])
def test_whole_number_float_is_written_without_trailing_zero(
    value: object, written: str, tmp_path: Path,
) -> None:
    cmd = _build({"mass_error_tolerance": value}, tmp_path / "run.msalign", tmp_path)
    assert cmd[1:3] == ["-e", written]


@pytest.mark.parametrize(("value", "expected"), [(None, []), ("", []), (0, ["-s", "0"])])
def test_none_and_empty_string_are_unset_but_zero_is_kept(
    value: object, expected: list[str], tmp_path: Path,
) -> None:
    cmd = _build({"num_shift": value}, tmp_path / "run.msalign", tmp_path)
    assert cmd[1:-2] == expected


def test_extra_cmdline_precedes_the_two_positionals(tmp_path: Path) -> None:
    cmd = _build({"decoy": True, "combined_file_name": "all", "extra_cmdline": "--x 1"}, tmp_path / "run.msalign",
                 tmp_path)
    assert cmd[1:] == [
        "-t", "FDR", "-v", "0.01", "-T", "FDR", "-V", "0.01",
        "-d", "-c", "all", "--x", "1", "db.fasta", "run.msalign",
    ]


def test_inputs_staged_in_output_dir_are_bare_names_others_keep_their_paths(tmp_path: Path) -> None:
    up = tmp_path / "up"
    fasta, msalign = up / "db.fasta", tmp_path / "out" / "run.msalign"
    cmd = SPEC.build_command({}, (msalign, fasta), tmp_path / "out")
    assert cmd == ["toppic", str(fasta), "run.msalign"]


def test_validate_inputs_accepts_fas_suffix(tmp_path: Path) -> None:
    ms = _msalign(tmp_path / "in" / "st_ms2.msalign")
    _feature(tmp_path / "in" / "st_ms2.feature")
    fa = _fasta(tmp_path / "in" / "db.FAS")
    checks.validate_inputs(SPEC, (ms, fa), {})


def _expect_refusal(
    exc_cls: type[Exception],
    inputs: tuple[Path, ...],
    params: dict[str, Any],
    expected_message: str,
) -> None:
    with pytest.raises(exc_cls) as exc:
        checks.validate_inputs(SPEC, inputs, params)
    assert str(exc.value) == expected_message


def test_validate_inputs_exact_cardinality_and_role_refusals(tmp_path: Path) -> None:
    d = tmp_path / "in"
    ms = _msalign(d / "st_ms2.msalign")
    ms2 = _msalign(d / "b.msalign")
    fa = _fasta(d / "db.fasta")
    fa2 = _fasta(d / "db2.fasta")
    fab = _fasta(d / "b.fa")
    feat = _feature(d / "st_ms2.feature")
    feat2 = _feature(d / "b.feature")
    txt = d / "x.txt"
    txt.write_text("x\n", encoding="utf-8")

    _expect_refusal(
        InputError, (ms,), {},
        f"step 'toppic' [inputs.count]: toppic requires 2 or 3 inputs (msalign, fasta[, feature]); "
        f"received: [{ms} (role=spectra)]",
    )
    _expect_refusal(
        InputError, (ms, fa, feat, txt), {},
        f"step 'toppic' [inputs.count]: toppic requires 2 or 3 inputs (msalign, fasta[, feature]); "
        f"received: [{ms} (role=spectra), {fa} (role=database), {feat} (role=feature), {txt} (role=unknown)]",
    )
    _expect_refusal(
        InputError, (fa, fa2), {},
        f"step 'toppic' [inputs.groups.spectra]: toppic requires exactly one .msalign input; "
        f"received: [{fa} (role=database), {fa2} (role=database)]",
    )
    _expect_refusal(
        InputError, (ms, ms2, fa), {},
        f"step 'toppic' [inputs.groups.spectra]: toppic requires exactly one .msalign input; "
        f"received: [{ms} (role=spectra), {ms2} (role=spectra), {fa} (role=database)]",
    )
    _expect_refusal(
        InputError, (ms, feat), {},
        f"step 'toppic' [inputs.groups.database]: toppic requires exactly one FASTA input; "
        f"received: [{ms} (role=spectra), {feat} (role=feature)]",
    )
    _expect_refusal(
        InputError, (ms, fa, fab), {},
        f"step 'toppic' [inputs.groups.database]: toppic requires exactly one FASTA input; "
        f"received: [{ms} (role=spectra), {fa} (role=database), {fab} (role=database)]",
    )
    _expect_refusal(
        InputError, (feat, feat2), {},
        f"step 'toppic' [inputs.groups.spectra]: toppic requires exactly one .msalign input; "
        f"received: [{feat} (role=feature), {feat2} (role=feature)]",
    )
    _expect_refusal(
        InputError, (ms, feat, feat2), {},
        f"step 'toppic' [inputs.groups.database]: toppic requires exactly one FASTA input; "
        f"received: [{ms} (role=spectra), {feat} (role=feature), {feat2} (role=feature)]",
    )


def test_validate_inputs_exact_content_and_feature_refusals(tmp_path: Path) -> None:
    d = tmp_path / "in"
    ms = _msalign(d / "st_ms2.msalign")
    _feature(d / "st_ms2.feature")
    fa = _fasta(d / "db.fasta")

    missing_ms = d / "missing.msalign"
    empty_ms = d / "empty.msalign"
    empty_ms.write_text("", encoding="utf-8")
    noblock_ms = _msalign(d / "noblock.msalign", "#header only", "")
    missing_fa = d / "missing.fasta"
    not_fa = _fasta(d / "not.fasta", "no header here\n")
    missing_feat = d / "none.feature"
    no_sib_ms = _msalign(tmp_path / "nosib" / "st_ms2.msalign")

    _expect_refusal(
        InputError, (missing_ms, fa), {},
        f"step 'toppic' [inputs.spectra.exists]: msalign input validation failed: {missing_ms} does not exist",
    )
    _expect_refusal(
        InputError, (empty_ms, fa), {},
        f"step 'toppic' [inputs.spectra.exists]: msalign input validation failed: {empty_ms} is empty",
    )
    _expect_refusal(
        InputError, (noblock_ms, fa), {},
        "step 'toppic' [msalign.ion_blocks]: "
        "msalign file does not contain any BEGIN IONS / END IONS blocks",
    )
    _expect_refusal(
        InputError, (ms, missing_fa), {},
        f"step 'toppic' [inputs.database.exists]: FASTA input validation failed: {missing_fa} does not exist",
    )
    _expect_refusal(
        InputError, (ms, not_fa), {},
        "step 'toppic' [fasta.header]: FASTA input does not look like FASTA: not.fasta",
    )
    _expect_refusal(
        InputError, (ms, fa, missing_feat), {},
        f"step 'toppic' [inputs.feature.exists]: TopPIC feature file not found: {missing_feat}",
    )
    _expect_refusal(
        InputError, (no_sib_ms, fa), {},
        f"step 'toppic' [sibling_files.spectra]: TopPIC requires a TopFD feature file; "
        f"expected near msalign: {no_sib_ms.with_suffix('.feature')}",
    )


def test_validate_inputs_exact_ptm_and_constraint_refusals(tmp_path: Path) -> None:
    d = tmp_path / "in"
    ms = _msalign(d / "st_ms2.msalign")
    _feature(d / "st_ms2.feature")
    fa = _fasta(d / "db.fasta")
    nope = tmp_path / "mods" / "nope.txt"
    bad_ptm = tmp_path / "mods" / "bad.txt"
    bad_ptm.parent.mkdir(parents=True)
    bad_ptm.write_text("Phospho,79.97,STY\n", encoding="utf-8")
    bad_fixed = tmp_path / "mods" / "bad_fixed.txt"
    bad_fixed.write_text("x,y,z,w,v\n", encoding="utf-8")

    _expect_refusal(
        ParamError, (ms, fa), {"fixed_mod": "none"},
        "step 'toppic' [ptm_params.fixed_mod.exists]: TopPIC fixed_mod must be C57, C58 or an existing "
        "modification file, got 'none'; leave fixed_mod unset for no fixed modification",
    )
    _expect_refusal(
        ParamError, (ms, fa), {"fixed_mod": "0"},
        "step 'toppic' [ptm_params.fixed_mod.exists]: TopPIC fixed_mod must be C57, C58 or an existing "
        "modification file, got '0'; leave fixed_mod unset for no fixed modification",
    )
    _expect_refusal(
        ParamError, (ms, fa), {"variable_ptm_file_name": str(nope)},
        f"step 'toppic' [ptm_params.variable_ptm_file_name.exists]: TopPIC variable_ptm_file_name not found: {nope}",
    )
    _expect_refusal(
        ParamError, (ms, fa), {"mod_file_name": str(nope)},
        f"step 'toppic' [ptm_params.mod_file_name.exists]: TopPIC mod_file_name not found: {nope}",
    )
    _expect_refusal(
        ParamError, (ms, fa), {"variable_ptm_file_name": str(bad_ptm)},
        "step 'toppic' [ptm_params.variable_ptm_file_name.format]: TopPIC variable_ptm_file_name: "
        "文件 bad.txt 第 1 行：共 3 列，应为 5 列；每行应为 name,mass,residues,position,unimod_id"
        "（名称,质量,残基,位置,unimod 编号），位置取 any/N-term/C-term（实际：Phospho,79.97,STY）",
    )
    _expect_refusal(
        ParamError, (ms, fa), {"fixed_mod": str(bad_fixed)},
        "step 'toppic' [ptm_params.fixed_mod.format]: TopPIC fixed_mod: "
        "文件 bad_fixed.txt 第 1 行：位置不是 any/N-term/C-term；每行应为 name,mass,residues,position,unimod_id"
        "（名称,质量,残基,位置,unimod 编号），位置取 any/N-term/C-term（实际：x,y,z,w,v）",
    )
    _expect_refusal(
        ParamError, (ms, fa), {"lookup_table": True, "mass_error_tolerance": 7.0},
        "step 'toppic' [LOOKUP_TABLE_TOLERANCE]: TopPIC lookup_table=true requires mass_error_tolerance ∈ "
        "{5, 10, 15} ppm; got 7.0. Either pick one of those values, or set lookup_table=false to use the "
        "default GF-based E-value computation.",
    )
    _expect_refusal(
        ParamError, (ms, fa), {"decoy": True, "spectrum_cutoff_value": 1.0},
        "step 'toppic' [INVALID_FDR_CUTOFF]: TopPIC spectrum_cutoff_value=1.0 with spectrum_cutoff_type=FDR "
        "must be a fraction strictly between 0 and 1: write 1% FDR as 0.01, 5% as 0.05 (1 would be 100% FDR)",
    )
    _expect_refusal(
        ParamError, (ms, fa), {"decoy": True, "extra_cmdline": "-V 1.5"},
        "step 'toppic' [INVALID_FDR_CUTOFF]: TopPIC proteoform_cutoff_value=1.5 with "
        "proteoform_cutoff_type=FDR must be a fraction strictly between 0 and 1: write 1% FDR as 0.01, "
        "5% as 0.05 (1 would be 100% FDR)",
    )


def test_toppic_declares_no_python_hooks() -> None:
    assert SPEC.pack is not None
    assert not SPEC.pack.meta.get("hooks")
    assert not (SPEC.pack.tool_dir / "hooks.py").exists()


def test_toppic_preflight_referenced_params_is_minimal() -> None:
    assert SPEC.pack is not None
    assert fields.preflight_referenced_params(SPEC.pack.meta) == {"msalign_preflight_blocks"}


def test_flashdeconv_marker_only_on_line_two_still_requires_sibling_feature(tmp_path: Path) -> None:
    """Both validate_inputs and build_command sniff FLASHDeconv on the first line only."""
    d = tmp_path / "in"
    ms_line2 = _msalign(d / "line2_ms2.msalign", "#TopFD 1.0", "#FLASHDeconv generated msalign file\n" + _MSALIGN_BODY)
    fa = _fasta(d / "db.fasta")
    _expect_refusal(
        InputError, (ms_line2, fa), {},
        f"step 'toppic' [sibling_files.spectra]: TopPIC requires a TopFD feature file; "
        f"expected near msalign: {ms_line2.with_suffix('.feature')}",
    )
    cmd = SPEC.build_command({"binary_path": "toppic"}, (fa, ms_line2), tmp_path / "out")
    assert "-x" not in cmd

    ms_line1 = _msalign(d / "line1_ms2.msalign", "#FLASHDeconv generated msalign file", _MSALIGN_BODY)
    checks.validate_inputs(SPEC, (ms_line1, fa), {})
    cmd_fd = SPEC.build_command({"binary_path": "toppic"}, (fa, ms_line1), tmp_path / "out")
    assert "-x" in cmd_fd


@pytest.mark.parametrize(
    ("overrides", "expected_flags"),
    [
        ({"spectrum_cutoff_type": ""}, ["-t", "FDR", "-v", "0.01", "-T", "FDR", "-V", "0.01", "-d"]),
        (
            {
                "spectrum_cutoff_type": "",
                "spectrum_cutoff_value": "",
                "proteoform_cutoff_type": "",
                "proteoform_cutoff_value": "",
            },
            ["-t", "FDR", "-v", "0.01", "-T", "FDR", "-V", "0.01", "-d"],
        ),
        (
            {"spectrum_cutoff_type": "EVALUE", "spectrum_cutoff_value": ""},
            ["-t", "EVALUE", "-T", "FDR", "-V", "0.01", "-d"],
        ),
    ],
)
def test_decoy_with_empty_string_cutoff_derives_both_type_and_value(
    overrides: dict[str, Any], expected_flags: list[str], tmp_path: Path,
) -> None:
    ms = _msalign(tmp_path / "run.msalign")
    fa = _fasta(tmp_path / "db.fasta")
    params: dict[str, Any] = {"binary_path": "toppic", "decoy": True, **overrides}
    cmd = SPEC.build_command(params, (fa, ms), tmp_path)
    assert cmd[1:-2] == expected_flags
