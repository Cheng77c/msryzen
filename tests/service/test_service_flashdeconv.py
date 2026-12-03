"""Unit tests for the FLASHDeconv ToolSpec wiring (build_command, validate, parse).

Mirrors the topfd test structure so the two deconvolvers stay symmetrical.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS


def _write_minimal_mzml(path: Path) -> None:
    path.write_text("<?xml version='1.0'?><mzML><spectrumList count='1'/></mzML>")


# ── Spec / catalog sanity ──────────────────────────────────────────────────────


def test_flashdeconv_spec_registered() -> None:
    from topdown_agent.service.specs import TOOL_SPECS

    assert "flashdeconv" in TOOL_SPECS
    assert TOOL_SPECS["flashdeconv"] is TOOL_SPECS["flashdeconv"]
    assert TOOL_SPECS["flashdeconv"].supported_input_extensions == (".mzML",)
    # OpenMS C++ iostream block-buffers stdout over a pipe; PTY capture is
    # required for live Logs-panel output during the run.
    assert TOOL_SPECS["flashdeconv"].tty_output is True


def test_flashdeconv_param_defaults_match_doc() -> None:
    # Top-level I/O toggles default ON for TopFD-compatible drop-in
    for key in ("write_msalign1", "write_msalign2", "write_feature1", "write_feature2"):
        assert TOOL_SPECS["flashdeconv"].param_defs[key].default is True
    # Optional outputs default OFF
    for key in ("write_spec1", "write_spec2", "write_deconv_mzml", "write_quant_tsv"):
        assert TOOL_SPECS["flashdeconv"].param_defs[key].default is False


# ── validate_inputs ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_validate_flashdeconv_rejects_missing_input(tmp_path: Path, repo_tool_service: ToolService) -> None:
    result = await repo_tool_service.validate("flashdeconv", [str(tmp_path / "missing.mzML")], {})
    assert result.valid is False
    assert any(err.field.startswith("input_files") for err in result.errors)


@pytest.mark.asyncio
async def test_validate_flashdeconv_rejects_wrong_extension(tmp_path: Path, repo_tool_service: ToolService) -> None:
    bad = tmp_path / "input.raw"
    bad.write_bytes(b"RAW")
    result = await repo_tool_service.validate("flashdeconv", [str(bad)], {})
    assert result.valid is False
    assert any("only accepts .mzML" in err.message for err in result.errors)


@pytest.mark.asyncio
async def test_validate_flashdeconv_rejects_extra_inputs(tmp_path: Path, repo_tool_service: ToolService) -> None:
    a, b = tmp_path / "a.mzML", tmp_path / "b.mzML"
    _write_minimal_mzml(a)
    _write_minimal_mzml(b)
    result = await repo_tool_service.validate("flashdeconv", [str(a), str(b)], {})
    assert result.valid is False
    assert any("exactly one input file" in err.message for err in result.errors)


async def test_validate_flashdeconv_rejects_min_snr_below_its_range(
        tmp_path: Path, repo_tool_service: ToolService) -> None:
    # FLASHDeconv 3.5 exits at once on min_snr < 0.25; this used to pass
    # validation and fail the run 0.2 s in.
    a = tmp_path / "a.mzML"
    _write_minimal_mzml(a)
    bad = await repo_tool_service.validate("flashdeconv", [str(a)], {"sd_min_snr": ["0.0", "0.0"]})
    assert bad.valid is False
    assert any("sd_min_snr[0]" in err.message and "0.25" in err.message for err in bad.errors)
    ok = await repo_tool_service.validate("flashdeconv", [str(a)], {"sd_min_snr": ["0.25", "0.5"]})
    # Only the range check is under test: whether the FLASHDeconv binary is
    # installed (and confirmed) on this machine is not, so other errors may stand.
    assert not any("sd_min_snr" in err.message for err in ok.errors), ok.errors


# ── build_command ──────────────────────────────────────────────────────────────


def _build(params: dict, input_name: str = "sample.mzML", output_dir: str = "/out") -> list[str]:
    runtime = dict(params)
    runtime.setdefault("binary_path", "/usr/bin/FLASHDeconv")
    runtime.setdefault("run_id", "test")
    return TOOL_SPECS["flashdeconv"].build_command(runtime, (Path(input_name),), Path(output_dir))


def test_build_command_emits_mandatory_io() -> None:
    cmd = _build({})
    assert cmd[0] == "/usr/bin/FLASHDeconv"
    assert "-in" in cmd and cmd[cmd.index("-in") + 1] == "sample.mzML"
    assert "-out" in cmd and cmd[cmd.index("-out") + 1] == str(Path("/out/sample.tsv"))


def test_build_command_includes_topfd_compatible_outputs_by_default() -> None:
    cmd = _build({"write_msalign1": True, "write_msalign2": True, "write_feature1": True, "write_feature2": True})
    assert "-out_msalign1" in cmd and str(Path("/out/sample_ms1.msalign")) in cmd
    assert "-out_msalign2" in cmd and str(Path("/out/sample_ms2.msalign")) in cmd
    assert "-out_feature1" in cmd and str(Path("/out/sample_ms1.feature")) in cmd
    assert "-out_feature2" in cmd and str(Path("/out/sample_ms2.feature")) in cmd


def test_build_command_optional_outputs_off_by_default() -> None:
    cmd = _build({})
    for flag in ("-out_spec1", "-out_spec2", "-out_mzml", "-out_annotated_mzml", "-out_quant"):
        assert flag not in cmd


def test_build_command_optional_outputs_when_enabled() -> None:
    cmd = _build({"write_spec1": True, "write_deconv_mzml": True, "write_quant_tsv": True})
    assert "-out_spec1" in cmd and str(Path("/out/sample_spec1.tsv")) in cmd
    assert "-out_mzml" in cmd and str(Path("/out/sample_deconv.mzML")) in cmd
    assert "-out_quant" in cmd and str(Path("/out/sample_quant.tsv")) in cmd


def test_build_command_passes_threads() -> None:
    cmd = _build({"threads": 8})
    assert "-threads" in cmd and cmd[cmd.index("-threads") + 1] == "8"


def test_build_command_emits_fd_prefix_flags() -> None:
    cmd = _build({"fd_report_fdr": True, "fd_use_rna_averagine": True, "fd_merging_method": 2})
    assert "-FD:report_FDR" in cmd
    assert "-FD:use_RNA_averagine" in cmd
    assert "-FD:merging_method" in cmd and cmd[cmd.index("-FD:merging_method") + 1] == "2"


def test_build_command_emits_sd_list_params_with_spaces() -> None:
    cmd = _build({"sd_tol": ["10.0", "5.0"], "sd_min_snr": ["0.5", "0.6"]})
    tol_idx = cmd.index("-SD:tol")
    assert cmd[tol_idx + 1] == "10.0"
    assert cmd[tol_idx + 2] == "5.0"
    snr_idx = cmd.index("-SD:min_snr")
    assert cmd[snr_idx + 1] == "0.5"
    assert cmd[snr_idx + 2] == "0.6"


def test_build_command_omits_iq_type_when_none() -> None:
    cmd = _build({"iq_type": "none"})
    assert "-iq:type" not in cmd


def test_build_command_emits_iq_type_when_chosen() -> None:
    cmd = _build({"iq_type": "tmt10plex", "iq_isotope_correction": "true"})
    assert "-iq:type" in cmd and cmd[cmd.index("-iq:type") + 1] == "tmt10plex"
    assert "-iq:isotope_correction" in cmd and cmd[cmd.index("-iq:isotope_correction") + 1] == "true"


def test_build_command_emits_range_filters_only_when_set() -> None:
    cmd_no = _build({})
    for flag in ("-min_mz", "-max_mz", "-min_rt", "-max_rt", "-max_ms_level"):
        assert flag not in cmd_no
    cmd_yes = _build({"min_mz": 200.0, "max_mz": 2000.0, "max_ms_level": 2})
    assert "-min_mz" in cmd_yes and "-max_mz" in cmd_yes and "-max_ms_level" in cmd_yes


# ── parse_progress ─────────────────────────────────────────────────────────────


def test_parse_progress_matches_percent_lines() -> None:
    p = checks.parse_progress(TOOL_SPECS["flashdeconv"], "  42.30 % ", {}, "2026-04-20T00:00:00", 1.0)
    assert p is not None and p.percent == 42.30
    p_done = checks.parse_progress(TOOL_SPECS["flashdeconv"], "99.36 %               ", {}, "2026-04-20T00:00:00", 1.0)
    assert p_done is not None and p_done.percent == 99.36


def test_parse_progress_ignores_non_progress_lines() -> None:
    for line in (
        "Processing : st_1.mzML",
        "Filtering low peaks in spectra ... Done",
        "So far, FLASHDeconv found 55391 masses",
        "",
    ):
        assert checks.parse_progress(TOOL_SPECS["flashdeconv"], line, {}, "x", 0.0) is None


# ── output validation ─────────────────────────────────────────────────────────


