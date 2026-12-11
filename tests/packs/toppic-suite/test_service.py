"""Per-suite tests split from tests/service/test_service.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.service import ToolService


def test_unknown_param_error_lists_valid_keys(repo_tool_service: ToolService) -> None:
    # An unknown param key must surface the tool's valid keys so the model can
    # self-correct in one round-trip instead of re-calling describe_tool.
    from topdown_agent.service.specs import TOOL_SPECS

    _, errors = repo_tool_service._normalize_params(TOOL_SPECS["topfd"], {"max_charge": 30, "bogus_key": 1})
    unknown = [e for e in errors if e.code == "UNKNOWN_PARAM"]
    assert unknown, "expected an UNKNOWN_PARAM error"
    assert unknown[0].field == "bogus_key"
    assert "Valid params for topfd:" in unknown[0].message
    assert "max_charge" in unknown[0].message  # a real key is listed

def test_unknown_param_error_omits_hint_when_nothing_is_close(repo_tool_service: ToolService) -> None:
    from topdown_agent.service.specs import TOOL_SPECS

    _, errors = repo_tool_service._normalize_params(TOOL_SPECS["topfd"], {"zzzzzzzz": 1})
    assert "Did you mean" not in errors[0].message

@pytest.mark.asyncio
async def test_validate_topfd_rejects_missing_input(tmp_path: Path, repo_tool_service: ToolService) -> None:
    result = await repo_tool_service.validate("topfd", [str(tmp_path / "missing.mzML")], {})

    assert result.valid is False
    assert any(error.field == "input_files" for error in result.errors)

@pytest.mark.asyncio
async def test_validate_toppic_rejects_missing_inputs(tmp_path: Path, repo_tool_service: ToolService) -> None:
    result = await repo_tool_service.validate(
        "toppic",
        [str(tmp_path / "missing.msalign"), str(tmp_path / "missing.fasta")],
        {},
    )

    assert result.valid is False
    assert any(
        error.field == "input_files" or error.field.startswith("FASTA") or error.field.startswith("msalign")
        for error in result.errors
    )

@pytest.mark.asyncio
async def test_validate_toppic_rejects_extra_inputs(tmp_path: Path, repo_tool_service: ToolService) -> None:
    fasta = tmp_path / "input.fasta"
    msalign = tmp_path / "input.msalign"
    feature = tmp_path / "input.feature"
    extra = tmp_path / "extra.msalign"
    fasta.write_text(">protein\nAAA\n")
    msalign.write_text("BEGIN IONS\nEND IONS\n")
    feature.write_text("feature\n")
    extra.write_text("BEGIN IONS\nEND IONS\n")

    # 4 inputs exceeds the allowed maximum of 3
    result = await repo_tool_service.validate("toppic", [str(msalign), str(fasta), str(feature), str(extra)], {})

    assert result.valid is False
    assert any(error.field == "input_files" for error in result.errors)

@pytest.mark.asyncio
async def test_validate_toppic_requires_feature_file_when_enabled(
        tmp_path: Path, repo_tool_service: ToolService) -> None:
    fasta = tmp_path / "input.fasta"
    msalign = tmp_path / "input.msalign"
    fasta.write_text(">protein\nAAA\n")
    msalign.write_text("BEGIN IONS\nEND IONS\n")

    # inputs[0]=msalign, inputs[1]=fasta — no feature file provided, no_topfd_feature not set
    result = await repo_tool_service.validate("toppic", [str(msalign), str(fasta)], {})

    assert result.valid is False
    assert any("TopFD feature file" in error.message for error in result.errors)
