"""Per-suite tests split from tests/service/test_service.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests import _trust_doubles
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService


def _write_input_raw(path: Path) -> None:
    path.write_bytes(b"RAW")

def _msconvert_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ToolService:
    """msconvert on a program that exists and is confirmed, as on a user's Windows
    machine (§5.1 rule 1; tests/_trust_doubles.py): the preview is what is tested."""
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)
    return ToolService(ToolServiceConfig(
        binaries={"msconvert": ToolBinaryConfig(binary=_trust_doubles.STAND_IN)}))

@pytest.mark.asyncio
async def test_validate_msconvert_preserves_filter_order(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_file = tmp_path / "input.raw"
    _write_input_raw(input_file)

    svc = _msconvert_service(tmp_path, monkeypatch)
    result = await svc.validate(
        "msconvert",
        [str(input_file)],
        {"filters": ["msLevel 1-", "scanTime [0,600]"]},
    )

    assert result.valid is True
    assert result.normalized_params["filters"] == ["msLevel 1-", "scanTime [0,600]"]
    assert result.command_preview.count("--filter") == 2
    assert result.command_preview.index("msLevel 1-") < result.command_preview.index("scanTime [0,600]")

@pytest.mark.asyncio
async def test_validate_msconvert_does_not_duplicate_precision_flag(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_file = tmp_path / "input.raw"
    _write_input_raw(input_file)

    svc = _msconvert_service(tmp_path, monkeypatch)
    result = await svc.validate("msconvert", [str(input_file)], {})

    assert result.command_preview.count("--64") == 1
    assert "--32" not in result.command_preview
