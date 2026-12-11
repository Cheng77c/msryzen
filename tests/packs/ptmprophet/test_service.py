"""Per-suite tests split from tests/service/test_service.py."""
from __future__ import annotations

from topdown_agent.service.service import ToolService


def test_normalize_params_materializes_real_spec_defaults(repo_tool_service: ToolService) -> None:
    """Production command construction relies on this normalization contract."""
    from topdown_agent.service.specs import TOOL_SPECS

    params, errors = repo_tool_service._normalize_params(TOOL_SPECS["ptmprophet"], {})

    assert errors == []
    assert params["keepold"] is True
    assert params["static"] is True
    assert params["nostack"] is False
    assert params["fragppmtol"] == 10.0
    assert params["threads"] == 4
