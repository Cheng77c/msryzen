"""Shared fixtures for tests/service."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import limits
from topdown_agent.service.service import ToolService

REPO_TOOL_SERVICE_TOML = Path(__file__).resolve().parents[2] / "tool_service.toml"


@pytest.fixture
def repo_tool_service() -> ToolService:
    """ToolService configured from the repository's template tool_service.toml."""
    return ToolService.from_config_file(REPO_TOOL_SERVICE_TOML)


@pytest.fixture
def roomy_host_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixed memory reading for tests asserting a concrete ``-Xmx``.

    Since DEC-089 every JVM heap is cut to the memory free at build time, so an
    explicit ``ram_gb: 32`` came out as ``-Xmx31G`` on a busy host. Pin the live
    reading (free memory and heap leases held by other runs) so the result does
    not depend on the machine the tests run on.
    """
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 256 * 1024**3)
    monkeypatch.setattr(limits, "_leased_bytes", lambda: 0)
