"""Gated: real LLM credential liveness probe. Real API, real cost.

Run with: RUN_CONFIG_PROBE=1 LLM_API_KEY=... pytest tests/config/test_preflight_integration.py -v -m integration
"""
from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.integration

_GATED = os.environ.get("RUN_CONFIG_PROBE") != "1" or not os.environ.get("LLM_API_KEY")
_SKIP = pytest.mark.skipif(_GATED, reason="set RUN_CONFIG_PROBE=1 and LLM_API_KEY to run")


@_SKIP
def test_real_probe_passes_with_valid_key():
    from topdown_agent.config.settings import get_settings
    from topdown_agent.config import preflight as pf

    get_settings.cache_clear()
    os.environ["LLM_PREFLIGHT_PROBE"] = "1"
    report = pf.build_report(probe=True)
    assert not report.has_fatal(), report.render()


@_SKIP
def test_real_probe_fatal_with_bad_key(monkeypatch):
    from topdown_agent.config.settings import get_settings
    from topdown_agent.config import preflight as pf

    monkeypatch.setenv("LLM_API_KEY", "sk-deliberately-invalid")
    get_settings.cache_clear()
    report = pf.build_report(probe=True)
    assert report.has_fatal()
