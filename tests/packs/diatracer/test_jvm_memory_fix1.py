"""Per-suite tests split from tests/service/test_jvm_memory_fix1.py."""
from __future__ import annotations

import pytest

from tests.service.test_jvm_memory_fix1 import (
    GIB,
    TOTAL,
    _clean,  # noqa: F401  reason: pytest autouse fixture
    _readings,
)
from topdown_agent.service import limits, specs


def test_explicit_ram_gb_below_the_minimum_is_refused(monkeypatch):
    _readings(monkeypatch, 5)
    with pytest.raises(limits.InsufficientMemoryError):
        specs._jvm_ram({"ram_gb": 40}, 16, "diatracer")

def test_unset_ram_gb_is_not_recorded_as_requested(monkeypatch):
    _readings(monkeypatch, 20)
    params: dict = {}
    specs._jvm_ram(params.get("ram_gb"), 16, "diatracer")
    assert params == {} and limits.take_decision().requested_gb is None

def test_tools_without_an_estimator_keep_half_of_the_declared_floor():
    assert limits.size_heap(16, tool="diatracer", available_bytes=30 * GIB, total_mem_bytes=TOTAL).min_gb == 8
