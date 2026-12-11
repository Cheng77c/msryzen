"""Per-suite tests split from tests/service/test_jvm_memory_fix1.py."""
from __future__ import annotations

import pytest

from tests.service.test_jvm_memory_fix1 import (
    GIB,
    _clean,  # noqa: F401  reason: pytest autouse fixture
    _readings,
)
from topdown_agent.service import jvm_heap, limits
from topdown_agent.service import msfragger_memory as mm
from topdown_agent.service.specs import TOOL_SPECS


def _estimate(peptides, mod):
    return mm.IndexEstimate(peptides=peptides, modified_peptides=mod, sampled_peptides=1000)

def test_msfragger_plan_survives_an_unreadable_total(monkeypatch, tmp_path):
    def boom():
        raise RuntimeError("psutil")
    monkeypatch.setattr(limits, "_usable_mem_bytes", boom)
    _readings(monkeypatch, 40)
    spec = TOOL_SPECS["msfragger-closed"]
    decl = spec.pack.meta["resources"]["jvm_heap"]
    plan = jvm_heap.evaluate_jvm_heap(decl, jvm_heap.JvmHeapInputs(tool=spec.name, params={}, inputs=()))
    assert plan.planned_mb >= 8 * 1024

def test_msfragger_minimum_comes_from_the_estimator_at_the_planned_split():
    est = _estimate(80_000_000, 400_000_000)               # one part needs ~ 40 GB with its margin
    whole = mm.plan_memory(requested_gb=None, floor_gb=16, budget_bytes=200 * GIB, estimate=est,
                           split_available=True)
    assert whole.slices == 1 and whole.min_gb == int(-(-mm.heap_needed_gb(80_000_000, 400_000_000) // 1.25))
    cut = mm.plan_memory(requested_gb=None, floor_gb=16, budget_bytes=24 * GIB, estimate=est,
                         split_available=True)
    assert cut.slices > 1 and cut.min_gb < whole.min_gb     # a split lowers what one part needs

def test_refusal_numbers_match_the_decision_boundary(monkeypatch):
    """The refusal message threshold N GB matches the pass/fail decision boundary."""
    need = limits.available_gib_for_heap(8)
    limits.require_fit("msfragger-closed", 8, need * GIB)
    with pytest.raises(limits.InsufficientMemoryError) as ei:
        limits.require_fit("msfragger-closed", 8, (need - 1) * GIB)
    assert f"约 {need} GB 以上" in str(ei.value) and "8 GB 的 Java 堆" in str(ei.value)
