"""Tests for templates/policy.yaml exact copy parity."""
from __future__ import annotations

from topdown_agent.templates.policy import UNSUPPORTED_TEMPLATE_REASONS


def test_unsupported_reasons_match_exact_single_line_copy_without_folded_spaces() -> None:
    assert UNSUPPORTED_TEMPLATE_REASONS["fp-tmt10-ubiquitination-k-tmt-plus-ubiq"] == (
        "该模板尚未在泛素富集数据上验证通过：K+114.0429 位点级定量依赖定位步骤，"
        "而上游 FragPipe 工作流不含该步骤；定位结果缺失时 TMT-Integrator 无法继续。"
        "请改用 TMT16 对应模板。"
    )
