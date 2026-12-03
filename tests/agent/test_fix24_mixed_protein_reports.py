"""Completion notices keep the primary combined protein count and its source."""
from tests.agent.test_fix_rf8 import _env, _node
from tests.service.test_fix24_mixed_protein_reports import mixed_quant  # noqa: F401


async def test_completion_keeps_combined_count_in_mixed_reports(mixed_quant):
    node = _node("ionquant", mixed_quant.facts)
    node.metadata["workflow_step_id"] = "quant"
    result = await _env([node])
    fact = result["data"]["counts"]["quant"]["proteins"]
    assert (fact["proteins"], fact["in_all_samples"]) == (3, 1)
    assert "quant: proteins=3" in result["message"]
    assert fact["table_level"] == "combined"
    assert fact["file"] == mixed_quant.combined
    assert set(fact["per_file"]) == set(mixed_quant.outputs)
