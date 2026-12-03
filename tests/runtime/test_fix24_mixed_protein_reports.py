"""Batch report counts use the positive values of each sample report."""
import json

from tests.runtime.test_p4a2_origin_and_batch import _own, env  # noqa: F401
from tests.service.test_fix24_mixed_protein_reports import mixed_quant  # noqa: F401
from topdown_agent.runtime.facts_batch import write_facts_batch


async def test_batch_mixed_reports_keep_positive_sample_counts(env, mixed_quant):
    await _own(env, "quant", "quant", mixed_quant.facts, group="g")
    path = await write_facts_batch(env.store, "g", env.tmp / "out" / "g")
    fact = json.loads(path.read_text())["steps"][0]["facts"]["proteins"]
    assert (fact["distinct_proteins"], fact["in_all_reports"]) == (3, 1)
    assert set(fact["per_file"]) == set(mixed_quant.samples)
    assert fact["column"] == "Total Intensity"
    assert fact["table_level"] == "sample"
    for path in mixed_quant.samples:
        assert fact["per_file"][path]["proteins"] == 2
        assert fact["per_file"][path]["column"] == "Total Intensity"
    primary = fact["per_sample_facts"]["quant"]
    assert primary["proteins"] == 3 and primary["in_all_samples"] == 1
    assert primary["table_level"] == "combined"
    assert primary["per_file"][mixed_quant.combined]["column"] == "MaxLFQ Intensity"
