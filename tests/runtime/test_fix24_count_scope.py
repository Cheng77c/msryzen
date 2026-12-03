"""Batch counts retain their filtering scope and individual report sources."""
import json

from tests.runtime.test_p4a2_origin_and_batch import _own, env  # noqa: F401
from topdown_agent.runtime.facts_batch import write_facts_batch


async def test_batch_keeps_zero_targets_and_q_scope_per_sample(env):
    for key, rows in (("a", 7), ("b", 9)):
        await _own(env, key, f"filter[{key}]", {"psm_fdr": {
            "rows": rows, "target_at_q": 0, "q_threshold": 0.01,
            "scope": "all_hits", "basis": "q-value <= threshold; target rows",
            "source": {"files": [f"/{key}/target_psms.tsv"]}}}, group="g")
    path = await write_facts_batch(env.store, "g", env.tmp / "out" / "g")
    fact = json.loads(path.read_text())["steps"][0]["facts"]["psm_fdr"]
    assert fact["additive"]["target_at_q"] == 0
    assert fact["q_threshold"] == 0.01 and fact["level"] == "psm"
    assert fact["per_sample_facts"]["a"]["rows"] == 7
    assert fact["per_sample_facts"]["b"]["source"]["files"] == ["/b/target_psms.tsv"]


async def test_batch_does_not_sum_filtered_counts_at_different_thresholds(env):
    for key, threshold in (("a", 0.01), ("b", 0.05)):
        await _own(env, key, f"filter[{key}]", {"psm_fdr": {
            "rows": 9, "target_at_q": 3, "q_threshold": threshold}}, group="g")
    path = await write_facts_batch(env.store, "g", env.tmp / "out" / "g")
    fact = json.loads(path.read_text())["steps"][0]["facts"]["psm_fdr"]
    assert "target_at_q" not in fact["additive"]
    assert fact["per_sample_facts"]["b"]["q_threshold"] == 0.05


async def test_quantified_protein_intersection_uses_the_sample_reports(env):
    from topdown_agent.service.facts import compute_facts
    from topdown_agent.service.specs import TOOL_SPECS

    for key, body in (("a", "P1\ti1\t8\nP2\ti2\t3\nP2\ti2\t9\nP4\ti4\t0\n"),
                      ("b", "P2\ti2\t6\nP3\ti3\t2\nP4\ti4\t0\n")):
        folder = env.tmp / key
        folder.mkdir()
        path = folder / "protein.tsv"
        path.write_text("Protein\tProtein ID\tTotal Intensity\n" + body)
        facts = compute_facts(TOOL_SPECS["ionquant"], output_files=(str(path),), input_paths=(), params={})
        await _own(env, key, f"quant[{key}]", facts, group="g")
    path = await write_facts_batch(env.store, "g", env.tmp / "out" / "g")
    fact = json.loads(path.read_text())["steps"][0]["facts"]["proteins"]
    assert fact["distinct_proteins"] == 3 and fact["in_all_reports"] == 1
    assert fact["per_sample_facts"]["a"]["proteins"] == 2
    assert fact["per_sample_facts"]["b"]["column"] == "Total Intensity"
    assert "proteins" not in fact["additive"]
