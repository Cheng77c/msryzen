"""Completion counts name the cut and keep different workflow steps separate."""
from tests.agent.test_fix_rf8 import _env, _node


async def test_completion_reports_zero_at_q_instead_of_all_rows():
    nodes = []
    for step, rows in (("left", 7), ("right", 9)):
        node = _node("percolator", {"psm_fdr": {
            "rows": rows, "target_at_q": 0, "q_threshold": 0.01,
            "scope": "all_hits", "source": {"files": [f"/{step}/target_psms.tsv"]}}})
        node.metadata["workflow_step_id"] = step
        nodes.append(node)
    result = await _env(nodes)
    counts = result["data"]["counts"]
    assert counts["left"]["psm_fdr"]["target_at_q"] == 0
    assert counts["right"]["psm_fdr"]["rows"] == 9
    assert counts["left"]["psm_fdr"]["q_threshold"] == 0.01
    assert counts["left"]["psm_fdr"]["level"] == "psm"
    assert "q<=0.01" in result["message"] and "target_at_q=0" in result["message"]


async def test_long_report_sources_leave_room_for_both_filtered_summaries():
    nodes = []
    paths = {}
    for sample in ("a", "b"):
        path = "/" + "report-source/" * 25 + sample + "/protein.tsv"
        paths[sample] = path
        quant = _node("ionquant", {"proteins": {
            "proteins": 41, "distinct_proteins": 41, "in_all_reports": 41,
            "column": "Total Intensity", "count_unit": "report_rows",
            "per_file": {path: {"proteins": 41}}, "source": {"files": [path]}}})
        quant.metadata["workflow_step_id"] = f"quant[{sample}]"
        nodes.append(quant)
    for sample in ("a", "b"):
        filtered = _node("percolator", {"psm_fdr": {
            "rows": 113, "target_at_q": 0, "q_threshold": 0.01, "scope": "all_hits"}})
        filtered.metadata["workflow_step_id"] = f"filter[{sample}]"
        nodes.append(filtered)
    result = await _env(nodes)
    for sample, path in paths.items():
        assert result["data"]["counts"][f"quant[{sample}]"]["proteins"]["per_file"][path]["proteins"] == 41
        assert f"filter[{sample}]: psm_fdr=target_at_q=0 (q<=0.01, level=psm; rows=113)" in result["message"]
