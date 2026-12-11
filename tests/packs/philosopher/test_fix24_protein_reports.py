"""Per-suite tests split from tests/service/test_fix24_protein_reports.py."""
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_report_proteins_do_not_present_the_sum_as_unique_proteins(tmp_path):
    outputs = []
    for sample, body in (("a", "P1\nP2\n"), ("b", "P2\nP3\n")):
        folder = tmp_path / sample
        folder.mkdir()
        path = folder / "protein.tsv"
        path.write_text("Protein\n" + body)
        outputs.append(str(path))
    fact = compute_facts(TOOL_SPECS["philosopher-report"], output_files=tuple(outputs),
                         input_paths=(), params={})["proteins"]
    assert {p: v["count"] for p, v in fact["per_file"].items()} == dict.fromkeys(outputs, 2)
    assert fact["distinct_proteins"] == 3 and fact["in_all_reports"] == 1
    assert fact["count"] == 4 and fact["count_unit"] == "report_rows"
    assert [s["path"] for s in fact["source"]["files"]] == outputs
