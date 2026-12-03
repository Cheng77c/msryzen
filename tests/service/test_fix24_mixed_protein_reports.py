"""Combined and sample reports retain independent count sources."""
from types import SimpleNamespace

import pytest

from topdown_agent.service.claiming import claim_outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


@pytest.fixture(params=[("a", "b"), ("x", "y")], ids=["sample-first", "combined-first"])
def mixed_quant(tmp_path, request):
    names = request.param
    combined = tmp_path / "combined_protein.tsv"
    combined.write_text(
        f"Protein\tProtein ID\t{names[0]} MaxLFQ Intensity\t{names[1]} MaxLFQ Intensity\n"
        "P1\ti1\t8\t0\nP2\ti2\t3\t6\nP3\ti3\t0\t2\nP4\ti4\t0\t0\n")
    samples = []
    for name, values in zip(names, ((8, 3, 0, 0), (0, 6, 2, 0))):
        folder = tmp_path / name
        folder.mkdir()
        path = folder / "protein.tsv"
        path.write_text("Protein\tProtein ID\tTotal Intensity\n" + "".join(
            f"P{i}\ti{i}\t{value}\n" for i, value in enumerate(values, 1)))
        samples.append(str(path))
    outputs = claim_outputs(TOOL_SPECS["ionquant"], tmp_path)
    facts = compute_facts(TOOL_SPECS["ionquant"], output_files=outputs,
                          input_paths=(), params={})
    return SimpleNamespace(facts=facts, combined=str(combined), samples=samples, outputs=outputs)


def test_combined_report_remains_the_primary_count(mixed_quant):
    fact = mixed_quant.facts["proteins"]
    assert (fact["proteins"], fact["in_all_samples"]) == (3, 1)
    assert fact["file"] == mixed_quant.combined
    assert fact["column"] == "MaxLFQ Intensity"
    assert fact["table_level"] == "combined"
    assert fact["per_file"][mixed_quant.combined]["table_level"] == "combined"
    for path in mixed_quant.samples:
        record = fact["per_file"][path]
        assert record["table_level"] == "sample"
        assert record["column"] == "Total Intensity"
        assert record["proteins"] == record["in_all_samples"] == 2
    assert {p["path"] for p in fact["source"]["files"]} == set(mixed_quant.outputs)


def test_output_order_keeps_the_same_primary_source(mixed_quant):
    fact = compute_facts(TOOL_SPECS["ionquant"], output_files=tuple(reversed(mixed_quant.outputs)),
                         input_paths=(), params={})["proteins"]
    assert (fact["proteins"], fact["in_all_samples"], fact["file"]) == (3, 1, mixed_quant.combined)
    assert fact["table_level"] == "combined"
