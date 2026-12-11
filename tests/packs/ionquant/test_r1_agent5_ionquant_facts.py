"""IonQuant's facts say how many proteins were quantified and in how many samples (R1-AGENT5).

tpl-lfq-v2 (A100 dev run, template route): the run's quant facts held only
`ions.count` (156 — the combined table and both per-sample tables added up) and
nothing at protein level. The agent never opened combined_protein.tsv and wrote
"82 proteins, 0 in both samples" for two copies of one run whose table has 41
proteins with a value in both columns.
"""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

HEAD = ["Protein", "Protein ID", "Combined Spectral Count", "sampleA Spectral Count",
        "sampleB Spectral Count", "sampleA Intensity", "sampleB Intensity",
        "sampleA MaxLFQ Intensity", "sampleB MaxLFQ Intensity"]


def _run(tmp_path: Path, rows: list[list[str]], head: list[str] = HEAD) -> dict:
    out = tmp_path / "out"
    out.mkdir()
    (out / "combined_protein.tsv").write_text("\n".join("\t".join(r) for r in [head, *rows]) + "\n")
    (out / "combined_ion.tsv").write_text("Peptide\nAAA\n")
    return compute_facts(TOOL_SPECS["ionquant"], output_files=_outputs("ionquant", out),
                         input_paths=(), params={})


def test_samples_with_a_value_and_the_proteins_that_have_one_in_every_sample(tmp_path: Path) -> None:
    rows = [["P1", "i1", "5", "3", "2", "10", "20", "11", "21"],
            ["P2", "i2", "4", "4", "0", "30", "0", "31", "0"],
            ["P3", "i3", "1", "0", "1", "0", "5", "0", "6"],
            ["P4", "i4", "6", "3", "3", "7", "8", "7", "8"]]
    p = _run(tmp_path, rows)["proteins"]
    assert p["proteins"] == 4
    assert p["column"] == "MaxLFQ Intensity"
    assert p["nonzero"] == {"sampleA": 3, "sampleB": 3}
    assert p["in_all_samples"] == 2


def test_plain_intensity_when_there_is_no_maxlfq_column(tmp_path: Path) -> None:
    head = [h for h in HEAD if "MaxLFQ" not in h]
    rows = [["P1", "i1", "5", "3", "2", "10", "20"], ["P2", "i2", "4", "4", "0", "30", "0"]]
    p = _run(tmp_path, rows, head)["proteins"]
    assert p["column"] == "Intensity" and p["nonzero"] == {"sampleA": 2, "sampleB": 1}
    assert p["in_all_samples"] == 1


def test_two_copies_of_one_run_share_every_protein(tmp_path: Path) -> None:
    rows = [[f"P{i}", f"i{i}", "2", "1", "1", "9", "9", "9", "9"] for i in range(41)]
    p = _run(tmp_path, rows)["proteins"]
    assert p["proteins"] == 41 and p["in_all_samples"] == 41


def test_no_protein_table_no_protein_fact(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "combined_ion.tsv").write_text("Peptide\nAAA\n")
    f = compute_facts(TOOL_SPECS["ionquant"], output_files=_outputs("ionquant", out), input_paths=(), params={})
    assert "proteins" not in f and f["ions"]["count"] == 1


def test_all_zero_rows_and_repeated_protein_keys_are_not_counted_twice(tmp_path: Path) -> None:
    rows = [["P1", "i1", "5", "3", "2", "10", "20", "11", "21"],
            ["P1", "i1", "5", "3", "2", "10", "20", "11", "21"],       # the same protein again
            ["P1", "i1", "1", "0", "1", "0", "0", "0", "6"],           # and a row that adds nothing new
            ["P2", "i2", "0", "0", "0", "0", "0", "0", "0"],           # not quantified in any sample
            ["P3", "i3", "4", "4", "0", "30", "0", "31", "0"]]
    p = _run(tmp_path, rows)["proteins"]
    assert p["proteins"] == 2 and p["nonzero"] == {"sampleA": 2, "sampleB": 1} and p["in_all_samples"] == 1


def test_the_fact_says_what_it_counts_and_which_column(tmp_path: Path) -> None:
    p = _run(tmp_path, [["P1", "i1", "5", "3", "2", "10", "20", "11", "21"]])["proteins"]
    assert "distinct" in p["basis"] and "upstream-filtered" in p["basis"] and "all-zero" in p["basis"]
    assert p["column"] == "MaxLFQ Intensity"


def test_the_two_columns_can_disagree_and_the_fact_names_the_one_it_read(tmp_path: Path) -> None:
    """MaxLFQ is 0 where plain Intensity is not: the count follows the named column, so a check
    against the table has to use the same one."""
    rows = [["P1", "i1", "5", "3", "2", "10", "20", "11", "21"],
            ["P2", "i2", "4", "4", "2", "30", "40", "0", "41"]]
    p = _run(tmp_path, rows)["proteins"]
    assert (p["column"], p["nonzero"], p["in_all_samples"]) == ("MaxLFQ Intensity", {"sampleA": 1, "sampleB": 2}, 1)
    (tmp_path / "plain").mkdir()
    plain = _run(tmp_path / "plain", [r[:7] for r in rows], HEAD[:7])["proteins"]
    assert plain["column"] == "Intensity" and plain["in_all_samples"] == 2
