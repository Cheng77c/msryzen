"""Per-suite tests split from tests/service/test_facts_v2.py."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from tests.service.test_facts import _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def _perc(tmp_path: Path, rows: list[tuple[float, str]], decoy: dict | None = None) -> dict:
    head = "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\n"
    (tmp_path / "target_psms.tsv").write_text(head + "".join(
        f"s.{i}\t0\t{q}\t0.03\tK.PEP{i}.R\t{prot}\n" for i, (q, prot) in enumerate(rows)))
    conf = {"kind": "psm", "output_type": "percolator_tsv", "pattern": "target_psms.tsv",
            "q_column": "q-value", "protein_column": "proteinIds", "q_threshold": 0.01}
    if decoy is not None:
        conf["decoy"] = decoy
    spec = replace(TOOL_SPECS["percolator"], facts={"psm_fdr": conf})
    return compute_facts(spec, output_files=_outputs("percolator", tmp_path), input_paths=(),
                         params={})["psm_fdr"]

def test_a_target_with_the_tag_in_the_middle_is_not_a_decoy_under_any_declaration(tmp_path: Path) -> None:
    rows = [(0.005, "protein_rev_domain"), (0.005, "sp|P1|rev_kinase_HUMAN"), (0.005, "rev_P1")]
    p = _perc(tmp_path, rows, {"by": "prefix", "column": "proteinIds", "tag": "rev_"})
    assert (p["target"], p["decoy"], p["target_at_q"]) == (2, 1, 2)
    assert p["decoy_status"] == "present" and p["decoy_tag_source"] == "declaration"
    p = _perc(tmp_path, rows, {"by": "prefix", "column": "proteinIds", "tag": "_rev", "position": "suffix"})
    assert p["decoy"] == 0 and p["decoy_status"] == "none_found" and "fdr_estimate" not in p

def test_a_suffix_tag_is_honoured(tmp_path: Path) -> None:
    p = _perc(tmp_path, [(0.005, "P1_decoy"), (0.005, "P2"), (0.9, "P3_decoy")],
              {"by": "prefix", "column": "proteinIds", "tag": "_decoy", "position": "suffix"})
    assert (p["target"], p["decoy"], p["target_at_q"], p["decoy_at_q"]) == (1, 2, 1, 1)
    assert p["fdr_estimate"] == 1.0

def test_no_declared_tag_falls_back_to_rev_and_says_so(tmp_path: Path) -> None:
    p = _perc(tmp_path, [(0.005, "rev_P1"), (0.005, "P2")],
              {"by": "prefix", "column": "proteinIds"})
    assert p["decoy"] == 1 and p["decoy_tag_source"] == "default"

def test_undeclared_gives_no_decoy_numbers(tmp_path: Path) -> None:
    head = "PSMId\tscore\tq-value\tpeptide\tproteinIds\n"
    (tmp_path / "target_psms.tsv").write_text(head + "s.0\t0\t0.005\tK.A.R\trev_P1\n")
    spec = replace(TOOL_SPECS["percolator"], facts={"psm_fdr": {
        "kind": "psm", "output_type": "percolator_tsv", "pattern": "target_psms.tsv",
        "q_column": "q-value"}})
    p = compute_facts(spec, output_files=_outputs("percolator", tmp_path), input_paths=(),
                      params={})["psm_fdr"]
    assert p["decoy_status"] == "undeclared" and p["target_at_q"] == 1
    assert not {"decoy", "target", "fdr_estimate"} & set(p)
