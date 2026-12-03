"""R1-AGENT 事实层：给模型用户所问口径的数，而不是让它从别的数里猜或抄写。

依据 R1 第 1 轮：it-add-sample r3 把 percolator 的 target_psms.tsv 行数（91，全是靶标、
q 值都大于 0.01）说成「通过 1% 筛选」；tmt-v2 r1/r3 把逐通道有值数抄错、映射错；
wrongfasta-v2 只有「159 个命中」，没有分母，也看不到库头。
"""
from __future__ import annotations

from pathlib import Path

from topdown_agent.service import checks
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

from .test_facts import _outputs

_PERC_HEAD = "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\n"


def _perc(tmp_path: Path, qs: list[float]) -> dict:
    rows = "".join(f"s.{i}\t0\t{q}\t0.03\tK.PEP{i}.R\tsp|P{i}|X_HUMAN;\n" for i, q in enumerate(qs))
    (tmp_path / "target_psms.tsv").write_text(_PERC_HEAD + rows)
    return compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                         input_paths=(), params={"only_psms": True})


def test_percolator_reports_how_many_targets_pass_q(tmp_path: Path) -> None:
    f = _perc(tmp_path, [0.5, 0.2, 0.005, 0.01, 0.02])
    assert f["facts_status"] == "ok"
    assert f["psm"]["count"] == 5 and f["psm"]["scope"] == "all_hits"
    assert f["psm_fdr"]["target_at_q"] == 2 and f["psm_fdr"]["q_threshold"] == 0.01
    assert f["psm_fdr"]["scope"] == "fdr_filtered" and f["psm_fdr"]["method"] == "percolator"


def test_percolator_all_q_above_cutoff_is_zero_not_the_row_count(tmp_path: Path) -> None:
    """it-add-sample r3 的形状：91 行、全部 q > 0.01。口径数必须是 0，不是 91。"""
    f = _perc(tmp_path, [0.037037] * 91)
    assert f["psm"]["count"] == 91
    assert f["psm_fdr"]["target_at_q"] == 0


def test_method_is_named_on_both_fdr_routes(tmp_path: Path) -> None:
    (tmp_path / "psm.tsv").write_text("Spectrum\na\n")
    (tmp_path / "peptide.tsv").write_text("Peptide\na\n")
    (tmp_path / "protein.tsv").write_text("Protein\na\n")
    f = compute_facts(TOOL_SPECS["philosopher-report"],
                      output_files=_outputs("philosopher-report", tmp_path),
                      input_paths=(), params={"only_psms": True})
    assert f["psm"]["method"] == "philosopher filter"


_ABUNDANCE = (
    "Index\tNumberPSM\tReferenceIntensity\tsample_01\tsample_02\tsample_03\n"
    "P1\t1\t10.0\t11.0\tNA\t12.0\n"
    "P2\t1\t10.0\t11.5\tNA\t\n"
    "P3\t1\t10.0\t11.5\t13.0\tnull\n")


def test_tmt_reports_nonmissing_per_channel_with_channel_names(tmp_path: Path) -> None:
    (tmp_path / "abundance_protein_MD.tsv").write_text(_ABUNDANCE)
    (tmp_path / "abundance_gene_MD.tsv").write_text(_ABUNDANCE)
    anno = tmp_path / "annotation.txt"
    anno.write_text("126\tsample_01\n127N\tsample_02\n127C\tsample_03\n")
    f = compute_facts(TOOL_SPECS["tmtintegrator"],
                      output_files=_outputs("tmtintegrator", tmp_path), input_paths=(),
                      params={"annotation_file": str(anno)})
    assert f["facts_status"] == "ok"
    ch = f["channels"]
    assert ch["rows"] == 3
    assert ch["nonmissing"] == {"126 (sample_01)": 3, "127N (sample_02)": 1, "127C (sample_03)": 1}
    assert Path(ch["file"]).name == "abundance_protein_MD.tsv"


def test_tmt_channels_without_annotation_use_sample_names(tmp_path: Path) -> None:
    (tmp_path / "abundance_protein_MD.tsv").write_text(_ABUNDANCE)
    f = compute_facts(TOOL_SPECS["tmtintegrator"],
                      output_files=_outputs("tmtintegrator", tmp_path), input_paths=(), params={"only_psms": True})
    assert f["channels"]["nonmissing"]["sample_02"] == 1


def test_tmt_table_without_the_anchor_column_gives_no_channel_fact(tmp_path: Path) -> None:
    (tmp_path / "abundance_protein_MD.tsv").write_text("Index\tx\nP1\t1\n")
    f = compute_facts(TOOL_SPECS["tmtintegrator"],
                      output_files=_outputs("tmtintegrator", tmp_path), input_paths=(), params={"only_psms": True})
    assert "channels" not in f and f["facts_status"] == "ok"


def test_database_fact_carries_record_count_and_header_examples(tmp_path: Path) -> None:
    fa = tmp_path / "db.fasta"
    fa.write_text("".join(f">ECA{i:04d} putative protein number {i} " + "x" * 120 + "\nPEPTIDE\n"
                          for i in range(5)))
    f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(), input_paths=(),
                      params={"database_path": str(fa), "decoy_prefix": "rev_"})
    assert f["database"]["records"] == 5
    heads = f["database"]["header_examples"]
    assert len(heads) == 3 and heads[0].startswith("ECA0000 putative") and all(len(h) <= 80 for h in heads)
    assert f["database"]["has_decoys"] is False


def test_msfragger_reports_how_many_spectra_it_searched(tmp_path: Path) -> None:
    mz = tmp_path / "s.mzML"
    mz.write_text(_MZML.format(n=2, body=_spec(2) + _spec(2)))
    f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(), input_paths=(str(mz),),
                      params={})
    assert f["input_spectra"]["count"] == 2


def test_no_decoy_error_is_plain_product_text_without_internal_operation_names(tmp_path: Path) -> None:
    """The text is stored as the node's failure detail and shown to the person in the
    workbench (FailureSection); the agent's wiring recipe lives in the edit_workflow
    tool description instead (see tests/agent/test_r1_agent_prompts.py)."""
    import pytest

    from topdown_agent.service.models import ParamError
    from topdown_agent.service.specs import TOOL_SPECS

    mz = tmp_path / "s.mzML"
    mz.write_text("<mzML/>")
    fa = tmp_path / "t.fasta"
    fa.write_text(">P1\nPEPTIDE\n")
    with pytest.raises(ParamError) as ei:
        checks.validate_inputs(TOOL_SPECS["msfragger-closed"], (mz,), {"database_path": str(fa)})
    msg = str(ei.value)
    assert "no decoy sequences" in msg
    assert "decoy database" in msg and "connect" in msg
    for internal in ("edit_workflow", "add_step", "bind_input", "workflow.raw", "workflow.fasta"):
        assert internal not in msg, internal


# --- fix round 1 -----------------------------------------------------------

def _perc_rows(tmp_path: Path, rows: list[tuple[float, str]]) -> dict:
    body = "".join(f"s.{i}\t0\t{q}\t0.03\tK.PEP{i}.R\t{prot}\n" for i, (q, prot) in enumerate(rows))
    (tmp_path / "target_psms.tsv").write_text(_PERC_HEAD + body)
    return compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                         input_paths=(), params={"only_psms": True})


def test_percolator_count_is_not_cut_at_200000_rows(tmp_path: Path) -> None:
    n = 200_050
    f = _perc_rows(tmp_path, [(0.005, "sp|P1|X_HUMAN")] * n)
    assert f["psm_fdr"]["rows"] == n
    assert f["psm_fdr"]["target_at_q"] == n


def _legacy_psm_facts(tmp_path: Path, rows: list[tuple[float, str]]) -> dict:
    """A toolpack-style ``psm`` fact (``protein_column``, no ``decoy:`` block) over the same table."""
    from dataclasses import replace
    body = "".join(f"s.{i}\t0\t{q}\t0.03\tK.PEP{i}.R\t{prot}\n" for i, (q, prot) in enumerate(rows))
    (tmp_path / "target_psms.tsv").write_text(_PERC_HEAD + body)
    spec = replace(TOOL_SPECS["percolator"], facts={"psm_fdr": {
        "kind": "psm", "output_type": "percolator_tsv", "pattern": "target_psms.tsv",
        "q_column": "q-value", "protein_column": "proteinIds", "q_threshold": 0.01}})
    return compute_facts(spec, output_files=_outputs("percolator", tmp_path), input_paths=(),
                         params={})


def test_target_with_rev_inside_the_protein_id_is_not_taken_for_a_decoy(tmp_path: Path) -> None:
    f = _legacy_psm_facts(tmp_path, [(0.005, "protein_rev_domain"), (0.005, "sp|P1|rev_kinase_HUMAN"),
                                     (0.005, "rev_P1"), (0.005, "rev_P1,rev_P2"),
                                     (0.005, "rev_P1,sp|P2|X_HUMAN")])
    # only the two ids that are decoys by prefix (every protein of the row) drop out
    assert f["psm_fdr"]["target_at_q"] == 3
    assert f["psm_fdr"]["decoy"] == 2 and f["psm_fdr"]["target"] == 3


def test_percolator_target_table_gives_no_decoy_numbers(tmp_path: Path) -> None:
    """target_psms.tsv holds no decoy rows by definition: `decoy: 0` read as 'the library had no
    decoys' or 'FDR is 0'. Declared `by: none`, the fact says so instead of reporting a zero."""
    f = _perc_rows(tmp_path, [(0.005, "sp|P1|X_HUMAN"), (0.5, "sp|P2|X_HUMAN")])
    p = f["psm_fdr"]
    assert p["target_at_q"] == 1 and p["rows"] == 2 and p["decoy_status"] == "not_in_product"
    assert not {"decoy", "target", "fdr_estimate", "decoy_at_q"} & set(p)


def test_percolator_table_without_q_column_is_not_reported_as_ok(tmp_path: Path) -> None:
    (tmp_path / "target_psms.tsv").write_text("PSMId\tscore\tpeptide\tproteinIds\ns.1\t0\tK.A.R\tP1\n")
    f = compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                      input_paths=(), params={"only_psms": True})
    assert "psm_fdr" not in f and f["facts_status"] != "ok"


def test_percolator_zero_byte_table_is_not_reported_as_ok(tmp_path: Path) -> None:
    (tmp_path / "target_psms.tsv").write_text("")
    f = compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                      input_paths=(), params={"only_psms": True})
    assert "psm_fdr" not in f and f["facts_status"] != "ok"


def test_percolator_header_only_table_is_a_real_zero(tmp_path: Path) -> None:
    f = _perc_rows(tmp_path, [])
    assert f["psm_fdr"]["target_at_q"] == 0 and f["facts_status"] == "ok"


_MZML = ('<mzML><run><spectrumList count="{n}">{body}</spectrumList></run></mzML>')


def _spec(level: int, order: str = "a") -> str:
    if order == "a":
        cv = f'<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{level}"/>'
    else:
        cv = f'<cvParam value="{level}" name="ms level" accession="MS:1000511" cvRef="MS"/>'
    return f'<spectrum index="0"><cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum" value=""/>{cv}</spectrum>'


def _searched(mz: Path) -> dict:
    return compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(),
                         input_paths=(str(mz),), params={})["input_spectra"]


def test_input_spectra_counts_only_ms2_in_mzml(tmp_path: Path) -> None:
    mz = tmp_path / "s.mzML"
    body = _spec(1) + _spec(2) + _spec(2, "b") + _spec(1, "b") + _spec(3)
    mz.write_text(_MZML.format(n=5, body=body))
    got = _searched(mz)
    assert got["count"] == 2 and got["ms_level"] == 2 and got["files"] == {str(mz): 2}


def test_input_spectra_counts_only_ms2_in_mzxml(tmp_path: Path) -> None:
    mz = tmp_path / "s.mzXML"
    mz.write_text('<msRun scanCount="3"><scan num="1" msLevel="1"></scan>'
                  '<scan num="2" msLevel="2"><scan num="3" msLevel="2"></scan></scan></msRun>')
    assert _searched(mz)["count"] == 2


def test_input_spectra_ms_level_scan_survives_chunk_boundaries(tmp_path: Path, monkeypatch) -> None:
    from topdown_agent.service import facts

    monkeypatch.setattr(facts, "_MS_SCAN_CHUNK", 37)
    mz = tmp_path / "s.mzML"
    mz.write_text(_MZML.format(n=40, body="".join(_spec(1 + i % 2) for i in range(40))))
    assert _searched(mz)["count"] == 20


def test_input_spectra_reads_xml_attributes_in_any_legal_spelling(tmp_path: Path) -> None:
    mzml = tmp_path / "q.mzML"
    mzml.write_text(_MZML.format(n=4, body=(
        "<spectrum><cvParam accession='MS:1000511' name='ms level' value='2'/></spectrum>"
        '<spectrum><cvParam cvRef="MS" name = "ms level" value = "2" /></spectrum>'
        "<spectrum><cvParam accession = 'MS:1000511' value\n=\n'1'/></spectrum>"
        "<spectrum><cvParam name='ms level' value='2'/></spectrum>")))
    assert _searched(mzml)["count"] == 3
    mzx = tmp_path / "q.mzXML"
    mzx.write_text("<msRun><scan num='1' msLevel='2'></scan><scan num='2' msLevel = \"2\"></scan>"
                   "<scan num='3' msLevel = '1'></scan><scan\nnum='4'\nmsLevel\n=\n'2'></scan></msRun>")
    assert _searched(mzx)["count"] == 3
