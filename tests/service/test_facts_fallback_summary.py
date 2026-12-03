"""Fix 2 red/green tests: fallback structured artifact record counting in facts."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import facts as facts_mod


def _fake_spec(*outputs: tuple[str, str], facts: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        name="generic-tool",
        facts=facts if facts is not None else {},
        outputs=tuple(
            SimpleNamespace(pattern=pat, type=typ, required=True)
            for pat, typ in outputs
        ),
        inputs=(),
        param_defs={},
        hook=lambda _name: None,
    )


def test_zero_record_tsv_and_pepxml_flagged_in_output_summary(tmp_path: Path) -> None:
    tsv = tmp_path / "hits.tsv"
    tsv.write_text("id\tscore\n", encoding="utf-8")
    pep = tmp_path / "hits.pep.xml"
    pep.write_text(
        "<msms_pipeline_analysis><msms_run_summary>"
        "<spectrum_query index='1'/><spectrum_query index='2'/>"
        "</msms_run_summary></msms_pipeline_analysis>\n",
        encoding="utf-8",
    )
    spec = _fake_spec(("*.tsv", "psm_tsv"), ("*.pep.xml", "pepxml"))
    got = facts_mod.compute_facts(
        spec,
        output_files=(str(tsv), str(pep)),
        input_paths=(),
        params={},
    )
    assert got["facts_status"] == "ok"
    summary = got["output_summary"]
    assert summary["has_zero_records"] is True
    assert summary["all_zero_records"] is True
    assert summary["total_records"] == 0
    assert "artifact exists but has 0 records" in summary["status_note"]
    assert set(summary["zero_record_files"]) == {str(tsv), str(pep)}
    by_path = {entry["path"]: entry for entry in summary["files"]}
    assert by_path[str(tsv)]["records"] == 0 and by_path[str(tsv)]["counted"] is True
    assert by_path[str(pep)]["records"] == 0 and by_path[str(pep)]["queries"] == 2


def test_nonzero_counts_for_table_pepxml_mzid_and_protxml(tmp_path: Path) -> None:
    tsv = tmp_path / "res.tsv"
    tsv.write_text("col1\tcol2\na\t1\nb\t2\n\n", encoding="utf-8")
    pep = tmp_path / "res.pep.xml"
    pep.write_text(
        "<msms_run_summary>"
        "<spectrum_query index='1'><search_result><search_hit hit_rank='1'/></search_result></spectrum_query>"
        "<spectrum_query index='2'><search_result><search_hit hit_rank='1'/><search_hit hit_rank='2'/></search_result></spectrum_query>"
        "</msms_run_summary>",
        encoding="utf-8",
    )
    mzid = tmp_path / "res.mzid"
    mzid.write_text(
        "<MzIdentML><DataCollection><AnalysisData><SpectrumIdentificationList>"
        "<SpectrumIdentificationResult id='1'>"
        "<SpectrumIdentificationItem id='a'/><SpectrumIdentificationItem id='b'/>"
        "</SpectrumIdentificationResult>"
        "</SpectrumIdentificationList></AnalysisData></DataCollection></MzIdentML>",
        encoding="utf-8",
    )
    prot = tmp_path / "res.prot.xml"
    prot.write_text(
        "<protein_summary><protein_group group_number='1'>"
        "<protein protein_name='P1'/><protein protein_name='P2'/>"
        "</protein_group></protein_summary>",
        encoding="utf-8",
    )
    spec = _fake_spec(
        ("*.tsv", "tsv"),
        ("*.pep.xml", "pepxml"),
        ("*.mzid", "mzid"),
        ("*.prot.xml", "protxml"),
    )
    got = facts_mod.compute_facts(
        spec,
        output_files=(str(tsv), str(pep), str(mzid), str(prot)),
        input_paths=(),
        params={},
    )
    summary = got["output_summary"]
    assert summary["has_zero_records"] is False
    assert summary["total_records"] == 9
    by_path = {entry["path"]: entry["records"] for entry in summary["files"]}
    assert by_path[str(tsv)] == 2
    assert by_path[str(pep)] == 3
    assert by_path[str(mzid)] == 2
    assert by_path[str(prot)] == 2
    assert summary["coverage"]["mode"] == "stream"
    assert summary["coverage"]["complete"] is True
    assert summary["basis"]
    assert len(summary["source"]["files"]) == 4


def test_empty_mzid_and_protxml_with_wrapper_tags_report_zero(tmp_path: Path) -> None:
    mzid = tmp_path / "empty.mzid"
    mzid.write_text(
        "<MzIdentML><DataCollection><AnalysisData>"
        "<SpectrumIdentificationList id='empty'/>"
        "</AnalysisData></DataCollection></MzIdentML>",
        encoding="utf-8",
    )
    prot = tmp_path / "empty.prot.xml"
    prot.write_text(
        "<protein_summary><protein_group group_number='1'/></protein_summary>",
        encoding="utf-8",
    )
    spec = _fake_spec(("*.mzid", "mzid"), ("*.prot.xml", "protxml"))
    got = facts_mod.compute_facts(
        spec,
        output_files=(str(mzid), str(prot)),
        input_paths=(),
        params={},
    )
    summary = got["output_summary"]
    assert summary["has_zero_records"] is True
    assert summary["total_records"] == 0
    assert "artifact exists but has 0 records" in summary["status_note"]


def test_size_and_time_limits_mark_uncounted_without_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    big = tmp_path / "big.tsv"
    big.write_text("a\tb\n1\t2\n3\t4\n", encoding="utf-8")
    spec = _fake_spec(("*.tsv", "tsv"))

    monkeypatch.setattr(facts_mod, "FALLBACK_MAX_BYTES", 5)
    got_size = facts_mod.compute_facts(spec, output_files=(str(big),), input_paths=(), params={})
    assert got_size["facts_status"] == "ok"
    summary_size = got_size["output_summary"]
    assert summary_size["files"][0]["counted"] is False
    assert summary_size["files"][0]["records"] is None
    assert summary_size["files"][0]["uncounted_reason"] == "size_limit"
    assert summary_size["has_zero_records"] is False
    assert summary_size["coverage"]["complete"] is False

    monkeypatch.setattr(facts_mod, "FALLBACK_MAX_BYTES", 1024 * 1024)
    ticks = iter([100.0, 200.0])
    monkeypatch.setattr(facts_mod.time, "monotonic", lambda: next(ticks, 200.0))
    monkeypatch.setattr(facts_mod, "FALLBACK_TIME_BUDGET_SECONDS", 1.0)
    got_time = facts_mod.compute_facts(spec, output_files=(str(big),), input_paths=(), params={})
    assert got_time["facts_status"] == "ok"
    summary_time = got_time["output_summary"]
    assert summary_time["files"][0]["counted"] is False
    assert summary_time["files"][0]["uncounted_reason"] == "time_limit"


def test_existing_declared_facts_and_opaque_files_do_not_emit_fallback(tmp_path: Path) -> None:
    tsv = tmp_path / "out.tsv"
    tsv.write_text("h\n1\n", encoding="utf-8")
    opaque = tmp_path / "blob.bin"
    opaque.write_bytes(b"\x00\x01\x02")
    with_facts = _fake_spec(
        ("*.tsv", "tsv"),
        facts={"rows": {"kind": "table_rows", "output_type": "tsv"}},
    )
    got_existing = facts_mod.compute_facts(
        with_facts, output_files=(str(tsv),), input_paths=(), params={},
    )
    assert "output_summary" not in got_existing

    opaque_spec = _fake_spec(("*.bin", "file"))
    got_opaque = facts_mod.compute_facts(
        opaque_spec, output_files=(str(opaque),), input_paths=(), params={},
    )
    assert "output_summary" not in got_opaque


def test_windows_backslash_output_path_matches_pattern() -> None:
    assert facts_mod._matches(r"C:\runs\sample\out\hits.pep.xml", "*.pep.xml")
    assert facts_mod._matches(r"C:\runs\sample\sub\table.tsv", "sub/*.tsv")


def _fake_decl_spec(*outputs: tuple[str, str, bool]) -> SimpleNamespace:
    return SimpleNamespace(
        name="generic-tool",
        facts={},
        outputs=tuple(
            SimpleNamespace(pattern=pat, type=typ, required=req)
            for pat, typ, req in outputs
        ),
        inputs=(),
        param_defs={},
        hook=lambda _name: None,
    )


def test_xml_counting_ignores_prefixed_element_names_across_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mzid = tmp_path / "hits.mzid"
    mzid.write_text(
        "<MzIdentML><DataCollection><AnalysisData><SpectrumIdentificationList>"
        "<SpectrumIdentificationResult id='SIR_1'>"
        "<SpectrumIdentificationItem id='SII_1'/>"
        "<SpectrumIdentificationItem\nid='SII_2'/>"
        "</SpectrumIdentificationResult>"
        "<ProteinDetectionList><ProteinAmbiguityGroup><ProteinDetectionHypothesis>"
        "<SpectrumIdentificationItemRef spectrumIdentificationItem_ref='SII_1'/>"
        "<SpectrumIdentificationItemRef spectrumIdentificationItem_ref='SII_2'/>"
        "</ProteinDetectionHypothesis></ProteinAmbiguityGroup></ProteinDetectionList>"
        "</SpectrumIdentificationList></AnalysisData></DataCollection></MzIdentML>\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(facts_mod, "_FALLBACK_CHUNK_BYTES", 31)
    spec = _fake_spec(("*.mzid", "mzid"))
    got = facts_mod.compute_facts(spec, output_files=(str(mzid),), input_paths=(), params={})
    entry = got["output_summary"]["files"][0]
    assert entry["counted"] is True
    assert entry["records"] == 2

    protxml = tmp_path / "groups.prot.xml"
    protxml.write_text(
        "<protein_summary><protein_group group_number='1'>"
        "<protein\nprotein_name='P1'/></protein_group></protein_summary>\n",
        encoding="utf-8",
    )
    got_prot = facts_mod.compute_facts(
        _fake_spec(("*.prot.xml", "protxml")),
        output_files=(str(protxml),), input_paths=(), params={},
    )
    assert got_prot["output_summary"]["files"][0]["records"] == 1


def test_table_skips_comment_and_blank_lines_including_empty_table(tmp_path: Path) -> None:
    empty_commented = tmp_path / "empty.tsv"
    empty_commented.write_text("# generated header\n# params=1\n\ncol_a\tcol_b\n\n", encoding="utf-8")
    comments_only = tmp_path / "comments_only.tsv"
    comments_only.write_text("# comment 1\n# comment 2\n", encoding="utf-8")
    populated = tmp_path / "populated.tsv"
    populated.write_text("# c1\n\n# c2\na\tb\n1\t2\n\n3\t4\n", encoding="utf-8")

    spec = _fake_spec(("*.tsv", "tsv"))
    for p, expected in [(empty_commented, 0), (comments_only, 0), (populated, 2)]:
        got = facts_mod.compute_facts(spec, output_files=(str(p),), input_paths=(), params={})
        assert got["output_summary"]["files"][0]["records"] == expected


def test_table_skips_free_text_prologue_before_tsv_header_and_handles_one_col(tmp_path: Path) -> None:
    with_prologue = tmp_path / "report.tsv"
    with_prologue.write_text(
        "Tool Run Parameters\n"
        "  window = 15.0\n"
        "  threads = 4\n"
        "\n"
        "id\tscore\thit\n"
        "r1\t0.01\tP1\n"
        "r2\t0.02\tP2\n",
        encoding="utf-8",
    )
    empty_with_prologue = tmp_path / "empty_report.tsv"
    empty_with_prologue.write_text(
        "Tool Run Parameters\n"
        "  window = 15.0\n"
        "id\tscore\n",
        encoding="utf-8",
    )
    one_col = tmp_path / "ids.tsv"
    one_col.write_text("accession\nP1\nP2\nP3\n", encoding="utf-8")

    spec = _fake_spec(("*.tsv", "tsv"))
    got_p = facts_mod.compute_facts(spec, output_files=(str(with_prologue),), input_paths=(), params={})
    assert got_p["output_summary"]["files"][0]["records"] == 2
    got_e = facts_mod.compute_facts(spec, output_files=(str(empty_with_prologue),), input_paths=(), params={})
    assert got_e["output_summary"]["files"][0]["records"] == 0
    got_1 = facts_mod.compute_facts(spec, output_files=(str(one_col),), input_paths=(), params={})
    assert got_1["output_summary"]["files"][0]["records"] == 3


def test_compressed_and_binary_outputs_marked_uncounted(tmp_path: Path) -> None:
    import bz2
    import gzip

    gz_tsv = tmp_path / "hits.tsv.gz"
    with gzip.open(gz_tsv, "wt", encoding="utf-8") as fh:
        fh.write("a\tb\n1\t2\n3\t4\n")
    gz_xml = tmp_path / "hits.pep.xml.gz"
    with gzip.open(gz_xml, "wt", encoding="utf-8") as fh:
        fh.write("<msms_pipeline_analysis/>\n")
    bz_mzml = tmp_path / "raw.mzML.bz2"
    with bz2.open(bz_mzml, "wt", encoding="utf-8") as fh:
        fh.write("<mzML/>\n")
    bad_utf8 = tmp_path / "corrupt.tsv"
    bad_utf8.write_bytes(b"\x80\x81\x00\xff\n\xfe\n")

    for pat, typ, path in [
        ("*.tsv.gz", "tsv", gz_tsv),
        ("*.pep.xml.gz", "pepxml", gz_xml),
        ("*.mzML.bz2", "mzml", bz_mzml),
        ("*.tsv", "tsv", bad_utf8),
    ]:
        got = facts_mod.compute_facts(_fake_spec((pat, typ)), output_files=(str(path),), input_paths=(), params={})
        summary = got["output_summary"]
        assert summary["files"][0]["counted"] is False
        assert summary["files"][0]["records"] is None
        assert summary["files"][0]["uncounted_reason"] == "binary_or_compressed"
        assert summary["has_zero_records"] is False


def test_zero_record_optional_artifact_does_not_flag_has_zero_records(tmp_path: Path) -> None:
    primary = tmp_path / "main.tsv"
    primary.write_text("id\tval\n1\tok\n2\tok\n", encoding="utf-8")
    aux = tmp_path / "aux_filtered.tsv"
    aux.write_text("id\treason\n", encoding="utf-8")

    spec = _fake_decl_spec(("main.tsv", "tsv", True), ("aux_filtered.tsv", "tsv", False))
    got = facts_mod.compute_facts(
        spec, output_files=(str(primary), str(aux)), input_paths=(), params={},
    )
    summary = got["output_summary"]
    assert summary["has_zero_records"] is False
    assert summary["zero_record_files"] == []
    assert "artifact exists but has 0 records" not in summary["status_note"]
    assert "0 records" in summary["status_note"]
    aux_entry = next(f for f in summary["files"] if f["path"] == str(aux))
    assert aux_entry["records"] == 0 and aux_entry["required"] is False


def test_zero_record_without_required_role_uses_neutral_wording(tmp_path: Path) -> None:
    only_opt = tmp_path / "report.tsv"
    only_opt.write_text("id\tval\n", encoding="utf-8")
    spec = _fake_decl_spec(("*.tsv", "tsv", False))
    got = facts_mod.compute_facts(
        spec, output_files=(str(only_opt),), input_paths=(), params={},
    )
    summary = got["output_summary"]
    assert summary["has_zero_records"] is False
    assert summary["zero_record_files"] == []
    assert "artifact exists but has 0 records" not in summary["status_note"]
    assert "0 records" in summary["status_note"]
