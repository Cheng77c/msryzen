"""Tests for offline single-amino-acid variant FASTA generation."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.variant_fasta import (
    VariantBuildReport,
    build_variant_fasta,
    parse_fasta_records,
    parse_variant_table,
)


def _sample_fasta(path: Path) -> Path:
    path.write_text(
        ">sp|P05204|HMGN2_HUMAN Non-histone protein\n"
        "MPKRKAEGDA\n"
        "KGDKAKVKDE\n"
        ">sp|P62891|RL39_HUMAN Ribosomal protein\n"
        "MSSHKTFRIK\n",
        encoding="utf-8",
    )
    return path


def test_parse_and_expand_single_aa_variants_from_tsv(tmp_path: Path) -> None:
    fasta = _sample_fasta(tmp_path / "db.fasta")
    table = tmp_path / "variants.tsv"
    table.write_text(
        "accession\tvariant\n"
        "P05204\tp.K3R\n"
        "sp|P62891|RL39_HUMAN\tS2A\n"
        "P05204\tp.K3R\n",  # duplicate must be deduplicated
        encoding="utf-8",
    )
    out = tmp_path / "out" / "variant.fasta"
    report = build_variant_fasta(fasta, table, out)

    assert isinstance(report, VariantBuildReport)
    assert report.base_proteins == 2
    assert report.variants_written == 2
    assert report.truncated_by_cap is False
    assert report.output_fasta == out

    records = parse_fasta_records(out)
    assert len(records) == 4
    by_token = {hdr.split()[0]: seq for hdr, seq in records}
    assert by_token["sp|P05204|HMGN2_HUMAN"] == "MPKRKAEGDAKGDKAKVKDE"
    assert by_token["sp|P62891|RL39_HUMAN"] == "MSSHKTFRIK"
    assert by_token["var|sp|P05204|HMGN2_HUMAN|K3R"] == "MPRRKAEGDAKGDKAKVKDE"
    assert by_token["var|sp|P62891|RL39_HUMAN|S2A"] == "MASHKTFRIK"
    assert not any(hdr.startswith("DECOY_") for hdr, _ in records)


def test_expand_four_column_tsv_and_three_letter_hgvs(tmp_path: Path) -> None:
    fasta = _sample_fasta(tmp_path / "db.fasta")
    table = tmp_path / "variants.csv"
    table.write_text(
        "protein,position,ref,alt\n"
        "P05204,1,M,A\n"
        "HMGN2_HUMAN,4,R,K\n",
        encoding="utf-8",
    )
    out = tmp_path / "variant_4col.fasta"
    report = build_variant_fasta(fasta, table, out)
    assert report.variants_written == 2

    hgvs_table = tmp_path / "hgvs3.tsv"
    hgvs_table.write_text("P05204\tp.Lys3Arg\n", encoding="utf-8")
    out2 = tmp_path / "variant_3letter.fasta"
    report2 = build_variant_fasta(fasta, hgvs_table, out2)
    assert report2.variants_written == 1
    records = parse_fasta_records(out2)
    assert any(seq == "MPRRKAEGDAKGDKAKVKDE" for _h, seq in records)


def test_parse_annotated_vcf_single_aa_variants(tmp_path: Path) -> None:
    fasta = _sample_fasta(tmp_path / "db.fasta")
    vcf = tmp_path / "variants.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t100\t.\tA\tG\t.\tPASS\tANN=G|missense_variant|MODERATE|HMGN2|P05204|transcript|T1|protein_coding|1/3|c.8A>G|p.Lys3Arg\n"
        "chr1\t200\t.\tC\tT\t.\tPASS\tCSQ=T|synonymous|LOW|HMGN2|P05204|p.Pro2Pro\n",
        encoding="utf-8",
    )
    parsed = parse_variant_table(vcf)
    assert len(parsed) == 1
    assert parsed[0].accession == "P05204"
    assert (parsed[0].position, parsed[0].ref, parsed[0].alt) == (3, "K", "R")

    out = tmp_path / "vcf_variant.fasta"
    report = build_variant_fasta(fasta, vcf, out)
    assert report.variants_written == 1


def test_skips_mismatched_ref_out_of_bounds_and_unknown_proteins(tmp_path: Path) -> None:
    fasta = _sample_fasta(tmp_path / "db.fasta")
    table = tmp_path / "bad.tsv"
    table.write_text(
        "accession\tvariant\n"
        "P05204\tA3R\n"        # wrong ref (pos 3 is K, not A)
        "P05204\tK999R\n"      # out of range
        "UNKNOWN\tM1A\n"       # protein not in FASTA
        "P05204\tK3*\n"        # nonsense stop, not single-AA substitution
        "P05204\tK3R\n",       # valid
        encoding="utf-8",
    )
    out = tmp_path / "filtered.fasta"
    report = build_variant_fasta(fasta, table, out)
    assert report.variants_written == 1
    assert report.skipped_ref_mismatch >= 2
    assert report.skipped_unmatched_protein == 1
    assert report.skipped_invalid >= 1


def test_enforces_per_protein_total_and_ratio_caps(tmp_path: Path) -> None:
    fasta = _sample_fasta(tmp_path / "db.fasta")
    table = tmp_path / "many.tsv"
    lines = ["accession\tvariant"]
    seq1 = "MPKRKAEGDAKGDKAKVKDE"
    for idx, aa in enumerate(seq1, 1):
        alt = "A" if aa != "A" else "G"
        lines.append(f"P05204\t{aa}{idx}{alt}")
    seq2 = "MSSHKTFRIK"
    for idx, aa in enumerate(seq2, 1):
        alt = "A" if aa != "A" else "G"
        lines.append(f"P62891\t{aa}{idx}{alt}")
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Per-protein cap
    rep_per = build_variant_fasta(
        fasta, table, tmp_path / "per.fasta",
        max_variants_per_protein=3, max_total_variants=100,
    )
    assert rep_per.variants_written == 6
    assert rep_per.truncated_by_cap is True

    # Total cap
    rep_tot = build_variant_fasta(
        fasta, table, tmp_path / "tot.fasta",
        max_variants_per_protein=20, max_total_variants=4,
    )
    assert rep_tot.variants_written == 4
    assert rep_tot.truncated_by_cap is True

    # Expansion ratio cap: 2 base proteins * 2.0 => max 4 total sequences => max 2 variants
    rep_ratio = build_variant_fasta(
        fasta, table, tmp_path / "ratio.fasta",
        max_variants_per_protein=20, max_total_variants=100, max_expansion_ratio=2.0,
    )
    assert rep_ratio.variants_written == 2
    assert rep_ratio.truncated_by_cap is True
    assert len(parse_fasta_records(tmp_path / "ratio.fasta")) == 4


def test_rejects_empty_fasta_or_invalid_caps(tmp_path: Path) -> None:
    empty_fasta = tmp_path / "empty.fasta"
    empty_fasta.write_text("", encoding="utf-8")
    table = tmp_path / "v.tsv"
    table.write_text("P1\tM1A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="FASTA"):
        build_variant_fasta(empty_fasta, table, tmp_path / "out.fasta")

    good_fasta = _sample_fasta(tmp_path / "db.fasta")
    with pytest.raises(ValueError, match="max_"):
        build_variant_fasta(good_fasta, table, tmp_path / "out.fasta", max_total_variants=0)


def test_parse_vcf_with_empty_prior_fields_and_short_hgvs_index(tmp_path: Path) -> None:
    fasta = _sample_fasta(tmp_path / "db.fasta")
    vcf = tmp_path / "edge_cases.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t100\t.\tA\tG\t.\tPASS\tANN=G||MODERATE|HMGN2|P05204|p.Lys3Arg\n"
        "chr1\t101\t.\tA\tG\t.\tPASS\tANN=G||MODERATE|HMGN2|P05204|transcript|p.Met1Ala\n"
        "chr1\t102\t.\tC\tT\t.\tPASS\tCSQ=T|missense_variant|MODERATE|P62891|p.Ser2Ala|extra_col\n",
        encoding="utf-8",
    )
    parsed = parse_variant_table(vcf)
    assert [(s.accession, s.position, s.ref, s.alt) for s in parsed] == [
        ("P05204", 3, "K", "R"),
        ("P05204", 1, "M", "A"),
        ("P62891", 2, "S", "A"),
    ]
    report = build_variant_fasta(fasta, vcf, tmp_path / "vcf_edge.fasta")
    assert report.variants_written == 3
