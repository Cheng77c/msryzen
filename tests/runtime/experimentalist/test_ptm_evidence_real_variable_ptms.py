"""-B localized parsing and named-PTM counting on a real TopPIC 1.8.1 output with non-zero Variable PTMs.

Fixture ``data/toppic181_proteoform_variable_ptm_real.tsv`` is the untrimmed 89-line file (16129 bytes)
``/data/topdown-agent/dev3/depthab/out-tgt5-D1p-b9902c78d/workspace/runs/ab-new-strategy/verify/
incumbent-t-094f5b49/D1p_ms2_toppic_proteoform_single.tsv`` (retest 4, D1+ B half, variable_ptms=oxidation,
-B local-ptm file, MIScore threshold 0.15). Line numbers below are fixture line numbers (1-based): the
parameter block is lines 1-60 (ends at line 60), the column header is line 61, and the 28 data rows are lines 62-89.
"""

from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime.experimentalist import ptm_evidence

REAL_TSV = Path(__file__).parent / "data" / "toppic181_proteoform_variable_ptm_real.tsv"
# Lines 67-70, 79, 81: "# Variable PTMs" == 1 with an "Oxidation:[a-b]" interval and no MIScore.
_NAMED_LINES = (67, 68, 69, 70, 79, 81)
# Lines 65, 66, 71, 87: "# Unexpected modifications" == 1 and "# Variable PTMs" == 0.
_UNKNOWN_SHIFTS = [226.1193, 16.011, 15.9766, 16.0103]


def _data_rows() -> list[dict[str, str]]:
    lines = REAL_TSV.read_text(encoding="utf-8").splitlines()
    cols = lines[60].split("\t")
    return [dict(zip(cols, ln.split("\t"), strict=True)) for ln in lines[61:]]


def test_fixture_is_real_toppic_181_with_nonzero_variable_ptms() -> None:
    lines = REAL_TSV.read_text(encoding="utf-8").splitlines()
    assert REAL_TSV.stat().st_size < 30_000
    assert lines[60].startswith("Data file name\t")  # line 61
    assert lines[53].split("\t")[-1] == "1.8.1"  # line 54, "Version:"
    rows = _data_rows()
    assert len(rows) == 28  # lines 62-89; line 58 "Number of identified proteoforms: 28"
    nonzero = [i + 62 for i, r in enumerate(rows) if r["# Variable PTMs"] != "0"]
    assert nonzero == list(_NAMED_LINES)
    assert [rows[n - 62]["Variable PTMs"] for n in nonzero] == [
        "Oxidation:[62]", "Oxidation:[13-19]", "Oxidation:[15-20]",
        "Oxidation:[25-26]", "Oxidation:[20-21]", "Oxidation:[18-24]",
    ]
    assert all(r["MIScore"] == "-" for r in rows)  # real data never carries MIScore


def test_header_local_modification_block_is_parsed() -> None:
    with REAL_TSV.open(encoding="utf-8") as fh:
        cols, miscore_enabled, local_mods = ptm_evidence._read_tsv_header_meta(fh)
    assert cols[0] == "Data file name" and "Variable PTMs" in cols and "MIScore" in cols
    assert miscore_enabled is True  # line 26 "Localization with MIScore: True"
    assert len(local_mods) == 19  # lines 30-48 (casefolded names)
    assert local_mods["oxidation"] == 15.994915  # line 38
    assert local_mods["phosphorylation"] == 79.966331  # line 35
    assert local_mods["met-loss"] == -131.040485  # line 41


def test_named_ptm_and_unknown_shift_counts_match_manual_tally() -> None:
    counts = ptm_evidence.summarize_proteoform_annotations(REAL_TSV, roots=(REAL_TSV.parent,))
    assert counts.named_ptm_proteoform_count == 6  # lines 67-70, 79, 81 (Oxidation:[...])
    assert counts.unknown_shift_proteoform_count == 4  # lines 65, 66, 71, 87
    assert len(counts.named_ptm_keys) == 6 and len(counts.unknown_shift_keys) == 4
    assert ("sp|Q16778|H2B2E_HUMAN", 13796.52756) in counts.named_ptm_keys  # line 67
    assert ("sp|P23527|H2B1O_HUMAN", 9721.148612) in counts.unknown_shift_keys  # line 71, +15.9766
    assert not set(counts.named_ptm_keys) & set(counts.unknown_shift_keys)


def test_stream_variant_agrees_with_file_variant() -> None:
    with REAL_TSV.open(encoding="utf-8") as fh:
        counts = ptm_evidence.summarize_proteoform_annotations_stream(fh)
    assert (counts.named_ptm_proteoform_count, counts.unknown_shift_proteoform_count) == (6, 4)


def test_localized_masses_exclude_interval_variable_ptms_without_percent() -> None:
    # Real "Oxidation:[13-19]" has no "NN%" localization score, so -B localized parsing adds no mass for
    # lines 67-70, 79, 81; only the four unexpected shifts (lines 65, 66, 71, 87) are returned.
    masses = ptm_evidence.parse_proteoform_tsv(REAL_TSV, roots=(REAL_TSV.parent,))
    assert [float(m) for m in masses] == _UNKNOWN_SHIFTS
    with REAL_TSV.open(encoding="utf-8") as fh:
        _cols, _flag, header_mods = ptm_evidence._read_tsv_header_meta(fh)
    name_map = ptm_evidence._ptm_name_mass_map(header_mods)
    assert name_map["oxidation"] == 15.994915
    for row in _data_rows():
        assert ptm_evidence._localized_ptm_masses(row, name_map) == []
    assert not ptm_evidence._localized_ptm_name_counts("Oxidation:[62]")


def test_localized_name_and_mass_parse_with_percent_scores_on_real_name_map() -> None:
    with REAL_TSV.open(encoding="utf-8") as fh:
        _cols, _flag, header_mods = ptm_evidence._read_tsv_header_meta(fh)
    name_map = ptm_evidence._ptm_name_mass_map(header_mods)
    row = {"Variable PTMs": "Oxidation:[62:99.9%]", "MIScore": "-"}
    assert ptm_evidence._localized_ptm_masses(row, name_map) == [15.994915]
