"""Annotation counting against the real TopPIC 1.8.1 TSV layout (parameter block above the header)."""

from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime.experimentalist import ptm_evidence
from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage

from .test_annotation_gain_adoption import _AnnotationToppic, _rows_with_ann, _write_annotation_tsv

REAL_TSV = Path(__file__).parent / "data" / "toppic181_proteoform_real.tsv"
_COLS = (
    "Data file name\tProtein accession\tProteoform mass\t# Unexpected modifications\t"
    "Unexpected modifications\t# Variable PTMs\tVariable PTMs\tMIScore\tProteoform-level Q-value\n"
)


def test_real_format_counts_named_and_unknown_from_data_file_name_header() -> None:
    counts = ptm_evidence.summarize_proteoform_annotations(REAL_TSV, roots=(REAL_TSV.parent,))
    assert counts.named_ptm_proteoform_count == 4
    assert counts.unknown_shift_proteoform_count == 5


def test_real_format_stream_variant_matches_file_variant() -> None:
    with REAL_TSV.open(encoding="utf-8") as fh:
        counts = ptm_evidence.summarize_proteoform_annotations_stream(fh)
    assert (counts.named_ptm_proteoform_count, counts.unknown_shift_proteoform_count) == (4, 5)


def test_real_format_shift_evidence_reads_unknown_masses() -> None:
    masses = ptm_evidence.parse_proteoform_tsv(REAL_TSV, roots=(REAL_TSV.parent,))
    assert len(masses) == 5


def test_header_without_parameter_block_still_parses(tmp_path: Path) -> None:
    tsv = tmp_path / "plain.tsv"
    tsv.write_text(_COLS + "d\tP1\t1000.0\t0\t\t1\tOxidation:[3-4]\t-\t0\n", encoding="utf-8")
    counts = ptm_evidence.summarize_proteoform_annotations(tsv, roots=(tmp_path,))
    assert (counts.named_ptm_proteoform_count, counts.unknown_shift_proteoform_count) == (1, 0)


def test_missing_or_dash_unexpected_count_is_not_unknown(tmp_path: Path) -> None:
    tsv = tmp_path / "dash.tsv"
    tsv.write_text(
        _COLS + "d\tP1\t1000.0\t-\t-\t0\t-\t-\t0\nd\tP2\t1001.0\t\t\t0\t-\t-\t0\n", encoding="utf-8",
    )
    counts = ptm_evidence.summarize_proteoform_annotations(tsv, roots=(tmp_path,))
    assert (counts.named_ptm_proteoform_count, counts.unknown_shift_proteoform_count) == (0, 0)


def test_missing_unexpected_count_column_is_not_unknown(tmp_path: Path) -> None:
    tsv = tmp_path / "nocol.tsv"
    tsv.write_text(
        "Data file name\tProtein accession\tProteoform mass\tVariable PTMs\tProteoform-level Q-value\n"
        "d\tP1\t1000.0\t-\t0\n",
        encoding="utf-8",
    )
    counts = ptm_evidence.summarize_proteoform_annotations(tsv, roots=(tmp_path,))
    assert counts.unknown_shift_proteoform_count == 0


def test_variable_ptm_localization_does_not_hide_a_separate_unexpected_shift(tmp_path: Path) -> None:
    tsv = tmp_path / "mixed.tsv"
    tsv.write_text(
        _COLS
        + "d\tP1\t1000.0\t1\t+42.0106:[2]\t1\tOxidation:[M10:90.0%]\t-\t0\n"
        + "d\tP2\t1001.0\t1\t+15.9949:[3]\t0\t-\tOxidation:[M10:91.0%]\t0\n",
        encoding="utf-8",
    )
    counts = ptm_evidence.summarize_proteoform_annotations(tsv, roots=(tmp_path,))
    assert counts.named_ptm_proteoform_count == 2
    assert counts.unknown_shift_proteoform_count == 1


def _selection_trial(tid: str, pfm: float, named: int, tsv: Path, role: str | None = None) -> T.Trial:
    cfg = {"toppic": {}} if role else {"toppic": {"num_shift": 2}}
    return T.Trial(
        trial_id=tid, cycle_id=0 if role else 1, config=cfg, split="A", pfm=pfm, result_tsv=str(tsv),
        role=role, named_ptm_count=named, unknown_shift_count=0,
        diagnostics={"named_ptm_proteoform_count": float(named), "unknown_shift_proteoform_count": 0.0},
    )


def test_selection_small_pfm_gain_with_named_gain_replaces_like_a_tie(tmp_path: Path) -> None:
    base_tsv = _write_annotation_tsv(tmp_path / "b.tsv", _rows_with_ann(33, unknown_count=8))
    cand_tsv = _write_annotation_tsv(tmp_path / "c.tsv", _rows_with_ann(34, named_count=8))
    flat_tsv = _write_annotation_tsv(tmp_path / "f.tsv", _rows_with_ann(34, unknown_count=8))
    st = RunState(run_id="r-p2", cycle_id=1)
    led = T.Ledger(st.trials)
    led.add(_selection_trial("t0", 33.0, 0, base_tsv, role="baseline"))
    st.baseline_id = st.incumbent_id = "t0"
    stage = ExecuteStage(
        fasta_path=tmp_path / "f.fa", msalign_path=None, work_root=tmp_path,
        mzml_path=None, runner=_AnnotationToppic(lambda c, p: ([], False)),
    )
    assert stage._replaces_incumbent(st, _selection_trial("t1", 34.0, 8, cand_tsv)) is True
    assert stage._replaces_incumbent(st, _selection_trial("t2", 34.0, 0, flat_tsv)) is False
