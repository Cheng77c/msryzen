"""g6fixX3 P6/P7: skill-card wording for MS1 detection and DIA-NN report columns.
Keyword assertions only; the cards are not matched sentence for sentence."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / "topdown_agent" / "skills"


def _read(name: str) -> str:
    return (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")


def _has(text: str, *words: str) -> bool:
    low = text.lower()
    return all(w.lower() in low for w in words)


def test_detection_needs_envelope_and_minimum_scans_not_auc_above_zero() -> None:
    text = _read("topdown-intact-mass-isoforms")
    assert _has(text, "同位素包络", "最少扫描数", "AUC>0")


def test_same_window_same_direction_targets_are_checked_against_tic() -> None:
    text = _read("topdown-intact-mass-isoforms")
    assert _has(text, "同一 RT 窗", "同向", "总离子流", "内参")


def test_diann_card_says_decoy_columns_are_scores_not_a_flag() -> None:
    text = _read("bio-proteomics-dia-analysis")
    assert _has(text, "Decoy.Evidence", "Decoy.CScore", "score", "not a decoy flag")


def test_diann_card_names_the_q_value_columns_for_one_percent_filtering() -> None:
    text = _read("bio-proteomics-dia-analysis")
    assert _has(text, "Q.Value", "PG.Q.Value", "Lib.Q.Value", "Lib.PG.Q.Value", "only when the library was generated")
    assert "discards most" not in text


def test_diann_card_asks_for_reconciliation_with_the_stats_file() -> None:
    text = _read("bio-proteomics-dia-analysis")
    assert _has(text, "stats.tsv", "Precursors.Identified", "Proteins.Identified", "filter")


def test_diann_card_uses_convert_library_tool_and_valid_rt_units() -> None:
    text = _read("bio-proteomics-dia-analysis")
    assert "python -m topdown_agent.service.library_conversion" not in text
    assert "`arbitrary`" not in text and "--rt-unit" not in text
    assert _has(text, "convert_library", "without rescaling", "rt_unit='irt'", "rt_basis")


def test_diann_card_avoids_hardcoded_parquet_conflict_with_18x() -> None:
    text = _read("bio-proteomics-dia-analysis")
    assert "# NOT report.tsv" not in text
    assert "hard-coding `report.tsv` silently break" not in text
    assert "not `report.tsv`" not in text
    assert "FileNotFoundError: report.tsv`" not in text
    assert _has(text, "report.tsv", "report.parquet", "declared_outputs", "find_tools")

    sh = (ROOT / "packs" / "diann" / "1.8.2-beta8" / "skills" / "diann" / "scripts" / "diann_analysis.sh").read_text(
        encoding="utf-8"
    )
    assert "NOT report.tsv" not in sh
    assert "report.tsv" in sh and "report.parquet" in sh

    cmds = (SKILLS / "bio-proteomics-dia-analysis" / "references" / "dia-commands.md").read_text(encoding="utf-8")
    assert "report.tsv" in cmds and "report.parquet" in cmds

    for skill in ("bio-proteomics-dia-analysis", "bio-proteomics-data-import"):
        guide = (SKILLS / skill / "references" / "usage-guide.md").read_text(encoding="utf-8")
        assert "dropped the TSV default" not in guide
        assert "assuming report.tsv silently break" not in guide
        assert "report.tsv" in guide and "report.parquet" in guide

    imp = _read("bio-proteomics-data-import")
    assert "report.tsv dropped as default" not in imp
    assert "only default" not in imp
    assert "TSV no longer the default output" not in imp
    assert _has(imp, "report.tsv", "report.parquet", "1.8.x")
