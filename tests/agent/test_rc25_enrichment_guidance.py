"""The offline recipe keeps the complete test family through BH correction."""
from pathlib import Path


def test_offline_enrichment_hit_filter_is_only_for_display_after_bh():
    text = (Path(__file__).resolve().parents[2] /
            "topdown_agent/skills/bio-proteomics-differential-abundance/SKILL.md").read_text()
    section = text.split("## Functional enrichment", 1)[1].split("## Related Skills", 1)[0]
    assert "all testable terms" in section
    assert "background term size" in section
    assert "after BH" in section and "display" in section
    assert "hits or more than ~500 members before correcting" not in section
