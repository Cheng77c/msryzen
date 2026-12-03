"""G12 report guidance: select the requested counting convention up front."""
from pathlib import Path

from topdown_agent.service.specs import TOOL_SPECS

ROOT = Path(__file__).resolve().parents[2]


def test_psm_only_count_names_first_call_settings_without_changing_defaults():
    params = TOOL_SPECS["philosopher-report"].param_defs
    description = params["psm_fdr"].description
    assert "only the PSM-level 0.01 FDR (one percent) count" in description
    assert "on the first call" in description
    assert "inference=false" in description
    for setting in ("peptide_fdr=1.0", "ion_fdr=1.0"):
        assert setting not in description
    for name in ("psm_fdr", "peptide_fdr", "ion_fdr", "protein_fdr"):
        assert params[name].default == 0.01
    assert params["inference"].default is True


def test_protein_count_defaults_to_named_protein_column_and_reports_union_alongside():
    card = (ROOT / "topdown_agent/skills/result-analysis/SKILL.md").read_text(encoding="utf-8")
    assert "默认只数 `Protein` 列" in card
    assert "写明所用列名" in card
    assert "`Protein` 与 `Mapped Proteins` 的并集" in card
    assert "两个数并列" in card
    assert "不要用 `Mapped Proteins` 替换 `Protein`" in card
