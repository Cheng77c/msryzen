"""Target-decoy filtering and FDR counts: use what the platform already has first.

Evidence: /share/jubao/c2-logs/exec/wf/onboardPreview/ROUND2.md and REC-JUDGE.md - a self-written
filter counted every ranked hit of a spectrum and reported about half of the real number. The rule
lives in the result-analysis card, checked here as the model receives it through load_skill.
"""
from __future__ import annotations

import asyncio

from topdown_agent.agent.tools.knowledge import build_knowledge_tools


def _loaded_card() -> str:
    tool = {t.name: t for t in build_knowledge_tools(object())}["load_skill"]
    return asyncio.run(tool.ainvoke({"name": "result-analysis"}))


def test_the_loaded_card_tells_the_model_to_use_existing_fdr_tools_before_writing_its_own() -> None:
    card = _loaded_card()
    bullet = next(line for line in card.splitlines() if "先用平台已有工具" in line)
    assert "目标–诱饵" in bullet and "给定 FDR" in bullet
    assert "percolator" in bullet and "philosopher" in bullet
    assert "仅在" in bullet and "不适用" in bullet and "自写" in bullet
    assert "每个谱图只留得分最优" in bullet
    assert "口径" in bullet


def test_the_card_points_at_the_shipped_counting_script_and_it_exists() -> None:
    from pathlib import Path

    bullet = next(line for line in _loaded_card().splitlines() if "先用平台已有工具" in line)
    assert "scripts/fdr_count.py" in bullet and "inspect" in bullet and "count" in bullet
    root = Path(__file__).resolve().parents[2] / "topdown_agent" / "skills"
    assert (root / "result-analysis" / "scripts" / "fdr_count.py").is_file()
    # one script only: the synthetic demo with a different convention was folded into it
    assert not (root / "bio-proteomics-peptide-identification" / "scripts" / "fdr_filtering.py").exists()
