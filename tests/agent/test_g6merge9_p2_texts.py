"""g6merge9 P2 text fixes (d: converted-library protein column name in the spectral-libraries
skill; c: no developer-only function name in the model-visible protein report;
e: unconfirmed sample list wording; b: inspect_autosearch names best_metric_values)."""
from __future__ import annotations

import re
from pathlib import Path

from topdown_agent.service.library_conversion import COLUMN_ALIASES

ROOT = Path(__file__).resolve().parents[2]
LIB_SKILL = ROOT / "topdown_agent" / "skills" / "bio-proteomics-spectral-libraries"


def test_d_skill_examples_use_converted_protein_column():
    # the converted library writes the canonical name; every protein-ish column the examples
    # index must be one of the converter's output names
    outputs = set(COLUMN_ALIASES)
    seen = []
    for path in (LIB_SKILL / "SKILL.md", LIB_SKILL / "scripts" / "build_library.py"):
        text = path.read_text(encoding="utf-8")
        for col in re.findall(r"""\[['"]([A-Za-z.]*(?:Protein|Uniprot)[A-Za-z.]*)['"]\]""", text):
            seen.append(col)
            assert col in outputs, f"{path.name}: {col} is not a converted-library column"
        assert "'ProteinId'" not in text, path.name
    assert "UniprotID" in seen


async def test_c_protein_report_names_no_developer_only_function(tmp_path, monkeypatch, file_workspace):
    import json
    from tests.agent.tools.test_conversion_protein_report import source_table, tool_for

    source = source_table(tmp_path, changes={"Protein.Ids": ["P1", "P2"]})
    tool = await tool_for(tmp_path, monkeypatch, file_workspace)
    result = await tool.ainvoke({"source_path": str(source), "output_path": "converted.tsv", "wait": True})
    assert json.loads(result)["protein_annotation"]["present"] is True
    assert "check_engine_read" not in result
    assert "DIA-NN log" in result


def test_e_unconfirmed_list_refusal_is_worded_for_any_referencing_run():
    # plan_run refuses every run that references an unconfirmed list (per sample, per experiment
    # or per plex group alike); the parenthesis must not narrow that to per-sample runs.
    text = (ROOT / "topdown_agent" / "agent" / "tools" / "edit_workflow.py").read_text(encoding="utf-8")
    assert "（按样本展开）的运行会被拒绝" not in text
    assert "确认前引用它的任何运行" in text


def test_b_inspect_autosearch_places_best_metric_values_in_the_selection_half():
    import json
    from types import SimpleNamespace

    from langchain_core.utils.function_calling import convert_to_openai_tool

    from topdown_agent.agent.tools import build_agent_tools

    tool = next(t for t in build_agent_tools(SimpleNamespace(_workspace_root="/tmp"))
                if t.name == "inspect_autosearch")
    text = json.dumps(convert_to_openai_tool(tool), ensure_ascii=False)
    assert "*_selection" not in text
    assert "选参半区非结果" in text
    assert len(text) < 1793, len(text)  # the g6fixTC guard, not widened

    card = (ROOT / "topdown_agent/skills/autosearch/SKILL.md").read_text(encoding="utf-8")
    assert "baseline_selection" in card and "incumbent_selection" in card and "best_metric_values" in card
    assert "选参半区" in card and "不是结果" in card
    assert "*_selection 与 best_metric_values 属选参半区，不是结果" in card
