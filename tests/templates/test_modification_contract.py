from __future__ import annotations

import pytest

from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


@pytest.mark.parametrize("tool,params,repair", [
    ("toppic", {"variable_ptm_num": 2}, "variable_ptm_file_name"),
    ("toppic", {"variable_ptm_num": 0, "variable_ptm_file_name": "mods.txt"}, "variable_ptm_num"),
    ("msfragger-closed", {"max_variable_mods_per_peptide": 2, "var_mod_oxidation_M": False,
                         "var_mod_acetyl_nterm": False}, "variable_mods"),
    ("diann", {"max_var_mods": 2}, "var_mods"),
    ("maxquant", {"max_var_mods": 2, "variable_mods": ""}, "variable_mods"),
])
def test_incomplete_variable_search_is_advisory(tool, params, repair):
    template = validate({"id": "neutral", "label": "neutral", "description": "neutral",
        "steps": [{"step_id": "search", "tool": tool, "params": params}], "edges": []}, origin="user")
    report = preflight_template(template)
    hints = [i for i in report.warnings if i.code == "MODIFICATION_SEARCH_INACTIVE"]
    assert hints
    assert "the variable modification search will not run" in hints[0].message
    assert repair in hints[0].message
    assert not any(i.code == "MODIFICATION_SEARCH_INACTIVE" for i in report.errors)


def test_toppic_file_only_uses_official_default_limit():
    template = validate({"id": "neutral", "label": "neutral", "description": "neutral",
        "steps": [{"step_id": "search", "tool": "toppic",
                   "params": {"variable_ptm_file_name": "mods.txt"}}], "edges": []}, origin="user")
    hints = preflight_template(template).warnings
    assert any(i.code == "MODIFICATION_LIMIT_DEFAULT" and "3" in i.message and i.message.isascii()
               for i in hints)
    assert not any(i.code == "MODIFICATION_SEARCH_INACTIVE" for i in hints)


@pytest.mark.parametrize("text,expected", [
    (None, "不存在"),
    ("Neutral,12.5,Z,any,-1\n", "残基"),
    ("K,12.5,Neutral\n", "旧三字段"),
])
def test_file_findings_are_explicit_advisories(tmp_path, text, expected):
    path = tmp_path / "mods.txt"
    if text is not None:
        path.write_text(text)
    template = validate({"id": "neutral", "label": "neutral", "description": "neutral",
        "steps": [{"step_id": "search", "tool": "toppic", "params": {
            "variable_ptm_num": 1, "variable_ptm_file_name": str(path)}}], "edges": []}, origin="user")
    report = preflight_template(template, workspace=tmp_path)
    hints = [i for i in report.warnings if i.code == "MODIFICATION_FILE_HINT"]
    assert hints and expected in hints[0].message
    assert "the variable modification search will not run" not in hints[0].message
    assert not any(i.code == "MODIFICATION_FILE_HINT" for i in report.errors)


def test_the_localization_hint_is_generated_from_the_declaration():
    template = validate({"id": "neutral", "label": "neutral", "description": "neutral",
        "steps": [{"step_id": "search", "tool": "toppic",
                   "params": {"miscore_threshold": 0.5}}], "edges": []}, origin="user")
    hints = [i for i in preflight_template(template).warnings
             if i.code == "MODIFICATION_LOCALIZATION_INACTIVE"]
    assert hints and hints[0].message.isascii() and "mod_file_name" in hints[0].message
