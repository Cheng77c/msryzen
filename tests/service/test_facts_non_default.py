"""``facts.non_default_params``: declared result-affecting parameters that differ from their default."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.helpers.user_pack import clone_pack_fixture
from topdown_agent.service import packs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.models import ParamDef
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError

DEMO_SUITE = Path(__file__).parent / "_toolpack_fixtures" / "demotool" / "9.9.9"


def _facts(spec, params):
    return compute_facts(spec, output_files=(), input_paths=(), params=params)


def _spec_with(**effects):
    """toppic's own spec, with ``effect`` set on the named params only."""
    base = TOOL_SPECS["toppic"]
    defs = {k: dataclasses.replace(v, effect=effects.get(k, "")) for k, v in base.param_defs.items()}
    return dataclasses.replace(base, param_defs=defs)


def test_declared_param_off_default_appears_in_facts():
    facts = _facts(TOOL_SPECS["toppic"], {"decoy": True, "mass_error_tolerance": 10.0, "threads": 16})
    items = {i["name"]: i for i in facts["non_default_params"]["params"]}
    assert items["decoy"] == {"name": "decoy", "value": True, "default": False}
    assert items["mass_error_tolerance"]["value"] == 10.0
    assert items["mass_error_tolerance"]["default"] == "engine default"
    assert "threads" not in items                # effect="resource" is never echoed


def test_defaults_give_no_key_at_all():
    facts = _facts(TOOL_SPECS["toppic"], {"decoy": False, "threads": 16})
    assert "non_default_params" not in facts


def test_changing_one_spec_param_to_result_makes_it_appear():
    params = {"keep_temp_files": True, "skip_html_folder": True}
    assert "non_default_params" not in _facts(_spec_with(), params)
    facts = _facts(_spec_with(keep_temp_files="result"), params)
    assert [i["name"] for i in facts["non_default_params"]["params"]] == ["keep_temp_files"]


def test_undeclared_tool_facts_are_unchanged():
    """No spec except the two starters declares result-fact effects; resource-only specs read as before."""
    undeclared = [s for s in TOOL_SPECS.values()
                  if not any(p.effect == "result" for p in s.param_defs.values())]
    assert len(undeclared) > 20
    for spec in undeclared[:25]:
        params = {k: (not v.default if isinstance(v.default, bool) else v.default) for k, v in spec.param_defs.items()}
        assert "non_default_params" not in _facts(spec, params), spec.name
    # and a declared spec given an all-default run produces the same keys as one with no declaration
    params = {k: v.default for k, v in TOOL_SPECS["toppic"].param_defs.items()}
    assert _facts(TOOL_SPECS["toppic"], params).keys() == _facts(_spec_with(), params).keys()


def test_paramdef_without_effect_is_unchanged():
    p = ParamDef("x", "int", default=3)
    assert p.effect == ""
    assert dataclasses.astuple(p)[:-1] == ("x", "int", 3, False, "", None, False, None, None, False)


# ── toolpack manifests ───────────────────────────────────────────────────────

def test_manifest_without_effect_loads_as_before(tmp_path):
    spec = packs.load_suite(clone_pack_fixture(DEMO_SUITE, tmp_path), origin="user", strict=False)["demotool"]
    assert all(p.effect == "" for p in spec.param_defs.values())


def test_manifest_effect_is_parsed_and_reaches_facts(tmp_path):
    def mutate(data):
        next(p for p in data["params"] if p["name"] == "mode")["effect"] = "result"
    spec = packs.load_suite(clone_pack_fixture(DEMO_SUITE, tmp_path, mutate), origin="user", strict=False)["demotool"]
    assert spec.param_defs["mode"].effect == "result"
    assert _facts(spec, {"mode": "thorough"})["non_default_params"]["params"] == [
        {"name": "mode", "value": "thorough", "default": "fast"}]
    assert "non_default_params" not in _facts(spec, {"mode": "fast"})


def test_manifest_with_unknown_effect_is_rejected(tmp_path):
    def mutate(data):
        data["params"][0]["effect"] = "important"
    with pytest.raises(ToolpackError, match="'important' is not one of"):
        packs.load_suite(clone_pack_fixture(DEMO_SUITE, tmp_path, mutate), origin="user", strict=False)


def test_tool_integration_card_asks_for_the_effect_field():
    card = (Path(__file__).resolve().parents[2] / "topdown_agent" / "skills" / "tool-integration" / "SKILL.md")
    assert "effect: result" in card.read_text(encoding="utf-8")
