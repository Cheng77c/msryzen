from __future__ import annotations

import copy
from decimal import Decimal
import re

import pytest

from tests.ptm_fixtures import DICTIONARY, MODIFICATIONS
from topdown_agent.runtime import ptm_loader
from topdown_agent.runtime.experimentalist import ptm_protocol


def test_recommendation_has_engine_rows_and_structured_set():
    recommendation = ptm_loader.suggest_protocol("neutral", dictionary=DICTIONARY)
    rows = [line.split(",") for line in recommendation.variable_ptm_file_content.splitlines()]
    assert all(len(row) == 5 for row in rows), rows
    assert recommendation.to_dict()["variable_modifications"] == MODIFICATIONS
    assert rows[1][2:4] == ["Q", "N-term"]


def test_both_routes_use_the_same_writer(monkeypatch):
    monkeypatch.setattr(ptm_protocol, "load_dictionary", lambda: {
        "atomic_ptms": {
            "neutral": {"name": "Neutral shift", "mass": 12.5, "residues": ["K"]},
            "terminal": {"name": "Terminal shift", "mass": -3.25, "residues": ["N-term Q"]},
        },
        "scenarios": {},
    })
    chat = ptm_loader.suggest_protocol("neutral", dictionary=DICTIONARY)
    sweep = ptm_protocol.suggest_protocol("neutral+terminal", num_shift=0)
    rows = lambda text: [line for line in text.splitlines() if line and not line.startswith("#")]
    assert rows(chat.variable_ptm_file_content) == rows(sweep.mod_file_text)


def test_paired_sites_are_explicitly_reported_outside_the_table():
    import copy
    dictionary = copy.deepcopy(DICTIONARY)
    dictionary["ptms"].append({"id": "paired", "name_en": "Paired shift", "delta_mass": -2.0,
                                "residue_specificity": ["C-C"]})
    dictionary["scenarios"]["neutral"]["variable_ptm_ids"].append("paired")
    recommendation = ptm_loader.suggest_protocol("neutral", dictionary=dictionary).to_dict()
    assert recommendation["variable_modifications"] == MODIFICATIONS
    assert recommendation["unrepresented_modifications"][0]["id"] == "paired"
    assert "成对残基" in recommendation["unrepresented_modifications"][0]["reason"]


@pytest.mark.parametrize("text,reason", [
    ("K,12.5,Neutral\n", "旧三字段"),
    ("Neutral,12.5,Z,any,-1\n", "残基"),
    ("Neutral,12.5,*,any,-1\n", "*"),
    ("Neutral,12.5,K,any,-1\nNeutral,2,Q,N-term,-1\n", "重复"),
])
def test_official_reader_rules_have_actionable_messages(text, reason):
    from topdown_agent.service.resource_check import ptm_problems
    problems = ptm_problems(text)
    assert problems, text
    assert reason in str(problems)


def _assert_generated_mass_grammar(text):
    masses = [line.split(',')[1] for line in text.splitlines()
              if line and not line.startswith('#')]
    assert masses
    for mass in masses:
        assert re.fullmatch(r'-?[0-9]+(?:\.[0-9]{1,6})?', mass), mass
        assert 0 < abs(Decimal(mass)) <= 100000, mass


@pytest.mark.parametrize('mass', [0.000001, -0.000001, 12.1234567, 57.021464,
                                  99999.999999, 100000, -100000])
def test_both_generators_emit_decimal_mass_grammar(monkeypatch, mass):
    dictionary = copy.deepcopy(DICTIONARY)
    dictionary['ptms'][0]['delta_mass'] = mass
    monkeypatch.setattr(ptm_protocol, 'load_dictionary', lambda: {
        'atomic_ptms': {'neutral': {'name': 'Neutral shift', 'mass': mass, 'residues': ['K']}},
        'scenarios': {},
    })
    chat = ptm_loader.suggest_protocol('neutral', dictionary=dictionary)
    sweep = ptm_protocol.suggest_protocol('neutral', num_shift=0)
    _assert_generated_mass_grammar(chat.variable_ptm_file_content)
    _assert_generated_mass_grammar(sweep.mod_file_text)


@pytest.mark.parametrize('mass', [0, -0.0, 0.0000001, 100001, -100001])
def test_writer_does_not_emit_zero_or_out_of_range_mass(mass):
    from topdown_agent.runtime.ptm_format import PTMVerificationIncomplete, format_modifications

    with pytest.raises(PTMVerificationIncomplete, match='未完整核实'):
        format_modifications([{**MODIFICATIONS[0], 'mass': mass}])


def test_all_dictionary_scenarios_emit_decimal_mass_grammar():
    for scenario in ptm_loader.load_dictionary()['scenarios']:
        text = ptm_loader.suggest_protocol(scenario).variable_ptm_file_content
        if text:
            _assert_generated_mass_grammar(text)
    for scenario in ptm_protocol.load_dictionary()['scenarios']:
        text = ptm_protocol.suggest_protocol(scenario + '_var_only').mod_file_text
        if text and any(line and not line.startswith('#') for line in text.splitlines()):
            _assert_generated_mass_grammar(text)
