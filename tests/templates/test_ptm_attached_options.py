"""Registered TopPIC short options retain their attached-value semantics."""
import shlex

import pytest

from topdown_agent.service.modification_contract import modification_configuration
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


@pytest.mark.parametrize('flag,field', [
    ('-b', 'variable_ptm_file_name'), ('-B', 'mod_file_name'), ('-f', 'fixed_mod'),
])
def test_attached_table_option_matches_separate_form(tmp_path, flag, field):
    mod = tmp_path / 'neutral mods.txt'
    mod.write_text('Neutral,12.5,K,any,-1\n')
    separated = {'variable_ptm_num': 1, 'extra_cmdline': shlex.join([flag, str(mod)])}
    attached = {**separated, 'extra_cmdline': shlex.quote(flag + str(mod))}
    left = modification_configuration(TOOL_SPECS["toppic"], separated, workspace=tmp_path)
    right = modification_configuration(TOOL_SPECS["toppic"], attached, workspace=tmp_path)
    assert right == left
    assert right['configured_params'][field] == str(mod)


def test_attached_variable_table_is_not_reported_inactive(tmp_path):
    mod = tmp_path / 'mods.txt'
    mod.write_text('Neutral,12.5,K,any,-1\n')
    template = validate({'id': 'neutral', 'label': 'neutral', 'description': 'neutral',
        'steps': [{'step_id': 'search', 'tool': 'toppic', 'params': {
            'variable_ptm_num': 1, 'extra_cmdline': '-b' + str(mod)}}], 'edges': []}, origin='user')
    report = preflight_template(template, workspace=tmp_path)
    assert not any('the variable modification search will not run' in w.message
                   for w in report.warnings), report.warnings


@pytest.mark.parametrize('flag,value', [('-S', '2'), ('-s', '0')])
def test_attached_numeric_options_match_separate_form(flag, value):
    assert modification_configuration(TOOL_SPECS["toppic"], {'extra_cmdline': flag + value}) == \
        modification_configuration(TOOL_SPECS["toppic"], {'extra_cmdline': flag + ' ' + value})
