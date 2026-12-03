"""TopPIC reader, argument and observed-set regressions from independent review."""
import json

import pytest

from tests.service.test_ptm_reader_compatibility import _inputs, _native
from topdown_agent.service.modification_contract import (
    modification_configuration,
    modification_file_hints,
    observe_modifications,
)
from topdown_agent.service.resource_check import check_ptm_file
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


@pytest.mark.parametrize('mass,residues,exit_code', [
    ('1e-999', 'K', -6), ('1e-310', 'K', -6),
    ('12.5', '', 0), ('nan', 'K', 0), ('inf', 'K', 0),
])
def test_uncertain_fields_match_real_reader_without_execution_claim(
        tmp_path, mass, residues, exit_code):
    inputs, mod = _inputs(tmp_path, f'Neutral,{mass},{residues},any,-1\n')
    params = {'variable_ptm_file_name': str(mod), 'variable_ptm_num': 1,
              'no_topfd_feature': True}
    checks.validate_inputs(TOOL_SPECS["toppic"], inputs, params)
    run, log = _native(tmp_path, params, inputs)
    assert run.returncode == exit_code, log.read_text()
    if exit_code:
        assert 'stod' in log.read_text()
    else:
        assert 'Variable PTM search - finished.' in log.read_text()
    record = modification_configuration(TOOL_SPECS["toppic"], params)
    (tmp_path / 'receipt.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    diagnostic = record['file_validation']['variable_ptm_file_name']
    assert diagnostic['valid'] is None, diagnostic
    assert '未完整核实' in diagnostic['message']
    hints = modification_file_hints(TOOL_SPECS["toppic"], params, tmp_path)
    assert hints and all('不会执行' not in h['message'] for h in hints)


@pytest.mark.parametrize('table,valid', [
    ('Neutral,12.5,K,any,-1\n', True),
    ('Neutral,1e999,K,any,-1\n', None),
    ('Neutral,12.5,K,any,2147483648\n', None),
    (',12.5,K,any,-1\n', None),
    ('Neutral,12.5suffix,K,any,-1\n', None),
    ('Neutral,0x1.8p+1,K,any,-1\n', None),
    ('Neutral,12.5,K,any,-1suffix\n', None),
    ('Neutral,12.5,K\n', False),
    ('Neutral,12.5,Z,any,-1\n', False),
    ('Neutral,12.5,K,other,-1\n', False),
    ('Neutral,12.5,*,any,-1\n', False),
])
def test_table_diagnostic_has_three_states_without_inactive_inference(tmp_path, table, valid):
    _, mod = _inputs(tmp_path, table)
    params = {'variable_ptm_file_name': str(mod), 'variable_ptm_num': 1}
    diagnostic = modification_configuration(TOOL_SPECS["toppic"], params)['file_validation']['variable_ptm_file_name']
    assert diagnostic['valid'] is valid, diagnostic
    assert all('不会执行' not in h['message']
               for h in modification_file_hints(TOOL_SPECS["toppic"], params, tmp_path))


def test_output_name_value_does_not_become_a_fixed_modification(tmp_path):
    inputs, _ = _inputs(tmp_path, 'Neutral,12.5,K,any,-1\n')
    ions = tmp_path / 'ions_ms2.msalign'
    ions.write_text(inputs[0].read_text())
    (tmp_path / 'ions_ms1.msalign').write_text(ions.read_text().replace('LEVEL=2', 'LEVEL=1'))
    params = {'extra_cmdline': '-c -fC57', 'no_topfd_feature': True}
    run, log = _native(tmp_path, params, (ions, inputs[1]))
    assert run.returncode == 0, log.read_text()
    assert 'Fixed modifications BEGIN' not in log.read_text()
    record = modification_configuration(TOOL_SPECS["toppic"], params)
    (tmp_path / 'receipt.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    assert record['configured_fixed_modifications'] == [], record


@pytest.mark.parametrize('name', [' Neutral ', 'Neutral  shift', 'Neutral\tshift'])
def test_spaced_name_keeps_the_observed_loaded_set(tmp_path, name):
    inputs, mod = _inputs(tmp_path, f'{name},12.5,K,any,-1\n')
    params = {'variable_ptm_file_name': str(mod), 'variable_ptm_num': 1,
              'no_topfd_feature': True}
    run, log = _native(tmp_path, params, inputs)
    assert run.returncode == 0, log.read_text()
    assert 'Variable PTM search - finished.' in log.read_text()
    record = observe_modifications(modification_configuration(TOOL_SPECS["toppic"], params), log)
    (tmp_path / 'receipt.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    assert [row['name'] for row in record['loaded_variable_modifications']] == [name]
    assert record['load_verification'] == 'engine_parameter_log'


@pytest.mark.parametrize('field,label', [
    ('variable_ptm_file_name', 'Variable'), ('fixed_mod', 'Fixed'),
    ('mod_file_name', 'Localization'),
])
def test_ambiguous_log_names_keep_confirmed_rows_and_mark_unverified(tmp_path, field, label):
    _, mod = _inputs(tmp_path, ' Neutral ,12.5,K,any,-1\nNeutral,12.5,K,any,1\n'
                    'Confirmed,2,Q,N-term,-1\n')
    log = tmp_path / 'engine.log'
    log.write_text(f'{label} modifications BEGIN\nNeutral 12.5 K\nConfirmed 2 Q\n'
                   f'{label} modifications END\n')
    record = observe_modifications(modification_configuration(TOOL_SPECS["toppic"], {field: str(mod)}), log)
    loaded = {'Variable': 'loaded_variable_modifications', 'Fixed': 'loaded_fixed_modifications',
              'Localization': 'loaded_local_modifications'}[label]
    assert [row['name'] for row in record[loaded]] == ['Confirmed'], record
    assert record['load_verification'] == 'unverified', record


def test_name_whitespace_collision_is_resolved_by_mass_and_residues(tmp_path):
    _, mod = _inputs(tmp_path, ' Neutral ,12.5,K,any,-1\nNeutral,2,Q,N-term,-1\n')
    log = tmp_path / 'engine.log'
    log.write_text('Variable modifications BEGIN\nNeutral 12.5 K\nNeutral 2 Q\n'
                   'Variable modifications END\n')
    record = observe_modifications(modification_configuration(TOOL_SPECS["toppic"],
        {'variable_ptm_file_name': str(mod)}), log)
    assert record['loaded_variable_modifications'] == record['configured_variable_modifications']
    assert record['load_verification'] == 'engine_parameter_log'


@pytest.mark.parametrize('mass,exit_code,valid', [
    ('2.2250738585072012e-308', -6, None),
    ('2.2250738585072014e-308', 0, None),
    ('12.5', 0, True),
])
def test_rounded_mass_boundary_against_real_toppic(tmp_path, mass, exit_code, valid):
    inputs, mod = _inputs(tmp_path, f'Neutral,{mass},K,any,-1\n')
    params = {'variable_ptm_file_name': str(mod), 'variable_ptm_num': 1,
              'no_topfd_feature': True}
    checks.validate_inputs(TOOL_SPECS["toppic"], inputs, params)
    run, log = _native(tmp_path, params, inputs)
    assert run.returncode == exit_code, log.read_text()
    if exit_code:
        assert 'std::out_of_range' in log.read_text() and 'stod' in log.read_text()
        assert 'Variable PTM search - finished.' not in log.read_text()
    else:
        assert 'Variable PTM search - finished.' in log.read_text()
    record = modification_configuration(TOOL_SPECS["toppic"], params)
    (tmp_path / 'receipt.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    assert record['file_validation']['variable_ptm_file_name']['valid'] is valid, record
    assert not any(f.blocking for f in check_ptm_file(mod))
    hints = modification_file_hints(TOOL_SPECS["toppic"], params, tmp_path)
    assert all('不会执行' not in hint['message'] for hint in hints)


@pytest.mark.parametrize('field', ['variable_ptm_file_name', 'fixed_mod', 'mod_file_name'])
@pytest.mark.parametrize('mass', ['1e0', '-1E-6', '12.1234567', '0.0000001',
                                  '100000.000001', '-100001', '0', '-0.000000'])
def test_noncanonical_mass_is_advisory_for_every_table_role(tmp_path, field, mass):
    inputs, mod = _inputs(tmp_path, f'Neutral,{mass},K,any,-1\n')
    params = {field: str(mod), 'variable_ptm_num': 1, 'no_topfd_feature': True}
    checks.validate_inputs(TOOL_SPECS["toppic"], inputs, params)
    assert not any(f.blocking for f in check_ptm_file(mod))
    record = modification_configuration(TOOL_SPECS["toppic"], params)
    diagnostic = record['file_validation'][field]
    assert diagnostic['valid'] is None, diagnostic
    assert '未完整核实' in diagnostic['message']
    hints = modification_file_hints(TOOL_SPECS["toppic"], params, tmp_path)
    assert hints and all('不会执行' not in hint['message'] for hint in hints)
