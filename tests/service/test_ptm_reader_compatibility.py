"""Submission compatibility and diagnostics for hand-written TopPIC tables."""
import json
import subprocess
from pathlib import Path

import pytest

from tests.ptm_fixtures import FASTA, MSALIGN
from topdown_agent.service.modification_contract import (
    modification_configuration,
    modification_file_hints,
)
from topdown_agent.service.resource_check import check_ptm_file
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks

BASELINE_TABLES = [
    ',12.5,K,any,-1\n',
    'Neutral,12.5,K,any,-1\n' + '# neutral annotation\n' * 54000,
    'Neutral,12.5,Z,any,-1\n',
    'Neutral,12.5, K,any,-1\n',
    'Neutral,12.5,K, any,-1\n',
    'Neutral,12.5,K,any,2147483648\n',
    'Neutral,12.5,K,any,-1\nNeutral,2,Q,N-term,-1\n',
    'Neutral,nan,K,any,-1\n',
]


def _inputs(tmp_path, table):
    fasta, ions, mod = (tmp_path / name for name in ('seq.fasta', 'ions.msalign', 'mods.txt'))
    fasta.write_text(FASTA)
    ions.write_text(MSALIGN)
    mod.write_text(table)
    return (ions, fasta), mod


def _native(tmp_path, params, inputs):
    binary = Path('/usr/bin/toppic')
    if not binary.is_file():
        pytest.skip('TopPIC binary unavailable')
    import resource
    command = TOOL_SPECS["toppic"].build_command({**params, 'binary_path': str(binary),
        'threads': 1, 'skip_html_folder': True, 'num_shift': 0}, inputs, tmp_path)
    run = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=90,
                         preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))
    log = tmp_path / 'engine.log'
    log.write_text(run.stdout + run.stderr)
    (tmp_path / 'native-facts.json').write_text(json.dumps({
        'command': command, 'exit_code': run.returncode, 'log': 'engine.log',
    }, indent=2))
    assert '1.8.1' in log.read_text(), log.read_text()
    return run, log


@pytest.mark.parametrize('table', BASELINE_TABLES,
    ids=['empty-name', 'large-comments', 'residue', 'residue-space', 'position-space',
         'int-range', 'duplicate-name', 'nonfinite'])
def test_baseline_accepted_table_remains_accepted(tmp_path, table):
    inputs, mod = _inputs(tmp_path, table)
    assert not any(f.blocking for f in check_ptm_file(mod))
    checks.validate_inputs(TOOL_SPECS["toppic"], inputs, {'variable_ptm_file_name': str(mod), 'no_topfd_feature': True})


@pytest.mark.parametrize('table', BASELINE_TABLES[:2], ids=['empty-name', 'large-comments'])
def test_officially_readable_tables_reach_real_engine(tmp_path, table):
    inputs, mod = _inputs(tmp_path, table)
    params = {'variable_ptm_file_name': str(mod), 'variable_ptm_num': 1, 'no_topfd_feature': True}
    checks.validate_inputs(TOOL_SPECS["toppic"], inputs, params)
    run, log = _native(tmp_path, params, inputs)
    assert run.returncode == 0, log.read_text()
    assert 'Variable PTM search - finished.' in log.read_text()


def test_large_table_is_unverified_without_an_inactive_claim(tmp_path):
    _, mod = _inputs(tmp_path, BASELINE_TABLES[1])
    params = {'variable_ptm_file_name': str(mod), 'variable_ptm_num': 1}
    hints = modification_file_hints(TOOL_SPECS["toppic"], params, tmp_path)
    assert hints and any('未完整核实' in h['message'] for h in hints)
    assert all('不会执行' not in h['message'] for h in hints)
    validation = modification_configuration(TOOL_SPECS["toppic"], params)['file_validation']['variable_ptm_file_name']
    assert validation['valid'] is None
    assert '未完整核实' in validation['message']


def test_attached_table_option_receipt_matches_real_engine(tmp_path):
    inputs, mod = _inputs(tmp_path, 'Neutral,12.5,K,any,-1\n')
    params = {'variable_ptm_num': 1, 'no_topfd_feature': True, 'extra_cmdline': '-b' + str(mod)}
    checks.validate_inputs(TOOL_SPECS["toppic"], inputs, params)
    run, log = _native(tmp_path, params, inputs)
    assert run.returncode == 0, log.read_text()
    assert 'Variable PTM search - finished.' in log.read_text()
    from topdown_agent.service.modification_contract import observe_modifications
    record = observe_modifications(modification_configuration(TOOL_SPECS["toppic"], params), log)
    (tmp_path / 'receipt.json').write_text(json.dumps(record, indent=2))
    assert record['variable_search_executed'] is True
    assert not any('不会执行' in h['message'] for h in record['hints'])
    assert record['loaded_variable_modifications'] == [
        {'name': 'Neutral', 'mass': 12.5, 'residues': 'K', 'position': 'any', 'unimod_id': -1}]
    assert record['load_verification'] == 'engine_parameter_log'


@pytest.mark.parametrize('table,reason,valid', [
    ('Neutral,12.5, K,any,-1\n', '残基', False),
    ('Neutral,12.5,K, any,-1\n', '位置', False),
    ('Neutral,12.5,K,any,2147483648\n', '范围', None),
])
def test_field_diagnostic_agrees_with_real_reader_without_new_refusal(tmp_path, table, reason, valid):
    inputs, mod = _inputs(tmp_path, table)
    params = {'variable_ptm_file_name': str(mod), 'variable_ptm_num': 1, 'no_topfd_feature': True}
    checks.validate_inputs(TOOL_SPECS["toppic"], inputs, params)
    run, log = _native(tmp_path, params, inputs)
    assert run.returncode != 0, log.read_text()
    assert 'Variable PTM search - finished.' not in log.read_text()
    record = modification_configuration(TOOL_SPECS["toppic"], params)
    diagnostic = record['file_validation']['variable_ptm_file_name']
    assert diagnostic['valid'] is valid
    assert reason in diagnostic['message']
    assert record['configured_variable_modifications'] == []
