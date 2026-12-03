"""Declared formats and resolved provenance earn hints, never a refusal."""
from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from scripts.e2e import compose_cases as cc
from tests.agent.test_edit_workflow import TID, _edit
from tests.agent.test_edit_workflow import adapter as adapter
from topdown_agent.runtime.dag_plan import connect_warnings, edge_warnings
from topdown_agent.runtime.plan_run import RunRequest, plan_run
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template

CASES = {case['id']: case for case in cc.load_cases()['cases']}
HINTS = [
    ('C13', 'a', 'FEATURE_FORMAT_RISK', ('search', 'feature', 'no_topfd_feature')),
    ('C20', 'a', 'PSM_TABLE_FORMAT_RISK', ('sage', 'iq', 'Philosopher')),
    ('C21', 'a_flashdeconv_mzml_into_msfragger', 'PROCESSED_SPECTRA_RISK', ('flash', 'search', 'mzML')),
    ('C21', 'b_diatracer_into_topfd', 'DIA_TOPDOWN_ROUTE_RISK', ('tracer', 'deconv', 'DIA')),
    ('C21', 'c_flashdeconv_tsv_into_percolator', 'PIN_TABLE_FORMAT_RISK', ('flash', 'perc', 'PIN')),
    ('C21', 'd_topfd_file_into_ionquant', 'AUXILIARY_FILE_ROLE_RISK', ('deconv', 'iq', 'glyco_masses', '未解析')),
    ('C16', 'a', 'OVERLAPPING_SEARCH_RESULTS', ('search_a', 'search_b', 'pep', '可能', '重复计数')),
]


def graph(cid, vid):
    variant = next(v for v in CASES[cid]['variants'] if v['id'] == vid)
    return cc.build_dag(variant)


def template(steps, edges):
    return validate({'id': 'hint-test', 'label': 'hint test', 'description': '',
                     'steps': steps, 'edges': edges}, specs=TOOL_SPECS)


def hints(warnings):
    return [w for w in warnings if w['code'] in {h[2] for h in HINTS}]


def assert_legal(steps, edges):
    report = preflight_template(template(steps, edges), specs=TOOL_SPECS,
                                fasta_path='/inputs/db.fasta')
    assert report.valid, report.errors
    assert not hints(edge_warnings(steps, edges, TOOL_SPECS))
    assert not hints([w.as_dict() for w in report.warnings])


@pytest.mark.parametrize('cid,vid,code,words', HINTS, ids=[f'{c}-{v}' for c,v,*_ in HINTS])
def test_declared_semantic_risk_is_nonblocking(cid, vid, code, words):
    steps, edges = graph(cid, vid)
    before = copy.deepcopy((steps, edges))
    found = [w for w in edge_warnings(steps, edges, TOOL_SPECS) if w['code'] == code]
    assert len(found) == 1, (cid, vid, found)
    warning = found[0]
    assert set(warning) == {'severity', 'code', 'field', 'message'}
    assert warning['severity'] == 'warning'
    assert all(word in warning['message'] for word in words), warning
    assert not any(word in warning['message'] for word in ('必崩溃', '已证实重复'))
    report = preflight_template(template(steps, edges), specs=TOOL_SPECS,
                                fasta_path='/inputs/db.fasta')
    assert report.valid, report.errors
    assert warning in [w.as_dict() for w in report.warnings]
    assert (steps, edges) == before


def test_disabled_topfd_feature_is_a_legal_counterexample():
    steps, edges = graph('C13', 'a')
    steps[-1]['params']['no_topfd_feature'] = True
    assert_legal(steps, edges)
    assert not hints(connect_warnings(steps[-2], steps[-1], TOOL_SPECS))


def test_philosopher_psms_into_ionquant_is_a_legal_counterexample():
    steps, edges = graph('C21', 'd_topfd_file_into_ionquant')
    steps = [s for s in steps if s['step_id'] != 'deconv']
    edges = [e for e in edges if 'deconv' not in e.values()]
    assert_legal(steps, edges)


def test_container_conversion_into_search_is_a_legal_counterexample():
    steps, edges = graph('C21', 'a_flashdeconv_mzml_into_msfragger')
    steps[0]['tool'] = 'msconvert'
    assert_legal(steps, edges)


def test_dia_derived_spectra_into_bottomup_search_is_a_legal_counterexample():
    steps, edges = graph('C21', 'b_diatracer_into_topfd')
    steps[-1]['tool'] = 'msfragger-closed'
    assert_legal(steps, edges)


def test_real_pin_into_percolator_is_a_legal_counterexample():
    steps, edges = graph('C21', 'c_flashdeconv_tsv_into_percolator')
    steps[0]['tool'] = 'msfragger-closed'
    assert_legal(steps, edges)


def test_glyco_mass_auxiliary_file_is_a_legal_counterexample():
    steps, edges = graph('C21', 'd_topfd_file_into_ionquant')
    next(s for s in steps if s['step_id'] == 'deconv')['tool'] = 'ptmshepherd'
    edges = [e for e in edges if e != {'from': 'convert', 'to': 'deconv'}]
    edges.append({'from': 'report', 'to': 'deconv'})
    assert_legal(steps, edges)


def test_separate_reports_for_parameter_comparison_are_legal():
    steps, edges = graph('C16', 'a')
    steps.extend([{'step_id': 'pep_b', 'tool': 'peptideprophet'},
                  {'step_id': 'report_b', 'tool': 'philosopher-report'}])
    edges.remove({'from': 'search_b', 'to': 'pep'})
    edges.extend([{'from': 'search_b', 'to': 'pep_b'}, {'from': 'pep_b', 'to': 'report_b'}])
    assert_legal(steps, edges)


def test_disjoint_bound_spectra_into_one_report_are_legal():
    steps, edges = graph('C16', 'a')
    steps[0]['tool'] = 'diaumpire'
    steps[0]['params'] = {}
    for step, suffix in zip(steps[1:3], ['_Q1.mzML', '_Q2.mzML']):
        step['inputs'] = {'spectra': {'from': 'convert.' + suffix}}
    assert_legal(steps, edges)


def test_overlap_is_traced_through_separate_container_converters():
    steps, edges = graph('C16', 'a')
    steps.append({'step_id': 'other_container', 'tool': 'msconvert'})
    edges.remove({'from': 'convert', 'to': 'search_b'})
    edges.append({'from': 'other_container', 'to': 'search_b'})
    assert len([w for w in edge_warnings(steps, edges, TOOL_SPECS)
                if w['code'] == 'OVERLAPPING_SEARCH_RESULTS']) == 1


@pytest.mark.parametrize('cid,vid,code,words', HINTS, ids=[f'{c}-{v}' for c,v,*_ in HINTS])
async def test_editor_complete_preflight_and_submission_agree(adapter, tmp_path, cid, vid, code, words):
    steps, edges = graph(cid, vid)
    fasta = tmp_path / 'db.fasta'
    fasta.write_text('>target\nMPEPTIDEK\n')
    raw = tmp_path / 'run.mzML'
    raw.write_text('<?xml version="1.0"?><mzML><run><spectrumList count="0"/></run></mzML>')
    if vid == 'b_diatracer_into_topfd':
        raw = tmp_path / 'run.d'
        raw.mkdir()
        (raw / 'analysis.tdf').write_bytes(b'plan-only fixture')
    for s in steps:
        if 'database_path' in TOOL_SPECS[s['tool']].param_defs:
            s['params']['database_path'] = str(fasta)
    ops = [{'op': 'add_step', **s} for s in steps]
    ops.extend({'op': 'connect', **e} for e in edges)
    edited = await _edit(adapter, ops)
    assert edited['ok'] is True, edited
    editor_report = edited['data']['preflight']
    assert editor_report['valid'] is True, editor_report['errors']
    expected = [w for w in edge_warnings(steps, edges, TOOL_SPECS) if w['code'] == code]
    assert len(expected) == 1
    draft = await adapter.preview_dag_execution(steps, edges, thread_id=TID, fasta_path=str(fasta))
    submitted = await plan_run(adapter, RunRequest(thread_id=TID, steps=steps, edges=edges,
                               raw_paths=[str(raw)], fasta_path=str(fasta)), submitting=True)
    assert draft['valid'] and submitted.valid, (draft['errors'], submitted.errors)
    for report in (editor_report, draft, submitted.report()):
        assert [w for w in report['warnings'] if w['code'] == code] == expected
    # Repeated connect ops must not repeat the same graph-level hint.
    applied = [w for entry in edited['data']['applied'] for w in entry.get('warnings', [])
               if w['code'] == code]
    assert applied == expected


def test_a_sage_dependency_does_not_override_resolved_philosopher_psms():
    steps, edges = graph('C21', 'd_topfd_file_into_ionquant')
    steps = [s for s in steps if s['step_id'] != 'deconv']
    edges = [e for e in edges if 'deconv' not in e.values()]
    steps.append({'step_id': 'other_engine', 'tool': 'sage'})
    edges.extend([{'from': 'convert', 'to': 'other_engine'}, {'from': 'other_engine', 'to': 'iq'}])
    next(s for s in steps if s['step_id'] == 'iq')['inputs'] = {'psms': {'from': 'report.tsv'}}
    assert_legal(steps, edges)


def test_topfd_feature_contract_is_a_legal_counterexample():
    steps, edges = graph('C13', 'a')
    steps[-2]['tool'] = 'topfd'
    assert_legal(steps, edges)


@pytest.mark.parametrize('cid,vid,code,words', HINTS, ids=[f'{c}-{v}' for c,v,*_ in HINTS])
def test_rules_follow_capabilities_and_real_ids(cid, vid, code, words):
    steps, edges = graph(cid, vid)
    ids = {s['step_id']: f'node_{i}' for i, s in enumerate(steps)}
    specs = {}
    for s in steps:
        alias = 'custom-' + s['tool']
        specs[alias] = replace(TOOL_SPECS[s['tool']], name=alias)
        s['step_id'], s['tool'] = ids[s['step_id']], alias
    edges = [{'from': ids[e['from']], 'to': ids[e['to']]} for e in edges]
    found = [w for w in edge_warnings(steps, edges + edges, specs) if w['code'] == code]
    assert len(found) == 1
    assert all(ids[word] in found[0]['message'] for word in words if word in ids)


@pytest.mark.parametrize('field,value', [
    ('inputs', {'feature': None}), ('inputs', {'feature': 'bad'}), ('inputs', 'bad'),
    ('params', 'bad'), ('params', [1]),
])
def test_connection_hints_do_not_break_edits_of_invalid_drafts(field, value):
    src = {'step_id': 'producer', 'tool': 'flashdeconv'}
    dst = {'step_id': 'consumer', 'tool': 'toppic', field: value}
    assert isinstance(connect_warnings(src, dst, TOOL_SPECS), list)


async def test_runtime_feature_override_is_used_by_the_submission_plan(adapter, tmp_path):
    steps, edges = graph('C13', 'a')
    draft = await adapter.preview_dag_execution(
        steps, edges, overrides={'search': {'no_topfd_feature': True}})
    assert draft['valid'], draft['errors']
    assert not hints(draft['warnings'])
