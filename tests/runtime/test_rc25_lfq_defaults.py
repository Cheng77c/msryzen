"""LFQ report defaults follow explicit parameters, manifest, then injections."""
import dataclasses
from pathlib import Path

import pytest

from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.runtime.test_samples_pairing import FASTA, INTERACT, TH, Rig, _files, store  # noqa: F401 -- fixtures by name
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.samples import SampleSet, group_runs_by_experiments
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,explicit', [
    ('no-manifest', None), ('ungrouped', None), ('grouped', None),
    ('grouped', []), ('grouped', ['chosen=*']), ('grouped', ['*']),
])
async def test_lfq_runtime_grouping_priority(tmp_path, store, monkeypatch, mode, explicit):
    rig = Rig(tmp_path, monkeypatch, pep_style='plain')
    seen = []

    monkeypatch.setitem(TOOL_SPECS, 'peptideprophet', rig._stub(
        TOOL_SPECS['peptideprophet'], 'peptideprophet', lambda inputs, out: [
            ('write', f'interact-{Path(p).stem}.pep.xml', INTERACT)
            for p in inputs if str(p).endswith('.pepXML')]))

    def build(params, inputs, out):
        if '__td_preview__' not in str(out):
            seen.append(dict(params))
        return ['/bin/true']

    monkeypatch.setitem(TOOL_SPECS, 'philosopher-report', dataclasses.replace(
        TOOL_SPECS['philosopher-report'], build_command=build))
    keys = [f'injection{i:02d}' for i in range(30 if mode == 'no-manifest' else 2)]
    files = _files(tmp_path, {f'{key}.raw': key for key in keys})
    rows = [dict(sample_key=k, file=files[f'{k}.raw'], experiment='treated' if mode == 'grouped' else None,
                 bio_rep='1' if mode == 'grouped' else None) for k in keys]
    samples = None if mode == 'no-manifest' else SampleSet.build(
        keys, [r['file'] for r in rows], rows=rows, manifest_id='lfq', version=1)
    params = {} if explicit is None else {'experiments': explicit}
    template = _Template('lfq', [
        _Step('convert', 'msconvert', map_over='samples' if samples else None),
        _Step('search', 'msfragger-closed'),
        _Step('validate', 'peptideprophet', {'combine': False}),
        _Step('report', 'philosopher-report', params),
        _Step('quant', 'ionquant'),
    ], [_Edge('convert', 'search'), _Edge('search', 'validate'),
        _Edge('validate', 'report'), _Edge('report', 'quant')])
    cfg = ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary='/bin/true', launcher='', version=None)
        for t in ('msconvert', 'msfragger-closed', 'peptideprophet', 'philosopher-report', 'ionquant')})
    jm = JobManager(service=ToolService(cfg), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    fasta = tmp_path / 'db.fasta'
    fasta.write_text(FASTA)
    await submit_workflow(jm, template=template, raw_files=list(files.values()), fasta_path=str(fasta),
                          output_root=tmp_path / 'out', samples=samples, thread_id=TH)
    assert seen, 'the report must be submitted'
    expected = explicit if explicit is not None else (
        [f'treated_1={key}' for key in keys] if mode == 'grouped' else ['*'])
    assert list(seen[0].get('experiments') or []) == expected, seen[0]
    groups = group_runs_by_experiments([Path(f'interact-{k}.pep.xml') for k in keys], seen[0]['experiments'])
    if mode == 'no-manifest':
        assert groups is not None and len(groups) == 30
