import pytest

from tests.runtime.test_root_shard_inputs import (
    FASTA,
    RAWS,
    _axis,
    _reader,
    _run,
    _Step,
    _Template,
    fake_svc,
    manager,
    store,
)
from topdown_agent.runtime import dag_runner
from topdown_agent.runtime.dag_plan import compile_execution_plan
from topdown_agent.service import binding
from topdown_agent.templates.models import InputBinding


@pytest.mark.parametrize('mode', ['samples', 'auto-manifest', 'auto-no-manifest'])
@pytest.mark.parametrize('explicit', [False, True])
async def test_adapter_root_shard_preflight_matches_execution(
        manager, fake_svc, tmp_path, monkeypatch, mode, explicit):
    _reader(monkeypatch, 'adapter')
    axis, samples = _axis(mode)
    inputs = ((InputBinding('database', 'workflow.fasta'),
               InputBinding('spectra', 'workflow.raw')) if explicit else ())
    step = _Step('read', 'sample-reader', inputs=inputs, map_over=axis)
    template = _Template('adapter-shard-preflight', [step], [])
    constructions = {}
    previews = []
    original_paths = dag_runner.step_input_paths

    def capture_paths(*args, **kwargs):
        result = original_paths(*args, **kwargs)
        key = kwargs.get('sample_key') or kwargs.get('shard_id')
        if key is not None:
            constructions[key] = result[1]
        return result

    monkeypatch.setattr(dag_runner, 'step_input_paths', capture_paths)
    role_resolver = getattr(binding, 'resolve_role_inputs', None)
    if role_resolver is not None:
        def capture_roles(*args, **kwargs):
            result = role_resolver(*args, **kwargs)
            previews.append({record['role']: record['files'] for record in result.bindings})
            return result

        monkeypatch.setattr(binding, 'resolve_role_inputs', capture_roles)
    options = {'raw_paths': RAWS, 'samples': samples, 'fasta_given': True}
    if role_resolver is not None:
        options['fasta_path'] = FASTA
    plan = compile_execution_plan(template, **options)
    assert not plan.missing_inputs
    assert set(constructions) == {'A', 'B'}, 'preflight did not resolve every adapter shard'
    for key, raw in zip(('A', 'B'), RAWS):
        expected = {'database': ['/workflow/target.fasta'], 'spectra': [raw]}
        assert expected in previews
        assert set(constructions[key]) == {'/workflow/target.fasta', raw}
    constructions.clear()
    _, nodes = await _run(manager, fake_svc, tmp_path, step, samples)
    for key, raw in zip(('A', 'B'), RAWS):
        actual = [item.path for item in nodes[f'read[{key}]'].inputs]
        assert set(actual) == {FASTA, raw}
        assert set(constructions[key]) == set(actual)
