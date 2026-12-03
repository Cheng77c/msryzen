"""Candidate writes invalidate a warmed registry, through the real agent tools."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.service import registry_cache, tool_status
from tests.service.test_registry import PACK
from tests.service._toolyaml import dump, write_tool_yaml


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['write_file', 'edit_file', 'copy_file', 'move_file', 'file_delete'])
async def test_candidate_mutation_invalidates(tmp_path, monkeypatch, operation, file_workspace):
    monkeypatch.setenv('STUDIO_WORKSPACE', str(tmp_path / 'global'))
    ws = tmp_path / 'workspace'
    ws.mkdir()
    adapter = AgentAdapter(Mock(), Mock(), ws)
    config = await file_workspace(adapter)
    tools = {tool.name: tool.with_config(config) for tool in build_file_tools(adapter)}
    target = ws / '.msryzen' / 'toolpacks' / 'ws-demo' / 'tool.yaml'
    target.parent.mkdir(parents=True)
    text = dump(PACK)
    if operation in ('edit_file', 'file_delete'):
        target.write_text(text)
    source = ws / 'candidate.yaml'
    source.write_text(text)
    before = await registry_cache.revision(str(ws), None)
    epoch = tool_status.epoch()
    args = {
        'write_file': {'file_path': str(target), 'text': text},
        'edit_file': {'file_path': str(target), 'old_string': 'version: \'1.0\'', 'new_string': 'version: \'2.0\''},
        'copy_file': {'source_path': str(source), 'destination_path': str(target)},
        'move_file': {'source_path': str(source), 'destination_path': str(target)},
        'file_delete': {'file_path': str(target)},
    }[operation]
    answer = await tools[operation].ainvoke(args)
    assert not answer.startswith('Error'), answer
    assert tool_status.epoch() > epoch
    assert await registry_cache.revision(str(ws), None) != before


@pytest.mark.asyncio
async def test_move_candidate_into_existing_directory_invalidates(tmp_path, monkeypatch, file_workspace):
    monkeypatch.setenv('STUDIO_WORKSPACE', str(tmp_path / 'global'))
    ws = tmp_path / 'workspace'
    candidate = ws / 'staging' / 'toolpacks' / 'ws-demo'
    candidate.mkdir(parents=True)
    (ws / '.msryzen').mkdir()
    write_tool_yaml(candidate, dump(PACK))
    adapter = AgentAdapter(Mock(), Mock(), ws)
    config = await file_workspace(adapter)
    tools = {tool.name: tool.with_config(config) for tool in build_file_tools(adapter)}
    before = await registry_cache.revision(str(ws), None)
    epoch = tool_status.epoch()
    answer = await tools['move_file'].ainvoke({'source_path': str(candidate.parent),
                                               'destination_path': str(ws / '.msryzen')})
    assert not answer.startswith('Error'), answer
    assert (ws / '.msryzen' / 'toolpacks' / 'ws-demo' / 'tool.yaml').is_file()
    assert tool_status.epoch() > epoch
    assert await registry_cache.revision(str(ws), None) != before


@pytest.mark.asyncio
async def test_partial_directory_delete_invalidates(tmp_path, monkeypatch, file_workspace):
    from topdown_agent.agent.tools import file_ops
    monkeypatch.setenv('STUDIO_WORKSPACE', str(tmp_path / 'global'))
    monkeypatch.setattr(registry_cache, '_clock', lambda: 100.0)
    ws = tmp_path / 'workspace'
    target = ws / '.msryzen' / 'toolpacks' / 'ws-demo'
    target.mkdir(parents=True)
    manifest = target / 'tool.yaml'
    manifest.write_text(dump(PACK))
    before = await registry_cache.revision(str(ws), None)
    adapter = AgentAdapter(Mock(), Mock(), ws)
    config = await file_workspace(adapter)
    tools = {tool.name: tool.with_config(config) for tool in build_file_tools(adapter)}
    def partial_delete(path):
        assert path.resolve() == target.resolve()
        assert manifest.resolve().is_relative_to(tmp_path.resolve())
        manifest.unlink()
        raise OSError('partial deletion')
    monkeypatch.setattr(file_ops.shutil, 'rmtree', partial_delete)
    answer = await tools['file_delete'].ainvoke({'file_path': str(target)})
    assert json.loads(answer)['error_code'] == 'INTERNAL_ERROR', answer
    assert target.exists() and not manifest.exists()
    assert await registry_cache.revision(str(ws), None) != before
