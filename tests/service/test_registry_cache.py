"""Explicit stamps, TTL, workspace isolation, concurrency and failed scans."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
import yaml

from topdown_agent.service import registry, registry_cache, tool_status, tool_supply, trust, user_packs
from tests.service.test_registry import PACK
from tests.service._toolyaml import write_tool_yaml


@pytest.fixture
def scans(monkeypatch):
    calls = []
    def scan(workspace):
        calls.append(workspace)
        return registry.RegistryView({}, {})
    monkeypatch.setattr(registry, 'view', scan)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize('signal', ['invalidate', 'generation', 'trust', 'ttl', 'workspace'])
async def test_registry_cache_invalidation(scans, monkeypatch, signal):
    now = [100.0]
    monkeypatch.setattr(registry_cache, '_clock', lambda: now[0])
    await registry_cache.revision('a', None)
    await registry_cache.revision('a', None)
    assert scans == ['a']
    workspace = 'a'
    if signal == 'invalidate':
        tool_status.invalidate()
    elif signal == 'generation':
        generation = tool_supply.generation()
        monkeypatch.setattr(tool_supply, 'generation', lambda: generation + 1)
    elif signal == 'trust':
        revision = trust.revision()
        monkeypatch.setattr(trust, 'revision', lambda: revision + 1)
    elif signal == 'ttl':
        now[0] += 5.001
    else:
        workspace = 'b'
    await registry_cache.revision(workspace, None)
    assert scans == ['a', workspace]


@pytest.mark.asyncio
async def test_changed_during_scan_is_not_published(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []
    def compute(workspace, service):
        calls.append(workspace)
        if len(calls) == 1:
            entered.set()
            assert release.wait(3)
            return registry.RegistryView({}, {}), 'old'
        return registry.RegistryView({}, {}), 'new'
    monkeypatch.setattr(registry_cache, '_compute', compute)
    first = asyncio.create_task(registry_cache.revision('a', None))
    assert await asyncio.to_thread(entered.wait, 3)
    tool_status.invalidate()
    second = asyncio.create_task(registry_cache.revision('a', None))
    release.set()
    assert await asyncio.gather(first, second) == ['new', 'new']
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_cancelled_poller_does_not_overlap_scans(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    active = []
    def compute(workspace, service):
        assert not active
        active.append(True)
        entered.set()
        assert release.wait(3)
        active.pop()
        return registry.RegistryView({}, {}), 'rev'
    monkeypatch.setattr(registry_cache, '_compute', compute)
    first = asyncio.create_task(registry_cache.revision('a', None))
    assert await asyncio.to_thread(entered.wait, 3)
    first.cancel()
    second = asyncio.create_task(registry_cache.revision('a', None))
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert await second == 'rev'


@pytest.mark.asyncio
async def test_failed_scan_can_retry(monkeypatch):
    calls = []
    def compute(*args):
        calls.append(1)
        if len(calls) == 1:
            raise OSError('unavailable')
        return registry.RegistryView({}, {}), 'recovered'
    monkeypatch.setattr(registry_cache, '_compute', compute)
    with pytest.raises(OSError, match='unavailable'):
        await registry_cache.revision('a', None)
    assert await registry_cache.revision('a', None) == 'recovered'


@pytest.mark.asyncio
async def test_install_and_remove_invalidate_warm_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('STUDIO_WORKSPACE', str(tmp_path / 'global'))
    source = tmp_path / 'source'
    source.mkdir()
    write_tool_yaml(source, yaml.safe_dump(PACK))
    before = await registry_cache.revision(None, None)
    await asyncio.to_thread(user_packs.install, str(source), 'ws-demo')
    installed = await registry_cache.revision(None, None)
    assert before != installed
    await asyncio.to_thread(user_packs.remove, 'ws-demo')
    assert await registry_cache.revision(None, None) == before


@pytest.mark.asyncio
async def test_remove_cleanup_failure_invalidates_warm_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('STUDIO_WORKSPACE', str(tmp_path / 'global'))
    source = tmp_path / 'source'
    source.mkdir()
    write_tool_yaml(source, yaml.safe_dump(PACK))
    await asyncio.to_thread(user_packs.install, str(source), 'ws-demo')
    before = await registry_cache.revision(None, None)
    epoch = tool_status.epoch()
    def fail(path):
        assert path.resolve().is_relative_to(tmp_path.resolve())
        raise OSError('cleanup failed')
    monkeypatch.setattr(user_packs.shutil, 'rmtree', fail)
    with pytest.raises(OSError, match='cleanup failed'):
        await asyncio.to_thread(user_packs.remove, 'ws-demo')
    assert not (user_packs.tool_settings.user_packs_dir() / 'ws-demo').exists()
    assert tool_status.epoch() > epoch
    assert await registry_cache.revision(None, None) != before
