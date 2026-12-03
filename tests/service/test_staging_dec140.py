"""DEC-140: usable staging without weakening source-entry protection."""
import asyncio
import ctypes
import errno
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.platform_layer import fs
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import runner, specs, staging
from topdown_agent.service.execution import staging_io
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.specs import ToolSpec


def file(p, text='ORIGINAL'):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


@pytest.fixture
def unsupported(monkeypatch):
    def rename(*args):
        ctypes.set_errno(errno.EINVAL)
        return -1
    monkeypatch.setattr(ctypes, 'CDLL', lambda *a, **kw: SimpleNamespace(renameat2=rename))


@pytest.mark.parametrize('copy', [staging.copy_path, staging_io._copy_input])
def test_directory_copy_needs_no_rename(tmp_path, monkeypatch, copy):
    src = file(tmp_path / 'source.d' / 'data').parent
    dst = tmp_path / 'copy.d'
    def forbidden(*a, **kw):
        pytest.fail('directory copy must not rename a temporary directory')
    monkeypatch.setattr(fs, 'rename_noreplace', forbidden)
    copy(src, dst)
    assert (dst / 'data').read_text() == 'ORIGINAL'
    assert not os.path.samefile(src / 'data', dst / 'data')


@pytest.mark.parametrize('copy', [staging.copy_path, staging_io._copy_input])
def test_directory_copy_failure_cleans_only_own_partial(tmp_path, monkeypatch, copy):
    src = file(tmp_path / 'source.d' / 'data').parent
    dst = tmp_path / 'copy.d'
    def broken(src, dst, **kw):
        file(Path(dst) / 'partial')
        raise OSError('copy interrupted')
    monkeypatch.setattr(staging.shutil, 'copytree', broken)
    with pytest.raises(OSError, match='copy interrupted'):
        copy(src, dst)
    assert not dst.exists()
    assert (src / 'data').read_text() == 'ORIGINAL'
    dst.mkdir()
    file(dst / 'USER')
    with pytest.raises(FileExistsError):
        copy(src, dst)
    assert (dst / 'USER').read_text() == 'ORIGINAL'


@pytest.mark.parametrize('shape', ['symlink', 'dangling', 'hardlink'])
def test_unrecorded_link_can_be_removed_but_source_entry_cannot(tmp_path, shape):
    src = file(tmp_path / 'data' / 'a')
    node = tmp_path / 'node'
    node.mkdir()
    dst = node / 'a'
    if shape == 'hardlink':
        os.link(src, dst)
    else:
        dst.symlink_to(src if shape == 'symlink' else tmp_path / 'missing')
    staging.remove_leftover(dst, src, root=node)
    assert not os.path.lexists(dst)
    assert src.read_text() == 'ORIGINAL'
    assert not (node / '.staging-legacy').exists()
    with pytest.raises(staging.RemovalRefused):
        staging.remove_staged(src, output_root=tmp_path, sources=(src,), manifest={})


@pytest.mark.parametrize('directory', [False, True])
def test_remounted_copy_recognized_and_added_children_preserved(tmp_path, directory):
    src = file(tmp_path / 'data' / 'source' / 'payload') if directory else file(tmp_path / 'data' / 'source')
    src = src.parent if directory else src
    node = tmp_path / 'node'
    node.mkdir()
    dst = node / src.name
    staging.copy_path(src, dst)
    ledger = node / '.run' / 'staging-created.json'
    rows = json.loads(ledger.read_text())
    rows[src.name]['device'] += 1
    ledger.write_text(json.dumps(rows))
    assert src.name in staging.created_manifest(node)
    if directory:
        file(dst / 'USER')
        assert src.name not in staging.created_manifest(node)
        staging.remove_leftover(dst, src, root=node)
        assert len(list((node / '.staging-legacy').rglob('USER'))) == 1
    else:
        staging.remove_leftover(dst, src, root=node)
        assert not (node / '.staging-legacy').exists()
    assert not dst.exists()


def test_legacy_retains_latest_generation_and_reports_bytes(tmp_path):
    # DEC-151: every generation is kept (nothing unprovable is auto-deleted); bytes still reported.
    node = tmp_path / 'node'
    node.mkdir()
    for i in range(3):
        old = file(node / 'old' / 'payload', f'OLD-{i}').parent
        metadata = {}
        with staging.run_scope(node, (), f'run{i}', metadata):
            staging.remove_leftover(old, root=node)
        kept = sorted(p.read_text() for p in (node / '.staging-legacy').rglob('payload'))
        assert kept == [f'OLD-{j}' for j in range(i + 1)]
        assert metadata['staging_legacy'][0]['bytes'] == 5


def _symlink_into_node(tmp_path, monkeypatch):
    monkeypatch.setenv('STUDIO_WORKSPACE', str(tmp_path / 'ws'))
    (tmp_path / 'ws').mkdir()
    node = tmp_path / 'node'
    real = file(node / 'a.mzML', 'ONLY-COPY-OF-USER-DATA')
    src = tmp_path / 'user' / 'a.mzML'
    src.parent.mkdir()
    src.symlink_to(real)
    return node, real, src


@pytest.mark.parametrize('entry', ['stage_link', 'stage_copy', 'builder_remove_leftover'])
def test_e6_symlinked_source_resolving_into_node_is_not_removed(tmp_path, monkeypatch, entry):
    """OPUS-FINAL A1/E6: the file a symlinked source resolves to is never a hardlink alias."""
    node, real, src = _symlink_into_node(tmp_path, monkeypatch)
    with pytest.raises(staging.RemovalRefused):
        if entry == 'builder_remove_leftover':
            staging.remove_leftover(node / 'a.mzML', src, root=node)
        else:
            staging_io._stage_input_path(src, node, staging_mode=entry.removeprefix('stage_'))
    assert real.is_file() and not real.is_symlink()
    assert real.read_text() == 'ONLY-COPY-OF-USER-DATA'
    assert src.exists()


def test_e6_recorded_hardlink_resolving_from_symlinked_source_is_not_removed(tmp_path, monkeypatch):
    """A1, _protect: an old ledger row saying hardlink does not let the resolved source go."""
    node, real, src = _symlink_into_node(tmp_path, monkeypatch)
    manifest = {staging._ledger_key(node, real): {'kind': 'hardlink', 'source': str(src),
                                                  'inode': real.lstat().st_ino}}
    with pytest.raises(staging.RemovalRefused):
        staging.remove_staged(real, output_root=node, sources=(src,), manifest=manifest)
    assert real.read_text() == 'ONLY-COPY-OF-USER-DATA'


def test_e7_displaced_user_original_survives_later_retention(tmp_path, monkeypatch):
    """OPUS-FINAL A2/E7: a user's in-place original moved to legacy is never pruned."""
    monkeypatch.setenv('STUDIO_WORKSPACE', str(tmp_path / 'ws'))
    (tmp_path / 'ws').mkdir()
    node = tmp_path / 'node'
    orig = file(node / 'a.mzML', 'USER-ORIGINAL-IN-NODE-DIR')
    file(node / 'b.mzML', 'unknown old item b')
    other_a = file(tmp_path / 'data' / 'a.mzML', 'other a')
    other_b = file(tmp_path / 'data' / 'b.mzML', 'other b')
    for rid, src in (('r1', orig), ('r2', other_a), ('r3', other_b)):
        with staging.run_scope(node, (src,), rid, {}):
            staging_io._stage_input_path(src, node, staging_mode='link')
    legacy = node / '.staging-legacy'
    survivors = [p for p in legacy.rglob('a.mzML-*') if p.suffix != '.json' and not p.is_symlink()]
    assert [p.read_text() for p in survivors] == ['USER-ORIGINAL-IN-NODE-DIR']
    assert sorted(p.name for p in legacy.iterdir()) == ['r2', 'r3']


@pytest.mark.parametrize('dangling', [False, True])
def test_nfs_symlink_move_recreates_link(tmp_path, unsupported, monkeypatch, dangling):
    src = tmp_path / 'link'
    src.symlink_to('missing' if dangling else file(tmp_path / 'target'))
    value = os.readlink(src)
    def no_hardlink(*a, **kw):
        pytest.fail('NFS symlinks must not be moved with hard links')
    monkeypatch.setattr(fs.os, 'link', no_hardlink)
    dst = tmp_path / 'moved'
    fs.rename_noreplace(src, dst)
    assert os.readlink(dst) == value
    assert not os.path.lexists(src)


async def test_copy_mode_stages_all_inputs_before_tool_rewrites(tmp_path, monkeypatch):
    monkeypatch.setenv('STUDIO_WORKSPACE', str(tmp_path / 'ws'))
    monkeypatch.setenv('STUDIO_TOOL_SANDBOX_DISABLED', '1')
    sources = [file(tmp_path / 'data' / name) for name in ('s.txt', 'db.fasta')]
    node = tmp_path / 'node'
    seen = []
    def command(params, inputs, out):
        seen.extend(inputs)
        return [sys.executable, '-c', 'import pathlib,sys; [pathlib.Path(p).write_text("TOOL") for p in sys.argv[1:]]', *map(str, inputs)]
    spec = ToolSpec(name='dec140', default_binary=sys.executable, version='test',
                    supported_input_extensions=('.txt', '.fasta'), param_defs={}, expected_output_patterns=(),
                    build_command=command,
                        hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda *a: None},
                        copy_reason='modifies_inputs',
                        origin='user')
    ins = tuple(InputSpec(path=str(p), input_type=InputType.PRIMARY if i == 0 else InputType.EXTERNAL,
                          name=p.name) for i,p in enumerate(sources))
    result = await runner.run_tool_process(spec, ins, node, {'binary_path': sys.executable, 'run_id': 'run'}, ToolServiceConfig())
    assert result.status == 'completed', result.error_message
    assert len(seen) == 2
    assert all(p.is_relative_to(node) for p in seen)
    assert all(p.read_text() == 'ORIGINAL' for p in sources)
