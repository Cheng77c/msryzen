"""CX-8 regressions: temporary data only."""
import errno
import os
from pathlib import Path

import pytest

from topdown_agent.service import specs, staging
from topdown_agent.service.execution import staging_io


def snapshot(root):
    return {str(p.relative_to(root)): None if p.is_dir() else p.read_bytes()
            for p in root.rglob('*')}


@pytest.mark.parametrize('shape', ['root', 'run', 'contains', 'alias'])
def test_legacy_destination_does_not_change_source(tmp_path, shape):
    out = tmp_path / 'out'
    legacy = out / '.staging-legacy'
    legacy.mkdir(parents=True)
    src = legacy
    if shape == 'run':
        src = legacy / 'run'
        src.mkdir()
    elif shape == 'contains':
        src = legacy / 'nested'
        src.mkdir()
    elif shape == 'alias':
        src = tmp_path / 'source-alias'
        src.symlink_to(legacy, target_is_directory=True)
    (src / 'data').write_text('SOURCE')
    old = out / 'old'
    old.write_text('USER')
    before = snapshot(legacy)
    refused = False
    try:
        staging.remove_staged(old, output_root=out, sources=[src], manifest={},
                              preserve=True, run_id='run')
    except staging.RemovalRefused:
        refused = True
    assert snapshot(legacy) == before, 'source directory changed'
    assert refused
    assert old.read_text() == 'USER'


def test_link_replacement_without_cow(tmp_path, monkeypatch):
    src = tmp_path / 'source'
    src.write_text('SOURCE')
    out = tmp_path / 'out'
    out.mkdir()
    dst = out / 'staged'
    monkeypatch.setattr(staging.fs, 'clone_file', lambda *a: False)
    staging.link_or_copy(src, dst)
    old_inode = dst.lstat().st_ino
    staging.replace_staged(dst, src, lambda p: staging.link_or_copy(src, p), output_root=out,
                           manifest=staging.created_manifest(out))
    assert src.read_text() == 'SOURCE'
    assert dst.samefile(src)
    assert dst.is_symlink()
    assert dst.lstat().st_ino != old_inode
    assert staging.created_manifest(out)['staged']['kind'] == 'symlink'


def test_spectra_replacement_reads_registration_root(tmp_path, monkeypatch):
    a = tmp_path / 'a' / 'a.mzML'
    b = tmp_path / 'b' / 'b.mzML'
    for src in (a, b):
        src.parent.mkdir()
        src.write_text('SOURCE')
    out = tmp_path / 'out'
    (out / 'spectra').mkdir(parents=True)
    monkeypatch.setattr(staging.fs, 'clone_file', lambda *a: False)
    with staging.run_scope(out, [a, b], 'run', {}):
        for src in (a, b):
            staging.link_or_copy(src, out / 'spectra' / src.name)
        specs._gather_spectra_dir([a, b], out, 'test')
    assert all(p.read_text() == 'SOURCE' for p in (a, b))
    assert all((out / 'spectra' / p.name).samefile(p) for p in (a, b))


@pytest.mark.parametrize('where', ['history', 'remove'])
@pytest.mark.parametrize('error', [errno.EACCES, errno.EIO])
def test_existence_errors_are_not_absence(tmp_path, monkeypatch, where, error):
    dst = tmp_path / 'staged'
    dst.write_text('DATA')
    entry = staging_io._staged_entry(tmp_path / 'source', dst)
    staging_io._write_staged_manifest(tmp_path, 'old', [entry])
    real_lstat = os.lstat
    def broken(path, *args, **kwargs):
        if Path(path) == dst:
            raise OSError(error, 'injected lstat failure')
        return real_lstat(path, *args, **kwargs)
    monkeypatch.setattr(os, 'lstat', broken)
    monkeypatch.setattr(Path, 'lstat', lambda self: broken(self))
    with pytest.raises(OSError, match='injected lstat failure'):
        if where == 'history':
            staging_io._reap_stale_staging(tmp_path, 'new')
        else:
            staging.remove_staged(dst, output_root=tmp_path, manifest={})
    assert dst.read_text() == 'DATA'
