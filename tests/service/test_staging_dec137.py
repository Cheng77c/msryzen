"""CX-7 regression cases; all filesystem data belongs to tmp_path."""
import os
import sys
from pathlib import Path

import pytest

from topdown_agent.platform_layer import fs
from topdown_agent.service import runner, staging
from topdown_agent.service.execution import staging_io
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service.specs import ToolSpec


def _spec(**kw):
    base = dict(name="lifecycle-tool", default_binary=sys.executable, version="test",
                supported_input_extensions=(".mzML", ".d"), param_defs={}, expected_output_patterns=(),
                build_command=lambda params, inputs, out: [sys.executable, "-c", "pass"],
                hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda *a: None},
                copy_reason="modifies_inputs", modifies_inputs=True)
    base.update(kw)
    return ToolSpec(**base)


def file(p, value='DATA'):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(value)
    return p


def test_cx01_all_inputs_are_protected(tmp_path):
    src = file(tmp_path / 'node' / 'in.mzML')
    _, ledger = staging_io._prepare_inputs(_spec(), (InputSpec(path=str(src), input_type=InputType.PRIMARY, name=src.name),), src.parent)
    assert src in ledger.sources


@pytest.mark.parametrize('shape', ['hardlink', 'symlink', 'parent', 'junction'])
def test_cx02_03_copy_claim_cannot_delete_source_alias(tmp_path, monkeypatch, shape):
    src = file(tmp_path / 'source' / 'a')
    out = tmp_path / 'out'
    out.mkdir()
    dst = out / 'a'
    if shape == 'hardlink':
        os.link(src, dst)
    elif shape == 'symlink':
        dst.symlink_to(src)
        src = dst  # a source may itself be a symlink directory entry
    elif shape == 'parent':
        alias = tmp_path / 'parent'
        alias.symlink_to(out, target_is_directory=True)
        dst.write_text('DATA')
        src = alias / 'a'
    else:
        dst.mkdir()
        src = file(dst / 'source')
        monkeypatch.setattr(os.path, 'isjunction', lambda p: Path(p) == dst, raising=False)
        src = dst
    with pytest.raises(staging.RemovalRefused):
        staging.remove_staged(dst, output_root=out, sources=[src], manifest=staging.manifest_of(out, dst))
    assert src.exists()


def test_cx04_missing_source_refuses(tmp_path):
    dst = file(tmp_path / 'a')
    with pytest.raises(staging.RemovalRefused):
        staging.remove_staged(dst, output_root=tmp_path, sources=[tmp_path / 'missing'], manifest=staging.manifest_of(tmp_path, dst))
    assert dst.read_text() == 'DATA'


def test_cx05_leftover_is_preserved_not_claimed(tmp_path):
    dst = file(tmp_path / 'node' / 'old' / 'user.txt').parent
    staging.remove_leftover(dst, root=dst.parent)
    kept = list((dst.parent / '.staging-legacy').rglob('user.txt'))
    assert len(kept) == 1 and kept[0].read_text() == 'DATA'


@pytest.mark.parametrize('alias', [False, True])
def test_cx06_directory_containing_source_is_protected(tmp_path, alias):
    dst = tmp_path / 'copy'
    src = file(dst / 'input')
    if alias:
        outside = tmp_path / 'alias'
        os.link(src, outside)
        src = outside
        # WINFIX-G5: the name inside is only another hard link of the source: that entry goes,
        # the source keeps its own name and bytes.
        assert staging.remove_staged(dst, output_root=tmp_path, sources=[src], manifest=staging.manifest_of(tmp_path, dst))
        assert not dst.exists() and os.stat(src).st_nlink == 1
    else:
        with pytest.raises(staging.RemovalRefused):
            staging.remove_staged(dst, output_root=tmp_path, sources=[src], manifest=staging.manifest_of(tmp_path, dst))
    assert src.read_text() == 'DATA'


def test_cx07_nested_missing_error_propagates(tmp_path, monkeypatch):
    dst = tmp_path / 'copy'
    dst.mkdir()
    def broken(*a, **kw):
        raise FileNotFoundError('nested child vanished')
    monkeypatch.setattr(staging.shutil, 'rmtree', broken)
    with pytest.raises(FileNotFoundError, match='nested child'):
        staging.remove_staged(dst, output_root=tmp_path, manifest=staging.manifest_of(tmp_path, dst))


def test_cx08_successful_discard_reports_failure(tmp_path, monkeypatch):
    dst = file(tmp_path / 'owned')
    def broken(*a, **kw):
        raise OSError('cleanup failure')
    monkeypatch.setattr(staging, 'remove_staged', broken)
    with pytest.raises(OSError, match='cleanup failure'):
        staging.discard(dst)


def test_cx11_clone_eexist_keeps_target(tmp_path):
    src = file(tmp_path / 'source')
    dst = file(tmp_path / 'destination', 'USER')
    assert fs.clone_file(src, dst) is False
    assert dst.read_text() == 'USER'


@pytest.mark.parametrize('named', [False, True])
def test_cx13_15_old_copy_is_preserved_and_restaged(tmp_path, named):
    src = file(tmp_path / 'data' / 'input.d' / 'f').parent
    out = tmp_path / 'node'
    old = file(out / 'input.d' / 'user-added', 'USER').parent
    old_stat = old.stat()
    ledger = staging_io._StagedPaths(out)
    if named:
        staging_io._stage_with_name(src, out, old.name, staging_mode='copy', ledger=ledger)
    else:
        staging_io._stage_input_path(src, out, staging_mode='copy', ledger=ledger)
    kept = list((out / '.staging-legacy').rglob('user-added'))
    assert len(kept) == 1 and kept[0].read_text() == 'USER'
    assert kept[0].parent.stat().st_ino == old_stat.st_ino
    assert (old / 'f').read_text() == 'DATA'


def test_cx14_history_mtime_does_not_claim_user_directory(tmp_path):
    import json
    out = tmp_path / 'node'
    source = file(tmp_path / 'source' / 'payload').parent
    old = file(out / 'input.d' / 'payload', 'DATA').parent
    entry = staging_io._staged_entry(source, old)      # the inventory proves the copy was untouched
    staging_io._write_staged_manifest(out, 'old', [entry])
    file(old / 'user-added', 'USER')
    staging_io._reap_stale_staging(out, 'new')
    assert (old / 'user-added').read_text() == 'USER'


@pytest.mark.parametrize('outcome', ['ok', 'failed', 'rewrite', 'sidewrite'])
@pytest.mark.parametrize('shape', ['in_place', 'hardlink', 'symlink', 'parent', 'junction'])
@pytest.mark.asyncio
async def test_cx09_runner_lifecycle(tmp_path, monkeypatch, outcome, shape):
    # Integrity comparison still checks in-place, alias, and junction input shapes.
    monkeypatch.setenv('STUDIO_WORKSPACE', str(tmp_path / 'ws'))
    src = file(tmp_path / 'data' / 'a.mzML')
    out = tmp_path / 'node'
    out.mkdir()
    if shape == 'in_place':
        src = file(out / 'a.mzML')
    elif shape == 'hardlink':
        alias = tmp_path / 'hard.mzML'
        os.link(src, alias)
        src = alias
    elif shape == 'symlink':
        alias = tmp_path / 'link.mzML'
        alias.symlink_to(src)
        src = alias
    elif shape in ('parent', 'junction'):
        alias = tmp_path / 'alias'
        alias.symlink_to(src.parent, target_is_directory=True)
        if shape == 'junction':
            monkeypatch.setattr(os.path, 'isjunction', lambda p: Path(p) == alias, raising=False)
        src = alias / src.name
    script = file(tmp_path / 'tool.py', "import pathlib,sys\np=pathlib.Path(sys.argv[1])\npathlib.Path('ran').write_text('yes')\n" +
                  ("p.write_text('CHANGED')\n" if outcome == 'rewrite' else "") +
                  ("p.with_name(p.name+'.side').write_text('SIDE')\n" if outcome == 'sidewrite' else "") +
                  ("sys.exit(7)\n" if outcome == 'failed' else ""))
    spec = _spec(build_command=lambda p, inputs, out: [sys.executable, str(script), str(inputs[0])])
    result = await runner.run_tool_process(spec, (InputSpec(path=str(src), input_type=InputType.PRIMARY, name=src.name),), out,
                                           {'binary_path': sys.executable, 'run_id': 'lifecycle'}, ToolServiceConfig())
    assert (out / 'ran').exists(), result.error_message
    assert (out / 'ran').read_text() == 'yes'
    assert result.status == ('failed' if outcome == 'failed' else 'completed'), result.error_message
    assert src.read_text() == 'DATA'
    assert not (tmp_path / 'data' / 'a.mzML.side').exists()


def test_cx03_bind_parent_identity_is_protected(tmp_path, monkeypatch):
    src = file(tmp_path / 'bind' / 'input')
    dst = file(tmp_path / 'out' / 'input')
    real_samefile = os.path.samefile
    def samefile(a, b):
        if {Path(a), Path(b)} == {src.parent, dst.parent}:
            return True
        return real_samefile(a, b)
    monkeypatch.setattr(os.path, 'samefile', samefile)
    with pytest.raises(staging.RemovalRefused):
        staging.remove_staged(dst, output_root=dst.parent, sources=[src], manifest=staging.manifest_of(dst.parent, dst))
    assert dst.exists()


def test_cx07_historical_cleanup_failure_propagates(tmp_path, monkeypatch):
    src = file(tmp_path / 'source')
    dst = file(tmp_path / 'node' / 'input')
    staging_io._write_staged_manifest(dst.parent, 'old', [staging_io._staged_entry(src, dst)])
    def broken(*args, **kw):
        raise OSError('cannot delete ledger item')
    monkeypatch.setattr(staging, 'remove_staged', broken)
    with pytest.raises(OSError, match='cannot delete ledger item'):
        staging_io._reap_stale_staging(dst.parent, 'new')


def test_cleanup_cannot_bypass_ledger(tmp_path):
    dst = file(tmp_path / 'user')
    ledger = staging_io._StagedPaths(tmp_path)
    ledger.append(dst)  # deliberately absent from the creation ledger
    with pytest.raises(OSError, match='not recorded'):
        staging_io._clean_staged(ledger)
    assert dst.read_text() == 'DATA'


@pytest.mark.asyncio
async def test_cx08_cleanup_error_is_in_run_record(tmp_path, monkeypatch):
    import json
    src = file(tmp_path / 'source' / 'a.mzML')
    def broken(self, path):
        raise OSError('injected cleanup failure')
    monkeypatch.setattr(staging_io._StagedPaths, 'delete', broken)
    out = tmp_path / 'node'
    result = await runner.run_tool_process(_spec(), (InputSpec(path=str(src), input_type=InputType.PRIMARY, name=src.name),), out,
                                           {'binary_path': sys.executable, 'run_id': 'cleanup'}, ToolServiceConfig())
    assert result.status == 'completed', result.error_message
    assert 'injected cleanup failure' in str(result.metadata['execution'].get('staging_cleanup_errors'))
    records = list((out / '.run').glob('*result*'))
    assert any('injected cleanup failure' in p.read_text() for p in records)


def test_old_source_alias_link_is_unlinked_but_never_the_source(tmp_path):
    src = file(tmp_path / 'source')
    alias = tmp_path / 'node' / 'alias'
    alias.parent.mkdir()
    alias.symlink_to(src)
    # DEC-140: a link needs no provenance; only the pointer goes, never the source.
    staging.remove_leftover(alias, src, root=alias.parent)
    assert not os.path.lexists(alias) and src.read_text() == 'DATA'
    with pytest.raises(staging.RemovalRefused):
        staging.remove_leftover(src, src, root=tmp_path)


def test_registered_hardlink_removes_only_its_own_entry(tmp_path):
    src = file(tmp_path / 'source')
    dst = tmp_path / 'link'
    os.link(src, dst)
    ledger = staging.manifest_of(tmp_path, dst, kind='hardlink')
    staging.remove_staged(dst, output_root=tmp_path, sources=[src], manifest=ledger)
    assert not dst.exists() and src.read_text() == 'DATA'


def test_registered_junction_uses_rmdir_not_recursive_delete(tmp_path, monkeypatch):
    src = file(tmp_path / 'source' / 'data').parent
    dst = tmp_path / 'junction'
    dst.symlink_to(src, target_is_directory=True)
    monkeypatch.setattr(os.path, 'isjunction', lambda p: Path(p) == dst, raising=False)
    calls = []
    monkeypatch.setattr(os, 'rmdir', lambda p: calls.append(Path(p)))
    staging.remove_staged(dst, output_root=tmp_path, sources=[src], manifest=staging.manifest_of(tmp_path, dst, kind='symlink'))
    assert calls == [dst] and (src / 'data').read_text() == 'DATA'


@pytest.mark.asyncio
async def test_cx15_runner_records_legacy_location(tmp_path):
    src = file(tmp_path / 'data' / 'a.mzML', 'NEW')
    out = tmp_path / 'node'
    file(out / 'a.mzML', 'USER')
    result = await runner.run_tool_process(_spec(), (InputSpec(path=str(src), input_type=InputType.PRIMARY, name=src.name),), out,
                                           {'binary_path': sys.executable, 'run_id': 'legacy'}, ToolServiceConfig())
    assert result.status == 'completed', result.error_message
    kept = result.metadata['execution'].get('staging_legacy', [])
    assert len(kept) == 1
    assert Path(kept[0]['preserved']).is_relative_to(out / '.staging-legacy' / 'legacy')
    assert Path(kept[0]['preserved']).read_text() == 'USER'
    assert src.read_text() == 'NEW'


def test_legacy_parent_cannot_redirect_preservation_into_a_source(tmp_path):
    out = tmp_path / 'node'
    source = file(out / 'source' / 'data').parent
    (out / '.staging-legacy').symlink_to(source, target_is_directory=True)
    old = file(out / 'old', 'USER')
    with pytest.raises(staging.RemovalRefused):
        staging.remove_leftover(old, source, root=out)
    assert old.read_text() == 'USER'
    assert [p.name for p in source.iterdir()] == ['data']


def test_directory_inspection_failure_refuses_removal(tmp_path, monkeypatch):
    src = file(tmp_path / 'source')
    dst = file(tmp_path / 'copy' / 'item').parent
    scan = os.scandir
    def inaccessible(path):
        if Path(path) == dst:
            raise PermissionError('cannot inspect directory')
        return scan(path)
    monkeypatch.setattr(os, 'scandir', inaccessible)
    deleted = []
    monkeypatch.setattr(staging.shutil, 'rmtree', lambda path: deleted.append(path))
    with pytest.raises(staging.RemovalRefused, match='cannot inspect'):
        staging.remove_staged(dst, output_root=tmp_path, sources=[src], manifest=staging.manifest_of(tmp_path, dst))
    assert deleted == []


@pytest.mark.parametrize("named", [False, True])
def test_private_copy_parent_cannot_alias_the_in_place_source(tmp_path, named):
    src = file(tmp_path / 'node' / 'a.mzML')
    (src.parent / '.staging-inputs').symlink_to(src.parent, target_is_directory=True)
    with pytest.raises(staging.RemovalRefused):
        staging_io._prepare_inputs(_spec(staged_input_indexes=(() if named else (0,))), (InputSpec(path=str(src), input_type=InputType.PRIMARY, name=src.name, staged_as=src.name if named else None),), src.parent)
    assert src.read_text() == 'DATA'


@pytest.mark.parametrize('named', [False, True])
def test_in_place_copy_preview_matches_execution(tmp_path, named):
    src = file(tmp_path / 'node' / 'a.mzML')
    spec = _spec(staged_input_indexes=(() if named else (0,)))
    inputs = (InputSpec(path=str(src), input_type=InputType.PRIMARY, name=src.name, staged_as=src.name if named else None),)
    preview = staging_io.preview_inputs(spec, inputs, src.parent)
    prepared, ledger = staging_io._prepare_inputs(spec, inputs, src.parent)
    assert preview == prepared
    assert not os.path.samefile(src, prepared[0])
    staging_io._clean_staged(ledger)
    assert src.read_text() == 'DATA'
