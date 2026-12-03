"""Round-2 review of P5-S1: old links must not defeat isolation or the name-clash refusal."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import os

import pytest

from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage
from topdown_agent.service import staging
from topdown_agent.service.models import InputError
from topdown_agent.service.execution.staging_io import _stage_with_name
from topdown_agent.service.specs import _gather_spectra_dir


def _f(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def _swap(dst, src, fill):
    dst = Path(dst)
    return staging.replace_staged(dst, src, fill, output_root=dst.parent,
                                  manifest=staging.manifest_of(dst.parent, dst, kind="symlink"))


def _independent_copy(dst: Path, src: Path) -> bool:
    st = dst.lstat()
    return (not dst.is_symlink()) and st.st_nlink == 1 and st.st_ino != src.stat().st_ino


def test_a_symlink_to_another_file_is_unlinked_before_restaging(tmp_path):
    old = _f(tmp_path / "old" / "f.feature", "OLD")
    new = _f(tmp_path / "new" / "f.feature", "NEW")
    out = tmp_path / "node"
    out.mkdir()
    (out / "s.feature").symlink_to(old)
    _stage_with_name(new, out, "s.feature", staging_mode="copy")
    assert not (out / ".staging-legacy").exists()      # DEC-140: an old link needs no preserving
    assert old.read_text() == "OLD"
    assert (out / "s.feature").read_text() == "NEW"


def test_a_same_source_symlink_is_replaced_by_a_copy_in_copy_mode(tmp_path):
    src = _f(tmp_path / "src" / "f.feature", "S")
    out = tmp_path / "node"
    out.mkdir()
    (out / "s.feature").symlink_to(src)
    staging.register_created(src, out / "s.feature", "symlink")
    _stage_with_name(src, out, "s.feature", staging_mode="copy")
    assert _independent_copy(out / "s.feature", src)


def test_gather_replaces_an_old_symlink_with_a_hardlink(tmp_path, monkeypatch):
    a = _f(tmp_path / "d0" / "a.mzML", "A")
    b = _f(tmp_path / "d1" / "b.mzML", "B")
    out = tmp_path / "out"
    (out / "spectra").mkdir(parents=True)
    (out / "spectra" / "a.mzML").symlink_to(a)
    monkeypatch.setattr(staging, "try_clone", lambda *_a, **_k: False)
    _gather_spectra_dir([a, b], out, "t")
    for s in (a, b):
        st = (out / "spectra" / s.name).lstat()
        assert not (out / "spectra" / s.name).is_symlink()
        assert st.st_ino == s.stat().st_ino


def test_gather_passes_staging_no_space_through_unwrapped(tmp_path, monkeypatch):
    a = _f(tmp_path / "d0" / "a.mzML", "A")
    b = _f(tmp_path / "d1" / "b.mzML", "B")
    out = tmp_path / "out"
    out.mkdir()

    def boom(*_a, **_k):
        raise staging.StagingNoSpace("no room")
    monkeypatch.setattr(staging, "try_clone", boom)
    with pytest.raises(staging.StagingNoSpace):
        _gather_spectra_dir([a, b], out, "t")


def test_executor_replaces_an_old_symlink_when_pipeline_copies(tmp_path, monkeypatch):
    msalign = _f(tmp_path / "in" / "x_ms2.msalign", "M")
    feat = _f(tmp_path / "in" / "x_ms2.feature", "F")
    fake = SimpleNamespace(msalign_path=msalign, feature_path=feat, work_root=tmp_path / "work",
                           _lock_for=lambda _k: nullcontext())
    monkeypatch.setattr(staging, "pipeline_mode", lambda: "link")
    staged = ExecuteStage._toppic_input(fake)
    assert staged.is_symlink()
    monkeypatch.setattr(staging, "pipeline_mode", lambda: "copy")
    staged = ExecuteStage._toppic_input(fake)
    assert _independent_copy(staged, msalign)
    assert _independent_copy(staged.with_suffix(".feature"), feat)


# ---- a copy that fails must not cost the old link (round 3) ----

import errno

ERRS = [OSError(errno.ENOSPC, "No space left on device"), OSError(errno.EIO, "I/O error")]


def _partial_then_fail(err):
    def bad(src, dst, *a, **k):
        Path(dst).write_text("par")
        raise err
    return bad


def _no_stray(d: Path, keep: set[str]) -> bool:
    return {p.name for p in d.iterdir() if p.name != ".run"} == keep


@pytest.mark.parametrize("err", ERRS, ids=["enospc", "eio"])
def test_runner_replace_keeps_the_old_link_when_the_copy_fails(tmp_path, monkeypatch, err):
    from topdown_agent.service.execution import staging_io
    src = _f(tmp_path / "src" / "f.feature", "S")
    out = tmp_path / "node"
    out.mkdir()
    (out / "s.feature").symlink_to(src)
    staging.register_created(src, out / "s.feature", "symlink")
    monkeypatch.setattr(staging_io, "_copy_file_in_chunks", _partial_then_fail(err))
    with pytest.raises(staging.StagingNoSpace if err.errno == errno.ENOSPC else OSError):
        _stage_with_name(src, out, "s.feature", staging_mode="copy")
    assert (out / "s.feature").is_symlink() and (out / "s.feature").resolve() == src.resolve()
    assert _no_stray(out, {"s.feature"})


@pytest.mark.parametrize("err", ERRS, ids=["enospc", "eio"])
def test_gather_replace_keeps_the_old_link_when_the_copy_fails(tmp_path, monkeypatch, err):
    a = _f(tmp_path / "d0" / "a.mzML", "A")
    b = _f(tmp_path / "d1" / "b.mzML", "B")
    out = tmp_path / "out"
    (out / "spectra").mkdir(parents=True)
    sp = out / "spectra"
    (sp / "a.mzML").symlink_to(a)
    staging.register_created(a, sp / "a.mzML", "symlink")
    monkeypatch.setattr(staging, "try_clone", lambda *_a, **_k: False)
    monkeypatch.setattr(os, "link", lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.EXDEV, "x")))
    monkeypatch.setattr(staging, "copy_file", _partial_then_fail(err))
    with pytest.raises(staging.StagingNoSpace if err.errno == errno.ENOSPC else InputError):
        _gather_spectra_dir([a, b], out, "t")
    assert (sp / "a.mzML").is_symlink() and (sp / "a.mzML").resolve() == a.resolve()
    assert _no_stray(sp, {"a.mzML"})


@pytest.mark.parametrize("err", ERRS, ids=["enospc", "eio"])
def test_executor_replace_keeps_the_old_link_when_the_copy_fails(tmp_path, monkeypatch, err):
    msalign = _f(tmp_path / "in" / "x_ms2.msalign", "M")
    feat = _f(tmp_path / "in" / "x_ms2.feature", "F")
    fake = SimpleNamespace(msalign_path=msalign, feature_path=feat, work_root=tmp_path / "work",
                           _lock_for=lambda _k: nullcontext())
    monkeypatch.setattr(staging, "pipeline_mode", lambda: "link")
    staged = ExecuteStage._toppic_input(fake)
    monkeypatch.setattr(staging, "pipeline_mode", lambda: "copy")
    monkeypatch.setattr(staging, "try_clone", lambda *_a, **_k: False)
    monkeypatch.setattr(staging, "copy_file", _partial_then_fail(err))
    with pytest.raises(staging.StagingNoSpace if err.errno == errno.ENOSPC else OSError):
        ExecuteStage._toppic_input(fake)
    assert staged.is_symlink() and staged.resolve() == msalign.resolve()
    assert _no_stray(staged.parent, {"x_ms2.msalign", "x_ms2.feature"})


def test_a_directory_is_deleted_then_copied_and_a_failed_copy_leaves_no_half(tmp_path, monkeypatch):
    import shutil
    from topdown_agent.service.execution import staging_io
    src = tmp_path / "src" / "r.d"
    src.mkdir(parents=True)
    (src / "x").write_text("N")
    out = tmp_path / "node"
    out.mkdir()
    (out / "r.d").symlink_to(src)
    staging.register_created(src, out / "r.d", "symlink")
    _stage_with_name(src, out, "r.d", staging_mode="copy")
    assert (out / "r.d").is_dir() and not (out / "r.d").is_symlink()
    shutil.rmtree(out / "r.d")
    (out / "r.d").symlink_to(src)
    staging.register_created(src, out / "r.d", "symlink")
    monkeypatch.setattr(staging_io, "_copy_file_in_chunks", _partial_then_fail(OSError(errno.EIO, "I/O error")))
    with pytest.raises(OSError, match="I/O error"):
        _stage_with_name(src, out, "r.d", staging_mode="copy")
    assert not os.path.lexists(out / "r.d")           # nothing half-made; the source is untouched
    assert (src / "x").read_text() == "N"


def test_a_file_swap_uses_an_exclusively_created_temporary(tmp_path, monkeypatch):
    src = _f(tmp_path / "s", "S")
    dst = tmp_path / "d"
    dst.symlink_to(src)
    seen = []
    real = staging.tempfile.mkdtemp
    monkeypatch.setattr(staging.tempfile, "mkdtemp", lambda **k: seen.append(k) or real(**k))
    _swap(dst, src, lambda t: Path(t).write_text("C"))
    assert seen and dst.read_text() == "C" and not dst.is_symlink()
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != ".run") == ["d", "s"]


def test_staged_name_under_a_link_out_of_the_root_is_refused_and_nothing_is_made(tmp_path):
    from topdown_agent.service.declarative import DeclarationError
    outside = tmp_path / "outside"
    outside.mkdir()
    src = _f(tmp_path / "src" / "f", "S")
    out = tmp_path / "node"
    out.mkdir()
    (out / "sub").symlink_to(outside)
    for mode in ("copy", "link"):
        with pytest.raises(DeclarationError):
            _stage_with_name(src, out, "sub/f", staging_mode=mode)
    assert list(outside.iterdir()) == []


def test_a_replace_under_a_link_out_of_the_root_is_refused_too(tmp_path):
    from topdown_agent.service.declarative import DeclarationError
    outside = tmp_path / "outside"
    old = _f(outside / "f", "OLD")
    src = _f(tmp_path / "src" / "f", "S")
    out = tmp_path / "node"
    out.mkdir()
    (out / "sub").symlink_to(outside)
    with pytest.raises(DeclarationError):
        _stage_with_name(old, out, "sub/f", staging_mode="copy")
    assert [p.name for p in outside.iterdir()] == ["f"] and old.read_text() == "OLD"


def test_a_failed_cleanup_is_logged_and_noted_without_hiding_the_first_error(tmp_path, monkeypatch, caplog):
    left = _f(tmp_path / "left", "x")
    real_unlink = os.unlink

    def bad(path, *a, **k):
        if Path(path) == left:
            raise PermissionError(errno.EACCES, "denied")
        return real_unlink(path, *a, **k)
    monkeypatch.setattr(os, "unlink", bad)
    primary = OSError(errno.EIO, "I/O error")
    with caplog.at_level("WARNING"):
        staging.discard(left, primary, manifest=staging.manifest_of(tmp_path, left))
    assert str(left) in caplog.text
    assert any(str(left) in n for n in primary.__notes__)
    assert primary.errno == errno.EIO


# ---- round 5 ----

def test_the_source_directory_standing_in_the_staging_place_is_never_deleted(tmp_path):
    out = tmp_path / "node"
    src = out / "r.d"                    # the source IS the staged entry
    src.mkdir(parents=True)
    (src / "x").write_text("DATA")
    got = _stage_with_name(src, out, "r.d", staging_mode="copy")
    assert got == src and (src / "x").read_text() == "DATA"
    # and the low-level swap refuses to delete it as well
    _swap(src, src, lambda t: pytest.fail("nothing to copy"))
    assert (src / "x").read_text() == "DATA"


def test_a_failed_removal_of_the_old_directory_is_raised_and_nothing_is_copied(tmp_path, monkeypatch):
    import shutil
    src = tmp_path / "src.d"
    src.mkdir()
    (src / "x").write_text("N")
    old = tmp_path / "old.d"
    old.mkdir()
    (old / "y").write_text("O")        # an earlier copy, a different inode
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied")))
    copied = []
    with pytest.raises(PermissionError):
        staging.replace_staged(old, src, lambda t: copied.append(t), output_root=tmp_path,
                               manifest=staging.manifest_of(tmp_path, old))
    assert copied == [] and (old / "y").read_text() == "O"


def test_a_leftover_temporary_is_named_on_the_error_and_raised_on_success(tmp_path, monkeypatch, caplog):
    src = _f(tmp_path / "s", "S")
    dst = tmp_path / "d"
    dst.symlink_to(src)
    import shutil
    real_rmtree = shutil.rmtree

    def stuck(path, *a, **k):
        if Path(path).name.startswith(".stg-"):
            raise PermissionError(errno.EACCES, "stuck")
        return real_rmtree(path, *a, **k)
    monkeypatch.setattr(shutil, "rmtree", stuck)
    with pytest.raises(PermissionError, match="stuck"):
        _swap(dst, src, lambda t: Path(t).write_text("C"))
    with pytest.raises(OSError) as ei:
        _swap(dst, src, lambda t: (_ for _ in ()).throw(OSError(errno.EIO, "I/O error")))
    assert any(".stg-" in n for n in ei.value.__notes__)
