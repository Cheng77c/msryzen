"""Linux filesystem primitives in topdown_agent.platform_layer.fs."""
from __future__ import annotations

import inspect
import os
import stat
from pathlib import Path

import pytest

from topdown_agent.platform_layer import fs


def test_platform_fs_has_no_windows_branches() -> None:
    for name in ("IS_WINDOWS", "_clone_windows", "_FSCTL_DUPLICATE_EXTENTS_TO_FILE", "_CLONE_ALIGN", "_CLONE_CHUNK"):
        assert not hasattr(fs, name), name
    assert "before_copy" not in inspect.signature(fs.link_or_copy).parameters


def test_posix_makes_the_symlink_it_always_made(tmp_path):
    (tmp_path / "a.mzML").write_text("spectra")
    assert fs.link_or_copy("a.mzML", tmp_path / "rel") == "symlink"
    assert os.readlink(tmp_path / "rel") == "a.mzML"          # src as given, relative too
    assert fs.link_or_copy(tmp_path / "a.mzML", tmp_path / "abs") == "symlink"
    assert os.readlink(tmp_path / "abs") == str(tmp_path / "a.mzML")
    assert fs.link_or_copy(tmp_path / "missing", tmp_path / "dangling") == "symlink"
    with pytest.raises(FileExistsError):
        fs.link_or_copy(tmp_path / "a.mzML", tmp_path / "abs")


def test_posix_mkdtemp_is_tempfiles(tmp_path):
    d = Path(fs.mkdtemp(prefix="smoke-x-", dir=tmp_path))
    assert d.parent == tmp_path and d.name.startswith("smoke-x-")
    assert stat.S_IMODE(d.stat().st_mode) == 0o700
