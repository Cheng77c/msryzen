"""Unit tests for standalone wrapper beneath-root link_or_copy helper."""
from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from topdown_agent.service.executors import script_io


def test_link_or_copy_creates_symlink_under_root(tmp_path: Path) -> None:
    src = tmp_path / "src" / "sample.mzML"
    src.parent.mkdir()
    src.write_text("<mzML/>", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    dst = script_io.link_or_copy(src, out, "sub/sample.mzML")

    assert dst == out / "sub" / "sample.mzML"
    assert dst.is_symlink()
    assert os.path.samefile(src, dst)


def test_link_or_copy_prefer_hardlink_creates_hardlink(tmp_path: Path) -> None:
    src = tmp_path / "sample.mzML"
    src.write_text("<mzML/>", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    dst = script_io.link_or_copy(src, out, "spectra/sample.mzML", prefer_hardlink=True, follow_src=False)

    assert not dst.is_symlink()
    assert os.path.samefile(src, dst)


def test_link_or_copy_falls_back_to_copy_on_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "sample.mzML"
    src.write_text("<mzML/>", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    def _fail_link(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.EOPNOTSUPP, "unsupported")

    monkeypatch.setattr(os, "symlink", _fail_link)
    monkeypatch.setattr(os, "link", _fail_link)

    dst = script_io.link_or_copy(src, out, "sample.mzML")

    assert dst.is_file() and not dst.is_symlink()
    assert not os.path.samefile(src, dst)
    assert dst.read_text(encoding="utf-8") == "<mzML/>"


def test_link_or_copy_refuses_escape_and_symlink_parent(tmp_path: Path) -> None:
    src = tmp_path / "sample.mzML"
    src.write_text("<mzML/>", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (out / "escape").symlink_to(outside, target_is_directory=True)

    with pytest.raises(script_io.BeneathIOError):
        script_io.link_or_copy(src, out, "../outside.mzML")
    with pytest.raises(script_io.BeneathIOError):
        script_io.link_or_copy(src, out, "escape/sample.mzML")
