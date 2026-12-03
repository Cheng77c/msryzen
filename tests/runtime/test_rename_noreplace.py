"""Exclusive rename on filesystems without RENAME_NOREPLACE."""
import ctypes
import errno
import os
from types import SimpleNamespace

import pytest

from topdown_agent.platform_layer import fs


@pytest.fixture
def rename_error(monkeypatch):
    def inject(code):
        def rename(*args):
            ctypes.set_errno(code)
            return -1
        monkeypatch.setattr(ctypes, "CDLL", lambda *a, **kw: SimpleNamespace(renameat2=rename))
    return inject


@pytest.mark.parametrize("code", [errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP])
@pytest.mark.parametrize("directory", [False, True], ids=["file", "directory"])
@pytest.mark.parametrize("occupied", [False, True], ids=["free", "existing"])
def test_unsupported_rename(tmp_path, rename_error, code, directory, occupied):
    rename_error(code)
    src, dst = tmp_path / "src", tmp_path / "dst"
    if directory:
        src.mkdir()
        (src / "payload").write_text("source")
    else:
        src.write_text("source")
    if occupied:
        dst.mkdir() if directory else dst.write_text("destination")
    if directory:
        inode = src.stat().st_ino
        dst_inode = dst.stat().st_ino if occupied else None
        with pytest.raises(OSError, match="exclusive rename refused") as error:
            fs.rename_noreplace(src, dst)
        assert type(error.value).__name__ == "RenameNotSupported"
        assert error.value.errno == code
        assert "手动移走" in str(error.value) and str(src) in str(error.value)
        assert src.stat().st_ino == inode
        assert (src / "payload").read_text() == "source"
        if occupied:
            assert dst.stat().st_ino == dst_inode and list(dst.iterdir()) == []
        else:
            assert not os.path.lexists(dst)
    elif occupied:
        with pytest.raises(FileExistsError) as error:
            fs.rename_noreplace(src, dst)
        assert error.value.errno == errno.EEXIST
        assert (src / "payload" if directory else src).read_text() == "source"
        assert list(dst.iterdir()) == [] if directory else dst.read_text() == "destination"
    else:
        inode = src.stat().st_ino
        fs.rename_noreplace(src, dst)
        assert not src.exists()
        assert dst.stat().st_ino == inode
        assert (dst / "payload" if directory else dst).read_text() == "source"


@pytest.mark.parametrize("code", [errno.EPERM, errno.EXDEV, errno.EOPNOTSUPP])
@pytest.mark.parametrize("occupied", [False, True])
def test_link_unsupported(tmp_path, monkeypatch, rename_error, code, occupied):
    rename_error(errno.EINVAL)
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.write_text("source")
    def link(*args, **kwargs):
        raise OSError(code, os.strerror(code))
    monkeypatch.setattr(os, "link", link)
    if occupied:
        dst.symlink_to("missing")
    with pytest.raises(OSError, match="exclusive rename refused") as error:
        fs.rename_noreplace(src, dst)
    assert error.value.errno == code
    assert type(error.value).__name__ == "RenameNotSupported"
    assert "手动移走" in str(error.value) and str(src) in str(error.value)
    assert src.read_text() == "source"
    if occupied:
        assert os.readlink(dst) == "missing"
    else:
        assert not dst.exists()


@pytest.mark.parametrize("code", [errno.EACCES, errno.ENOENT, errno.EXDEV, errno.EEXIST])
def test_other_rename_errors_propagate(tmp_path, rename_error, code):
    rename_error(code)
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.write_text("source")
    with pytest.raises(OSError) as error:
        fs.rename_noreplace(src, dst)
    assert error.value.errno == code
    assert src.read_text() == "source"
    assert not dst.exists()
