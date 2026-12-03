"""Unsupported safe rename must stop callers without publishing an untracked name."""
import ctypes
import errno
from types import SimpleNamespace

import pytest

from topdown_agent.platform_layer import fs
from topdown_agent.service import staging


@pytest.fixture
def unsupported(monkeypatch):
    def rename(*args):
        ctypes.set_errno(errno.EINVAL)
        return -1
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **kw: SimpleNamespace(renameat2=rename))


def test_legacy_directory_moves_inside_output_root_without_noreplace(tmp_path, unsupported):
    """DEC-140: the product's own .staging-legacy needs no RENAME_NOREPLACE; user directories still refuse."""
    old = tmp_path / "old"
    old.mkdir()
    (old / "payload").write_text("USER")
    metadata = {}
    with staging.run_scope(tmp_path, (), "dec139", metadata):
        staging.remove_leftover(old, root=tmp_path)
    assert not old.exists()
    kept = list((tmp_path / ".staging-legacy").rglob("payload"))
    assert len(kept) == 1 and kept[0].read_text() == "USER"
    assert len(metadata["staging_legacy"]) == 1
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    with pytest.raises(OSError, match="手动移走") as error:
        fs.rename_noreplace(outside, tmp_path / "target")
    assert type(error.value).__name__ == "RenameNotSupported" and outside.exists()
