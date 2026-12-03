"""The preview spy itself (cx second review, P2): every entry point it claims
to cover is refused AND recorded, and nothing reaches the disk or starts.

exec*/fork are patched too but not driven here: if the patch were missing the
test process itself would be replaced.
"""
from __future__ import annotations

import asyncio
import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from .preview_spy import forbid_side_effects


def _vectors(tmp: Path, fd: int):
    target, marker = tmp / "new", tmp / "ran"
    sh = ["sh", "-c", f"echo x > {marker}"]
    return {
        "open-w": lambda: open(target, "w"),
        "io.open-a": lambda: io.open(target, "a"),
        "io.FileIO-w": lambda: io.FileIO(target, "w"),
        "os.open-creat": lambda: os.open(target, os.O_CREAT | os.O_WRONLY),
        "Path.write_text": lambda: target.write_text("x"),
        "Path.write_bytes": lambda: target.write_bytes(b"x"),
        "Path.touch": lambda: target.touch(),
        "Path.mkdir": lambda: (tmp / "d").mkdir(),
        "os.makedirs": lambda: os.makedirs(tmp / "d1" / "d2"),
        "tempfile.mkstemp": lambda: tempfile.mkstemp(dir=tmp),
        "tempfile.mkdtemp": lambda: tempfile.mkdtemp(dir=tmp),
        "shutil.copy2": lambda: shutil.copy2(tmp / "old", target),
        "os.symlink": lambda: os.symlink(tmp / "old", target),
        "os.link": lambda: os.link(tmp / "old", target),
        "os.rename": lambda: os.rename(tmp / "old", target),
        "os.replace": lambda: os.replace(tmp / "old", target),
        "os.unlink": lambda: os.unlink(tmp / "old"),
        "os.chmod": lambda: os.chmod(tmp / "old", 0o777),
        "os.truncate": lambda: os.truncate(tmp / "old", 0),
        "os.write(fd)": lambda: os.write(fd, b"changed"),
        "os.pwrite(fd)": lambda: os.pwrite(fd, b"changed", 0),
        "os.ftruncate(fd)": lambda: os.ftruncate(fd, 0),
        "os.fchmod(fd)": lambda: os.fchmod(fd, 0o777),
        "os.sendfile": lambda: os.sendfile(fd, fd, 0, 1),
        "os.setxattr": lambda: os.setxattr(tmp / "old", "user.x", b"1"),
        "subprocess.run": lambda: subprocess.run(sh, check=False),
        "subprocess.Popen": lambda: subprocess.Popen(sh),
        "subprocess.check_output": lambda: subprocess.check_output(sh),
        "asyncio.create_subprocess_exec":
            lambda: asyncio.run(asyncio.create_subprocess_exec(*sh)),
        "asyncio.create_subprocess_shell":
            lambda: asyncio.run(asyncio.create_subprocess_shell(sh[2])),
        "os.system": lambda: os.system(sh[2]),
        "os.popen": lambda: os.popen(sh[2]),
        "os.posix_spawnp": lambda: os.posix_spawnp("sh", sh, os.environ),
        "os.spawnvp": lambda: os.spawnvp(os.P_WAIT, "sh", sh),
    }


VECTOR_NAMES = list(_vectors(Path("/nonexistent"), -1))
#: Vectors that are a function only some platforms have (Windows has none of these).
_NEEDS = {"os.pwrite(fd)": "pwrite", "os.fchmod(fd)": "fchmod", "os.sendfile": "sendfile",
          "os.setxattr": "setxattr", "os.posix_spawnp": "posix_spawnp", "os.spawnvp": "spawnvp"}


def _tree(d: Path) -> dict[str, bytes | str]:
    return {str(p.relative_to(d)): (p.read_bytes() if p.is_file() else "dir")
            for p in sorted(d.rglob("*"))}


@pytest.mark.parametrize("vector", VECTOR_NAMES)
def test_each_entry_point_is_refused_and_recorded(tmp_path, vector):
    if vector in _NEEDS and not hasattr(os, _NEEDS[vector]):
        pytest.skip(f"os.{_NEEDS[vector]} does not exist on this platform")
    (tmp_path / "old").write_bytes(b"original")
    fd = os.open(tmp_path / "old", os.O_RDWR)       # opened BEFORE the spy
    try:
        before = _tree(tmp_path)
        with forbid_side_effects() as events:
            with pytest.raises(PermissionError):
                _vectors(tmp_path, fd)[vector]()
        assert events, f"{vector} was refused but not recorded"
        assert _tree(tmp_path) == before
        assert not (tmp_path / "ran").exists()
    finally:
        os.close(fd)


def test_reads_pass_and_everything_is_restored(tmp_path):
    (tmp_path / "old").write_text("x")
    with forbid_side_effects() as events:
        assert (tmp_path / "old").read_text() == "x"
        with open(tmp_path / "old", "rb") as fh:
            assert fh.read() == b"x"
    assert events == []
    (tmp_path / "after").write_text("ok")
    assert subprocess.run(["true"]).returncode == 0
    assert io.FileIO.__name__ == "FileIO"
