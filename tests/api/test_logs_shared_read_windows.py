"""Tests verifying api/logs.py opens logs via open_shared_read with buffering=0."""
from __future__ import annotations

import io
from pathlib import Path

from topdown_agent.api import logs
from topdown_agent.platform_layer import fd as fd_helpers


def test_open_shared_read_supports_unbuffered_mode(tmp_path: Path) -> None:
    """Passing buffering=0 returns an unbuffered FileIO handle for seek/fstat log reading."""
    log_file = tmp_path / "tool.log"
    log_file.write_bytes(b"line1\nline2\n")

    with fd_helpers.open_shared_read(log_file, buffering=0) as fh:
        assert isinstance(fh, io.FileIO)
        assert fh.read() == b"line1\nline2\n"


def test_logs_readers_use_open_shared_read_unbuffered(tmp_path: Path, monkeypatch) -> None:
    """Both _read_log_sync and _authorized_open delegate to open_shared_read(..., buffering=0)."""
    log_file = tmp_path / "tool_stdout.log"
    log_file.write_bytes(b"first\n")
    calls: list[tuple[Path, int]] = []
    orig = fd_helpers.open_shared_read

    def _spy(path, *, windows=None, buffering=-1):
        calls.append((Path(path), buffering))
        return orig(path, windows=windows, buffering=buffering)

    monkeypatch.setattr(logs.fd_helpers, "open_shared_read", _spy)

    resp = logs._read_log_sync(tmp_path, None, 0, 4096, None, None, None, False, None)
    assert resp.status_code == 200
    assert calls[-1] == (log_file.resolve(), 0)

    fh, _info, _real, _base = logs._authorized_open(log_file, [tmp_path], None)
    fh.close()
    assert calls[-1] == (log_file.resolve(), 0)
