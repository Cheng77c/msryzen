"""rvW P2-2: reading a file's head never waits on a pipe or a device."""
from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest

from topdown_agent.service import toolpacks


class Blocked(Exception):
    """Not an OSError: file_kind swallows those."""


def test_a_fifo_named_exe_is_unrecognised_and_returns_within_two_seconds(tmp_path: Path) -> None:
    fifo = tmp_path / "bin" / "x.exe"
    fifo.parent.mkdir()
    os.mkfifo(fifo)

    def too_slow(*_):
        raise Blocked("file_kind blocked on a FIFO")

    old = signal.signal(signal.SIGALRM, too_slow)
    signal.alarm(2)
    try:
        assert toolpacks.file_kind(str(fifo)) is None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def test_a_device_file_is_unrecognised() -> None:
    assert toolpacks.file_kind("/dev/zero") is None
