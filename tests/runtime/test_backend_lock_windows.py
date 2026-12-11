"""Windows extended-length prefix normalization tests for backend_lock."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from topdown_agent.runtime import backend_lock


def test_lock_key_strips_windows_extended_prefixes_and_normalizes_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend_lock.os.path, "realpath", lambda p: os.fspath(p))
    norm = backend_lock._lock_key("C:\\Users\\Demo\\State")
    ext = backend_lock._lock_key("\\\\?\\C:\\Users\\Demo\\State")
    assert ext == norm

    unc = backend_lock._lock_key("\\\\server\\share\\State")
    ext_unc = backend_lock._lock_key("\\\\?\\UNC\\server\\share\\State")
    assert ext_unc == unc


def test_hold_data_dir_is_idempotent_across_extended_prefix_forms(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    held: dict[str, object] = {}
    monkeypatch.setattr(backend_lock, "_held", held)
    data_dir = tmp_path / "state"
    monkeypatch.setattr(backend_lock.os.path, "realpath", lambda p: os.fspath(p))

    backend_lock.hold_data_dir(data_dir)
    ext_path = f"\\\\?\\{os.fspath(data_dir)}"
    backend_lock.hold_data_dir(ext_path)
    assert len(held) == 1
    while held:
        held.popitem()[1].close()
