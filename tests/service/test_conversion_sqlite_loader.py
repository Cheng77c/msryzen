"""SQLite VFS loading with either an extension module or built-in SQLite."""
from __future__ import annotations

import _sqlite3

import pytest

from topdown_agent.service import conversion_io


@pytest.mark.parametrize("location", [None, "_sqlite3-extension.so"], ids=["builtin", "extension"])
def test_sqlite_vfs_loads_the_module_or_process(tmp_path, monkeypatch, location):
    real_location = getattr(_sqlite3, "__file__", None)
    library = conversion_io.C.CDLL(real_location)
    opened = []

    def load(name):
        opened.append(name)
        return library

    monkeypatch.setattr(conversion_io.C, "CDLL", load)
    if location is None:
        monkeypatch.delattr(_sqlite3, "__file__", raising=False)
    else:
        monkeypatch.setattr(_sqlite3, "__file__", location, raising=False)

    with conversion_io.Directory(tmp_path) as directory:
        conversion_io.SQLiteFiles(directory / "state.sqlite3")

    assert opened == [location]
