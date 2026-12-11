"""Windows extended-length SQLite URI helper tests."""
from __future__ import annotations

import sqlite3
from pathlib import Path, PureWindowsPath

import pytest

from topdown_agent.db import bootstrap


def test_sqlite_uri_path_strips_windows_extended_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakePath:
        def __init__(self, value: str) -> None:
            self._value = value

        def resolve(self) -> str:
            return self._value

    monkeypatch.setattr(bootstrap, "Path", PureWindowsPath)
    uri = bootstrap.sqlite_uri_path(_FakePath("\\\\?\\C:\\Users\\demo\\jobs.db")).as_uri()  # type: ignore[arg-type]: test stub mimics resolve()
    assert uri == "file:///C:/Users/demo/jobs.db"

    unc_uri = bootstrap.sqlite_uri_path(_FakePath("\\\\?\\UNC\\srv\\share\\jobs.db")).as_uri()  # type: ignore[arg-type]: test stub mimics resolve()
    assert unc_uri == "file://srv/share/jobs.db"


def test_inspect_existing_opens_db_when_resolve_returns_extended_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    db_file = tmp_path / "jobs.db"
    conn = sqlite3.connect(db_file)
    conn.close()

    orig_resolve = Path.resolve

    def _prefixed_resolve(self: Path, strict: bool = False) -> Path:
        real = orig_resolve(self, strict=strict)
        if self == db_file and str(real).startswith("C:\\") or (self == db_file and "\\" in str(real)):
            return Path(f"\\\\?\\{real}")
        return real

    called: list[Path] = []
    real_uri_path = bootstrap.sqlite_uri_path

    def _spy_uri_path(p: Path) -> Path:
        called.append(p)
        return real_uri_path(p)

    monkeypatch.setattr(bootstrap, "sqlite_uri_path", _spy_uri_path)
    monkeypatch.setattr(Path, "resolve", _prefixed_resolve)
    assert bootstrap._inspect_existing(db_file, bootstrap.SCHEMA_PATH.read_text(encoding="utf-8")) == "init"
    assert called == [db_file]
