"""State creation keeps directory identity and preserves existing files."""
import json
import os
from pathlib import Path
import sqlite3

import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.service import library_conversion as conversion


@pytest.mark.parametrize("replacement", ["directory", "matching_owner", "no_owner", "link"])
def test_create_to_pin_preserves_existing_files(tmp_path, monkeypatch, replacement):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    state = None
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for name in ("owner.json", "transitions.part"):
        (elsewhere / name).write_bytes(b"existing unrelated content")
    if replacement == "no_owner":
        (elsewhere / "owner.json").unlink()
    if replacement == "matching_owner":
        (elsewhere / "owner.json").write_text(json.dumps({
            "version": 1, "output": str(output), "source": str(source), "directory": str(state),
        }))
    before = {p.name: p.read_bytes() for p in elsewhere.iterdir()}
    real = os.mkdir
    changed = False

    def mkdir(path, *args, **kwargs):
        nonlocal changed, state
        result = real(path, *args, **kwargs)
        if Path(path).name.startswith(output.name + ".conversion-") and not changed:
            state = output.parent / Path(path).name
            if replacement == "matching_owner":
                owner = json.loads((elsewhere / "owner.json").read_text())
                owner["directory"] = str(state)
                (elsewhere / "owner.json").write_text(json.dumps(owner))
                before["owner.json"] = (elsewhere / "owner.json").read_bytes()
            state.rename(tmp_path / "saved-state")
            if replacement == "link":
                state.symlink_to(elsewhere, target_is_directory=True)
            else:
                elsewhere.rename(state)
            changed = True
        return result

    monkeypatch.setattr(os, "mkdir", mkdir)
    error = None
    try:
        conversion.convert_library(source, output)
    except (OSError, ValueError, sqlite3.Error) as exc:
        error = str(exc)
    other = elsewhere if replacement == "link" else state
    actual = {p.name: p.read_bytes() for p in other.iterdir()}
    assert changed
    assert actual == before, {"actual": actual, "error": error}
    assert error and not output.exists(), "A replaced creation must be declined"


def test_empty_directory_replaced_between_stat_and_open_is_declined(tmp_path, monkeypatch):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    state = None
    real = os.open
    changed = False

    def opening(path, flags, *args, **kwargs):
        nonlocal changed, state
        if Path(path).name.startswith(output.name + ".conversion-") and flags & os.O_DIRECTORY and not changed:
            state = output.parent / Path(path).name
            state.rename(tmp_path / "saved-state")
            state.mkdir()
            changed = True
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", opening)
    monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {opening})
    error = None
    try:
        conversion.convert_library(source, output)
    except (OSError, ValueError, sqlite3.Error) as exc:
        error = str(exc)
    assert changed
    assert not list(state.iterdir()), "The replacement directory must stay empty"
    assert error and not output.exists()


@pytest.mark.parametrize("name", [
    "owner.json", "lock", "ledger.sqlite3", "ledger.sqlite3-journal", "transitions.part",
    "progress.tmp", "progress.json", "publication.json", "receipt.pending",
])
def test_file_added_after_empty_check_is_not_adopted(tmp_path, monkeypatch, name):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    state = None
    content = b"existing unrelated content"
    if name == "ledger.sqlite3":
        database = tmp_path / "existing.sqlite3"
        with sqlite3.connect(database) as db:
            db.execute("CREATE TABLE unrelated (value TEXT)")
            db.execute("INSERT INTO unrelated VALUES ('existing unrelated content')")
        content = database.read_bytes()
    real = conversion._durable_json
    added = False

    def initialize(path, value):
        nonlocal added, state
        if path.name == "owner.json" and not added:
            state = path.directory.path
            (state / name).write_bytes(content)
            added = True
        return real(path, value)

    monkeypatch.setattr(conversion, "_durable_json", initialize)
    error = None
    try:
        conversion.convert_library(source, output)
    except (OSError, ValueError, sqlite3.Error) as exc:
        error = str(exc)
    assert added
    state = next(tmp_path.glob(output.name + ".conversion-*"))
    actual = (state / name).read_bytes() if (state / name).exists() else None
    assert actual == content, {"name": name, "actual": actual, "error": error}
    assert error, "An existing file cannot become a newly created conversion file"


@pytest.mark.parametrize("name", [
    "owner.json", "lock", "ledger.sqlite3", "ledger.sqlite3-journal", "transitions.part",
    "progress.tmp", "publication.json", "receipt.pending",
])
def test_file_added_at_exclusive_open_is_preserved(tmp_path, monkeypatch, name):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    state = None
    content = b"existing unrelated content"
    if name == "ledger.sqlite3":
        database = tmp_path / "existing.sqlite3"
        with sqlite3.connect(database) as db:
            db.execute("CREATE TABLE unrelated (value TEXT)")
        content = database.read_bytes()
    real = os.open
    added = False

    def opening(path, flags, *args, **kwargs):
        nonlocal added
        if Path(path).name == name and flags & os.O_CREAT and "dir_fd" in kwargs and not added:
            fd = real(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=kwargs["dir_fd"])
            with os.fdopen(fd, "wb") as stream:
                stream.write(content)
            added = True
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", opening)
    monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {opening})
    error = None
    try:
        conversion.convert_library(source, output)
    except (OSError, ValueError, sqlite3.Error) as exc:
        error = str(exc)
    assert added
    state = next(tmp_path.glob(output.name + ".conversion-*"))
    actual = (state / name).read_bytes() if (state / name).exists() else None
    assert actual == content, {"name": name, "actual": actual, "error": error}
    assert error, "An existing file at the open handoff must be declined"


def test_verifier_creation_handoff_preserves_existing_files(tmp_path, monkeypatch):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    conversion.convert_library(source, output)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    database = elsewhere / "distinct.sqlite3"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE unrelated (value TEXT)")
    before = database.read_bytes()
    real = os.mkdir
    changed = None

    def mkdir(path, *args, **kwargs):
        nonlocal changed
        result = real(path, *args, **kwargs)
        if Path(path).name.startswith(".transition-verify-") and changed is None:
            directory = tmp_path / Path(path).name
            directory.rename(tmp_path / "saved-verifier")
            elsewhere.rename(directory)
            changed = directory
        return result

    monkeypatch.setattr(os, "mkdir", mkdir)
    error = None
    try:
        conversion.verify_conversion(source, output)
    except (OSError, ValueError, sqlite3.Error) as exc:
        error = str(exc)
    assert changed is not None
    database = changed / "distinct.sqlite3"
    assert database.exists() and database.read_bytes() == before
    assert error, "A replaced verifier directory must be declined before opening its database"
