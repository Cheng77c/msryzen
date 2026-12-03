import sqlite3

import pytest

from topdown_agent.runtime import demo_sessions
from topdown_agent.service import sandbox, tool_settings


@pytest.mark.parametrize("caller", ["packages", "registry"])
def test_missing_identity_database_is_ordinary(tmp_path, monkeypatch, caller):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    workspace = tmp_path / "copy"
    workspace.mkdir()
    shared = tmp_path / "shared"
    if caller == "packages":
        chosen = sandbox.session_package_dir(str(workspace), str(shared))
        assert chosen == str(shared)
    else:
        assert tool_settings.session_registry_root(workspace) is None


@pytest.mark.parametrize("caller", ["packages", "registry"])
def test_missing_identity_table_is_ordinary(tmp_path, monkeypatch, caller):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    with sqlite3.connect(tmp_path / "jobs.db") as connection:
        connection.execute("CREATE TABLE unrelated (id INTEGER)")
    workspace = tmp_path / "copy"
    workspace.mkdir()
    shared = tmp_path / "shared"
    if caller == "packages":
        chosen = sandbox.session_package_dir(str(workspace), str(shared))
        assert chosen == str(shared)
    else:
        assert tool_settings.session_registry_root(workspace) is None


@pytest.mark.parametrize("error", [sqlite3.OperationalError, sqlite3.DatabaseError])
def test_registry_lookup_error_uses_local_registry(tmp_path, monkeypatch, error):
    workspace = tmp_path / "copy"
    workspace.mkdir()

    def fail(*args, **kwargs):
        raise error("synthetic database read failure")

    monkeypatch.setattr(demo_sessions, "_find", fail)
    assert tool_settings.session_registry_root(workspace) == workspace / ".msryzen/state/registry"
