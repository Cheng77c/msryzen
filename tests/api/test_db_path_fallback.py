"""Where the state lives without STUDIO_STATE_DIR (L8 §4.1): the deployment workspace, or a
local directory keyed on it when the workspace is on the /share network mount. The
databases sit in ``<state>/db-v{N}/`` (checkpoints.db beside jobs.db)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from topdown_agent.db.bootstrap import SCHEMA_VERSION
from topdown_agent.runtime.state_db import data_dir, state_dir, studio_db_path


def test_state_dir_falls_back_to_workspace(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    assert state_dir() == tmp_path / "ws"
    assert studio_db_path() == str(tmp_path / "ws" / f"db-v{SCHEMA_VERSION}" / "jobs.db")


def test_checkpoints_db_colocates(monkeypatch, tmp_path: Path) -> None:
    from topdown_agent.agent.checkpointer import _checkpoints_db_path

    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    assert Path(_checkpoints_db_path()) == data_dir() / "checkpoints.db"
    assert Path(studio_db_path()).with_name("checkpoints.db") == data_dir() / "checkpoints.db"


def test_a_workspace_on_share_never_resolves_to_the_dev_database(monkeypatch, tmp_path: Path) -> None:
    """D145: the /share redirect used to be one fixed file — the development
    database — so a test whose tmp dir sat on /share wrote into it. Only the
    resolution is checked; nothing is opened."""
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))    # Path.home() on Windows
    monkeypatch.setenv("STUDIO_WORKSPACE", "/share/jubao/some-test/ws-a")
    a = state_dir()
    monkeypatch.setenv("STUDIO_WORKSPACE", "/share/jubao/some-test/ws-b")
    b = state_dir()
    assert not str(a).startswith("/root/topdown_state") and not str(b).startswith("/root/topdown_state")
    assert not str(a).startswith("/share") and not str(b).startswith("/share")     # still off NFS
    assert a != b                                                                   # one per workspace
    monkeypatch.setenv("STUDIO_WORKSPACE", "/share/jubao/some-test/ws-a")
    assert state_dir() == a                                                         # and stable
    key = hashlib.sha256(os.path.abspath("/share/jubao/some-test/ws-a").encode("utf-8")).hexdigest()[:16]
    assert a == tmp_path / "home" / ".local" / "state" / "topdown" / f"ws-{key}"


def test_an_explicit_state_dir_still_wins_for_a_share_workspace(monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", "/share/jubao/some-test/ws-a")
    monkeypatch.setenv("STUDIO_STATE_DIR", "/srv/x/state")
    assert state_dir() == Path("/srv/x/state")
    assert studio_db_path() == f"/srv/x/state/db-v{SCHEMA_VERSION}/jobs.db"
