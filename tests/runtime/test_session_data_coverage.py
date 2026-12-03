"""S11: the guard that keeps session deletion complete (DEC-016 item 9).

The table side is the registry ``db.tables`` (its guards are in
``tests/invariants/test_schema_inventory.py``); here: the deletion list is that
registry, and every file store and state-directory user is accounted for. Each guard
has a test that makes the mistake first (rule 17)."""
from __future__ import annotations

from pathlib import Path

import pytest

import topdown_agent
from topdown_agent.db.tables import TABLES, session_tables
from topdown_agent.runtime import session_data as sd
from topdown_agent.workspace import layout

PKG = Path(topdown_agent.__file__).parent


def test_the_deletion_list_is_the_registry_session_tables_in_order():
    assert [(e.table, e.where) for e in sd.DB_ENTRIES] == [
        (s.name, s.delete_where) for s in session_tables()]
    assert set(sd.NOT_SESSION_TABLES) == {s.name for s in TABLES if s.scope != "session"}
    assert {"roots", "projects"} <= set(sd.NOT_SESSION_TABLES)


def test_every_file_store_has_a_remover():
    assert sd.unwired_file_stores() == []


def test_thread_state_is_in_the_deletion_inventory():
    assert any(fs.name == "thread_state" and fs.remover == "remove_queued_paths" for fs in sd.FILE_STORES)
    assert "tool_results" not in sd.NOT_DELETED


def test_no_unlisted_source_file_names_the_state_directory():
    assert sd.uncovered_state_users(PKG) == []
    assert "runtime/presets/store.py" in sd.STATE_DIR_USERS


# ── rule 17: make the mistake, the guard must go red ─────────────────────────


def test_guard_goes_red_for_a_new_state_directory_user(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "agent" / "tools").mkdir(parents=True)
    (pkg / "agent" / "tools" / "knowledge.py").write_text("from x import studio_db_path\n")  # listed
    (pkg / "agent" / "scratch_notes.py").write_text(
        "from topdown_agent.runtime.state_db import studio_db_path\n"
        "def d(tid): return Path(studio_db_path()).with_name('notes') / tid\n")      # a new store
    assert sd.uncovered_state_users(pkg) == ["agent/scratch_notes.py"]


@pytest.mark.parametrize("use", [
    "from topdown_agent.runtime.state_db import state_dir\ndef d(tid): return state_dir() / 'notes' / tid\n",
    "from topdown_agent.runtime import state_db\ndef d(tid): return state_db.data_dir() / 'notes' / tid\n",
    "from topdown_agent.config.settings import studio_state_dir\nNOTES = studio_state_dir() / 'notes'\n",
], ids=["state_dir", "data_dir", "studio_state_dir"])
def test_guard_goes_red_for_a_user_of_the_state_and_data_directory_helpers(tmp_path, use):
    """The helpers that replaced studio_db_path name the same directories."""
    pkg = tmp_path / "pkg"
    (pkg / "api").mkdir(parents=True)
    (pkg / "api" / "scratch_notes.py").write_text(use)
    (pkg / "api" / "unrelated.py").write_text(
        "def state_dir(output): return output / '.state'\n"
        "def f(conversion, out): return conversion.state_dir(out), {'data_dir': 1}\n")
    assert sd.uncovered_state_users(pkg) == ["api/scratch_notes.py"]


def test_guard_goes_red_for_a_file_store_without_remover(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sd, "FILE_STORES", sd.FILE_STORES + (sd.FileStore("scratch_notes", "remove_notes", "x"),))
    assert sd.unwired_file_stores() == ["scratch_notes"]


def test_deleted_layout_dirs_are_derived_into_file_stores(monkeypatch: pytest.MonkeyPatch):
    assert sd.uncovered_layout_dirs() == []
    assert layout.soft_limit_bytes("scratch") == 20 << 30
    assert layout.soft_limit_bytes("state/threads") == 2 << 30
    assert layout.soft_limit_bytes("memory") is None

    store_names = {fs.name for fs in sd.FILE_STORES}
    assert {"thread_state", "artifact_snapshots", "product_runs", "thread_scratch"} <= store_names
    assert sd.file_stores() == sd.FILE_STORES

    from dataclasses import replace

    toggled = tuple(replace(d, deleted_with_session=False) if d.rel == "runs" else d for d in layout.DIRS)
    monkeypatch.setattr(layout, "DIRS", toggled)
    assert "product_runs" not in {fs.name for fs in sd.file_stores()}


def test_guard_goes_red_for_unmapped_deleted_layout_dir(monkeypatch: pytest.MonkeyPatch):
    extra = layout.ManagedDir("extra_session_dir", layout.Mount.RO, "thread", True)
    monkeypatch.setattr(layout, "DIRS", layout.DIRS + (extra,))
    assert sd.uncovered_layout_dirs() == ["extra_session_dir"]


def test_retired_jobs_and_autosearch_stores_are_removed():
    store_names = {fs.name for fs in sd.FILE_STORES}
    assert {"run_outputs", "jobs_layer", "autosearch_dirs"}.isdisjoint(store_names)
    assert not hasattr(sd, "_run_dir_under")
    assert "jobs/" not in sd.NOT_DELETED["project_files"]
