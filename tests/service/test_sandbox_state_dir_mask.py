"""Fix 4: directory-level tmpfs mask for dedicated state dir and bounded -journal race retries."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from topdown_agent.agent.tools import bash_ops
from topdown_agent.db.bootstrap import data_dir_of
from topdown_agent.service import sandbox as sandbox_mod
from topdown_agent.service import seccomp as seccomp_mod


def _tmpfs_targets(argv: list[str]) -> list[str]:
    inner = seccomp_mod.detach(argv)
    return [inner[i + 1] for i, tok in enumerate(inner) if tok == "--tmpfs" and i + 1 < len(inner)]


def _ro_binds(argv: list[str]) -> list[tuple[str, str]]:
    inner = seccomp_mod.detach(argv)
    return [
        (inner[i + 1], inner[i + 2])
        for i, tok in enumerate(inner)
        if tok == "--ro-bind" and i + 2 < len(inner)
    ]


def _setup_env(tmp_path: Path, monkeypatch, *, colocated: bool = False):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    ws = tmp_path / "ws"
    ws.mkdir()
    state = ws if colocated else (tmp_path / "state")
    state.mkdir(exist_ok=True)
    for sub in ("secrets/models", "config", "completion_reviews", "loaded-skills", "goals"):
        (state / sub).mkdir(parents=True, exist_ok=True)
    (state / "secrets" / "models" / "anthropic-main").write_text("sk-secret-provider")
    (state / "config" / "models.yaml").write_text("version: 1\n")
    data_dir_of(state).mkdir()
    for name in ("jobs.db", "jobs.db-journal", "jobs.db-wal", "checkpoints.db", "checkpoints.db-wal"):
        (data_dir_of(state) / name).write_text("secret-state")
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    return ws, state, home


def test_dedicated_state_dir_collapses_to_single_tmpfs_without_journal_mount(tmp_path, monkeypatch):
    ws, state, _home = _setup_env(tmp_path, monkeypatch, colocated=False)
    empty = tmp_path / "empty"
    empty.mkdir()

    argv = sandbox_mod.build_bwrap_argv(
        bwrap="/usr/bin/bwrap",
        command="true",
        allow_write=[str(ws)],
        deny_read=sandbox_mod.default_deny_read(),
        deny_write=[],
        cwd=str(ws),
        empty_dir=str(empty),
        fresh_proc=False,
    )
    resolved_state = str(state.resolve())
    assert resolved_state in _tmpfs_targets(argv)
    ro = _ro_binds(argv)
    for name in ("jobs.db", "jobs.db-journal", "jobs.db-wal", "checkpoints.db", "checkpoints.db-wal"):
        assert ("/dev/null", str((data_dir_of(state) / name).resolve())) not in ro
    # Built-in skills read-back remains intact.
    assert any(
        tgt == str(Path(sandbox_mod.READ_BACK_UNDER_MASKS[0]).resolve())
        for _, tgt in ro
    )


def test_colocated_or_protected_state_dir_keeps_per_file_masks(tmp_path, monkeypatch):
    ws, state, _home = _setup_env(tmp_path, monkeypatch, colocated=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    argv = sandbox_mod.build_bwrap_argv(
        bwrap="/usr/bin/bwrap",
        command="true",
        allow_write=[str(ws)],
        deny_read=sandbox_mod.default_deny_read(),
        deny_write=[],
        cwd=str(ws),
        empty_dir=str(empty),
        fresh_proc=False,
    )
    resolved_state = str(state.resolve())
    assert resolved_state not in _tmpfs_targets(argv)
    assert ("/dev/null", str((data_dir_of(state) / "jobs.db-journal").resolve())) in _ro_binds(argv)


def test_state_dir_containing_readonly_extra_does_not_collapse(tmp_path, monkeypatch):
    ws, state, _home = _setup_env(tmp_path, monkeypatch, colocated=False)
    shared_ro = state / "extra_ro"
    shared_ro.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_READONLY_EXTRA", json.dumps([str(shared_ro)]))
    empty = tmp_path / "empty"
    empty.mkdir()

    argv = sandbox_mod.build_bwrap_argv(
        bwrap="/usr/bin/bwrap",
        command="true",
        allow_write=[str(ws)],
        deny_read=sandbox_mod.default_deny_read(),
        deny_write=[],
        cwd=str(ws),
        empty_dir=str(empty),
        fresh_proc=False,
    )
    assert str(state.resolve()) not in _tmpfs_targets(argv)
    assert ("/dev/null", str((data_dir_of(state) / "jobs.db-journal").resolve())) in _ro_binds(argv)


def test_empty_deny_read_equivalence_with_dedicated_state_dir(tmp_path, monkeypatch):
    """Rule 1 equivalence: explicit deny_read=[] must produce identical argv regardless of STUDIO_STATE_DIR."""
    ws = tmp_path / "ws"
    ws.mkdir()
    state = tmp_path / "state"
    data_dir_of(state).mkdir(parents=True)
    (data_dir_of(state) / "jobs.db").write_text("x")
    empty = tmp_path / "empty"
    empty.mkdir()

    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    with_db = sandbox_mod.build_bwrap_argv(
        bwrap="/usr/bin/bwrap", command="echo hi", allow_write=[str(ws)],
        deny_read=[], deny_write=[], cwd=str(ws), empty_dir=str(empty), fresh_proc=False,
    )
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "other_non_share_ws"))
    (tmp_path / "other_non_share_ws").mkdir()
    without_db = sandbox_mod.build_bwrap_argv(
        bwrap="/usr/bin/bwrap", command="echo hi", allow_write=[str(ws)],
        deny_read=[], deny_write=[], cwd=str(ws), empty_dir=str(empty), fresh_proc=False,
    )
    assert with_db == without_db


def test_e2e_dedicated_state_dir_masks_existing_and_future_files(tmp_path, monkeypatch):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        pytest.skip("no bwrap")
    ws, state, _home = _setup_env(tmp_path, monkeypatch, colocated=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    probe_argv = sandbox_mod.build_bwrap_argv(
        bwrap=bwrap,
        command="true",
        allow_write=[str(ws)],
        deny_read=sandbox_mod.default_deny_read(),
        deny_write=[],
        cwd=str(ws),
        empty_dir=str(empty),
        fresh_proc=sandbox_mod.fresh_proc_mountable(bwrap),
    )
    probe = subprocess.run(probe_argv, capture_output=True, text=True, timeout=30)
    if probe.returncode != 0 and ("Operation not permitted" in probe.stderr or "uid map" in probe.stderr):
        pytest.skip("bwrap unprivileged userns unavailable")

    # Delete -journal between build and execution? With --tmpfs on state_dir, removing -journal does not fail!
    # Wait: test with writable parent (like WorkspaceBadge Case C) too so even under a
    # writable parent bind (bypassing /tmp tmpfs), state/ and post-build transients stay hidden!
    cmd = (
        f"ls -la {state} 2>&1; echo ===LS_END===; "
        f"cat {data_dir_of(state) / 'jobs.db'} 2>&1 || echo NO_DB; "
        f"cat {state / 'secrets' / 'models' / 'anthropic-main'} 2>&1 || echo NO_KEYS; "
        f"cat {state / 'config' / 'models.yaml'} 2>&1 || echo NO_CFG; "
        f"cat {data_dir_of(state) / 'jobs.db-new-transient'} 2>&1 || echo NO_TRANSIENT"
    )
    argv = sandbox_mod.build_bwrap_argv(
        bwrap=bwrap,
        command=cmd,
        allow_write=[str(tmp_path)],
        deny_read=sandbox_mod.default_deny_read(),
        deny_write=[],
        cwd=str(ws),
        empty_dir=str(empty),
        fresh_proc=sandbox_mod.fresh_proc_mountable(bwrap),
    )
    (data_dir_of(state) / "jobs.db-journal").unlink()
    (data_dir_of(state) / "jobs.db-new-transient").write_text("late-secret")
    res = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    ls_part, cat_part = res.stdout.split("===LS_END===", 1)
    assert "db-v" not in ls_part
    assert "secrets" not in ls_part and "config" not in ls_part
    assert "secret-state" not in cat_part
    assert "sk-secret-provider" not in cat_part
    assert "late-secret" not in cat_part
    assert "NO_DB" in cat_part and "NO_KEYS" in cat_part and "NO_CFG" in cat_part and "NO_TRANSIENT" in cat_part


@pytest.mark.asyncio
async def test_mount_point_race_retries_up_to_three_times_with_backoff(monkeypatch, tmp_path):
    """Rule 2 & Rule 5: real run_sandboxed path recovers on 3rd attempt and caps at 3 retries."""
    calls: list[list[str]] = []
    sleeps: list[float] = []
    race_msg = "bwrap: Can't create file at /x/jobs.db-journal: Read-only file system"

    async def fake_sleep(delay: float):
        sleeps.append(delay)

    monkeypatch.setattr(bash_ops.asyncio, "sleep", fake_sleep)

    async def succeed_on_third(argv, mount_points, *, workspace, timeout_s, outcome=None):
        calls.append(list(argv))
        bash_ops._close_status(outcome)
        if len(calls) < 3:
            if outcome is not None:
                outcome["started"] = False
            return race_msg + "\n\n[Command failed with exit code 1]"
        if outcome is not None:
            outcome["started"] = True
        return "recovered-ok\n\n[Command succeeded with exit code 0]"

    monkeypatch.setattr(bash_ops, "_execute", succeed_on_third)
    out = await bash_ops.run_sandboxed("echo ok", workspace=str(tmp_path), timeout_s=10)
    assert "recovered-ok" in out
    assert len(calls) == 3
    assert sleeps == [0.005, 0.015]

    # Worst case (Rule 5 boundedness): persistent race terminates after 1 + 3 retries.
    calls.clear()
    sleeps.clear()

    async def always_fail(argv, mount_points, *, workspace, timeout_s, outcome=None):
        calls.append(list(argv))
        bash_ops._close_status(outcome)
        if outcome is not None:
            outcome["started"] = False
        return race_msg + "\n\n[Command failed with exit code 1]"

    monkeypatch.setattr(bash_ops, "_execute", always_fail)
    out_fail = await bash_ops.run_sandboxed("echo ok", workspace=str(tmp_path), timeout_s=10)
    assert "Read-only file system" in out_fail
    assert len(calls) == 4
    assert sleeps == [0.005, 0.015, 0.030]


def test_dedicated_state_dir_ignores_relative_and_windows_style_paths(tmp_path, monkeypatch):
    """Rule 7: relative or Windows-style unrooted paths fall back cleanly without collapsing."""
    monkeypatch.setenv("STUDIO_STATE_DIR", "rel-state")
    ws = tmp_path / "ws"
    ws.mkdir()
    assert sandbox_mod._dedicated_state_dir(
        [], protected_paths=[str(ws)],
    ) is None
    monkeypatch.setenv("STUDIO_STATE_DIR", r"C:\app\state")
    if os.name != "nt":
        assert sandbox_mod._dedicated_state_dir([], protected_paths=[str(ws)]) is None


def test_the_model_keys_alone_are_a_state_candidate(tmp_path, monkeypatch):
    """<state_dir>/secrets/models and config/models.yaml are recognised without a database path."""
    _ws, state, _home = _setup_env(tmp_path, monkeypatch, colocated=False)
    for rel in (Path("secrets") / "models", Path("config") / "models.yaml"):
        candidate = str((state / rel).resolve())
        assert sandbox_mod._dedicated_state_dir([candidate], protected_paths=[]) == str(state.resolve())
