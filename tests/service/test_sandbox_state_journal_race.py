"""The sandbox must not depend on a transient SQLite companion file existing
between argv construction and bwrap's mount step, and must keep hiding state
files that appear only after the sandbox started."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import threading
from pathlib import Path

import pytest

from topdown_agent.db.bootstrap import SCHEMA_VERSION
from topdown_agent.service import sandbox as sandbox_mod
from topdown_agent.service import seccomp as seccomp_mod

_DB_DIR = f"db-v{SCHEMA_VERSION}"
_SQLITE_SUFFIXES = ("", "-wal", "-shm", "-journal")


def _inner(argv):
    return seccomp_mod.detach(argv)


def _tmpfs(argv):
    i = _inner(argv)
    return [i[k + 1] for k, t in enumerate(i) if t == "--tmpfs"]


def _devnull_targets(argv):
    i = _inner(argv)
    return [i[k + 2] for k, t in enumerate(i) if t == "--ro-bind" and i[k + 1] == "/dev/null"]


def _layout(tmp_path: Path, monkeypatch, layout: str):
    """layout: 'under' (workspace under state, the real deployment),
    'sibling', 'colocated' (workspace root == state dir)."""
    home = tmp_path / "home"; home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    base = tmp_path / "base"; base.mkdir()
    state = base / "state"; state.mkdir()
    if layout == "under":
        wsroot = state / "workspace"
    elif layout == "sibling":
        wsroot = base / "workspace"
    else:
        wsroot = state
    wsroot.mkdir(exist_ok=True)
    ws = wsroot / "t1"; ws.mkdir()
    other = wsroot / "t2"; other.mkdir()
    (other / "other-secret.txt").write_text("other-thread")
    (wsroot / "uploads").mkdir(exist_ok=True)
    (wsroot / "uploads" / "shared.txt").write_text("shared-upload")
    (ws / "mine.txt").write_text("mine")
    (state / "secrets" / "models").mkdir(parents=True, exist_ok=True)
    (state / "secrets" / "models" / "anthropic-main").write_text("sk-secret")
    (state / "config").mkdir(exist_ok=True)
    (state / "config" / "models.yaml").write_text("version: 1\n")
    (state / _DB_DIR).mkdir()
    (state / _DB_DIR / "jobs.db").write_text("secret-state")
    monkeypatch.setenv("STUDIO_WORKSPACE", str(wsroot))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("STUDIO_SANDBOX_READONLY_EXTRA", raising=False)
    empty = tmp_path / "empty"; empty.mkdir()
    return state, wsroot, ws, empty


def _build(bwrap, ws, wsroot, empty, command="true", allow=None, exists=None):
    return sandbox_mod.build_bwrap_argv(
        bwrap=bwrap, command=command, allow_write=allow or [str(ws)],
        deny_read=sandbox_mod.default_deny_read(), deny_write=[], cwd=str(ws),
        empty_dir=str(empty), fresh_proc=False,
        thread_workspace_root=str(wsroot),
    )


def test_journal_existence_check_race_leaves_no_bind_that_can_fail(tmp_path, monkeypatch):
    """os.path.exists says the journal exists, but the file is already gone."""
    state, wsroot, ws, empty = _layout(tmp_path, monkeypatch, "under")
    journal = str((state / _DB_DIR / "jobs.db-journal").resolve())
    real_exists = os.path.exists
    monkeypatch.setattr(
        sandbox_mod.os.path, "exists",
        lambda p: True if os.fspath(p) == journal else real_exists(p))
    argv = _build("/usr/bin/bwrap", ws, wsroot, empty)
    assert journal not in _devnull_targets(argv)
    assert str(state.resolve()) in _tmpfs(argv)


def test_state_dir_masked_before_workspace_is_bound_back(tmp_path, monkeypatch):
    state, wsroot, ws, empty = _layout(tmp_path, monkeypatch, "under")
    inner = _inner(_build("/usr/bin/bwrap", ws, wsroot, empty))
    s = str(state.resolve())
    mask_at = inner.index(s)  # first mention: its --tmpfs
    assert inner[mask_at - 1] == "--tmpfs"
    bind_at = [k for k, t in enumerate(inner)
               if t in ("--bind", "--bind-fd") and inner[k + 2] == str(ws.resolve())]
    assert bind_at and bind_at[0] > mask_at
    # no later tmpfs may bury the bound workspace
    assert all(k < bind_at[0] for k, t in enumerate(inner)
               if t == "--tmpfs" and inner[k + 1] == s)


@pytest.mark.parametrize("layout,collapsed", [
    ("under", True), ("sibling", True), ("colocated", False)])
def test_layout_table(tmp_path, monkeypatch, layout, collapsed):
    state, wsroot, ws, empty = _layout(tmp_path, monkeypatch, layout)
    argv = _build("/usr/bin/bwrap", ws, wsroot, empty)
    s = str(state.resolve())
    if collapsed:
        assert s in _tmpfs(argv)
        assert str((state / _DB_DIR / "jobs.db").resolve()) not in _devnull_targets(argv)
    else:
        # state == thread-workspace root: not collapsed as a dedicated state dir
        # (per-file masks stay); the thread-root tmpfs is laid down before them,
        # so their mount points are created on a tmpfs, never on the read-only root.
        inner = _inner(argv)
        assert str((state / _DB_DIR / "jobs.db").resolve()) in _devnull_targets(argv)
        assert inner.index(s) < inner.index(str((state / _DB_DIR / "jobs.db").resolve()))


def test_unset_state_dir_unchanged(tmp_path, monkeypatch):
    state, wsroot, ws, empty = _layout(tmp_path, monkeypatch, "under")
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    argv = _build("/usr/bin/bwrap", ws, wsroot, empty)
    assert str(state.resolve()) not in _tmpfs(argv)


def test_readonly_mount_into_tmp_inside_state_keeps_per_file(tmp_path, monkeypatch):
    """A /tmp read-only bind is applied before the workspace bind, so its source
    inside the state dir would vanish under the mask: such layouts must not collapse."""
    state, wsroot, ws, empty = _layout(tmp_path, monkeypatch, "under")
    monkeypatch.setattr(sandbox_mod, "_readonly_extra_mounts",
                        lambda roots, tmp_dir=None: [(str(ws), "/tmp")])
    argv = _build("/usr/bin/bwrap", ws, wsroot, empty)
    assert str(state.resolve()) not in _tmpfs(argv)


# ── real bwrap ────────────────────────────────────────────────────────────
# The sandbox replaces /tmp with its own, so real-bwrap fixtures live in
# /var/tmp: state under /tmp would be hidden regardless of the masks tested.
@pytest.fixture
def tmp_path():
    import tempfile
    d = Path(tempfile.mkdtemp(prefix="sbjournal-", dir="/var/tmp"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _bwrap_or_skip(tmp_path, monkeypatch, layout="under"):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        pytest.skip("no bwrap")
    state, wsroot, ws, empty = _layout(tmp_path, monkeypatch, layout)
    probe = subprocess.run(
        sandbox_mod.build_bwrap_argv(
            bwrap=bwrap, command="true", allow_write=[str(ws)],
            deny_read=sandbox_mod.default_deny_read(), deny_write=[], cwd=str(ws),
            empty_dir=str(empty), fresh_proc=sandbox_mod.fresh_proc_mountable(bwrap),
            thread_workspace_root=str(wsroot)),
        capture_output=True, text=True, timeout=30)
    if probe.returncode != 0:
        pytest.skip(f"bwrap unusable here: {probe.stderr[:80]}")
    return bwrap, state, wsroot, ws, empty


def _run(bwrap, ws, wsroot, empty, command):
    argv = sandbox_mod.build_bwrap_argv(
        bwrap=bwrap, command=command, allow_write=[str(ws)],
        deny_read=sandbox_mod.default_deny_read(), deny_write=[], cwd=str(ws),
        empty_dir=str(empty), fresh_proc=sandbox_mod.fresh_proc_mountable(bwrap),
        thread_workspace_root=str(wsroot))
    return argv


def test_real_secrecy_and_visibility_workspace_under_state(tmp_path, monkeypatch):
    bwrap, state, wsroot, ws, empty = _bwrap_or_skip(tmp_path, monkeypatch)
    (state / _DB_DIR / "jobs.db-journal").write_text("secret-journal")
    (state / _DB_DIR / "jobs.db-wal").write_text("secret-wal")
    cmd = (
        f"for f in jobs.db jobs.db-journal jobs.db-wal jobs.db-shm jobs.db-late "
        f"secrets/models/anthropic-main config/models.yaml; do "
        f"cat {state}/$f 2>&1 | head -c 40; echo \"|$f\"; done; "
           f"echo ===; cat {ws}/mine.txt; echo; cat {wsroot}/uploads/shared.txt; echo; "
           f"cat {wsroot}/t2/other-secret.txt 2>&1; echo ===; echo w > {ws}/new.txt && echo WROTE; "
           f"touch {state}/jobs.db-journal 2>&1 | head -c 60")
    argv = _run(bwrap, ws, wsroot, empty, cmd)
    (state / _DB_DIR / "jobs.db-journal").unlink()
    (state / _DB_DIR / "jobs.db-late").write_text("late-secret")
    res = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    denied, rest = res.stdout.split("===\n", 1)
    for secret in ("secret-state", "secret-journal", "secret-wal", "late-secret", "sk-secret"):
        assert secret not in res.stdout
    assert "mine" in rest and "shared-upload" in rest and "WROTE" in rest
    assert "other-thread" not in rest
    assert (ws / "new.txt").read_text().strip() == "w"


def test_real_file_created_while_command_runs_is_unreadable(tmp_path, monkeypatch):
    bwrap, state, wsroot, ws, empty = _bwrap_or_skip(tmp_path, monkeypatch)
    flag = tmp_path / "go"
    cmd = (f"while [ ! -e {ws}/ready ]; do sleep 0.05; done; "
           f"cat {state}/jobs.db-journal 2>&1; ls {state} 2>&1; echo END")
    argv = _run(bwrap, ws, wsroot, empty, cmd)
    # `ready` is a signal inside the writable workspace
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    (state / _DB_DIR / "jobs.db-journal").write_text("secret-live-journal")  # appears after start
    (ws / "ready").write_text("1")
    out, err = p.communicate(timeout=30)
    assert "secret-live-journal" not in out and "END" in out


def test_real_concurrent_sqlite_writer_never_breaks_startup(tmp_path, monkeypatch):
    bwrap, state, wsroot, ws, empty = _bwrap_or_skip(tmp_path, monkeypatch)
    db = state / _DB_DIR / "jobs.db"
    db.unlink()
    con = sqlite3.connect(db, isolation_level=None)
    con.execute("PRAGMA journal_mode=DELETE")
    con.execute("create table t(x)")
    stop = threading.Event()

    def writer():
        c = sqlite3.connect(db, isolation_level=None)
        while not stop.is_set():
            c.execute("begin"); c.execute("insert into t values (1)"); c.execute("commit")
        c.close()

    th = threading.Thread(target=writer); th.start()
    n = int(os.environ.get("SBJOURNAL_N", "300"))
    failures = []
    try:
        for _ in range(n):
            argv = _run(bwrap, ws, wsroot, empty, "true")
            r = subprocess.run(argv, capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                failures.append(r.stderr[:200])
    finally:
        stop.set(); th.join(); con.close()
    assert failures == []


# ── deny-read entries inside the re-bound roots (review P1-A) ─────────────
def _extra_layout(tmp_path, monkeypatch):
    state, wsroot, ws, empty = _layout(tmp_path, monkeypatch, "under")
    shared_secret = wsroot / "uploads" / "private.txt"
    shared_secret.write_text("shared-secret")
    ws_secret = ws / "denied.txt"
    ws_secret.write_text("ws-secret")
    (ws / "ok.txt").write_text("ok-file")
    (wsroot / "uploads" / "ok.txt").write_text("ok-shared")
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA",
                       json.dumps([str(shared_secret.resolve()), str(ws_secret.resolve())]))
    return state, wsroot, ws, empty, shared_secret.resolve(), ws_secret.resolve()


def test_deny_entries_inside_rebound_roots_survive_collapse_after_rebind(tmp_path, monkeypatch):
    state, wsroot, ws, empty, shared_secret, ws_secret = _extra_layout(tmp_path, monkeypatch)
    inner = _inner(_build("/usr/bin/bwrap", ws, wsroot, empty))
    assert str(state.resolve()) in _tmpfs(_build("/usr/bin/bwrap", ws, wsroot, empty))
    ws_bind = [k for k, t in enumerate(inner)
               if t in ("--bind", "--bind-fd") and inner[k + 2] == str(ws.resolve())][0]
    shared_bind = [k for k, t in enumerate(inner)
                   if t == "--ro-bind" and inner[k + 2] == str((wsroot / "uploads").resolve())][0]
    masks = {inner[k + 2]: k for k, t in enumerate(inner)
             if t == "--ro-bind" and inner[k + 1] == "/dev/null"}
    assert masks[str(shared_secret)] > shared_bind
    assert masks[str(ws_secret)] > ws_bind


def test_real_deny_entries_inside_rebound_roots_unreadable_and_unwritable(tmp_path, monkeypatch):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        pytest.skip("no bwrap")
    state, wsroot, ws, empty, shared_secret, ws_secret = _extra_layout(tmp_path, monkeypatch)
    cmd = (f"for f in {shared_secret} {ws_secret}; do "
           f"cat $f 2>&1 | head -c 30; echo \"|R:$f\"; "
           f"(echo x > $f) 2>&1 | head -c 60; echo \"|W:$f\"; done; echo ===; "
           f"cat {ws}/ok.txt; echo; cat {wsroot}/uploads/ok.txt; echo; "
           f"echo new > {ws}/ok.txt && echo WROTE_OK; "
           f"(echo new > {wsroot}/uploads/ok.txt) 2>&1 | head -c 60")
    argv = _run(bwrap, ws, wsroot, empty, cmd)
    res = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    if res.returncode != 0 and "ok-file" not in res.stdout:
        pytest.skip(f"bwrap unusable here: {res.stderr[:80]}")
    denied, rest = res.stdout.split("===\n", 1)
    assert "shared-secret" not in res.stdout and "ws-secret" not in res.stdout
    # the mask is /dev/null: reading gives nothing, a write goes nowhere
    assert (shared_secret.read_text(), ws_secret.read_text()) == ("shared-secret", "ws-secret")
    assert "ok-file" in rest and "ok-shared" in rest and "WROTE_OK" in rest
    assert (ws / "ok.txt").read_text().strip() == "new"
    assert (wsroot / "uploads" / "ok.txt").read_text() == "ok-shared"
