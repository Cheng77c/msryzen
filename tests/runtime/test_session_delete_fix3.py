"""P0-11 round 3: link-safe container removal, unreadable undo record, no second delete
flow for a conversation, realpath off the event loop."""
from __future__ import annotations

import asyncio
import os

import pytest

from topdown_agent.runtime import deletion_gate
from topdown_agent.runtime import session_data as sd
from topdown_agent.runtime import session_delete as sdel
from tests.runtime.test_session_delete import (  # noqa: F401 — fixtures and fakes
    A, B, FakeLG, _Client, env, seed, services, store,
)


def test_rmdir_if_empty_leaves_a_link_to_an_empty_directory(tmp_path, monkeypatch):
    """Windows' RemoveDirectoryW removes a junction whatever its target holds; os.rmdir on a
    Linux symlink refuses. Emulate the Windows call so the Linux run shows the difference."""
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "container"
    os.symlink(target, link)
    real_rmdir = os.rmdir

    def windows_like(p, *a, **k):
        if os.path.islink(p):
            os.unlink(p)
        else:
            real_rmdir(p, *a, **k)
    monkeypatch.setattr(os, "rmdir", windows_like)
    sdel._rmdir_if_empty(str(link))
    assert os.path.islink(link) and target.is_dir()


def test_rmdir_if_empty_still_removes_a_plain_empty_directory(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    sdel._rmdir_if_empty(str(d))
    assert not d.exists()


async def test_unreadable_undo_record_backs_out_instead_of_sticking_in_stopping(env, store, monkeypatch):
    seed(env, A, tag="a")

    async def boom(store_, tid):
        raise RuntimeError("db read failed")
    monkeypatch.setattr(sd, "get_undo", boom)
    with pytest.raises(sdel.DeletionRefused) as ei:
        await sdel.delete(services(store, client=_Client(FakeLG()), inline_wait=30), A)
    assert ei.value.code == "INTERNAL_ERROR"
    assert await sd.get_stage(store, A) is None
    assert not deletion_gate.is_deleting(A)


async def test_resume_pending_does_not_run_a_second_flow_for_a_conversation_already_deleting(env, store, monkeypatch):
    seed(env, A, tag="a")
    seed(env, B, tag="b")
    await sd.mark_pending(store, A)
    await sd.mark_pending(store, B)
    running, peak, calls = {}, {}, []
    gates = {A: asyncio.Event(), B: asyncio.Event()}
    real_flow = sdel._flow

    async def slow_flow(sv, tid):
        calls.append(tid)
        running[tid] = running.get(tid, 0) + 1
        peak[tid] = max(peak.get(tid, 0), running[tid])
        await gates[tid].wait()
        running[tid] -= 1
        return await real_flow(sv, tid)
    monkeypatch.setattr(sdel, "_flow", slow_flow)
    sv = services(store, client=_Client(FakeLG()), inline_wait=0)
    await sdel.resume_pending(sv)                         # A is being resumed, B waits for its turn
    await asyncio.sleep(0.05)
    out = await sdel.delete(sv, B)                         # the user deletes B meanwhile
    assert out.status in ("stopping", "cleaning")
    gates[A].set()                                         # A done: the start-up pass reaches B now
    await asyncio.sleep(0.2)
    gates[B].set()
    for t in list(sdel._tasks) + list(sdel._bg.values()):
        await asyncio.wait_for(asyncio.shield(t), 60)
    assert peak.get(B) == 1, f"two flows ran for the same conversation: {peak}"


async def test_collect_runs_realpath_for_uploads_and_item_checks_off_the_loop(env, store, monkeypatch):
    import threading
    seed(env, A, tag="a")
    loop_thread = threading.get_ident()
    real = sd.norm_path
    on_loop = []

    def spy(text, windows=None):
        if threading.get_ident() == loop_thread:
            on_loop.append(text)
        return real(text, windows)
    monkeypatch.setattr(sd, "norm_path", spy)
    await sd.collect(store, A, with_sizes=False)
    assert on_loop == []
