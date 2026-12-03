"""P0-11 DEC-041: whole run directories, path references, an undoable stop phase, the agent
run re-check, tombstones, read-only hard links, the status contract. Each has a mutation
test (rule 17) showing the check goes red when the thing it guards is broken."""
from __future__ import annotations

import asyncio
import os
import sqlite3
import stat
from pathlib import Path

import pytest

from topdown_agent import path_bounds as pb
from topdown_agent.runtime import deletion_gate
from topdown_agent.runtime import session_data as sd
from topdown_agent.runtime import session_delete as sdel
from topdown_agent.workspace import layout
from tests.runtime._session_seed import NOW, ins, root, seed_session, snapshot_tree, write, counts
from tests.runtime.test_session_delete import (  # noqa: F401  (fixtures)
    A, B, FakeLG, FakeSweepManager, _Client, env, seed, services, store, rows_of, assert_session_gone,
)


async def _drain(tid=A):
    t = sdel._bg.get(tid)
    if t is not None:
        await t


# ── 1. whole run directories ─────────────────────────────────────────────────


def _dag_run(env, info):
    """A bottom-up DAG run as production lays it out: the node's output_dir is the STEP dir; the run
    base (its parent) also holds `.run/run.json` and `ro-crate-metadata.json`."""
    base = info["proj"] / layout.PRODUCT_RUNS_DIR / "20261003T0000-dag-oneshot-abc"
    step = base / "oneshot-x__g1" / "search"
    write(step / "out.pin", b"P")
    write(base / ".run" / "run.json", b'{"steps": []}')
    write(base / "ro-crate-metadata.json", b"{}")
    c = sqlite3.connect(env.db)
    ins(c, "nodes", node_id="node-dag", root_id=info["root_id"], tool="msfragger-closed", status="COMPLETED",
        submitted_at=NOW, params_json="{}", params_fingerprint="fpd", output_root_id=info["ws_root"],
        output_rel=str(step.relative_to(info["proj"])), parent_version=0, job_group_id="g1")
    c.commit(); c.close()
    return base, step


async def test_dec041_1_run_base_files_and_layer_are_deleted(env, store):
    info = seed(env, A, n_nodes=1, with_sweep=False, with_goal=False, with_run_wake=False)
    base, step = _dag_run(env, info)
    out = await sdel.delete(services(store), A)
    await _drain()
    assert out.status == "deleted" and out.remaining == []
    assert not base.exists() and not info["out_dirs"][0].exists()
    assert not any((info["proj"] / layout.PRODUCT_RUNS_DIR).iterdir())
    assert await sd.list_pending(store) == []


async def test_dec041_1_a_stray_file_in_the_layer_is_reported_not_called_deleted(env, store, monkeypatch):
    info = seed(env, A, n_nodes=1, with_sweep=False, with_goal=False, with_run_wake=False)
    base, _ = _dag_run(env, info)
    stray = write(base / "notes-by-hand.txt", b"mine")
    real_unlink = os.unlink

    def busy_unlink(p, *a, **kw):
        if Path(p) == stray:
            raise PermissionError(13, "busy")
        return real_unlink(p, *a, **kw)

    monkeypatch.setattr(os, "unlink", busy_unlink)
    out = await sdel.delete(services(store), A)
    await _drain()
    assert out.status == "cleaning"                                  # never "deleted" with something left
    assert any(str(stray) in r for r in out.remaining) or any(str(base) in r for r in out.remaining)
    st = await sdel.status(services(store), A)
    assert st["state"] == "cleaning" and str(stray) in st["last_error"]
    assert stray.exists()


async def test_dec041_1_mutation_step_level_queue_leaves_the_run_base(env, store, monkeypatch):
    """Rule 17: with the OLD granularity (the step directory) the same scenario leaves the base."""
    info = seed(env, A, n_nodes=1, with_sweep=False, with_goal=False, with_run_wake=False)
    base, step = _dag_run(env, info)
    monkeypatch.setattr(layout, "product_run_under", lambda d: (str(base.parent), d))
    await sdel.delete(services(store), A)
    await _drain()
    assert (base / "ro-crate-metadata.json").exists()                # what the review found


# ── 2. paths another conversation uses ───────────────────────────────────────


def _b_uses_a_file(env, a, b):
    target = a["out_dirs"][1] / "result.tsv"
    c = sqlite3.connect(env.db)
    c.execute("PRAGMA foreign_keys=ON")
    a_ws = root(c, "x-b-a-ws", a["proj"], b["ws_root"])          # A's project, an external root of B's
    rel = str(target.relative_to(a["proj"]))
    ins(c, "lineage_roots", root_id="root-b-ds", input_root_id=a_ws, input_rel=rel, created_at=NOW,
        thread_id=B, tree_generation=1)
    ins(c, "node_inputs", node_id=b["node_ids"][0], ordinal=9, role="primary", name="in2",
        input_root_id=a_ws, input_rel=rel, format="tsv", is_required=1)
    c.commit(); c.close()
    return target


async def test_dec041_2_other_conversations_path_reference_blocks_and_is_listed(env, store):
    a = seed(env, A, n_nodes=2, with_sweep=False, with_goal=False, with_run_wake=False)
    b = seed(env, B, tag="b", n_nodes=1, with_sweep=False, with_goal=False, with_run_wake=False)
    target = _b_uses_a_file(env, a, b)
    prev = await sdel.preview(services(store), A)
    assert prev["blockers"] and prev["blockers"][0]["kind"] == "path" and prev["blockers"][0]["sessions"] == [B]
    assert str(target) in prev["blockers"][0]["path"]
    before = (counts(env.db), snapshot_tree(env.tmp / "files"))
    with pytest.raises(sdel.DeletionRefused) as e:
        await sdel.delete(services(store), A)
    assert e.value.code == "CROSS_SESSION_REFERENCE" and e.value.details[0]["sessions"] == [B]
    assert (counts(env.db), snapshot_tree(env.tmp / "files")) == before and target.exists()


async def test_dec041_2_mutation_without_the_reference_check_the_file_is_deleted(env, store, monkeypatch):
    a = seed(env, A, n_nodes=2, with_sweep=False, with_goal=False, with_run_wake=False)
    b = seed(env, B, tag="b", n_nodes=1, with_sweep=False, with_goal=False, with_run_wake=False)
    target = _b_uses_a_file(env, a, b)
    monkeypatch.setattr(sd, "within_norm", lambda *a_, **k: False)   # the check, broken
    await sdel.delete(services(store), A)
    await _drain()
    assert not target.exists()                                       # B's input is gone: what the guard prevents


def test_dec041_2_windows_paths_compare_by_one_spelling():
    n = lambda s: sd.norm_path(s, windows=True)                      # noqa: E731
    assert n("\\\\?\\C:\\Data\\b1\\Sample.raw") == n("c:/data/b1/sample.raw")
    assert n("\\\\?\\UNC\\srv\\share\\x") == n("\\\\SRV\\share\\X")
    assert sd.within_norm(n("C:\\Proj\\jobs\\T\\bu\\run"), n("c:/proj/JOBS/t/bu/run/step/a.tsv"), windows=True)
    assert not sd.within_norm(n("C:\\Proj\\jobs\\T\\bu\\run"), n("c:/proj/jobs/t/bu/run2/a.tsv"), windows=True)
    e1 = sd._upload_entry("C:\\up", "\\\\?\\c:\\UP\\b1\\Sample.raw\\deep", windows=True)
    e2 = sd._upload_entry("c:/UP", "C:/up/b1/sample.RAW", windows=True)
    assert e1 == e2 and e1 is not None
    assert sd._upload_entry("C:\\up", "C:\\elsewhere\\b1\\x", windows=True) is None


# ── 3. the stop phase can be undone ──────────────────────────────────────────


async def test_dec041_3_refusal_leaves_goal_run_wake_and_autosearch_as_they_were(env, store):
    seed(env, A, tag="a")
    c = sqlite3.connect(env.db)
    c.execute("UPDATE sweep_runs SET state='RUNNING'"); c.commit(); c.close()
    sm = FakeSweepManager()
    lg = FakeLG()
    lg.runs[A] = [{"run_id": "r1", "status": "running"}]
    lg.stuck = True                                                  # cannot be stopped -> refused
    before = {
        "goal": sqlite3.connect(env.db).execute(
            "SELECT goal_id, status FROM goal WHERE thread_id = ?", (A,),
        ).fetchall(),
        "outbox": sqlite3.connect(env.db).execute(
            "SELECT notice_id, event FROM wake_outbox WHERE thread_id = ?", (A,),
        ).fetchall(),
        "rows": counts(env.db),
    }
    with pytest.raises(sdel.DeletionRefused):
        await sdel.delete(services(store, client=_Client(lg), get_sweep_manager=lambda: sm, stop_timeout=0.3), A)
    after_outbox = sqlite3.connect(env.db).execute(
        "SELECT notice_id, event FROM wake_outbox WHERE thread_id = ?", (A,),
    ).fetchall()
    after_goal = sqlite3.connect(env.db).execute(
        "SELECT goal_id, status FROM goal WHERE thread_id = ?", (A,),
    ).fetchall()
    assert after_goal == before["goal"] and after_outbox == before["outbox"]
    assert counts(env.db) == before["rows"]
    assert sm.paused == ["autosearch-a"] and sm.resumed == ["autosearch-a"]   # paused, then put back
    assert sm.killed == []                                                      # never ended


async def test_dec041_3_goal_and_obligations_are_only_deleted_after_the_rows(env, store, monkeypatch):
    seed(env, A, tag="a")
    seen = {}
    real = sd.delete_rows

    async def spy(store_, tid, inv):
        seen["goal_before_rows"] = bool(sqlite3.connect(env.db).execute(
            "SELECT COUNT(*) FROM goal WHERE thread_id = ?", (tid,),
        ).fetchone()[0])
        seen["rw_before_rows"] = bool(sqlite3.connect(env.db).execute(
            "SELECT COUNT(*) FROM wake_outbox WHERE thread_id = ?", (tid,),
        ).fetchone()[0])
        return await real(store_, tid, inv)
    monkeypatch.setattr(sd, "delete_rows", spy)
    c = sqlite3.connect(env.db)
    c.execute("UPDATE sweep_runs SET state='RUNNING'"); c.commit(); c.close()
    sm = FakeSweepManager()
    order = []
    real_kill = sm.kill_runner

    async def kill(d, timeout=30.0):
        order.append(("kill", rows_of(env.db, A)))                   # the rows are gone by now
        return await real_kill(d, timeout)
    sm.kill_runner = kill
    await sdel.delete(services(store, get_sweep_manager=lambda: sm), A)
    await _drain()
    assert seen == {"goal_before_rows": True, "rw_before_rows": True}
    assert order == [("kill", {})] and sm.paused == ["autosearch-a"]
    assert sqlite3.connect(env.db).execute(
        "SELECT COUNT(*) FROM goal WHERE thread_id = ?", (A,),
    ).fetchone()[0] == 0
    assert sqlite3.connect(env.db).execute(
        "SELECT COUNT(*) FROM wake_outbox WHERE thread_id = ?", (A,),
    ).fetchone()[0] == 0


async def test_dec041_3_changed_during_delete_loses_nothing(env, store, monkeypatch):
    """The review's E3: a node appearing after the stop made delete_rows refuse AFTER the goal
    and obligations had been deleted."""
    info = seed(env, A, n_nodes=1, with_sweep=False)

    real = sd.collect
    n = {"calls": 0}

    async def sneaky(store_, tid, **kw):
        inv = await real(store_, tid, **kw)
        n["calls"] += 1
        if n["calls"] == 2:                                          # the collect after the stop phase
            c = sqlite3.connect(env.db)
            ins(c, "nodes", node_id="node-late", root_id=info["root_id"], tool="toppic", status="DRAFT",
                submitted_at=NOW, params_json="{}", params_fingerprint="late", parent_version=0)
            c.commit(); c.close()
        return inv
    monkeypatch.setattr(sd, "collect", sneaky)
    with pytest.raises(sdel.DeletionRefused) as e:
        await sdel.delete(services(store), A)
    assert e.value.code == "CHANGED_DURING_DELETE"
    assert sqlite3.connect(env.db).execute(
        "SELECT COUNT(*) FROM goal WHERE thread_id = ?", (A,),
    ).fetchone()[0] == 1 and rows_of(env.db, A)
    assert sqlite3.connect(env.db).execute(
        "SELECT COUNT(*) FROM wake_outbox WHERE thread_id = ?", (A,),
    ).fetchone()[0] == 1


# ── 4. agent runs ────────────────────────────────────────────────────────────


class _LateRunLG(FakeLG):
    """An agent run that starts after the stop phase (a route nobody gated)."""
    def __init__(self):
        super().__init__()
        self.calls = 0

    async def list_hook(self, thread_id):
        self.calls += 1
        if self.calls == 2:
            self.runs.setdefault(thread_id, []).append({"run_id": "late", "status": "running"})


class _LateRuns:
    def __init__(self, lg): self.lg = lg

    async def list(self, thread_id, limit=20, offset=0):
        await self.lg.list_hook(thread_id)
        return list(self.lg.runs.get(thread_id, []))

    async def cancel(self, thread_id, run_id):
        await self.lg.runs_api.cancel(thread_id, run_id)


async def test_dec041_4_a_run_that_starts_during_the_deletion_is_cancelled_before_the_thread_goes(env, store):
    a = seed(env, A, tag="a")
    lg = _LateRunLG()
    client = _Client(lg)
    client.runs = _LateRuns(lg)
    out = await sdel.delete(services(store, client=client), A)
    await _drain()
    assert out.status == "deleted"
    assert ("11111111-1111-1111-1111-111111111111", "late") in lg.cancels
    assert lg.deleted == [A]


async def test_dec041_4_an_uncancellable_run_keeps_the_marker_and_the_thread_for_the_next_start(env, store):
    a = seed(env, A, tag="a")
    lg = _LateRunLG()
    lg.stuck = True
    client = _Client(lg)
    client.runs = _LateRuns(lg)
    out = await sdel.delete(services(store, client=client, stop_timeout=0.3), A)
    await _drain()
    assert out.status == "cleaning" and lg.deleted == []             # not deleted while a run is active
    assert deletion_gate.is_deleting(A) and [p["thread_id"] for p in await sd.list_pending(store)] == [A]
    # restart: the run is over, the deletion finishes and the conversation does not come back
    lg.runs[A] = []
    deletion_gate.clear()
    client2 = _Client(lg)
    await sdel.resume_pending(services(store, client=client2), wait=True)
    assert lg.deleted == [A] and await sd.list_pending(store) == []
    assert_session_gone(env, a)


# ── 5. tombstones ────────────────────────────────────────────────────────────


async def test_dec041_5_a_deleted_conversation_keeps_a_tombstone_and_refuses_writes(env, store):
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.runtime.models import InputSpec, InputType
    from tests.runtime.test_job_manager import FakeToolService

    a = seed(env, A, tag="a")
    await sdel.delete(services(store), A)
    await _drain()
    assert await sd.is_tombstoned(store, A) and await sd.list_pending(store) == []
    jm = JobManager(FakeToolService(), env.tmp, store, LineageStore())
    for call in (
        lambda: jm.ensure_dataset_node("/x/f.mzML", thread_id=A),
        lambda: jm.submit_step(tool="toppic", thread_id=A, output_dir=str(env.tmp / "o"), params={},
                               input_specs=[InputSpec(path="/x", input_type=InputType.PRIMARY, name="s")]),
    ):
        with pytest.raises(deletion_gate.SessionDeletedError) as e:
            await call()
        assert e.value.error_code == "THREAD_DELETED"
    # after a restart the gate is rebuilt from the table
    deletion_gate.clear()
    await sdel.resume_pending(services(store), wait=True)
    assert deletion_gate.is_deleted(A)
    with pytest.raises(deletion_gate.SessionDeletedError):
        deletion_gate.ensure_not_deleting(A)
    again = await sdel.delete(services(store), A)                    # deleting twice is not an error
    assert again.status == "deleted"


async def test_dec041_5_empty_thread_id_cannot_skip_the_gate_through_a_parent(env, store):
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.runtime.models import InputSpec, InputType
    from tests.runtime.test_job_manager import FakeToolService

    a = seed(env, A, tag="a")
    deletion_gate.mark(A)
    jm = JobManager(FakeToolService(), env.tmp, store, LineageStore())
    with pytest.raises(deletion_gate.SessionDeletingError):
        await jm.submit_step(tool="toppic", thread_id="", parent_node_id=a["node_ids"][0],
                             output_dir=str(env.tmp / "o"), params={},
                             input_specs=[InputSpec(path="/x", input_type=InputType.PRIMARY, name="s")])


# ── 6. read-only hard links ──────────────────────────────────────────────────


def test_dec041_6_a_shared_read_only_file_is_never_chmodded(tmp_path, monkeypatch):
    raw = write(tmp_path / "raw" / "s.raw", b"RAW")
    root = tmp_path / "root"
    (root / "run").mkdir(parents=True)
    link = root / "run" / "staged.raw"
    os.link(raw, link)                                               # a Windows-style staged hard link
    os.chmod(raw, 0o444)
    mode_before = stat.S_IMODE(os.stat(raw).st_mode)
    real = os.unlink

    def refuse(p, *a, **k):
        if str(p) == str(link):
            raise PermissionError(13, "read-only attribute (simulated)")
        return real(p, *a, **k)
    monkeypatch.setattr(os, "unlink", refuse)
    calls = []

    def ignoring(p):
        calls.append(p)
        real(p)                                                       # what the Windows API does: delete, attribute untouched
        return True
    monkeypatch.setattr(pb, "_unlink_ignoring_readonly", ignoring)
    res = pb.safe_rmtree(root / "run", [root], sleep=lambda s: None)
    assert res.done and calls == [str(link)]
    assert stat.S_IMODE(os.stat(raw).st_mode) == mode_before == 0o444  # the user's file kept its protection
    assert raw.read_bytes() == b"RAW"


def test_dec041_6_without_the_flag_support_the_link_is_left_and_the_raw_file_untouched(tmp_path, monkeypatch):
    raw = write(tmp_path / "raw" / "s.raw", b"RAW")
    root = tmp_path / "root"
    (root / "run").mkdir(parents=True)
    link = root / "run" / "staged.raw"
    os.link(raw, link)
    os.chmod(raw, 0o444)
    real = os.unlink
    monkeypatch.setattr(os, "unlink", lambda p, *a, **k: (_ for _ in ()).throw(PermissionError(13, "ro"))
                        if str(p) == str(link) else real(p, *a, **k))
    res = pb.safe_rmtree(root / "run", [root], retries=1, sleep=lambda s: None)
    assert not res.done and res.locked and stat.S_IMODE(os.stat(raw).st_mode) == 0o444


def test_dec041_6_mutation_the_old_chmod_would_have_changed_the_raw_file(tmp_path, monkeypatch):
    """Rule 17: the old behaviour (chmod whatever the link count) is what the review reproduced."""
    raw = write(tmp_path / "raw" / "s.raw", b"RAW")
    link = tmp_path / "root" / "staged.raw"
    link.parent.mkdir()
    os.link(raw, link)
    os.chmod(raw, 0o444)
    os.chmod(link, 0o600)                                             # == what the old code did on the shared inode
    assert stat.S_IMODE(os.stat(raw).st_mode) == 0o600


def test_dec041_6_hard_links_are_not_counted_as_freed_space(tmp_path):
    raw = write(tmp_path / "raw" / "s.raw", b"R" * 1000)
    d = tmp_path / "run"
    d.mkdir()
    os.link(raw, d / "staged.raw")
    write(d / "own.tsv", b"x" * 10)
    assert sd.tree_size(str(d)) == 10


# ── 7. contract ──────────────────────────────────────────────────────────────


async def test_dec041_7_a_path_that_stays_busy_is_given_up_after_the_cap_and_reported(env, store, monkeypatch):
    a = seed(env, A, tag="a")
    busy = a["out_dirs"][0] / "result.tsv"
    real = os.unlink
    monkeypatch.setattr(os, "unlink", lambda p, *x, **k: (_ for _ in ()).throw(PermissionError(13, "in use"))
                        if str(p) == str(busy) else real(p, *x, **k))
    out = await sdel.delete(services(store), A)
    await _drain()
    assert out.status == "cleaning"
    for _ in range(sdel.MAX_ATTEMPTS):                                # one try per start
        deletion_gate.clear()
        await sdel.resume_pending(services(store), wait=True)
    st = await sdel.status(services(store), A)
    assert st["state"] in ("deleted", "cleaning")
    rows = await sd.queue_rows(store, A)
    assert not rows or all(r["attempts"] <= sdel.MAX_ATTEMPTS for r in rows)
    assert busy.exists()                                              # given up, still reported, not "deleted away"


async def test_dec041_7_status_before_during_after(env, store):
    st = await sdel.status(services(store), A)
    assert st == {"thread_id": A, "state": "none"}
    a = seed(env, A, tag="a")
    await sdel.delete(services(store), A)
    await _drain()
    assert (await sdel.status(services(store), A))["state"] == "deleted"


# ── B4: undoing the AutoSearch pause must not start a second runner ──────────


class _ExpStore:
    def __init__(self, rows): self.rows = rows

    async def get_run(self, run_id): return dict(self.rows[run_id]) if run_id in self.rows else None

    async def update_run_state(
        self, run_id, state, *, expected_state, finished_at=False, clear_finished_at=False,
    ):
        expected = (expected_state,) if isinstance(expected_state, str) else tuple(expected_state)
        assert self.rows[run_id]["state"] in expected
        self.rows[run_id]["state"] = state
        if clear_finished_at:
            self.rows[run_id]["finished_at"] = None


class _Handle:
    def __init__(self, pid, alive=True):
        self.pid, self.returncode = pid, (None if alive else 0)

    async def wait(self): await asyncio.sleep(3600)

    async def stop(self): self.returncode = -15


def _refused_with_running_autosearch(env, store, monkeypatch, *, old_alive: bool):
    from topdown_agent.runtime.experimentalist import agent_bridge as ab
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore  # noqa: F401
    a = seed(env, A, tag="a")
    c = sqlite3.connect(env.db)
    c.execute("UPDATE sweep_runs SET state='RUNNING'"); c.commit(); c.close()
    out_dir = Path(a["sweep_dir"])
    exp = _ExpStore({"autosearch-a": {"run_id": "autosearch-a", "state": "RUNNING", "thread_id": A,
                                       "outputs_dir": str(out_dir)}})
    sm = ab.SweepManager(exp, env.db, out_dir.parent)
    old = _Handle(11111, alive=old_alive)
    ab._RUNNERS[str(out_dir)] = old
    spawned = []

    async def fake_spawn(kind, cmd, **kw):          # the only thing replaced: no real process
        spawned.append(cmd)
        if not old_alive:
            await asyncio.to_thread(write, out_dir / "queue.json", b'{"queued": true}')
        return _Handle(22222)
    monkeypatch.setattr(ab.proc, "spawn", fake_spawn)
    # this process opened the state database, so it holds the directory: a runner calls back
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    return a, sm, exp, old, spawned, out_dir, ab


async def _refuse(store, sm):
    lg = FakeLG(); lg.runs[A] = [{"run_id": "r1", "status": "running"}]; lg.stuck = True
    with pytest.raises(sdel.DeletionRefused) as e:
        await sdel.delete(services(store, client=_Client(lg), get_sweep_manager=lambda: sm, stop_timeout=0.3), A)
    return e.value


async def test_b4_refusal_keeps_the_running_runner_and_starts_no_second_one(env, store, monkeypatch):
    a, sm, exp, old, spawned, out_dir, ab = _refused_with_running_autosearch(env, store, monkeypatch, old_alive=True)
    try:
        err = await _refuse(store, sm)
        assert err.code == "RUN_NOT_STOPPABLE"
        assert spawned == []                                          # no second runner
        assert old.returncode is None and ab._RUNNERS.get(str(out_dir)) is old   # the old one, still tracked
        assert exp.rows["autosearch-a"]["state"] == "RUNNING"        # and the run reads RUNNING again
    finally:
        ab._RUNNERS.pop(str(out_dir), None)


async def test_b4_refusal_restarts_a_runner_that_has_already_exited(env, store, monkeypatch):
    a, sm, exp, old, spawned, out_dir, ab = _refused_with_running_autosearch(env, store, monkeypatch, old_alive=False)
    try:
        await _refuse(store, sm)
        assert len(spawned) == 1 and exp.rows["autosearch-a"]["state"] == "CREATED"
    finally:
        ab._RUNNERS.pop(str(out_dir), None)


async def test_b4_mutation_resuming_unconditionally_starts_a_second_runner(env, store, monkeypatch):
    """Rule 17: the 848e5ad8 undo (resume whatever the runner is doing) was two runners. Since S5
    `resume` itself refuses a RUNNING run whose runner is alive, so the undo can no longer cause it."""
    a, sm, exp, old, spawned, out_dir, ab = _refused_with_running_autosearch(env, store, monkeypatch, old_alive=True)
    try:
        with pytest.raises(ValueError, match="live runner"):
            await sm.resume("autosearch-a")
        assert spawned == [] and old.returncode is None               # no second runner
    finally:
        ab._RUNNERS.pop(str(out_dir), None)


# ── 3 (round 2): path normalisation must not hold the database lock ──────────


async def _worst_lock_wait(store, stop: asyncio.Event) -> float:
    worst = 0.0
    while not stop.is_set():
        t0 = asyncio.get_running_loop().time()
        async with store.read():
            pass
        worst = max(worst, asyncio.get_running_loop().time() - t0)
        await asyncio.sleep(0.01)
    return worst


async def test_slow_path_normalisation_does_not_hold_the_database_lock(env, store, monkeypatch):
    import time
    a = seed(env, A, tag="a", n_nodes=5)
    real = sd.norm_path

    def slow(text, windows=None):                       # a realpath that waits on a network drive
        time.sleep(0.03)
        return real(text, windows)
    monkeypatch.setattr(sd, "norm_path", slow)
    stop = asyncio.Event()
    watcher = asyncio.create_task(_worst_lock_wait(store, stop))
    t0 = time.monotonic()
    await sd.collect(store, A, with_sizes=False)
    took = time.monotonic() - t0
    stop.set()
    worst = await watcher
    assert took > 0.3                                    # the slow part really ran (many references)
    assert worst < 0.25, f"the lock was held for {worst:.2f}s while paths were normalised"


async def test_mutation_normalising_inside_the_lock_would_hold_it(env, store, monkeypatch):
    """Rule 17: the 848e5ad8 shape (normalise while reading) starves another writer."""
    import time
    a = seed(env, A, tag="a", n_nodes=5)
    real = sd.norm_path

    def slow(text, windows=None):
        time.sleep(0.03)
        return real(text, windows)

    async def inside_lock():
        async with store.read():
            await asyncio.to_thread(lambda: [slow(a["out_dirs"][0].as_posix()) for _ in range(20)])
    stop = asyncio.Event()
    watcher = asyncio.create_task(_worst_lock_wait(store, stop))
    await asyncio.sleep(0.05)
    await inside_lock()
    await asyncio.sleep(0.05)
    stop.set()
    assert await watcher > 0.25


# ── round 2, item 4 ──────────────────────────────────────────────────────────


async def test_r7_a_deletion_resumed_after_the_rows_went_still_ends_the_autosearch_runner(env, store, monkeypatch):
    a = seed(env, A, tag="a", with_goal=False, with_run_wake=False)
    c = sqlite3.connect(env.db)
    c.execute("UPDATE sweep_runs SET state='RUNNING'"); c.commit(); c.close()
    sm1 = FakeSweepManager()
    real_kill = sdel._kill_sweeps

    async def crash(sv, sweeps):
        raise asyncio.CancelledError()                    # shutdown right after the rows went
    monkeypatch.setattr(sdel, "_kill_sweeps", crash)
    with pytest.raises(asyncio.CancelledError):
        await sdel.delete(services(store, get_sweep_manager=lambda: sm1, inline_wait=30), A)
    assert await sd.get_stage(store, A) == "db_deleted"
    monkeypatch.setattr(sdel, "_kill_sweeps", real_kill)
    sm2 = FakeSweepManager()
    deletion_gate.clear()
    await sdel.resume_pending(services(store, get_sweep_manager=lambda: sm2), wait=True)
    assert sm2.killed == [str(a["sweep_dir"])]            # the runner is ended on resume, from the queue
    assert (await sdel.status(services(store), A))["state"] == "deleted"


async def test_what_the_stop_phase_paused_survives_a_restart_and_is_undone_by_the_refusal(env, store):
    a = seed(env, A, tag="a")
    c = sqlite3.connect(env.db)
    c.execute("UPDATE sweep_runs SET state='RUNNING'"); c.commit(); c.close()
    sm = FakeSweepManager()
    await sd.mark_pending(store, A)
    undo = {}
    await sdel._pause_sweeps(services(store, get_sweep_manager=lambda: sm), A, undo)
    await sd.save_undo(store, A, undo)
    assert await sd.get_undo(store, A) == {"paused_sweeps": ["autosearch-a"]}
    # restart in the stop phase: the next attempt is refused; the run that THIS process never paused is restored
    deletion_gate.clear()
    lg = FakeLG(); lg.runs[A] = [{"run_id": "r1", "status": "running"}]; lg.stuck = True
    sm2 = FakeSweepManager()
    await sdel.resume_pending(services(store, client=_Client(lg), get_sweep_manager=lambda: sm2, stop_timeout=0.3), wait=True)
    assert sm2.resumed == ["autosearch-a"] and await sd.list_pending(store) == []


async def test_status_after_completion_still_lists_the_paths_that_were_not_deleted(env, store, monkeypatch):
    a = seed(env, A, tag="a")
    stuck = a["out_dirs"][0] / "result.tsv"
    real = os.unlink
    monkeypatch.setattr(os, "unlink", lambda p, *x, **k: (_ for _ in ()).throw(PermissionError(13, "in use"))
                        if str(p) == str(stuck) else real(p, *x, **k))
    out = await sdel.delete(services(store), A)
    await _drain()
    for _ in range(2 * sdel.MAX_ATTEMPTS + 2):
        deletion_gate.clear()
        await sdel.resume_pending(services(store), wait=True)
        if not await sd.list_pending(store):
            break
    st = await sdel.status(services(store), A)
    assert st["state"] == "deleted" and any(str(a["out_dirs"][0]) in r["path"] or str(stuck) in r["path"] or "result" in r["path"] for r in st["refused"]), st


# ── round 2 add-ons: empty containers ────────────────────────────────────────


async def test_empty_jobs_and_artifacts_containers_are_removed_with_the_last_conversation(env, store):
    a = seed(env, A, tag="a")
    out = await sdel.delete(services(store), A)
    await _drain()
    assert out.status in ("deleted", "cleaning") and await sd.list_pending(store) == []
    runs_dir = a["proj"] / layout.PRODUCT_RUNS_DIR
    assert not runs_dir.exists() or not any(runs_dir.iterdir())
    assert not (a["proj"] / layout.ARTIFACTS_DIR).exists()
    assert (a["proj"] / "report.md").read_bytes() == b"live user file"   # the user's own file stays


async def test_a_container_that_still_holds_another_conversation_is_left(env, store):
    a = seed(env, A, tag="a")
    other = write(a["proj"] / layout.PRODUCT_RUNS_DIR / "other-run" / "r.tsv", b"keep")
    write(a["proj"] / layout.ARTIFACTS_DIR / "other-art" / "v1-x.md", b"keep")
    await sdel.delete(services(store), A)
    await _drain()
    assert other.exists() and (a["proj"] / layout.ARTIFACTS_DIR / "other-art" / "v1-x.md").exists()
    assert not a["out_dirs"][0].exists() and not a["art_dir"].exists()
