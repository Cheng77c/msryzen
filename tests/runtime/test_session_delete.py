"""P0-11 session deletion: scenarios S1-S10 (S11 is test_session_data_coverage.py,
S12 is test_session_delete_paths.py). Each runs on a temp state dir and a copy-sized
database; nothing here can reach a real database or workspace."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from topdown_agent.runtime import deletion_gate
from topdown_agent.runtime import session_data as sd
from topdown_agent.runtime import session_delete as sdel
from topdown_agent.workspace import layout
from tests.runtime._session_seed import counts, ins, root, seed_session, snapshot_tree, write, NOW
from tests.helpers.state import make_job_store, make_thread_store, state_db_file, state_env

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"


# ── fakes ────────────────────────────────────────────────────────────────────


class _Runs:
    def __init__(self, lg): self.lg = lg

    async def list(self, thread_id, limit=20, offset=0):
        return list(self.lg.runs.get(thread_id, []))

    async def cancel(self, thread_id, run_id):
        self.lg.cancels.append((thread_id, run_id))
        if not self.lg.stuck:
            for r in self.lg.runs.get(thread_id, []):
                if r["run_id"] == run_id:
                    r["status"] = "interrupted"


class _Threads:
    def __init__(self, lg): self.lg = lg

    async def delete(self, thread_id):
        self.lg.deleted.append(thread_id)
        if self.lg.fail_delete:
            raise RuntimeError("500 from LangGraph")


class FakeLG:
    def __init__(self):
        self.runs: dict[str, list[dict]] = {}
        self.cancels: list = []
        self.deleted: list[str] = []
        self.stuck = False
        self.fail_delete = False
        self.runs_api = _Runs(self)
        self.threads = _Threads(self)


class _Client:
    """langgraph_sdk-shaped: client.runs.list / .cancel, client.threads.delete."""
    def __init__(self, lg: FakeLG):
        self.runs = lg.runs_api
        self.threads = lg.threads


class FakeSweepManager:
    """pause / resume / kill_runner as SweepManager has them; records the calls."""
    def __init__(self, ok=True):
        self.ok, self.paused, self.resumed, self.killed = ok, [], [], []

    async def pause(self, run_id):
        self.paused.append(run_id)
        return {"ok": True}

    async def restore_paused(self, run_id):
        self.resumed.append(run_id)
        return "kept"

    async def kill_runner(self, outputs_dir, timeout=30.0):
        self.killed.append(str(outputs_dir))
        return self.ok


@pytest.fixture
def env(tmp_path, monkeypatch):
    from topdown_agent.agent import goal_controller

    # Importing api.app in the HTTP test registers the live provider. Restore
    # it afterwards so later goal controller tests do not inherit a missing JM.
    monkeypatch.setattr(goal_controller, "_adapter_provider", goal_controller._adapter_provider)
    state = state_db_file(tmp_path).parent        # goals/, loaded-skills/ sit beside jobs.db
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    deletion_gate.clear()
    yield SimpleNamespace(tmp=tmp_path, state=state, db=state_db_file(tmp_path),
                          uploads=tmp_path / "uploads", raw=write(tmp_path / "raw" / "sample.raw", b"RAW" * 1000))
    deletion_gate.clear()


@pytest_asyncio.fixture
async def store(env):
    s = await make_job_store(env.tmp)
    t = await make_thread_store(env.tmp)
    await t.close()
    yield s
    await s.close()


def services(store, **kw):
    kw.setdefault("stop_timeout", 0.5)
    kw.setdefault("poll", 0.02)
    kw.setdefault("sleep", lambda s: None)
    kw.setdefault("get_sweep_manager", lambda: FakeSweepManager())
    return sdel.Services(store, **kw)


def seed(env, thread_id, **kw):
    return seed_session(env.db, thread_id, env.tmp / "files", uploads=env.uploads, raw=env.raw, **kw)


def rows_of(db, thread_id) -> dict[str, int]:
    """Every conversation row left, by table, using the registry's own WHEREs."""
    c = sqlite3.connect(db)
    out = {e.table: c.execute(f"SELECT COUNT(*) FROM {e.table} WHERE {e.where}", {"t": thread_id}).fetchone()[0]
           for e in sd.DB_ENTRIES}
    c.close()
    return {k: v for k, v in out.items() if v}


def assert_session_gone(env, info, thread_id=A):
    assert rows_of(env.db, thread_id) == {}
    for d in info["out_dirs"]:
        assert not d.exists(), d
    assert not info["layer"].exists()
    assert not info["art_dir"].exists()
    art_root = info["proj"] / layout.ARTIFACTS_DIR
    assert not art_root.exists() or not any(art_root.iterdir())
    if info["sweep_dir"]:
        assert not info["sweep_dir"].exists()
    for u in info["uploads"]:
        assert not u.exists()
    with sqlite3.connect(env.db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM goal WHERE thread_id = ?", (thread_id,)).fetchone()[0] == 0
    assert not (env.state / "run_wake").exists()
    c = sqlite3.connect(env.db)
    assert c.execute("SELECT COUNT(*) FROM wake_outbox WHERE thread_id = ?", (thread_id,)).fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM pending_deletions").fetchone()[0] == 0
    c.close()
    assert not deletion_gate.is_deleting(thread_id)


# ── S1 ───────────────────────────────────────────────────────────────────────


async def test_s1_delete_removes_everything_and_leaves_raw_data_and_others(env, store):
    a = seed(env, A, tag="a")
    b = seed(env, B, tag="b")
    before_b_rows = rows_of(env.db, B)
    before_b_files = snapshot_tree(env.tmp / "files" / "proj-b")
    before_raw = snapshot_tree(env.raw.parent)
    assert rows_of(env.db, A)["nodes"] == 5 and rows_of(env.db, A)["sweep_runs"] == 1
    lg = FakeLG()

    out = await sdel.delete(services(store, client=_Client(lg)), A)

    assert out.status == "deleted"
    assert_session_gone(env, a)
    assert lg.deleted == [A]
    assert snapshot_tree(env.raw.parent) == before_raw            # raw data byte for byte
    assert env.raw.read_bytes() == b"RAW" * 1000
    assert rows_of(env.db, B) == before_b_rows                    # the other conversation
    assert snapshot_tree(env.tmp / "files" / "proj-b") == before_b_files
    with sqlite3.connect(env.db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM goal WHERE thread_id = ?", (B,)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM wake_outbox WHERE thread_id = ?", (B,)).fetchone()[0] == 1
    # the live artifact source file is not ours to delete
    assert (a["proj"] / "report.md").read_bytes() == b"live user file"
    # raw rows by registry: nothing of A in ANY table with a thread_id column
    c = sqlite3.connect(env.db)
    for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        cols = [r[1] for r in c.execute(f"PRAGMA table_info({t})")]
        if "thread_id" in cols and t not in sd.NOT_SESSION_TABLES:
            assert c.execute(f"SELECT COUNT(*) FROM {t} WHERE thread_id=?", (A,)).fetchone()[0] == 0, t
    c.close()


# ── S2 ───────────────────────────────────────────────────────────────────────


async def test_s2_upload_used_by_another_conversation_is_kept_and_listed(env, store):
    a = seed(env, A, tag="a", upload_names=("own.mzML", "shared.mzML"))
    b = seed(env, B, tag="b")
    shared = a["uploads"][1]
    c = sqlite3.connect(env.db)
    c.execute("PRAGMA foreign_keys=ON")
    ins(c, "node_inputs", node_id=a["node_ids"][0], ordinal=1, role="primary", name="in2",
        input_root_id=a["up_root"], input_rel=shared.name, format="mzML", is_required=1)
    held = root(c, "x-b-held", shared.parent, b["ws_root"])
    ins(c, "lineage_roots", root_id="root-b-shared", thread_id=B, input_root_id=held,
        input_rel=shared.name, created_at=NOW, tree_generation=0)
    c.commit(); c.close()

    prev = await sdel.preview(services(store), A)
    assert [s["path"] for s in prev["will_keep"]["shared_files"]] == [str(shared)]
    assert prev["will_keep"]["shared_files"][0]["referenced_by"] == [B]
    assert str(a["uploads"][0]) in [u["path"] for u in prev["will_delete"]["uploads"]]
    assert str(shared) not in [u["path"] for u in prev["will_delete"]["uploads"]]

    await sdel.delete(services(store), A)
    assert shared.exists() and shared.read_bytes() == b"U" * 100
    assert not a["uploads"][0].exists()
    assert (shared.parent).exists()                       # the batch still holds the shared file


async def test_preview_numbers(env, store):
    a = seed(env, A, tag="a")
    prev = await sdel.preview(services(store), A)
    w = prev["will_delete"]
    assert (w["workflows"], w["runs"], w["nodes"], w["autosearch_runs"]) == (2, 5, 5, 1)
    assert len(w["output_dirs"]) == 5
    assert w["autosearch_dirs"] == [{"path": str(a["sweep_dir"]), "bytes": 2}]
    assert w["total_bytes"] == sum(
        d["bytes"] for d in w["output_dirs"] + w["artifact_dirs"] + w["autosearch_dirs"] + w["uploads"]
    )
    assert w["output_dirs"][0]["bytes"] >= 1003          # symlink to raw not counted
    assert prev["will_keep"]["raw_data"] is True
    assert rows_of(env.db, A)["nodes"] == 5               # preview deleted nothing


# ── S3 ───────────────────────────────────────────────────────────────────────


async def test_s3_after_restart_nothing_of_it_comes_back(env, store, monkeypatch):
    from topdown_agent.agent import goal as goal_mode, goal_controller, run_wake, wake_delivery

    a = seed(env, A, tag="a")
    await sdel.delete(services(store, client=_Client(FakeLG())), A)

    verified, spawned = [], []
    monkeypatch.setattr(
        goal_controller, "_run_verify_task",
        AsyncMock(side_effect=lambda _db, *, goal_id, thread_id: verified.append(thread_id)),
    )

    async def _spy_deliver(_db, row, **_kw):
        spawned.append(row["thread_id"])
        return "run"

    monkeypatch.setattr(wake_delivery, "deliver_row", _spy_deliver)
    deletion_gate.clear()                                  # a new process
    await sdel.resume_pending(services(store), wait=True)
    await goal_mode.resume()
    await run_wake.resume(lambda: store)
    await asyncio.sleep(0.05)
    await run_wake.shutdown()
    assert verified == [] and spawned == []
    assert await sd.list_pending(store) == []


async def test_s3_marked_conversation_is_not_revived_by_goal_or_run_wake_resume(env, store, monkeypatch):
    """The marker is read BEFORE the resumes: a deletion that a restart interrupted
    must not deliver its wakes nor verify its claims."""
    from topdown_agent.agent import goal as goal_mode, goal_controller, run_wake, wake_delivery

    a = seed(env, A, tag="a")
    b = seed(env, B, tag="b")
    await sd.mark_pending(store, A)
    deletion_gate.clear()
    verified, spawned = [], []
    monkeypatch.setattr(
        goal_controller, "_run_verify_task",
        AsyncMock(side_effect=lambda _db, *, goal_id, thread_id: verified.append(thread_id)),
    )

    async def _spy_deliver(_db, row, **_kw):
        spawned.append(row["thread_id"])
        return "run"

    monkeypatch.setattr(wake_delivery, "deliver_row", _spy_deliver)
    sv = services(store)
    release = asyncio.Event()

    async def hold(*a_, **k_):                             # the background deletion has not finished
        await release.wait()
    monkeypatch.setattr(sdel, "_run", hold)
    ids = await sdel.resume_pending(sv)                    # background, as in the lifespan
    await goal_mode.resume()
    await run_wake.resume(lambda: store)
    await asyncio.sleep(0.05)
    await run_wake.shutdown()
    assert ids == [A]
    assert verified == [] and spawned == [B]               # B resumes, A does not
    release.set()
    await asyncio.sleep(0.05)


# ── S4 ───────────────────────────────────────────────────────────────────────


class _CancellableHandle:
    """A run that ends as CANCELLED when cancelled (what a real tool run does)."""

    def __init__(self, run_id, tool, out_dir):
        from tests.runtime.test_job_manager import make_tool_result
        self.run_id, self.log_file = run_id, None
        self._ev = asyncio.Event()
        self._res = make_tool_result(tool=tool, run_id=run_id, status="cancelled",
                                     output_dir=out_dir, output_files=(), cancelled_reason="user")

    @property
    def done(self): return self._ev.is_set()
    @property
    def status(self): return "cancelled" if self._ev.is_set() else "running"
    def cancel(self):
        self._ev.set(); return True
    async def wait(self, timeout=None):
        await asyncio.wait_for(self._ev.wait(), timeout=timeout or 10)
        return self._res
    def get_progress(self): return None
    @property
    def result(self): return self._res


async def test_s4_running_conversation_is_stopped_before_anything_is_deleted(env, store, tmp_path):
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.runtime.models import InputSpec, InputType
    from tests.runtime.test_job_manager import FakeToolService

    a = seed(env, A, tag="a")
    svc = FakeToolService()
    out_dir = a["proj"] / layout.PRODUCT_RUNS_DIR / "live"
    out_dir.mkdir(parents=True)
    handle = _CancellableHandle("live-run", "toppic", str(out_dir))
    svc.register("toppic", handle)
    jm = JobManager(svc, env.tmp, store, LineageStore())
    ref = await jm.submit_step(tool="toppic", thread_id=A, output_dir=str(out_dir), params={},
                               input_specs=[InputSpec(path=str(a["uploads"][0]), input_type=InputType.PRIMARY,
                                                      name="spectrum")])
    assert (await store.get_node(ref.node_id)).status == "RUNNING"
    log: list = []
    real_cancel = jm.cancel

    async def spy(job_id, reason=None):
        # at the moment of the stop, nothing has been deleted yet
        log.append(("cancel", rows_of(env.db, A).get("nodes")))
        return await real_cancel(job_id, reason)
    jm.cancel = spy                                         # type: ignore[method-assign]
    sm = FakeSweepManager()

    out = await sdel.delete(services(store, get_job_manager=lambda: jm, get_sweep_manager=lambda: sm,
                                     stop_timeout=3), A)
    assert out.status == "deleted"
    assert log == [("cancel", 6)]                           # 5 seeded + the live one, all still there
    assert handle.done
    assert sm.killed == [str(a["sweep_dir"])] and sm.paused == []
    assert_session_gone(env, a)
    assert not out_dir.exists()


async def test_s4_agent_runs_of_the_thread_are_cancelled_first(env, store):
    a = seed(env, A, tag="a")
    lg = FakeLG()
    lg.runs[A] = [{"run_id": "r1", "status": "running"}, {"run_id": "r2", "status": "pending"},
                  {"run_id": "r0", "status": "success"}]
    out = await sdel.delete(services(store, client=_Client(lg)), A)
    assert out.status == "deleted"
    assert sorted(c[1] for c in lg.cancels) == ["r1", "r2"]


# ── S5 ───────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("what", ["node", "agent_run"])
async def test_s5_a_run_that_cannot_be_stopped_refuses_and_deletes_nothing(env, store, what):
    a = seed(env, A, tag="a")
    c = sqlite3.connect(env.db)
    if what == "node":
        ins(c, "nodes", node_id="stuck", root_id=a["root_id"], tool="toppic", status="RUNNING",
            submitted_at=NOW, params_json="{}", params_fingerprint="s", parent_version=0)
    c.commit(); c.close()
    lg, sm = FakeLG(), FakeSweepManager()
    if what == "agent_run":
        lg.runs[A] = [{"run_id": "r1", "status": "running"}]
        lg.stuck = True
    jm = SimpleNamespace(cancel=_noop_cancel)
    before = {"rows": counts(env.db), "files": snapshot_tree(env.tmp / "files")}

    with pytest.raises(sdel.DeletionRefused) as exc:
        await sdel.delete(services(store, client=_Client(lg), get_job_manager=lambda: jm,
                                   get_sweep_manager=lambda: sm, stop_timeout=0.3), A)

    assert exc.value.code == "RUN_NOT_STOPPABLE" and exc.value.details
    after = {"rows": counts(env.db), "files": snapshot_tree(env.tmp / "files")}
    assert after == before                                  # nothing deleted, goal / outbox rows included
    assert lg.deleted == []
    assert not deletion_gate.is_deleting(A)                 # the mark is taken back
    assert await sd.list_pending(store) == []


async def _noop_cancel(node_id, reason=None):
    return False


# ── S6 ───────────────────────────────────────────────────────────────────────


async def test_s6_crash_while_stopping_resumes_to_the_same_end_state(env, store):
    a = seed(env, A, tag="a")
    await sd.mark_pending(store, A)                         # the process died right after the mark
    deletion_gate.clear()
    await sdel.resume_pending(services(store, client=_Client(lg := FakeLG())), wait=True)
    assert_session_gone(env, a)
    assert lg.deleted == [A]


async def test_s6_crash_after_rows_deleted_before_files_resumes(env, store, monkeypatch):
    a = seed(env, A, tag="a")
    real = sdel.remove_queued_paths

    async def die(*_a, **_k):
        raise RuntimeError("process killed here")
    monkeypatch.setattr(sdel, "remove_queued_paths", die)
    with pytest.raises(sdel.DeletionRefused) as e:          # the flow reports an unexpected failure with a code
        await sdel.delete(services(store, client=_Client(FakeLG())), A)
    assert e.value.code == "INTERNAL_ERROR"
    # the state a restart finds: rows gone, files and queue still there
    assert rows_of(env.db, A) == {}
    assert a["out_dirs"][0].exists()
    assert await sd.get_stage(store, A) == "db_deleted"
    assert len(await sd.queue_rows(store, A)) >= 8
    monkeypatch.setattr(sdel, "remove_queued_paths", real)
    deletion_gate.clear()
    await sdel.resume_pending(services(store, client=_Client(lg := FakeLG())), wait=True)
    assert_session_gone(env, a)
    assert lg.deleted == [A]


async def test_s6_langgraph_thread_not_deleted_is_retried_at_next_start(env, store):
    a = seed(env, A, tag="a")
    lg = FakeLG()
    lg.fail_delete = True
    out = await sdel.delete(services(store, client=_Client(lg)), A)
    assert out.status == "cleaning" and "LangGraph" in out.pending[0]
    assert deletion_gate.is_deleting(A)                      # still hidden from the list
    assert rows_of(env.db, A) == {} and not a["out_dirs"][0].exists()   # everything else is done
    assert [p["thread_id"] for p in await sd.list_pending(store)] == [A]
    lg.fail_delete = False
    deletion_gate.clear()
    await sdel.resume_pending(services(store, client=_Client(lg)), wait=True)
    assert lg.deleted == [A, A]
    assert_session_gone(env, a)


async def test_s6_langgraph_404_counts_as_deleted(env, store):
    a = seed(env, A, tag="a")

    class NotFound(Exception):
        response = SimpleNamespace(status_code=404)
    lg = FakeLG()

    async def gone(thread_id):
        raise NotFound()
    client = _Client(lg)
    client.threads = SimpleNamespace(delete=gone)
    out = await sdel.delete(services(store, client=client), A)
    assert out.status == "deleted"


# ── S7 ───────────────────────────────────────────────────────────────────────


async def test_s7_a_busy_file_stays_queued_and_goes_at_next_start(env, store, monkeypatch):
    a = seed(env, A, tag="a")
    busy = a["out_dirs"][1] / "result.tsv"
    real_unlink = os.unlink

    def locked_unlink(p, *args, **kw):
        if str(p) == str(busy):
            raise PermissionError(13, "The process cannot access the file (simulated)")
        return real_unlink(p, *args, **kw)
    monkeypatch.setattr(os, "unlink", locked_unlink)

    out = await sdel.delete(services(store, client=_Client(FakeLG())), A)

    assert out.status == "cleaning" and out.files_left == 1     # the busy run dir
    assert rows_of(env.db, A) == {}                          # the database is done
    assert busy.exists() and not a["out_dirs"][0].exists()   # only the busy one is left
    left = await sd.queue_rows(store, A)
    assert [r["path"] for r in left] == [str(a["out_dirs"][1])]
    assert [r["attempts"] for r in left if r["path"] == str(a["out_dirs"][1])] == [1]
    assert deletion_gate.is_deleting(A)
    # next start: the lock is gone
    monkeypatch.setattr(os, "unlink", real_unlink)
    deletion_gate.clear()
    await sdel.resume_pending(services(store, client=_Client(FakeLG())), wait=True)
    assert_session_gone(env, a)


async def test_s7_read_only_file_is_made_writable_and_removed(env, store, monkeypatch):
    a = seed(env, A, tag="a")
    ro = a["out_dirs"][2] / "result.tsv"
    real_unlink = os.unlink
    state = {"n": 0}

    def readonly_unlink(p, *args, **kw):
        if str(p) == str(ro) and not (os.stat(p).st_mode & 0o200):
            raise PermissionError(13, "read-only (simulated)")
        return real_unlink(p, *args, **kw)
    os.chmod(ro, 0o444)
    monkeypatch.setattr(os, "unlink", readonly_unlink)
    out = await sdel.delete(services(store, client=_Client(FakeLG())), A)
    assert out.status == "deleted" and not ro.exists()


# ── S8 ───────────────────────────────────────────────────────────────────────


async def test_s8_staged_links_to_raw_data_are_removed_as_links(env, store):
    a = seed(env, A, tag="a")
    raw_dir = env.tmp / "raw" / "run.d"
    write(raw_dir / "analysis.tdf", b"BRUKER")
    (a["out_dirs"][3] / "staged_dir").symlink_to(raw_dir, target_is_directory=True)
    dangling = a["out_dirs"][3] / "dangling"
    dangling.symlink_to(env.tmp / "raw" / "missing")
    before = snapshot_tree(env.tmp / "raw")
    link_in_out = a["out_dirs"][0] / "staged_raw"
    assert link_in_out.is_symlink()

    out = await sdel.delete(services(store, client=_Client(FakeLG())), A)

    assert out.status == "deleted"
    assert snapshot_tree(env.tmp / "raw") == before          # target files and dirs untouched
    assert (raw_dir / "analysis.tdf").read_bytes() == b"BRUKER"
    assert not a["out_dirs"][3].exists() and not link_in_out.is_symlink()


# ── S9 ───────────────────────────────────────────────────────────────────────


# ── S10 ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("how", ["parent_node_id", "parent_node_ids", "input_source", "sweep_run"])
async def test_s10_another_conversations_node_built_on_ours_blocks_the_deletion(env, store, how):
    a = seed(env, A, tag="a")
    b = seed(env, B, tag="b")
    mine = a["node_ids"][2]
    c = sqlite3.connect(env.db)
    if how == "parent_node_id":
        c.execute("UPDATE nodes SET parent_node_id = ? WHERE node_id = ?", (mine, b["node_ids"][0]))
    elif how == "parent_node_ids":
        c.execute("UPDATE nodes SET parent_node_ids = ? WHERE node_id = ?", (json.dumps([mine]), b["node_ids"][1]))
    elif how == "input_source":
        c.execute("UPDATE node_inputs SET source_node_id = ? WHERE node_id = ?", (mine, b["node_ids"][1]))
    else:
        c.execute("UPDATE nodes SET sweep_run_id = 'autosearch-a' WHERE node_id = ?", (b["node_ids"][1],))
    c.commit(); c.close()
    before = {"rows": counts(env.db), "files": snapshot_tree(env.tmp / "files")}

    prev = await sdel.preview(services(store), A)
    assert prev["blockers"] and prev["blockers"][0]["code"] == "CROSS_SESSION_REFERENCE"
    with pytest.raises(sdel.DeletionRefused) as exc:
        await sdel.delete(services(store), A)

    assert exc.value.code == "CROSS_SESSION_REFERENCE"
    assert exc.value.details[0]["node_id"] in b["node_ids"]
    assert {"rows": counts(env.db), "files": snapshot_tree(env.tmp / "files")} == before
    assert not deletion_gate.is_deleting(A)
    with sqlite3.connect(env.db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM goal WHERE thread_id = ?", (A,)).fetchone()[0] == 1


# ── gates ────────────────────────────────────────────────────────────────────


async def test_submissions_into_a_deleting_conversation_are_refused(env, store):
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.runtime.models import InputSpec, InputType
    from tests.runtime.test_job_manager import FakeToolService

    a = seed(env, A, tag="a")
    jm = JobManager(FakeToolService(), env.tmp, store, LineageStore())
    deletion_gate.mark(A)
    with pytest.raises(deletion_gate.SessionDeletingError):
        await jm.submit_step(tool="toppic", thread_id=A, output_dir=str(env.tmp / "o"), params={},
                             input_specs=[InputSpec(path="/x", input_type=InputType.PRIMARY, name="s")])
    # a draft of the same conversation, found through its lineage root
    c = sqlite3.connect(env.db)
    c.execute("UPDATE nodes SET status='DRAFT' WHERE node_id=?", (a["node_ids"][4],))
    c.commit(); c.close()
    with pytest.raises(deletion_gate.SessionDeletingError):
        await jm.submit_from_draft(a["node_ids"][4])


async def test_autosearch_start_and_resume_are_refused(env, store):
    from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    a = seed(env, A, tag="a")
    c = sqlite3.connect(env.db)
    c.execute("UPDATE sweep_runs SET state='PAUSED'"); c.commit(); c.close()
    sm = SweepManager(ExperimentalistStore(store), env.db, env.tmp / layout.PRODUCT_RUNS_DIR)
    deletion_gate.mark(A)
    with pytest.raises(deletion_gate.SessionDeletingError):
        await sm.start_run(fasta_path="/f.fasta", goal={}, max_cpu_hours=1, max_wall_clock_hours=1,
                           thread_id=A)
    with pytest.raises(deletion_gate.SessionDeletingError):
        await sm.resume("autosearch-a")


async def test_the_gate_is_visible_in_the_http_error(env, store):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from topdown_agent.api.app import _session_deleting

    app = FastAPI()
    app.add_exception_handler(deletion_gate.SessionDeletingError, _session_deleting)

    @app.get("/x")
    async def x():
        deletion_gate.ensure_not_deleting(A)

    deletion_gate.mark(A)
    r = TestClient(app).get("/x")
    assert r.status_code == 409 and r.json()["code"] == "THREAD_DELETING"


# ── the stop primitives added to goal / run_wake ─────────────────────────────


async def test_goal_forget_stops_the_worker_before_deleting_its_row(env, store, monkeypatch):
    from topdown_agent.agent import goal as goal_mode
    from topdown_agent.agent import goal_controller

    created = await asyncio.to_thread(goal_mode.create, A, "objective")
    gid = created["goal_id"]
    started = asyncio.Event()

    async def verify_task(db, *, goal_id, thread_id):
        started.set()
        await asyncio.sleep(60)
    monkeypatch.setattr(goal_controller, "_run_verify_task", verify_task)
    goal_controller.schedule_verify(store.database, goal_id=gid, thread_id=A)
    await started.wait()
    task = goal_controller._verify_tasks[gid]
    await goal_mode.suspend(A)
    assert task.cancelled() or task.done()
    assert goal_mode.load(A) is not None                    # suspend keeps the DB row
    started.clear()
    goal_controller.schedule_verify(store.database, goal_id=gid, thread_id=A)
    await started.wait()
    await goal_mode.forget(A)
    assert goal_mode.load(A) is None and gid not in goal_controller._verify_tasks


async def test_run_wake_suspend_cancels_observers_and_delete_clears_outbox_only_for_thread(env, store):
    from topdown_agent.agent import run_wake

    c = sqlite3.connect(env.db)
    ins(c, "wake_outbox", notice_id="job-1", thread_id=A, event="final", facts_json='{"job_id":"job-1"}')
    ins(c, "wake_outbox", notice_id="job-2", thread_id=B, event="final", facts_json='{"job_id":"job-2"}')
    c.commit(); c.close()

    async def forever():
        await asyncio.sleep(60)
    t1 = asyncio.get_running_loop().create_task(forever())
    t2 = asyncio.get_running_loop().create_task(forever())
    run_wake._watchers["job-1"] = (A, t1)
    run_wake._watchers["job-2"] = (B, t2)
    try:
        assert await run_wake.suspend_thread(A) == ["job-1"]
        assert t1.cancelled() and not t2.done() and run_wake.pending_for(A)
        await sdel.delete(services(store, client=_Client(FakeLG())), A)
        assert not run_wake.pending_for(A) and run_wake.pending_for(B)
    finally:
        t2.cancel()
        run_wake._watchers.pop("job-1", None)
        run_wake._watchers.pop("job-2", None)


# ── file cleanup runs in the background (DEC-024) ────────────────────────────


def _big_dir(d: Path, n: int = 30000) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for sub in range(30):
        s = d / f"s{sub}"
        s.mkdir()
        for i in range(n // 30):
            (s / f"f{i}.bin").write_bytes(b"")


async def test_big_directory_request_returns_fast_cleanup_finishes_in_background(env, store, monkeypatch):
    import time
    a = seed(env, A, tag="a")
    _big_dir(a["out_dirs"][0] / "bulk")
    real = sdel._remove_row
    gate = {"hold": True}

    def slow(row, sv):
        if gate["hold"]:
            time.sleep(1.5)                      # a deletion that takes longer than the request may
        return real(row, sv)
    monkeypatch.setattr(sdel, "_remove_row", slow)
    t0 = time.monotonic()
    out = await sdel.delete(services(store, client=_Client(FakeLG()), inline_wait=0.3), A)
    took = time.monotonic() - t0
    assert took < 1.0, took
    assert out.status == "cleaning" and out.files_left > 0
    assert rows_of(env.db, A) == {}                       # rows are gone already
    assert [p["thread_id"] for p in await sd.list_pending(store)] == [A]
    with pytest.raises(sdel.DeletionRefused) as e:        # a second call while it runs
        await sdel.delete(services(store), A)
    assert e.value.code == "ALREADY_DELETING"
    gate["hold"] = False
    await asyncio.wait_for(sdel._bg[A], 60)
    assert await sd.list_pending(store) == []             # marker removed
    assert not deletion_gate.is_deleting(A)
    assert_session_gone(env, a)


async def test_background_cleanup_interrupted_by_restart_is_resumed(env, store, monkeypatch):
    import time
    a = seed(env, A, tag="a")
    _big_dir(a["out_dirs"][1] / "bulk", 3000)
    real = sdel._remove_row
    monkeypatch.setattr(sdel, "_remove_row", lambda row, sv: (time.sleep(1.0), real(row, sv))[1])
    out = await sdel.delete(services(store, client=_Client(FakeLG()), inline_wait=0.05), A)
    assert out.status in ("stopping", "cleaning")          # the whole flow is a task: 'stopping' is a true answer too
    for _ in range(300):                                   # wait for the cleaning stage, not for the clock
        if await sd.get_stage(store, A) not in (None, "stopping"):
            break
        await asyncio.sleep(0.02)
    assert (await sdel.status(services(store), A))["state"] == "cleaning"
    await sdel.shutdown()                                  # the backend stops mid-cleanup
    assert [p["thread_id"] for p in await sd.list_pending(store)] == [A]
    monkeypatch.setattr(sdel, "_remove_row", real)
    deletion_gate.clear()                                  # new process
    await sdel.resume_pending(services(store, client=_Client(FakeLG())), wait=True)
    assert_session_gone(env, a)


async def test_langgraph_error_reaches_the_status_when_the_request_did_not_wait(env, store):
    """With inline_wait=0 the request answers 'stopping' on any machine. The LangGraph failure
    comes out of the flow later and must be in the status (the contract: poll after a 202)."""
    a = seed(env, A, tag="a")
    lg = FakeLG()
    lg.fail_delete = True
    out = await sdel.delete(services(store, client=_Client(lg), inline_wait=0), A)
    assert out.status in ("stopping", "cleaning")
    await asyncio.wait_for(sdel._bg[A], 30) if A in sdel._bg else None
    st = await sdel.status(services(store), A)
    assert st["state"] == "cleaning" and "LangGraph" in st["last_error"]


# ── a raw data directory (a Bruker .d run) staged by a link ───────────────────


async def test_deleting_a_session_never_deletes_a_data_directory_or_what_a_link_points_at(env, store):
    a = seed(env, A, tag="a")
    run_d = env.tmp / "raw" / "hek_C04.d"
    write(run_d / "analysis.tdf", b"TDF" * 100)
    (a["out_dirs"][0] / "staged.d").symlink_to(run_d, target_is_directory=True)   # how a run stages it
    before = snapshot_tree(run_d)

    await sdel.delete(services(store), A)

    assert snapshot_tree(run_d) == before and run_d.is_dir()
    assert not os.path.lexists(a["out_dirs"][0] / "staged.d")
    assert rows_of(env.db, A) == {}


# ── a directory another conversation's project holds as a data directory ─────


def _hold(env, owner: dict, path, origin: str = "user") -> None:
    """``owner``'s project registers ``path`` as an external root (a data directory when 'user')."""
    c = sqlite3.connect(env.db)
    c.execute("PRAGMA foreign_keys=ON")
    held = Path(path).resolve()
    root(c, f"x-held-{owner['ws_root']}-{len(held.parts)}-{held.name}", held, owner["ws_root"], origin=origin)
    c.commit(); c.close()


async def test_upload_inside_a_directory_another_conversation_holds_is_kept_and_listed(env, store):
    a = seed(env, A, tag="a", upload_names=("own.mzML", "shared.mzML"))
    b = seed(env, B, tag="b")
    held = a["uploads"][1]
    c = sqlite3.connect(env.db)
    ins(c, "node_inputs", node_id=a["node_ids"][0], ordinal=1, role="primary", name="in2",
        input_root_id=a["up_root"], input_rel=held.name, format="mzML", is_required=1)
    c.commit(); c.close()                                 # A reads both uploads of the batch
    _hold(env, b, held.parent)                            # the whole batch directory
    prev = await sdel.preview(services(store), A)
    assert sorted(s["path"] for s in prev["will_keep"]["shared_files"]) == sorted([str(a["uploads"][0]), str(held)])
    assert all(s["referenced_by"] == [B] for s in prev["will_keep"]["shared_files"])
    await sdel.delete(services(store), A)
    assert held.exists() and a["uploads"][0].exists()


async def test_a_look_alike_directory_does_not_keep_the_upload(env, store):
    a = seed(env, A, tag="a", upload_names=("own.mzML",))
    b = seed(env, B, tag="b")
    own = a["uploads"][0]
    look_alike = Path(str(own.parent) + "2")              # shares the name prefix only
    look_alike.mkdir()
    _hold(env, b, look_alike)
    prev = await sdel.preview(services(store), A)
    assert prev["will_keep"]["shared_files"] == []
    assert str(own) in [u["path"] for u in prev["will_delete"]["uploads"]]


async def test_an_upload_that_is_a_link_into_the_held_directory_is_covered(env, store):
    a = seed(env, A, tag="a", upload_names=("in.mzML",))
    b = seed(env, B, tag="b")
    held = env.tmp / "held"
    held.mkdir()
    real_in = held / "real.mzML"; real_in.write_bytes(b"x")
    a["uploads"][0].unlink(); a["uploads"][0].symlink_to(real_in)
    _hold(env, b, held)
    prev = await sdel.preview(services(store), A)
    assert [s["path"] for s in prev["will_keep"]["shared_files"]] == [str(a["uploads"][0])]


async def test_an_upload_that_is_a_link_leading_out_of_the_held_directory_is_not(env, store):
    a = seed(env, A, tag="a", upload_names=("out.mzML",))
    b = seed(env, B, tag="b")
    outside = env.tmp / "elsewhere.mzML"; outside.write_bytes(b"x")
    a["uploads"][0].unlink(); a["uploads"][0].symlink_to(outside)
    _hold(env, b, a["uploads"][0].parent)                 # holds the batch, not where the link leads
    prev = await sdel.preview(services(store), A)
    assert prev["will_keep"]["shared_files"] == []
    assert str(a["uploads"][0]) in [u["path"] for u in prev["will_delete"]["uploads"]]


async def test_a_directory_held_above_this_conversations_runs_keeps_them_and_lists_them(env, store):
    """Not a blocker: the covered run outputs stay and are listed with the holder; the rest goes."""
    a = seed(env, A, tag="a")
    b = seed(env, B, tag="b")
    _hold(env, b, a["out_dirs"][0].parent)                # the runs directory above A's runs
    prev = await sdel.preview(services(store), A)
    assert [b for b in prev["blockers"] if b.get("kind") == "exposed_directory"] == []
    kept = {s["path"]: s for s in prev["will_keep"]["shared_files"]}
    assert set(str(d) for d in a["out_dirs"]) <= set(kept)
    one = kept[str(a["out_dirs"][0])]
    assert one["referenced_by"] == [B]
    assert one["exposed_by"] == [{"session": B, "exposure": str(a["out_dirs"][0].parent.resolve())}]
    assert prev["will_delete"]["output_dirs"] == []
    await sdel.delete(services(store), A)
    assert all(d.exists() for d in a["out_dirs"])             # kept
    assert rows_of(env.db, A) == {}                            # the conversation itself is gone


async def test_two_conversations_holding_one_project_directory_can_both_be_deleted(env, store):
    """No deadlock: A and B each hold the directory above both projects and each has runs in it."""
    a = seed(env, A, tag="a")
    b = seed(env, B, tag="b")
    common = Path(os.path.commonpath([str(a["out_dirs"][0]), str(b["out_dirs"][0])]))
    _hold(env, a, common)
    _hold(env, b, common)
    await sdel.delete(services(store), A)
    assert rows_of(env.db, A) == {}
    await sdel.delete(services(store), B)
    assert rows_of(env.db, B) == {}


async def test_an_automatic_external_root_covers_nothing_when_a_conversation_is_deleted(env, store):
    """Only the data directories users added protect a path; one the product registered does not."""
    a = seed(env, A, tag="a", upload_names=("own.mzML",))
    b = seed(env, B, tag="b")
    _hold(env, b, a["uploads"][0].parent, origin="auto")
    prev = await sdel.preview(services(store), A)
    assert prev["will_keep"]["shared_files"] == []
    assert [b for b in prev["blockers"] if b.get("kind") == "exposed_directory"] == []


# ── the index of directories another conversation holds ─────────────────────


def test_the_covering_index_finds_owners_by_ancestor_with_windows_spelling():
    idx = sd.covering_dir_index([("B", "\\\\?\\C:\\Data\\Run.D"), ("C", "C:\\other")], windows=True)
    assert sd.covering_owners(idx, "c:/data/run.d/analysis.tdf", windows=True, resolve=False) == {"B"}
    assert sd.covering_owners(idx, "C:\\Data\\Run.D2\\a", windows=True, resolve=False) == set()
    assert sd.covering_owners(idx, "C:\\Data", windows=True, resolve=False) == set()
    unc = sd.covering_dir_index([("B", "\\\\srv\\share\\runs")], windows=True)
    assert sd.covering_owners(unc, "\\\\SRV\\Share\\runs\\x.d\\f", windows=True, resolve=False) == {"B"}


def test_the_covering_index_does_not_walk_every_directory_per_path(monkeypatch):
    rows = [("B", f"/data/d{i}") for i in range(2000)]
    idx = sd.covering_dir_index(rows)
    seen = []
    real = idx.get
    class Spy(dict):
        def get(self, k, d=None): seen.append(k); return real(k, d)
    spy = Spy(idx)
    assert sd.covering_owners(spy, "/data/d77/x/y", resolve=False) == {"B"}
    assert len(seen) <= 5                                     # the depth of the path, not 2000


async def test_delete_removes_loaded_skills_for_parent_and_all_scopes(env, store):
    from topdown_agent.agent.tools import knowledge
    seed(env, A, tag="a")
    for tid, scope in ((A, ""), (A, "worker-1"), (A, "worker-2"), (B, ""), (B, "worker-1")):
        cfg = {"configurable": {"thread_id": tid, **({"skill_scope": scope} if scope else {})}}
        knowledge._claim_skill_load(cfg, "result-analysis", "body", False)
    before = set((env.state / "loaded-skills").glob("*.json"))
    assert len(before) == 5
    knowledge._LOADED_SKILLS.clear()  # deletion after a backend restart
    out = await sdel.delete(services(store, client=_Client(FakeLG()), inline_wait=10), A)
    assert out.status == "deleted", out
    after = set((env.state / "loaded-skills").glob("*.json"))
    assert len(after) == 2
    assert knowledge._claim_skill_load(
        {"configurable": {"thread_id": B}}, "result-analysis", "body", False
    ) == ("stub", 1, [])
    assert knowledge._claim_skill_load(
        {"configurable": {"thread_id": A}}, "result-analysis", "body", False
    ) == ("full", None, [])
