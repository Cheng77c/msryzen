"""Deleting a conversation (P0-11, DEC-016).

Order (DEC-016 item 2):

1. mark ``pending_deletions`` ('stopping') and the in-process gate: the
   conversation leaves the list and nothing new starts in it;
2. stop everything — goal worker, run_wake workers, LangGraph runs, nodes and
   run groups, AutoSearch runners — and wait, with a timeout. Only *stopping*
   happens here: if something cannot be stopped the deletion is refused, the
   mark is removed and no data has been deleted;
3. read what the conversation owns (paths too) and check no other conversation
   builds on it;
4. remove the goal file, run_wake obligations and the kernel
   (idempotent; they are what a restart would otherwise bring back);
5. ONE transaction: queue the paths, delete the rows, stage 'db_deleted';
6. delete the LangGraph thread (404 counts as success; the checkpoints go with it);
7. consume ``cleanup_queue``; what cannot be removed (a busy file on Windows)
   stays queued for the next start; when nothing is left the marker is removed.

``resume_pending`` repeats this from the marker's stage after a restart.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from topdown_agent import path_bounds
from topdown_agent.repos import deletion
from topdown_agent.runtime import deletion_gate
from topdown_agent.runtime import session_data as sd
from topdown_agent.runtime.task_lifecycle import track
from topdown_agent.workspace import layout, upload_partials

logger = logging.getLogger(__name__)

_LG_ACTIVE = ("pending", "running")
#: A queued path that stays busy (a locked file) is tried this many times, then given up and
#: reported; each start would otherwise retry it for ever.
MAX_ATTEMPTS = 5


def _res(kind: str, id_: Any, status: Any, message: str) -> dict:
    """One thing that stopped the deletion, in a shape the UI can localise (DEC-041 item 7)."""
    return {"kind": kind, "id": id_, "status": status, "message": message}


class DeletionRefused(Exception):
    """The conversation could not be deleted; nothing was deleted."""

    def __init__(self, code: str, message: str, details: list | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or []


@dataclass
class Outcome:
    status: str                       # 'deleted' | 'cleaning' | 'stopping'
    thread_id: str
    files_left: int = 0
    pending: list[Any] = field(default_factory=list)   # what is still to do
    remaining: list[str] = field(default_factory=list)  # paths still queued (cleaning)
    refused: list[dict] = field(default_factory=list)   # paths the queue refused (not deleted)


class Services:
    """What the deletion talks to. Defaults reach the live process; tests pass fakes.

    ``client``: a langgraph_sdk client, or None outside a LangGraph server (then
    there is no thread record to remove and no run to cancel).
    """

    def __init__(self, store: Any, *, client: Any = None,
                 get_job_manager: Callable[[], Any] | None = None,
                 get_sweep_manager: Callable[[], Any] | None = None,
                 stop_timeout: float = 30.0, poll: float = 0.2,
                 retry_delay: float = 1.0, retries: int = 3,
                 sleep: Callable[[float], None] = time.sleep,
                 sweep_outputs_root: Any = None, inline_wait: float = 2.0) -> None:
        self.inline_wait = inline_wait   # how long a request waits for the whole deletion before answering 202
        self.store = store
        self.client = client
        self._get_jm = get_job_manager
        self._get_sm = get_sweep_manager
        self.stop_timeout = stop_timeout
        self.poll = poll
        self.retry_delay = retry_delay
        self.retries = retries
        self.sleep = sleep
        self.sweep_outputs_root = sweep_outputs_root

    def job_manager(self) -> Any | None:
        if self._get_jm is None:
            return None
        try:
            return self._get_jm()
        except RuntimeError:
            return None

    async def sweep_manager(self) -> Any | None:
        if self._get_sm is None:
            return None
        res = self._get_sm()
        return await res if asyncio.iscoroutine(res) else res


# ── step 2: stop ─────────────────────────────────────────────────────────────


def _status_code(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    return getattr(resp, "status_code", None)


async def _cancel_langgraph_runs(sv: Services, thread_id: str) -> list[dict]:
    """Cancel pending / running LangGraph runs of the thread and wait for them."""
    if sv.client is None:
        return []
    deadline = time.monotonic() + sv.stop_timeout
    cancelled: set[str] = set()
    while True:
        try:
            runs = await sv.client.runs.list(thread_id, limit=50)
        except Exception as exc:  # noqa: BLE001
            if _status_code(exc) == 404:
                return []
            return [_res("agent_run", None, None, f"cannot list the agent runs of the conversation: {exc}")]
        active = [r for r in runs if r.get("status") in _LG_ACTIVE]
        if not active:
            return []
        from topdown_agent.agent import thread_stop

        for r in active:
            if r["run_id"] not in cancelled:
                cancelled.add(r["run_id"])
                try:
                    with thread_stop.internal_cancel(thread_id, str(r["run_id"])):
                        await sv.client.runs.cancel(thread_id, r["run_id"])
                except Exception as exc:  # noqa: BLE001
                    if _status_code(exc) != 404:
                        logger.info("session delete: cancel of run %s failed: %s", r["run_id"], exc)
        if time.monotonic() >= deadline:
            return [_res("agent_run", r["run_id"], r.get("status"), f"agent run {r['run_id']} is still {r.get('status')}")
                    for r in active]
        await asyncio.sleep(sv.poll)


async def _stop_nodes(sv: Services, thread_id: str) -> list[dict]:
    """Stop the conversation's nodes (P0-3 close-out) and prove their processes are gone.

    Live in-process runs are cancelled and waited for. What is still unfinished
    after that (a run no watcher holds, a run that would not stop) goes through
    ``JobManager.stop_node_for_deletion``: identity-checked
    termination, then the node is finished from its record or as LOST. A node's
    ``active_runs`` row survives when its process is not confirmed gone, so the
    deletion is refused while any row of the conversation's nodes is left."""
    store = sv.store
    nodes = await store.list_thread_unfinished_nodes(thread_id)
    jm = sv.job_manager()
    if not nodes:
        return await _registered_residual(sv, thread_id)
    if jm is None:
        return [_res("node", n.node_id, n.status,
                     f"node {n.node_id} ({n.tool}) is {n.status} and there is no job manager to stop it")
                for n in nodes]
    for n in nodes:
        try:
            await jm.cancel(n.node_id, "conversation is being deleted")
        except Exception as exc:  # noqa: BLE001 -- one node's cancel must not stop the deletion
            logger.info("session delete: cancel of node %s failed: %s", n.node_id, exc)
    deadline = time.monotonic() + sv.stop_timeout
    while True:
        left = await store.list_thread_unfinished_nodes(thread_id)
        if not left or time.monotonic() >= deadline:
            break
        await asyncio.sleep(sv.poll)
    closer = getattr(jm, "stop_node_for_deletion", None)
    for n in left:
        if closer is None:
            break
        try:
            await closer(n.node_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("session delete: close-out of node %s failed: %s", n.node_id, exc)
    left = await store.list_thread_unfinished_nodes(thread_id)
    residual = [_res("node", n.node_id, n.status, f"node {n.node_id} ({n.tool}) is still {n.status}")
                for n in left]
    return residual + await _registered_residual(sv, thread_id)


async def _registered_residual(sv: Services, thread_id: str) -> list[dict]:
    """Nodes of the conversation whose ``active_runs`` registration is still there:
    the close-out keeps the row when it could not confirm the process gone. A
    finish deletes its row a moment after the node turns terminal, so the rows
    are given ``stop_timeout`` to go before they count."""
    deadline = time.monotonic() + sv.stop_timeout
    while True:
        async with sv.store.read() as db:
            async with db.execute(
                    "SELECT node_id FROM active_runs WHERE node_id IN (SELECT node_id FROM nodes WHERE root_id IN "
                    "(SELECT root_id FROM lineage_roots WHERE thread_id = ?))", (thread_id,)) as cur:
                rows = [r[0] for r in await cur.fetchall()]
        if not rows or time.monotonic() >= deadline:
            break
        await asyncio.sleep(sv.poll)
    return [_res("registration", r, None, f"node {r}: its process is not confirmed gone (registration kept)")
            for r in rows]


async def _pause_sweeps(sv: Services, thread_id: str, undo: dict) -> list[dict]:
    """Stop phase for AutoSearch: only PAUSE what is running (DEC-041 item 3). The runner
    is ended after the rows are deleted; a refusal resumes what was paused here."""
    async with sv.store.read() as db:
        async with db.execute("SELECT run_id, state FROM sweep_runs WHERE thread_id = ?", (thread_id,)) as cur:
            runs = [(r[0], r[1]) for r in await cur.fetchall()]
    if not runs:
        return []
    sm = await sv.sweep_manager()
    if sm is None:
        return [_res("autosearch", r, st, f"AutoSearch run {r} cannot be checked (no manager)") for r, st in runs]
    residual = []
    for run_id, state in runs:
        if state != "RUNNING":
            continue
        try:
            await sm.pause(run_id)
            if run_id not in undo.setdefault("paused_sweeps", []):
                undo["paused_sweeps"].append(run_id)
        except Exception as exc:  # noqa: BLE001
            residual.append(_res("autosearch", run_id, state, f"AutoSearch run {run_id} could not be paused: {exc}"))
    return residual


async def _kill_sweeps(sv: Services, sweeps: list[dict]) -> list[str]:
    """After the rows are gone: end the AutoSearch runners (their directories are about
    to be deleted). Returns what is still alive."""
    out = []
    if not sweeps:
        return out
    sm = await sv.sweep_manager()
    for sw in sweeps:
        if not sw["outputs_dir"]:
            continue
        try:
            ok = sm is not None and await sm.kill_runner(sw["outputs_dir"], timeout=sv.stop_timeout)
        except Exception as exc:  # noqa: BLE001
            logger.warning("session delete: could not end the runner of %s: %s", sw["run_id"], exc)
            ok = False
        if not ok:
            out.append(f"AutoSearch run {sw['run_id']} is still running")
    return out


async def stop_everything(sv: Services, thread_id: str, undo: dict | None = None) -> list[dict]:
    """The stop phase: pause or cancel the conversation's activity and return what
    could not be stopped. Everything here can be undone (``_abort``); nothing is deleted."""
    from topdown_agent.agent import goal as goal_mode
    from topdown_agent.agent import run_wake

    undo = undo if undo is not None else {}
    await goal_mode.suspend(thread_id)          # first: it would start the next turn
    await run_wake.suspend_thread(thread_id)    # and this one would deliver a report
    residual: list[dict] = []
    residual += await _cancel_langgraph_runs(sv, thread_id)
    residual += await _stop_nodes(sv, thread_id)
    residual += await _pause_sweeps(sv, thread_id, undo)
    await sd.save_undo(sv.store, thread_id, undo)
    return residual


# ── the removers named in session_data.FILE_STORES ───────────────────────────


async def remove_goal(sv: Services, thread_id: str) -> None:
    from topdown_agent.agent import goal as goal_mode

    await goal_mode.forget(thread_id)


async def remove_loaded_skills(sv: Services, thread_id: str) -> None:
    from topdown_agent.agent.tools.knowledge import forget_loaded_skills

    await asyncio.to_thread(forget_loaded_skills, thread_id)


async def remove_kernel(sv: Services, thread_id: str) -> None:
    from topdown_agent.service import kernel_host

    await kernel_host.drop_kernel(thread_id)


async def remove_langgraph_thread(sv: Services, thread_id: str) -> str | None:
    """Delete the LangGraph thread and checkpoints, returning any retry reason."""
    from topdown_agent.agent.checkpointer import get_running_checkpointer

    # isolation point: a failing LangGraph transport must leave the deletion pending for retry.
    try:
        if sv.client is not None:
            await sv.client.threads.delete(thread_id)
            return None
    except Exception as exc:
        if _status_code(exc) != 404:
            logger.exception("LangGraph thread deletion failed for %s", thread_id)
            return f"LangGraph thread delete failed: {exc}"

    # LangGraph can return 404 before reaching the saver when its registry lost the thread.
    saver = get_running_checkpointer()
    if saver is not None:
        try:
            await saver.adelete_thread(thread_id)
        except sqlite3.Error as exc:
            return f"LangGraph checkpoint delete failed: {exc}"
    return None


async def remove_demo_owner(sv: Services, thread_id: str) -> None:
    """Forget which demo visitor owned the conversation (its row in ``demo_owner.sqlite3``)."""
    from topdown_agent.config.settings import studio_state_dir
    from topdown_agent.db.connection import Database
    from topdown_agent.workspace import read_roots

    path = studio_state_dir() / sd.DEMO_OWNER_DB
    if not thread_id or not await asyncio.to_thread(path.exists):
        return
    try:
        async with Database(path) as db, db.write() as tx:
            await tx.execute("DELETE FROM demo_owner WHERE thread_id = ?", (read_roots.thread_identity(thread_id),))
    except sqlite3.OperationalError as exc:      # the table appears with the first recorded thread
        if "no such table" not in str(exc):
            raise


async def remove_queued_paths(sv: Services, thread_id: str) -> tuple[int, list[str]]:
    """Consume ``cleanup_queue`` for the conversation (DEC-016 item 6).

    Returns (rows left to retry, notes). A row outside its root is refused and
    recorded, never deleted; a busy file stays queued."""
    rows = await sd.queue_rows(sv.store, thread_id)
    for r in rows:
        r["thread_id"] = thread_id
    rows.sort(key=lambda r: 1 if r["root_kind"] == "demo_workspace" else 0)
    left = 0
    notes: list[str] = []
    refused_seen = False
    for row in rows:
        if (await _already_refused(sv.store, row["id"])):
            refused_seen = True
            continue
        if row["root_kind"] == "demo_workspace" and refused_seen:
            reason = "REFUSED: another cleanup item needs attention"
            await _refuse(sv.store, row["id"], reason)
            notes.append(f"{row['path']}: {reason}")
            continue
        if row["root_kind"] == "demo_workspace" and left:
            left += 1                  # wait until owned paths under the demo workspace are removed
            continue
        res = await asyncio.to_thread(_remove_row, row, sv)
        if res == "done":
            await sd.queue_done(sv.store, row["id"])
        elif res.startswith("busy") and row["attempts"] + 1 >= MAX_ATTEMPTS:
            reason = "GAVE UP after %d tries: %s" % (MAX_ATTEMPTS, res)
            await _refuse(sv.store, row["id"], reason)
            refused_seen = True
            notes.append(f"{row['path']}: {reason}")
            logger.warning("session delete: %s not deleted (%s)", row["path"], reason)
        elif res.startswith("REFUSED"):
            await _refuse(sv.store, row["id"], res)
            refused_seen = True
            notes.append(f"{row['path']}: {res}")
            logger.warning("session delete: %s not deleted (%s)", row["path"], res)
        else:
            await sd.queue_failed(sv.store, row["id"], res)
            left += 1
            notes.append(f"{row['path']}: {res}")
    return left, notes


_LAYOUT_SHAPE_CHECKS = {
    "thread_state": layout.is_thread_state_entry,
    "thread_scratch": layout.is_scratch_entry,
    "product_runs": lambda root, path, _tid: layout.is_product_run_entry(root, path),
    "artifact_snapshots": lambda root, path, _tid: layout.is_artifact_snapshot_entry(root, path),
}

_KNOWN_KINDS = frozenset({
    *_LAYOUT_SHAPE_CHECKS,
    "uploads",
    "workspace_uploads",
    "demo_workspace",
})


def supports_kind(kind: str) -> bool:
    """Return True when ``_root_shape_ok`` validates queued paths of *kind*."""
    return kind in _KNOWN_KINDS


def _root_shape_ok(thread_id: str, kind: str, root: str, path: str) -> bool:
    """A root must look like the kind of root the kind names, so a queue row whose
    root was widened (``/``, a home directory) cannot turn into a delete."""
    name = os.path.basename(os.path.normpath(root))
    if (checker := _LAYOUT_SHAPE_CHECKS.get(kind)) is not None:
        return checker(root, path, thread_id)
    if kind == "uploads":
        return os.path.normcase(os.path.abspath(root)) == os.path.normcase(os.path.abspath(sd._upload_root()))
    if kind == "workspace_uploads":
        # A workspace entry is exactly uploads/<batch>/<entry>, never uploads itself.
        relative = os.path.relpath(os.path.abspath(path), os.path.abspath(root)).split(os.sep)
        return name == "uploads" and len(relative) == 2 and all(p not in ("", ".", "..") for p in relative)
    if kind == "demo_workspace":
        from topdown_agent.runtime.demo_presets import MANAGED_DIRECTORY

        return (name == MANAGED_DIRECTORY and os.path.basename(os.path.normpath(path)) == thread_id
                and os.path.dirname(os.path.abspath(path)) == os.path.abspath(root))
    return False


def _remove_row(row: dict, sv: Services) -> str:
    path, root, kind = row["path"], row["root"], row["root_kind"]
    if not _root_shape_ok(row["thread_id"], kind, root, path):
        return "REFUSED: the root is not an allowed root for this kind"
    legacy = []
    if kind == "demo_workspace":
        legacy = upload_partials.legacy_workspace_partials(Path(path))
    path_bounds.clear_readonly_tree(path, [root])      # read-only products (Windows) would refuse the delete
    res = path_bounds.safe_rmtree(path, [root], retries=sv.retries, delay=sv.retry_delay,
                                  sleep=sv.sleep)
    if res.refused:
        return "REFUSED: " + res.refused[0][1]
    if not res.done:
        return "busy: " + "; ".join(res.locked[:3])
    if kind in ("uploads", "workspace_uploads"):  # the batch directory, once empty
        batch = os.path.relpath(os.path.abspath(path), os.path.abspath(root)).split(os.sep)[0]
        try:
            path_bounds.check_ident(batch, "uploadId")
            if os.path.isdir(root):
                with upload_partials.capacity_lock(Path(root)):
                    upload_partials.cleanup_normal_chunks(Path(root), batch)
                    upload_partials.forget_partial(Path(root), batch)
            else:
                upload_partials.cleanup_normal_chunks(Path(root), batch)
                upload_partials.forget_partial(Path(root), batch)
        except path_bounds.PathBoundsError:
            pass
        path_bounds.prune_empty_dirs(os.path.dirname(path), [root])
    elif kind == "demo_workspace":
        upload_partials.forget_workspace_partials(Path(path), legacy)
    elif kind == "artifact_snapshots":
        _rmdir_if_empty(root)               # .artifacts/ that this left empty
    return "done"


def _rmdir_if_empty(d: str) -> None:
    """Non-recursive: removes ``d`` only when it holds nothing (a shared container directory
    that still has other conversations' entries is left alone)."""
    if os.path.islink(d) or os.path.isjunction(d):   # RemoveDirectoryW drops a junction even when its target is not empty
        return
    try:
        os.rmdir(d)
    except OSError:
        pass


async def _already_refused(store: Any, row_id: int) -> bool:
    async with store.read() as db:
        async with db.execute("SELECT last_error FROM cleanup_queue WHERE id = ?", (row_id,)) as cur:
            r = await cur.fetchone()
    return bool(r and r[0] and str(r[0]).startswith(("REFUSED", "GAVE UP")))


async def _refuse(store: Any, row_id: int, reason: str) -> None:
    async with store.transaction() as db:
        await deletion.queue_failed(db, row_id, reason)


# the names the coverage guard resolves
REMOVERS = {
    "remove_queued_paths": remove_queued_paths,
    "remove_loaded_skills": remove_loaded_skills,
    "remove_langgraph_thread": remove_langgraph_thread,
    "remove_kernel": remove_kernel,
}


# ── the flow ─────────────────────────────────────────────────────────────────

_active: dict[str, asyncio.Lock] = {}
_bg: dict[str, asyncio.Task] = {}
#: The last result of a deletion this process ran, for the status endpoint.
_results: dict[str, dict] = {}


async def preview(sv: Services, thread_id: str) -> dict:
    inv = await sd.collect(sv.store, thread_id, sweep_outputs_root=sv.sweep_outputs_root)
    out = sd.preview_dict(inv)
    out["deleting"] = deletion_gate.is_deleting(thread_id)
    return out


def _refusal_dict(exc: DeletionRefused) -> dict:
    return {"code": exc.code, "message": exc.message, "details": exc.details}


async def status(sv: Services, thread_id: str) -> dict:
    """``GET /threads/{id}/deletion-status``: where a deletion is. state: none | stopping |
    cleaning | deleted | refused (the last refusal is kept until the next attempt)."""
    stage = await sd.get_stage(sv.store, thread_id)
    if stage == "stopping":
        return {"thread_id": thread_id, "state": "stopping"}
    if stage:
        row = next((p for p in await sd.list_pending(sv.store) if p["thread_id"] == thread_id), {})
        return {"thread_id": thread_id, "state": "cleaning", "files_left": row.get("files_left", 0),
                "last_error": row.get("last_error")}
    r = _results.get(thread_id)
    if r and r.get("state") == "refused":
        return {"thread_id": thread_id, **r}
    if deletion_gate.is_deleted(thread_id) or await sd.is_tombstoned(sv.store, thread_id):
        return {"thread_id": thread_id, "state": "deleted", "refused": await sd.get_refused(sv.store, thread_id)}
    return {"thread_id": thread_id, "state": "none"}


async def delete(sv: Services, thread_id: str) -> Outcome:
    """Delete a conversation. Raises ``DeletionRefused`` (nothing deleted).

    The whole flow runs as a task; the request waits ``request_wait`` seconds for it. Past
    that it answers 'stopping' or 'cleaning' and the caller polls ``status``."""
    if not sd.is_valid_thread_id(thread_id):
        raise DeletionRefused("BAD_THREAD_ID", f"{thread_id!r} is not a valid conversation id")
    lock = _active.setdefault(thread_id, asyncio.Lock())
    if lock.locked() or (thread_id in _bg and not _bg[thread_id].done()):
        raise DeletionRefused("ALREADY_DELETING", "this conversation is already being deleted")
    async with lock:
        if await sd.get_stage(sv.store, thread_id) is None and \
                (deletion_gate.is_deleted(thread_id) or await sd.is_tombstoned(sv.store, thread_id)):
            return Outcome("deleted", thread_id)            # already gone: deleting again is not an error
        # Nothing is changed yet: a rule that forbids the deletion says so first.
        inv = await sd.collect(sv.store, thread_id, sweep_outputs_root=sv.sweep_outputs_root,
                               with_sizes=False)
        if inv.blockers:
            raise DeletionRefused("CROSS_SESSION_REFERENCE",
                                  "another conversation uses this one's nodes or files", inv.blockers)
        # Atomically refuse active diagnostic leases BEFORE any durable change.
        try:
            deletion_gate.mark(thread_id)
        except deletion_gate.DiagnosticExportActive as exc:
            raise DeletionRefused('DIAGNOSTIC_EXPORT_ACTIVE', str(exc)) from exc
        try:
            await sd.mark_pending(sv.store, thread_id)
        except BaseException:
            deletion_gate.unmark(thread_id)
            raise
        _results.pop(thread_id, None)
        task = track(asyncio.get_running_loop().create_task(_flow(sv, thread_id), name=f"session-delete-{thread_id}"))
        _bg[thread_id] = task
        task.add_done_callback(lambda t: _bg.pop(thread_id, None) if _bg.get(thread_id) is t else None)
    done, _ = await asyncio.wait({task}, timeout=sv.inline_wait)
    if task in done:
        res = task.result()
        if isinstance(res, DeletionRefused):
            raise res
        return res
    stage = await sd.get_stage(sv.store, thread_id)
    left = len(await sd.queue_rows(sv.store, thread_id))
    return Outcome("stopping" if stage in (None, "stopping") else "cleaning", thread_id, files_left=left,
                   pending=[{"kind": "background", "id": None, "status": stage,
                             "message": "the deletion goes on in the background; ask the status endpoint"}])


async def _flow(sv: Services, thread_id: str) -> Outcome | DeletionRefused:
    """The task behind a deletion. Returns the Outcome, or the DeletionRefused (not raised, so
    an unawaited task never leaves an unretrieved exception)."""
    try:
        res = await _run(sv, thread_id)
    except DeletionRefused as exc:
        _results[thread_id] = {"state": "refused", **_refusal_dict(exc)}
        return exc
    except asyncio.CancelledError:
        raise
    except BaseException as exc:  # noqa: BLE001
        logger.exception("session delete: %s failed", thread_id)
        _results[thread_id] = {"state": "refused", "code": "INTERNAL_ERROR", "message": str(exc), "details": []}
        return DeletionRefused("INTERNAL_ERROR", str(exc))
    _results[thread_id] = {"state": res.status}
    return res


async def _run(sv: Services, thread_id: str) -> Outcome:
    """Stop (undoable) -> check -> delete the rows (the point of no return) -> finish."""
    stage = await sd.get_stage(sv.store, thread_id) or "stopping"
    inv = None
    if stage == "stopping":
        try:
            undo: dict = await sd.get_undo(sv.store, thread_id)     # a restart in the stop phase must not lose it
        except Exception as exc:  # noqa: BLE001 — unreadable undo record: back out, not stuck in "stopping"
            await _abort(sv, thread_id, {})
            raise DeletionRefused("INTERNAL_ERROR", f"could not read the undo record: {exc}") from exc
        try:
            residual = await stop_everything(sv, thread_id, undo)
            if residual:
                raise DeletionRefused("RUN_NOT_STOPPABLE",
                                      "something in the conversation could not be stopped", residual)
            inv = await sd.collect(sv.store, thread_id, sweep_outputs_root=sv.sweep_outputs_root,
                                   with_sizes=False)
            if inv.blockers:
                raise DeletionRefused("CROSS_SESSION_REFERENCE",
                                      "another conversation uses this one's nodes or files", inv.blockers)
            await sd.delete_rows(sv.store, thread_id, inv)
        except sd.DeletionBlocked as exc:
            await _abort(sv, thread_id, undo)
            raise DeletionRefused(exc.code, str(exc), exc.details) from exc
        except DeletionRefused:
            await _abort(sv, thread_id, undo)
            raise
        except asyncio.CancelledError:
            raise                                   # shutdown: the marker resumes it
        except BaseException:
            await _abort(sv, thread_id, undo)
            raise
        deletion_gate.mark_deleted(thread_id)       # the tombstone row went in with the delete
    return await _finish(sv, thread_id, inv)


async def _abort(sv: Services, thread_id: str, undo: dict | None = None) -> None:
    """Take the mark back and undo the stop phase: the conversation is as it was (apart
    from the runs that were cancelled)."""
    await sd.clear_pending(sv.store, thread_id)
    deletion_gate.unmark(thread_id)
    from topdown_agent.agent import goal as goal_mode
    from topdown_agent.agent import run_wake, wake_delivery

    try:                                           # put the workers back
        g = await asyncio.to_thread(goal_mode.load, thread_id)
        if g and sv.client is not None:
            wake_delivery.kick(thread_id)
        if sv.client is not None:
            await run_wake.resume(lambda: sv.store)
        paused = (undo or {}).get("paused_sweeps") or []
        sm = await sv.sweep_manager() if paused else None
        for run_id in paused:
            try:
                await sm.restore_paused(run_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("session delete: could not restore AutoSearch run %s: %s", run_id, exc)
    except Exception:  # noqa: BLE001
        logger.exception("session delete: could not restore the workers of %s", thread_id)


_SWEEP_RUNNER_MARKERS = ("runner.pid", "runner.log")


def _has_sweep_runner_marker(root: str, path: str) -> bool:
    root_dir, target = Path(root), Path(path)
    if not layout.is_product_run_entry(root_dir, target) or path_bounds.is_link_or_junction(target):
        return False
    return any(os.path.lexists(target / name) for name in _SWEEP_RUNNER_MARKERS)


def _resumed_sweeps(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sweeps: list[dict[str, Any]] = []
    for row in rows:
        if row["root_kind"] == "product_runs" and _has_sweep_runner_marker(row["root"], row["path"]):
            sweeps.append({"run_id": os.path.basename(row["path"]), "outputs_dir": row["path"]})
    return sweeps


async def _finish(sv: Services, thread_id: str, inv: sd.Inventory | None) -> Outcome:
    """Past the point of no return; safe to repeat after a restart."""
    pending: list[Any] = []
    await remove_goal(sv, thread_id)
    await remove_loaded_skills(sv, thread_id)
    await remove_kernel(sv, thread_id)
    try:
        await remove_demo_owner(sv, thread_id)
    except Exception as exc:  # noqa: BLE001 - isolation point: stays pending, the next start repeats it
        logger.warning("session delete: demo owner row of %s not removed: %s", thread_id, exc)
        pending.append(f"demo owner row could not be removed: {exc}")
    if inv is not None:
        sweeps = inv.sweeps
    else:                                           # resumed after a restart: only sweep runner dirs need kill_runner
        sweeps = await asyncio.to_thread(_resumed_sweeps, await sd.queue_rows(sv.store, thread_id))
    pending += await _kill_sweeps(sv, sweeps)
    # A run created since the stop phase would write its checkpoints back and bring the
    # conversation back after a restart: cancel again, and do not delete the thread while
    # one is still active (the marker stays, the next start tries again).
    still = await _cancel_langgraph_runs(sv, thread_id)
    if still:
        pending += [d["message"] for d in still]
    else:
        err = await remove_langgraph_thread(sv, thread_id)
        if err:
            pending.append(err)
    return await _cleanup(sv, thread_id, pending)


async def _cleanup(sv: Services, thread_id: str, pending: list[Any]) -> Outcome:
    left, notes = await remove_queued_paths(sv, thread_id)
    remaining = await _remaining_paths(sv, thread_id)
    if left:
        pending.append(f"{left} file(s) could not be removed yet")
    if pending:
        await sd.set_error(sv.store, thread_id, "; ".join([str(x) for x in pending] + notes)[:1000])
        return Outcome("cleaning", thread_id, files_left=left, pending=pending, remaining=remaining)
    refused = await _complete(sv, thread_id)
    return Outcome("deleted", thread_id, refused=refused)


async def _remaining_paths(sv: Services, thread_id: str) -> list[str]:
    return [r["path"] for r in await sd.queue_rows(sv.store, thread_id)]


async def shutdown() -> None:
    """Stop the running deletions; their markers and queue rows stay for the next start."""
    tasks = list(_bg.values())
    for t in tasks:
        t.cancel()
    for t in tasks:
        try:
            await t
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass


async def _complete(sv: Services, thread_id: str) -> list[dict]:
    """Nothing left to do: remove the marker. Rows the queue refused stay as a record
    and are reported (the files they name were NOT deleted)."""
    from topdown_agent.agent.checkpointer import get_running_checkpointer

    async with sv.store.transaction() as db:
        await deletion.complete(db, thread_id)
    deletion_gate.unmark(thread_id)
    refused = [{"path": r["path"], "reason": r.get("last_error")} for r in await sd.queue_rows(sv.store, thread_id)]
    await sd.save_refused(sv.store, thread_id, refused)
    await sv.store.database.checkpoint_wal()
    saver = get_running_checkpointer()
    if saver is not None:
        await saver.checkpoint_wal()
    return refused


async def resume_pending(sv: Services, *, wait: bool = False) -> list[str]:
    """At start-up, before goal / run_wake resume: put every conversation that
    was being deleted behind the gate (and every deleted one, from its tombstone),
    then finish the deletions in the background (``wait`` for tests)."""
    deletion_gate.load_deleted(await sd.list_tombstones(sv.store))
    pending = await sd.list_pending(sv.store)
    ids = [p["thread_id"] for p in pending]
    deletion_gate.load(ids)
    if not ids:
        return []

    async def go() -> None:
        for tid in ids:
            lock = _active.setdefault(tid, asyncio.Lock())
            async with lock:
                running = _bg.get(tid)
                if running is not None and not running.done():   # a delete call already runs this one
                    await asyncio.wait({running})
                    continue
                task = track(asyncio.get_running_loop().create_task(_flow(sv, tid), name=f"session-delete-{tid}"))
                _bg[tid] = task
                task.add_done_callback(lambda t, tid=tid: _bg.pop(tid, None) if _bg.get(tid) is t else None)
                res = await task
                if isinstance(res, DeletionRefused):
                    logger.warning("session delete: resumed deletion of %s refused: %s", tid, res.message)

    if wait:
        await go()
    else:
        _tasks.add(t := track(asyncio.get_running_loop().create_task(go(), name="session-delete-resume")))
        t.add_done_callback(_tasks.discard)
    return ids


_tasks: set[asyncio.Task] = set()
