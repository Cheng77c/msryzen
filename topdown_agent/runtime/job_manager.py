from __future__ import annotations

from topdown_agent.runtime import task_lifecycle
from topdown_agent.runtime.task_lifecycle import track

import asyncio
import json
import logging
import sqlite3
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import fields as _dc_fields
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from topdown_agent.db.connection import _LoopLock
from topdown_agent.runtime import deletion_gate
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import (
    AgentContextBundle,
    FrozenNodeError,
    InputSpec,
    InputType,
    JobRef,
    LineageNodeSummary,
    LineageTree,
    NodeFact,
    NodeLineageError,
    NodeRun,
    RecoveryReport,
    TERMINAL_STATES,
    VALID_PARENT_STATES,
    ToolName,
    _utcnow,
)
from topdown_agent.runtime import supervision
from topdown_agent.runtime.state_db import get_job_store
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.watcher import watch_run
from topdown_agent.service import ToolResult
from topdown_agent.workspace import layout

if TYPE_CHECKING:  # pragma: no cover - typing only
    # `service/__init__` binds these on its *last* line, so importing them here
    # closed the cycle: service -> runner -> topdown_agent.runtime ->
    # job_manager -> service, and the reverse import found the package without
    # them yet. `ToolResult` above is bound on the first line of that same
    # `__init__`, so it is already there when the cycle comes back around — and
    # it is the only one of the three used at run time (the other two are
    # annotations, kept as strings by `from __future__ import annotations`).
    from topdown_agent.service import RunHandle, ToolService

logger = logging.getLogger(__name__)

JobView = NodeFact


def _refuse_while_stopping() -> None:
    """A step submitted after the stop began would have nobody to finish it (L3 §2.4)."""
    if task_lifecycle.shutting_down():
        from topdown_agent.runtime import run_table
        raise run_table.BackendStopping()


def _cut_status(exc: BaseException) -> str:
    """The status of a run its submit could not finish: a user's cancel is CANCELLED; the
    backend's stop (L3 §2.2) and any failure are FAILED."""
    return "CANCELLED" if isinstance(exc, asyncio.CancelledError) and not task_lifecycle.shutting_down() else "FAILED"


def _workspace_of(output_dir: str) -> str | None:
    """The workspace an output directory belongs to: the parent of `.msryzen/runs`."""
    target = Path(layout.PRODUCT_RUNS_DIR).parts
    for parent in Path(output_dir or "").parents:
        if parent.parts[-len(target) :] == target:
            return str(parent.parents[len(target) - 1])
    return None


def _finished_before(record: dict[str, Any], moment: datetime) -> bool:
    try:
        finished = datetime.fromisoformat(str(record["finished_at"]))
        if finished.tzinfo is None:           # a time without a zone: taken as UTC
            finished = finished.replace(tzinfo=timezone.utc)
        return finished < moment
    except (KeyError, ValueError, TypeError):
        return False


def _result_from_record(record: dict[str, Any]) -> ToolResult:
    """The ``ToolResult`` a result record holds (JSON turned tuples into lists)."""
    names = {f.name for f in _dc_fields(ToolResult)}
    kw = {k: v for k, v in record.items() if k in names}
    kw["output_files"] = tuple(kw.get("output_files") or ())
    kw["warnings"] = tuple(kw.get("warnings") or ())
    kw.setdefault("params_used", {})
    kw.setdefault("metadata", {})
    kw.setdefault("exit_code", None)
    kw.setdefault("duration_seconds", 0.0)
    kw.setdefault("run_id", "")
    return ToolResult(**kw)


# Why a node that had a cancel pending is closed as cancelled, by who closed it:
# only the startup close-out may say a restart was involved.
_CANCEL_PENDING = {
    "startup": "后端重启时取消尚未完成",
    "monitor": "已请求取消，该运行已无人监管（巡检收口），按已取消处理",
    "watcher_error": "已请求取消，监管该运行的任务出错，按已取消处理",
}


def _lost_message(
    source: str, identity: dict[str, Any] | None, alive: bool | None,
    terminated: dict[str, Any] | None, state: str, why: str, error: BaseException | None,
    cancelled_here: bool = False,
) -> str:
    """Which LOST it is — the error message names the case (DEC-012c §2)."""
    when = {"startup": "后端重启时", "monitor": "巡检时发现该运行已无人监管，",
            "watcher_error": f"监管该运行时出错（{error}），",
            "deletion": "删除会话时，"}[source]
    if state == "corrupt":
        record = f"判定记录已损坏（{why}），按没有记录处理"
    else:
        record = "没有判定记录，运行没有走完整个计划或结果未能记下"
    if cancelled_here:
        proc = "进程内仍在运行的该运行已被取消"
    elif not identity:
        proc = "也没有进程身份记录，无法确认进程是否存在"
    elif terminated and terminated.get("terminated") and alive is False:
        proc = "进程仍在运行，已按身份核对后终止"
    elif alive is False:
        proc = "进程已不在"
    elif alive is None:
        proc = "无法核对进程身份，未终止任何进程"
    elif terminated and terminated.get("skipped"):
        proc = "进程仍在运行，终止被护栏或身份核对拦下，未动任何进程"
    else:
        proc = "进程仍在运行，终止未能完成"
    return f"{when}{record}；{proc}，无法确认结果，按 LOST 处理"


class PipelineTables:
    """The in-flight runs of one process and what remembers their submissions.

    REST (``/dag/submit``) and the agent each build their own ``AgentAdapter``,
    so the tables cannot live on an adapter: a run started over HTTP was
    invisible to the agent's cancel, and a retried HTTP submit started a second
    run (PF-7, PF-25). One set per ``JobManager`` — and a test's
    ``clear_job_manager`` drops it with the manager. Plain dicts only: nothing
    here is bound to an event loop, so it may be built in the temporary loop of
    ``asyncio.run(_build())`` and used in the serving one.

    * ``tasks``       job_group_id → the background task driving the run.
    * ``pipeline_idem`` ``thread_id:key`` → ``(pre_ref, task)`` from a submission.
    * ``inflight``    ``thread_id:key`` → a future for a submission still being
                      prepared, so a concurrent retry waits for it instead of
                      starting a second run.
    * ``preparing``   run ids this process drives: registered *before* the row is written
                      and kept until the end of the run is booked (the task ending is not
                      that moment: its closing write may still be in flight).
    * ``compensating`` run id → the background task that books the end of a run whose
                      closing write failed.

    ``tasks`` (not done), ``preparing`` and ``compensating`` are the process-level
    registry of DEC-072's R2: a run recorded as active that this process is driving.
    """

    def __init__(self) -> None:
        self.tasks: dict[str, asyncio.Task[Any]] = {}
        self.pipeline_idem: dict[str, tuple[dict[str, str], asyncio.Task[Any]]] = {}
        self.inflight: dict[str, asyncio.Future[Any]] = {}
        self.preparing: set[str] = set()
        self.compensating: dict[str, asyncio.Task[Any]] = {}
        # job_group_id → the run's directory, known before its first node exists.
        self.bases: dict[str, Path] = {}
        # RUNNING file writes already in progress must finish before cancellation settles.
        self.manifest_writes: dict[str, set[asyncio.Task[Any]]] = {}

    async def once(self, kind: str, key: str, make: Any) -> Any:
        """Run ``make()`` once per ``(kind, key)``; later and concurrent callers
        get its result. A failed first attempt is not remembered: a caller that
        waited on it tries for itself."""
        if kind != "pipeline":
            raise ValueError(f"unsupported PipelineTables.once kind: {kind!r}")
        store = self.pipeline_idem
        flight = f"{kind}|{key}"
        while True:
            if key in store:
                return store[key]
            pending = self.inflight.get(flight)
            if pending is None:
                break
            try:
                await asyncio.shield(pending)
            except Exception:  # noqa: BLE001 - the leader's failure is not ours
                pass
        pending = asyncio.get_running_loop().create_future()
        self.inflight[flight] = pending
        try:
            result = await make()
            store[key] = result
            return result
        finally:
            self.inflight.pop(flight, None)
            pending.set_result(None)

    #: How many finished runs (task, and the idempotency entry that holds it) stay
    #: readable for status queries; a run still going is never dropped.
    KEEP_FINISHED = 200

    def add_task(self, job_group_id: str, task: asyncio.Task[Any]) -> None:
        """Register a run's task and forget the oldest finished ones beyond
        ``KEEP_FINISHED`` — the tables otherwise keep every run, and its result,
        for the life of the process."""
        self.tasks[job_group_id] = task
        finished = [g for g, t in self.tasks.items() if t.done()]
        for g in finished[:max(0, len(finished) - self.KEEP_FINISHED)]:
            gone = self.tasks.pop(g)
            for key in [k for k, (_ref, t) in self.pipeline_idem.items() if t is gone]:
                del self.pipeline_idem[key]

    def running_groups(self) -> set[str]:
        return {g for g, t in self.tasks.items() if not t.done()}

    def registered(self, run: dict[str, Any]) -> bool:
        """Whether this process is driving the run: preparing, running or being compensated."""
        task = self.tasks.get(run.get("job_group_id") or "")
        return (run.get("run_id") in self.preparing or run.get("run_id") in self.compensating
                or (task is not None and not task.done()))


R1, R2, R3 = "R1", "R2", "R3"


def classify_run(run: dict[str, Any], tables: PipelineTables) -> str:
    """DEC-072's three cases for a run recorded as active — the one function cancel, start-up
    recovery and same-key replay all ask.

    R1: its owner is another backend process that is alive (``supervision.other_live_owner``);
    R2: its owner is this process and this process has it registered;
    R3: anything else (owner dead or unknown, or this process's own run left by an earlier
    start): nothing is executing it.
    """
    if supervision.other_live_owner(run.get("owner_pid"), run.get("owner_ctime")):
        return R1
    pid, ctime = run.get("owner_pid"), run.get("owner_ctime")
    me, my_ctime = supervision.self_owner()
    mine = pid == me and (ctime is None or my_ctime is None or abs(ctime - my_ctime) < 2.0)
    return R2 if mine and tables.registered(run) else R3


class JobManager:
    def __init__(
        self,
        service: ToolService,
        workspace_root: Path,
        store: JobStore,
        lineage_store: LineageStore,
    ) -> None:
        self._service = service
        self._workspace_root = workspace_root
        self._store = store
        self._lineage = lineage_store
        self._active_handles: dict[str, RunHandle] = {}
        self._watchers: dict[str, asyncio.Task[None]] = {}
        self._lock = asyncio.Lock()
        # Nodes being submitted or finished in this process. The monitor must
        # not take them for orphans: a node is registered (row, watcher, ids)
        # only at the end of a submit, and booked only at the end of a finish
        # (DEC-012c §4, B5). In-process only.
        self._starting: set[str] = set()
        # Startup recovery and the monitor both close nodes out; one at a time
        # (studio_entry registers the manager before it recovers, DEC-012d §6).
        # _LoopLock, not asyncio.Lock: recovery first runs in the temporary loop
        # of the graph loader's asyncio.run, and a plain lock that contended
        # there stays bound to that closed loop (P0-12c).
        self._recovery_lock = _LoopLock()
        self.pipeline_tables = PipelineTables()
        # Groups being cancelled (cancel_group): nothing may start under one.
        self._cancelling: set[str] = set()
        self._closing: set[str] = set()
        self._background: set[asyncio.Task[Any]] = set()

    @property
    def job_store(self) -> JobStore:
        return self._store

    @classmethod
    def create(cls, service: ToolService, workspace_root: Path) -> "JobManager":
        """A manager on the process's one state database (``Settings.state_dir``)."""
        from topdown_agent.service.toolsandbox_host import ensure_symlink_hmac_key

        ensure_symlink_hmac_key(workspace_root)
        return cls(
            service=service,
            workspace_root=workspace_root,
            store=get_job_store(),
            lineage_store=LineageStore(),
        )

    # ── Submit ───────────────────────────────────────────────────────────────

    async def record_reused(
        self, prior: NodeFact, *, tool: ToolName, input_specs: list[InputSpec],
        params: dict[str, Any], parent_node_id: str | None, thread_id: str,
        job_group_id: str | None, metadata: dict[str, Any],
    ) -> str:
        """A COMPLETED node of this run standing for a step that reused
        ``prior``'s products instead of running. It has no output directory of
        its own — deleting it removes nothing of ``prior``'s."""
        deletion_gate.ensure_not_deleting(thread_id)
        deletion_gate.ensure_not_deleting(await self._store.get_root_thread(prior.root_id))
        parent = (await self._store.get_node(parent_node_id)
                  if parent_node_id is not None else None)
        root_id = parent.root_id if parent is not None else prior.root_id
        parent_node_id = parent.node_id if parent is not None else None
        node_id = str(uuid.uuid4())
        # The original's times, not now: reuse checks inputs against when the
        # products were made and products against when they were finished.
        origin = (prior.metadata or {})
        await self._store.insert_node(NodeFact(
            node_id=node_id, root_id=root_id,
            parent_node_id=parent_node_id,
            job_group_id=job_group_id, tool=tool, inputs=list(input_specs),
            params=dict(params), status="COMPLETED", started_at=prior.started_at,
            finished_at=prior.finished_at, duration_seconds=0.0, output_dir=None,
            output_files=list(prior.output_files),
            metadata={**metadata, "reused_from": origin.get("reused_from") or prior.node_id,
                      "reused_output_dir": prior.output_dir or origin.get("reused_output_dir")},
        ))
        return node_id

    async def submit_step(
        self,
        tool: ToolName,
        input_specs: list[InputSpec],
        output_dir: str,
        params: dict[str, Any],
        parent_node_id: str | None = None,
        thread_id: str = "",
        job_group_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        workspace: str | None = None,
        admit: Callable[[], Awaitable[Any]] | None = None,
        draft_tools: tuple[str, ...] | list[str] = (),
    ) -> JobRef:
        """``admit`` (the step is waiting for room on the host): the node is written first,
        PENDING with ``metadata.queued`` (N25: a queued step is visible and a ``cancel_group``
        finds it), then ``admit()`` is awaited; once it returns the flag is cleared and the
        tool starts. A cancel while waiting ends the node CANCELLED."""
        # Nothing new starts in a conversation being deleted, nor while the backend stops.
        deletion_gate.ensure_not_deleting(thread_id)
        _refuse_while_stopping()
        # A run being cancelled starts nothing more (cancel_group, DEC-043 s3).
        if job_group_id and job_group_id in self._cancelling:
            raise asyncio.CancelledError(f"run {job_group_id} is being cancelled")

        # 1. Validate parent
        root_id: str
        if parent_node_id is not None:
            parent = await self._store.get_node(parent_node_id)
            if parent is None:
                raise NodeLineageError(f"parent node not found: {parent_node_id}")
            # I2: a child takes its parent's lineage root, and so its parent's
            # conversation. Deleting a conversation relies on a node never
            # belonging to a root of another conversation.
            parent_thread = await self._store.get_root_thread(parent.root_id)
            deletion_gate.ensure_not_deleting(parent_thread)   # an empty thread_id must not skip the gate
            if thread_id and parent_thread and parent_thread != thread_id:
                raise NodeLineageError(
                    f"parent node {parent_node_id} belongs to another conversation")
            if parent.status not in VALID_PARENT_STATES:
                # Valid parents are COMPLETED tool nodes and DATASET file nodes.
                raise NodeLineageError(
                    f"parent must be one of {sorted(VALID_PARENT_STATES)}, "
                    f"got: {parent.status}"
                )
            root_id = parent.root_id
        else:
            root_id = ""  # will be set to node_id below

        # 2. Allocate node_id
        node_id = str(uuid.uuid4())
        if not root_id:
            root_id = node_id

        self._starting.add(node_id)
        try:
            # 3. Persist lineage root (INSERT OR IGNORE)
            if parent_node_id is None:
                root_input_path = _primary_input_path(input_specs)
                await self._store.ensure_lineage_root(root_id, root_input_path, thread_id=thread_id or None)

            # 4. Create and persist NodeFact (PENDING)
            node = NodeFact(
                node_id=node_id,
                root_id=root_id,
                parent_node_id=parent_node_id,
                job_group_id=job_group_id,
                tool=tool,
                inputs=list(input_specs),
                params=dict(params),
                output_dir=output_dir,
                # 工作流标签（template_id / workflow_step_id）通过 metadata
                # 透传，tree_builder 据此把工作流渲染为带模板标签的子树。
                metadata={**(metadata or {}), **({"queued": True} if admit is not None else {})},
            )
            await self._store.insert_node(node)

            # 4b. Mirror v1 into node_runs immediately, mirroring submit_from_draft.
            #     Without this row, a later rerun_node would compute
            #     next_version = max([], default=0) + 1 = 1 and overwrite the
            #     original run's history when the user re-submits with new
            #     params — the bug that motivated this change.
            run_id = str(uuid.uuid4())
            now = _utcnow()
            v1_run = NodeRun(
                run_id=run_id,
                node_id=node_id,
                version=1,
                params=dict(params),
                status="PENDING",
                submitted_at=now,
                output_dir=output_dir,
            )
            try:
                await self._store.insert_node_run(v1_run)
            except Exception as exc:
                # The node is already recorded PENDING; left so, it reads as a run
                # still to come, and a goal waiting for its jobs waited on it for
                # hours (pruk2026 PXD060431). Record it as not submitted.
                await self._mark_submit_failed(node_id, tool, output_dir, params, exc)
                raise

            # 5. Submit to ToolService — pass full InputSpecs so the runner can use
            #    metadata such as staged_as for correct file staging.
            service_specs = [
                s for s in input_specs
                if s.input_type in (InputType.PRIMARY, InputType.EXTERNAL)
            ]
            try:
                if admit is not None:
                    await admit()
                    await self._store.set_node_queued(node_id, False)
                if job_group_id and job_group_id in self._cancelling:
                    raise asyncio.CancelledError(f"run {job_group_id} is being cancelled")
                # A workspace pack is only resolvable with its workspace. Pass it only
                # when set, so ToolService doubles written before this keep working.
                submit_kwargs: dict[str, Any] = {"workspace": workspace} if workspace else {}
                if getattr(self._service, "supports_receipt_gate", False):
                    submit_kwargs["receipt_gate"] = True
                else:
                    logger.warning("service %s has no receipt gate: this run's result record "
                                   "cannot be authenticated", type(self._service).__name__)
                if draft_tools:
                    submit_kwargs["draft_tools"] = list(draft_tools)
                handle = await self._service.submit(
                    tool, service_specs, output_dir, params, **submit_kwargs)
            except BaseException as exc:
                try:
                    await self._mark_submit_failed(node_id, tool, output_dir, params, exc)
                except Exception:  # noqa: BLE001 - a bookkeeping error must not replace
                    # the real one (a cancel above all); the startup close-out ends the node
                    logger.exception("could not finish %s after its submit was refused", node_id)
                # Mirror the failure onto v1 so the version-history panel matches
                # the NodeFact state. Best-effort — never let a bookkeeping
                # failure mask the original submit error.
                v1_run.status = _cut_status(exc)       # as the node: the stop's cut is FAILED
                v1_run.finished_at = _utcnow()
                v1_run.error_code = "SUBMIT_FAILED"
                v1_run.error_message = str(exc)
                try:
                    await self._store.update_node_run(v1_run)
                except Exception:
                    logger.exception("update_node_run failed after submit failure")
                raise

            # 6-7. From here the run exists but nothing watches it until the
            # handle is registered and the watcher started. A cancel landing in
            # this stretch (cancel_group) must still stop the run and book the
            # node, hence BaseException (DEC-043 s3).
            try:
                # 6. Register the run (with its receipt token) BEFORE the node says
                #    RUNNING: a crash between the two must not leave a RUNNING node
                #    with no row, whose forged record the old rule would accept (X9).
                await self._register_run(node_id, handle, run_id)
                await self._store.update_node_running(node_id, handle.run_id)

                # 6b. Mirror RUNNING transition onto v1 so the panel doesn't show a
                #     stale PENDING while the watcher is still working.
                v1_run.status = "RUNNING"
                v1_run.started_at = _utcnow()
                try:
                    await self._store.update_node_run(v1_run)
                except Exception:
                    logger.exception("update_node_run (RUNNING) failed")

                # 7. Start watcher
                async with self._lock:
                    self._active_handles[node_id] = handle
                    task: asyncio.Task[None] = track(asyncio.create_task(
                        watch_run(node_id, handle, self._finalizer(handle), self._on_watcher_error),
                        name=f"watcher-{node_id}",
                    ))
                    self._watchers[node_id] = task
            except BaseException as exc:
                if node_id not in self._watchers:
                    await self._abort_started(
                        node_id, tool, output_dir, params, handle, exc, v1_run)
                raise

            return JobRef(
                job_id=node_id,
                node_id=node_id,
                root_id=root_id,
                output_dir=output_dir,
                log_path=handle.log_file,
                mode="job",
            )
        finally:
            self._starting.discard(node_id)


    # ── Draft / Rerun (BE-4) ─────────────────────────────────────────────

    async def submit_from_draft(self, node_id: str) -> JobRef:
        """Promote a DRAFT node to PENDING/RUNNING and dispatch to ToolService.

        Invariants at entry:
          * Node exists and status is DRAFT.
          * All ancestors are non-DRAFT (caller's job — see
            DraftManager.run_draft / run_to_target).

        Behavior:
          * Creates a NodeRun(version=1) row and points nodes.latest_run_id at
            it; version starts at 1 since DRAFTs have no prior run.
          * Same submit sequence as submit_step steps 5-7 (ToolService handoff,
            RUNNING transition, watcher registration).
          * On submit failure, the NodeRun is marked FAILED and the NodeFact
            is finalized to FAILED, matching submit_step's error path.
        """
        node = await self._store.get_node(node_id)
        if node is None:
            raise NodeLineageError(f"node not found: {node_id}")
        deletion_gate.ensure_not_deleting(await self._store.get_root_thread(node.root_id))
        if node.status != "DRAFT":
            raise NodeLineageError(
                f"submit_from_draft requires DRAFT, got: {node.status}"
            )
        if node.tool is None:
            raise NodeLineageError(f"node {node_id} has no tool")

        ancestors = await self._store.list_ancestors(node_id)
        for anc in ancestors:
            if anc.status == "DRAFT":
                raise NodeLineageError(
                    f"ancestor {anc.node_id} is {anc.status}; cannot submit draft"
                )

        # Refused here, the node stays a DRAFT: no run row, no PENDING flip, no
        # process (DEC-028 §4–5).
        await self._refuse_unready_draft(node)

        self._starting.add(node_id)
        try:
            run_id = str(uuid.uuid4())
            now = _utcnow()
            run = NodeRun(
                run_id=run_id,
                node_id=node_id,
                version=1,
                params=dict(node.params),
                status="PENDING",
                submitted_at=now,
                output_dir=node.output_dir,
            )
            await self._store.insert_node_run(run)
            # Flip DRAFT → PENDING so the UI matches the tool-pipeline path.
            await self._store.force_node_status(node_id, "PENDING", run_id=None)

            output_dir = node.output_dir or ""
            try:
                # Submit to ToolService (same mechanics as submit_step steps 5-7).
                # Auto-derive inputs from the parent's actual outputs when the node
                # has no PRIMARY input wired (the agent's create_draft / chain path
                # leaves them empty — the canvas path fills them via deriveInputs).
                effective_inputs = await self._derive_effective_inputs(node)
                service_specs = [
                    s for s in effective_inputs
                    if s.input_type in (InputType.PRIMARY, InputType.EXTERNAL)
                ]
                # A workspace pack is only resolvable with its workspace, which the
                # output directory sits under (`<workspace>/jobs/...`); without it a
                # draft run of one raised KeyError. Passed only when found, so
                # ToolService doubles written before this keep working.
                workspace = _workspace_of(output_dir)
                handle = await self._service.submit(
                    node.tool, service_specs, output_dir, node.params,
                    **({"workspace": workspace} if workspace else {}),
                    **({"receipt_gate": True}
                       if getattr(self._service, "supports_receipt_gate", False) else {}),
                )
            except Exception as exc:
                await self._mark_submit_failed(
                    node_id, node.tool, output_dir, node.params, exc,
                )
                # Also mark the run row FAILED so version history matches.
                run.status = "FAILED"
                run.finished_at = _utcnow()
                run.error_code = "SUBMIT_FAILED"
                run.error_message = str(exc)
                try:
                    await self._store.update_node_run(run)
                except Exception:
                    logger.exception("update_node_run failed after submit failure")
                raise

            # Predict log_file so both the node row and the NodeRun mirror can
            # carry it immediately (Inspector Logs tab relies on nodes.log_file
            # being set). Matches runner.py:293 — `<output>/<tool>_stdout.log`.
            predicted_log = (
                str(Path(output_dir) / f"{node.tool}_stdout.log")
                if output_dir else None
            )
            try:
                await self._register_run(node_id, handle, run_id)       # token first, then RUNNING (X9)
                await self._store.update_node_running(
                    node_id, handle.run_id, log_file=predicted_log,
                )
            except BaseException as exc:
                await self._abort_started(
                    node_id, node.tool, output_dir, node.params, handle, exc, run)
                raise

            # Mirror the RUNNING transition onto the NodeRun row so the
            # version-history panel shows RUNNING instead of stale PENDING.
            run.status = "RUNNING"
            run.started_at = _utcnow()
            if predicted_log:
                run.log_file = predicted_log
            try:
                await self._store.update_node_run(run)
            except Exception:
                logger.exception("update_node_run (RUNNING) failed")

            async with self._lock:
                self._active_handles[node_id] = handle
                task: asyncio.Task[None] = track(asyncio.create_task(
                    watch_run(node_id, handle, self._finalizer(handle), self._on_watcher_error),
                    name=f"watcher-{node_id}",
                ))
                self._watchers[node_id] = task

            return JobRef(
                job_id=run_id,
                node_id=node_id,
                root_id=node.root_id,
                output_dir=output_dir,
                log_path=handle.log_file,
                mode="job",
            )
        finally:
            self._starting.discard(node_id)


    async def _refuse_unready_draft(self, node: NodeFact) -> None:
        """Root inputs that are missing, empty or cut off, and a disk that cannot
        take the run, refuse a draft before anything is recorded for it.

        Root = a file no earlier step produced: an external input, or one whose
        source node is a dataset (no tool). A parent step's product is another
        step's business.
        """
        from topdown_agent.service import submit_guard
        from topdown_agent.service.models import FieldError, InputError

        # Whether the program is there at all comes first: nothing else matters if not.
        probe = getattr(self._service, "tool_status", None)
        if callable(probe):
            found = await asyncio.to_thread(
                probe, node.tool, workspace=_workspace_of(node.output_dir or ""))
            if found.state in ("missing", "broken"):
                message = f"工具「{node.tool}」在本机不可用：{found.reason_with_code()}"
                raise InputError(message, errors=(FieldError(
                    field="tool", code="TOOL_UNAVAILABLE", message=message),))
        try:
            inputs = await self._derive_effective_inputs(node)
        except Exception:  # noqa: BLE001
            # Inputs that cannot be derived are recorded as a failed submit by the
            # caller's own path (the node's history shows why); not this check's call.
            return
        roots: list[str] = []
        parents = [await self._store.get_node(pid) for pid in node.parent_node_ids]
        step_parent = any(p is not None and p.tool is not None for p in parents)
        for spec in inputs:
            if spec.input_type not in (InputType.PRIMARY, InputType.EXTERNAL):
                continue
            if spec.input_type == InputType.EXTERNAL:
                roots.append(spec.path)
            elif spec.source_node_id:
                src = await self._store.get_node(spec.source_node_id)
                if src is None or src.tool is None:
                    roots.append(spec.path)
            elif not step_parent:
                # A primary input naming no source, under a node with no step
                # above it, is the user's own file. Under a step it may be that
                # step's product, which is not there until the step has run.
                roots.append(spec.path)
        floor, probe = submit_guard.disk_settings(getattr(self._service, "config", None))
        issues = await asyncio.to_thread(submit_guard.check_root_inputs, roots, "input_files",
            _workspace_of(node.output_dir or ""))
        if node.output_dir:
            issues += await asyncio.to_thread(
                submit_guard.check_disk, Path(node.output_dir).parent, roots,
                min_free_bytes=floor, probe_bytes=probe)
        if issues:
            raise InputError(
                "; ".join(f"[{i.code}] {i.message}" for i in issues),
                errors=tuple(FieldError(field=i.field, code=i.code, message=i.message)
                             for i in issues))

    async def _derive_effective_inputs(self, node: NodeFact) -> list[InputSpec]:
        """Inputs to hand ToolService: the node's own when a PRIMARY is
        already wired (canvas path), else derived from the parent's actual
        outputs (agent create_draft / build_pipeline_chain path).

        Truly-external inputs the parent can't supply (e.g. FASTA) ride on
        the node as EXTERNAL specs and are folded back in as ``extras`` so
        re-derivation keeps them. Falls back to the node's own inputs if
        derivation yields nothing (so behaviour never regresses).
        """
        from topdown_agent.runtime.input_derivation import (
            derive_inputs,
            extras_from_inputs,
            has_primary,
        )

        if has_primary(node.inputs) or node.tool is None:
            return list(node.inputs)
        if not node.parent_node_ids:
            return list(node.inputs)
        extras = extras_from_inputs(node.inputs)
        # Strict ancestors (nearest-first, excluding the direct parent) for
        # tools whose input lives further up the chain (mspathfindert).
        anc_facts = await self._store.list_ancestors(node.node_id)
        parent_ids = set(node.parent_node_ids)
        anc_pairs = [
            (a.node_id, list(a.output_files or []))
            for a in anc_facts
            if a.node_id not in parent_ids
        ]
        derived: list[InputSpec] = []
        missing_by_parent: list[str] = []
        for parent_id in node.parent_node_ids:
            parent = await self._store.get_node(parent_id)
            if parent is None:
                continue
            specs, missing = derive_inputs(
                parent.node_id,
                list(parent.output_files or []),
                node.tool,
                extras,
                anc_pairs,
            )
            derived.extend(specs)
            if len(node.parent_node_ids) == 1:
                missing_by_parent.extend(missing)
            else:
                missing_by_parent.extend(
                    f"{parent.node_id}:{name}" for name in missing
                )
        if missing_by_parent:
            raise NodeLineageError(
                f"cannot derive inputs for {node.tool}: missing "
                f"{', '.join(missing_by_parent)}"
            )
        deduped: list[InputSpec] = []
        seen: set[tuple[str, InputType, str | None, str | None, str | None]] = set()
        for spec in derived:
            key = (
                spec.path, spec.input_type, spec.name,
                spec.source_node_id, spec.staged_as,
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(spec)
        return deduped if deduped else list(node.inputs)

    async def ensure_dataset_node(
        self, file_path: str, thread_id: str = "",
    ) -> str:
        """Return the DATASET node_id for *file_path*; create one if missing.

        Thin passthrough to JobStore — DATASET creation is pure data plumbing
        with no runtime responsibilities (no watcher, no ToolService). Exposed
        here so the adapter/pipeline layer can reach it through the usual
        JobManager entry point without caring about the split.
        """
        deletion_gate.ensure_not_deleting(thread_id)
        return await self._store.ensure_dataset_node(file_path, thread_id or None)

    # ── Cancel ───────────────────────────────────────────────────────────────

    async def cancel(self, job_id: str, reason: str | None = None) -> bool:
        node = await self._store.get_node(job_id)
        if node is None or node.status in TERMINAL_STATES:
            return False

        async with self._lock:
            handle = self._active_handles.get(job_id)

        if handle is None:
            return False

        try:
            await self._store.update_node_cancel_requested(job_id, reason)
        except FrozenNodeError:
            return False

        handle.cancel()
        return True

    async def cancel_group(
        self, job_group_id: str, reason: str | None = None, *, grace: float = 30.0,
    ) -> dict[str, Any]:
        """Cancel a whole run: stop the task that would start its queued steps,
        and every node of the group still going.

        Order matters (DEC-043 s3, the fan-out case):

        1. mark the group *cancelling* — ``submit_step`` starts nothing under a
           marked group, whoever asks (a shard the resource gate admits a moment
           later included);
        2. cancel the runner task first, so no queued step or shard survives.
           ``_await_node`` shields the watcher: service/runner.py uncancels and
           returns on a cancel, so a cancel that travelled through the watcher
           was swallowed and the runner carried on. The mark stays until the
           runner task has ended (not just until this call returns): a runner
           whose next step queues at the resource gate past ``grace`` would
           otherwise start it once the mark was gone (reviewer's E8);
        3. cancel the nodes still going through :meth:`cancel` (their processes
           end under supervision, watchers book CANCELLED), then once more for
           any a racing start produced.

        The run's summary reads the nodes' final states (``tab_summary``): a step
        that failed earlier keeps the run FAILED. ``grace`` bounds the whole wait
        for processes to end, in total (the mark is not bounded by it). Returns ``{"found", "nodes",
        "task_cancelled"}``; ``found`` is False when this process knows no such
        run. REST and the graph run in one loop (LOOP_PROBE), so the task is
        cancelled directly.
        """
        from topdown_agent.runtime import run_table

        task = self.pipeline_tables.tasks.get(job_group_id)
        nodes = await self._store.list_nodes_by_job_group(job_group_id)
        record = await self._store.snapshot_run(job_group_id=job_group_id)
        if task is None and not nodes and record is None:
            return {"found": False, "nodes": [], "task_cancelled": False}
        if record is not None and record["state"] == run_table.NEEDS_DECISION:
            # N1/N7 (P3-A4): waiting for a decision means nothing executes it, whoever owns the
            # row; its nodes are all final. There is nothing to stop and no other backend to
            # ask: the run is cancelled at once.
            # Compare-and-swap on the state read: a decision may start the second pass between
            # the read and the write, and then this is a cancel of a running run, not of a waiting one.
            if await self._store.transition_run(
                    run_id=record["run_id"], to=run_table.CANCELLED, reason=reason or "cancelled",
                    expect=run_table.NEEDS_DECISION, expect_rev=record["rev"]):
                return {"found": True, "nodes": [], "task_cancelled": False}
            record = await self._store.get_run(job_group_id=job_group_id)
            if record is None or record["state"] in run_table.FINAL_STATES:
                return {"found": True, "nodes": [], "task_cancelled": False}
            # the decision won: its pass is registered by the task it launches right after
            for _ in range(50):
                task = self.pipeline_tables.tasks.get(job_group_id)
                if task is not None or record["run_id"] not in self.pipeline_tables.preparing:
                    break
                await asyncio.sleep(0.01)
            nodes = await self._store.list_nodes_by_job_group(job_group_id)
        active_record = record is not None and record["state"] in run_table.ACTIVE_STATES
        case = self.classify_run(record) if active_record else None
        if case == R1 or (task is None and await self._owned_by_another_backend(nodes)):
            # Not ours to end: the run belongs to another live backend (DEC-072 R1; and P0-3's
            # node owner rule, which also covers a run with no record). Book the request on the record and leave
            # the run, its nodes and the tab as they are; the owner, or the start-up of
            # whichever backend finds it dead, ends it.
            await self._mark_run_cancelling(job_group_id, reason, foreign=True)
            return {"found": True, "nodes": [], "task_cancelled": False, "foreign_owner": True}
        if case == R3:
            # Nothing executes it (owner dead, or left by an earlier start): the nodes are
            # cancelled and the run closed by the terminal verdict, not by this cancel's word.
            return await self._cancel_dead_run(job_group_id, reason, record, grace=grace)
        runner_alive = task is not None and not task.done()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + grace

        async def _settle(waiters: list[asyncio.Future[Any]]) -> None:
            waiters = [w for w in waiters if not w.done()]
            if waiters:
                await asyncio.wait(waiters, timeout=max(0.0, deadline - loop.time()))

        async def _cancel_live() -> list[str]:
            hit: list[str] = []
            for n in await self._store.list_nodes_by_job_group(job_group_id):
                if await self.cancel(n.node_id, reason):
                    hit.append(n.node_id)
            return hit

        await self._mark_run_cancelling(job_group_id, reason)
        self._cancelling.add(job_group_id)
        # The mark stays while the runner is alive: a runner that outlives the
        # deadline (it swallowed the cancel, or waits at the resource gate) must
        # still be refused every new step. It goes when the task has ended.
        if task is not None and not task.done():
            task.add_done_callback(lambda _t: self._cancelling.discard(job_group_id))
            keep_mark = True
        else:
            keep_mark = False
        try:
            task_cancelled = False
            if task is not None and not task.done():
                task.cancel()
                task_cancelled = True
            cancelled = await _cancel_live()
            await _settle([w for nid in cancelled
                           if (w := self._watchers.get(nid)) is not None])
            if task is not None:
                await _settle([task])
            # A step racing the mark: its start is cleaned up by submit_step
            # itself; this catches a node that registered just before.
            late = await _cancel_live()
            cancelled += late
            await _settle([w for nid in late if (w := self._watchers.get(nid)) is not None])
            await self.settle_cancelled_manifest(job_group_id)
            if not runner_alive:
                await self._close_runnerless_run(job_group_id)
        finally:
            if not keep_mark or (task is not None and task.done()):
                self._cancelling.discard(job_group_id)
        return {"found": True, "nodes": cancelled, "task_cancelled": task_cancelled}

    async def _cancel_dead_run(
        self, job_group_id: str, reason: str | None, record: dict[str, Any], *, grace: float,
    ) -> dict[str, Any]:
        """Cancel of a run in DEC-072's R3: cancel what nodes still go, then close the run with
        :meth:`settle_dead_run`. Never raises."""
        self._cancelling.add(job_group_id)
        cancelled: list[str] = []
        res: dict[str, Any] = {"outcome": "error"}
        try:
            for n in await self._store.list_nodes_by_job_group(job_group_id):
                if await self.cancel(n.node_id, reason):
                    cancelled.append(n.node_id)
            waiters = [w for nid in cancelled if (w := self._watchers.get(nid)) is not None
                       and not w.done()]
            if waiters:
                await asyncio.wait(waiters, timeout=grace)
            await self.settle_cancelled_manifest(job_group_id)
            try:
                # judged afresh on one snapshot (DEC-102): the run may have been reverted to waiting
                # (cancelled at once) or taken over by a live backend (R1: only the request is booked)
                res = await self.reconcile_orphan(run_id=record["run_id"], cancelled=True,
                                                  reason=reason)
            except Exception:  # noqa: BLE001
                logger.exception("could not close the runner-less run %s", job_group_id)
                res = {"outcome": "error"}
        finally:
            self._cancelling.discard(job_group_id)
        out: dict[str, Any] = {"found": True, "nodes": cancelled, "task_cancelled": False,
                               "outcome": res["outcome"]}
        if res["outcome"] == "foreign":
            await self._mark_run_cancelling(job_group_id, reason, foreign=True)
            out["foreign_owner"] = True
        return out

    async def _owned_by_another_backend(self, nodes: list[Any]) -> bool:
        """Whether a node of the run still going is registered by another backend that is
        alive (``supervision.other_live_owner``) and is not driven by this process."""
        for n in nodes:
            if n.status in TERMINAL_STATES or n.status == "DRAFT":
                continue
            async with self._lock:
                if n.node_id in self._active_handles:
                    continue
            row = await self._store.get_active_run(n.node_id)
            if row is not None and supervision.other_live_owner(row["owner_pid"], row["owner_ctime"]):
                return True
        return False

    async def _close_runnerless_run(self, job_group_id: str) -> None:
        """A cancel reached a run that has no runner to book its end (it never got one, or
        died, or its closing write failed): book it here, by the nodes' states and the shared
        cancel rule, so it does not stay CANCEL_REQUESTED and keep the tab busy. Never raises."""
        from topdown_agent.runtime import run_table
        from topdown_agent.runtime.tab_summary import cancelled_tab_status
        try:
            run = await self._store.get_run(job_group_id=job_group_id)
            if run is None or run["state"] in run_table.FINAL_STATES:
                return
            nodes = await self._store.list_nodes_by_job_group(job_group_id)
            await self._store.finish_run(
                run["run_id"], aggregate_status=cancelled_tab_status(n.status for n in nodes))
        except Exception:  # noqa: BLE001
            logger.exception("could not close the runner-less run %s", job_group_id)

    async def _mark_run_cancelling(
        self, job_group_id: str, reason: str | None, *, foreign: bool = False,
    ) -> None:
        """Book the cancel on the run's record: a running run is CANCEL_REQUESTED (it ends
        CANCELLED, or FAILED when a step failed first, by ``tab_summary``); one that has not
        started, or waits for a decision, is CANCELLED at once. A run that already ended, or
        has no record (older run), stays as it is. Never raises."""
        from topdown_agent.runtime import run_table
        try:
            run = await self._store.get_run(job_group_id=job_group_id)
            if run is None or run["state"] in run_table.FINAL_STATES:
                return
            to = (run_table.CANCEL_REQUESTED if run["state"] in (
                run_table.RUNNING, run_table.CANCEL_REQUESTED) else run_table.CANCELLED)
            if foreign:     # another backend runs it: nothing here may close it, the intent stays
                if run["state"] not in (run_table.QUEUED, run_table.RUNNING,
                                        run_table.CANCEL_REQUESTED):
                    return
                to = run_table.CANCEL_REQUESTED
            await self._store.transition_run(
                run_id=run["run_id"], to=to, reason=reason or "cancelled")
        except run_table.IllegalRunTransition:
            pass        # the run ended between the read and the write: nothing to cancel
        except Exception:  # noqa: BLE001
            logger.exception("could not book the cancel of run %s", job_group_id)

    async def settle_cancelled_manifest(self, job_group_id: str) -> None:
        """After a whole-run cancel, make ``<base>/.run/run.json`` say how the run
        ended: the runner was stopped mid-step and never wrote it, so the step that
        was running sat at PENDING with no node and the run had no end time — while
        the agent is told to read that file. Steps with a node take its state (not
        yet final means this cancel: CANCELLED), steps that never started are
        SKIPPED, the run gets ``finished_at`` and ``interrupted="cancelled"``. A run
        whose runner already finished it is left alone. Best effort, never raises."""
        from topdown_agent.runtime import provenance, run_records
        from topdown_agent.runtime.tab_summary import SKIPPED

        try:
            pending = tuple(self.pipeline_tables.manifest_writes.get(job_group_id, ()))
            if pending:
                await asyncio.gather(*(asyncio.shield(w) for w in pending), return_exceptions=True)
            nodes = await self._store.list_nodes_by_job_group(job_group_id)
            base = next((Path(n.output_dir).parent for n in nodes if n.output_dir), None)
            if base is None:
                base = self.pipeline_tables.bases.get(job_group_id)
            if base is None:
                return
            anc = await self._trusted_anchor(next((n.root_id for n in nodes if n.root_id), None), base)
            state = {n.node_id: (n.status if n.status in TERMINAL_STATES else "CANCELLED")
                     for n in nodes}
            from topdown_agent.service import beneath_io
            for n in nodes:
                label = (n.metadata or {}).get("workflow_step_id")
                if n.output_dir and label:
                    await asyncio.to_thread(
                        beneath_io.call_with_anchor, anc, run_records.settle_manifest_step, base, job_group_id,
                        {"step_id": label, "tool": n.tool, "status": state[n.node_id],
                         "node_id": n.node_id, "output_dir": n.output_dir})
            try:
                raw_m = beneath_io.call_with_anchor(
                    anc, beneath_io.read_text, base, f"{run_records.RUN_SUBDIR}/run.json")
                manifest = json.loads(raw_m)
            except (OSError, ValueError):
                return
            if manifest.get("job_group_id") != job_group_id or manifest.get("finished_at"):
                return
            now = _utcnow()
            for entry in manifest.get("steps") or []:
                node_id = entry.get("node_id")
                if node_id in state and entry.get("status") != "REUSED":
                    entry["status"] = state[node_id]
                elif not node_id and entry.get("status") == "PENDING":
                    entry["status"] = SKIPPED
                if entry.get("status") != "PENDING":
                    entry.setdefault("finished_at", now)
            manifest["finished_at"] = now
            manifest["interrupted"] = "cancelled"
            await asyncio.to_thread(beneath_io.call_with_anchor, anc, run_records.write_run_manifest, base, manifest)
            await asyncio.to_thread(beneath_io.call_with_anchor, anc, provenance.write_crate, base)
        except Exception:  # noqa: BLE001 - the cancel itself has succeeded
            logger.exception("could not settle run.json of cancelled run %s", job_group_id)

    # ── Query ────────────────────────────────────────────────────────────────

    async def get_job(self, job_id: str) -> JobView | None:
        node = await self._store.get_node(job_id)
        if node is None:
            return None
        # Overlay live last_log_line from in-memory handle while RUNNING
        # (DB log_tail is only written at finalize_node)
        if node.status == "RUNNING" and node.log_tail is None:
            handle = self._active_handles.get(job_id)
            if handle is not None:
                progress = handle.get_progress()
                if progress is not None and progress.last_log_line:
                    node.log_tail = progress.last_log_line
        return node

    async def get_node(self, node_id: str) -> LineageNodeSummary | None:
        node = await self._store.get_node(node_id)
        return node.to_summary() if node is not None else None

    async def list_children(self, node_id: str) -> list[LineageNodeSummary]:
        nodes = await self._store.list_children(node_id)
        return [n.to_summary() for n in nodes]

    async def get_ancestors(self, node_id: str) -> list[LineageNodeSummary]:
        ancestors = await self._store.list_ancestors(node_id)
        return [n.to_summary() for n in ancestors]

    async def resolve_node_files(
        self,
        node_id: str,
        role: InputType | None = None,
    ) -> list[str]:
        node = await self._store.get_node(node_id)
        if node is None:
            return []
        if role is None:
            return list(node.output_files)
        return [s.path for s in node.inputs if s.input_type == role]

    async def get_lineage_tree(self, spectrum_path: str) -> LineageTree:
        root_id = await self._store.get_root_by_input_path(spectrum_path)
        if root_id is None:
            return LineageTree(root_id="", root_input_path=spectrum_path)
        nodes = await self._store.list_nodes_by_root(root_id)
        return self._lineage.build_tree(root_id, spectrum_path, nodes)

    async def export_agent_context(
        self,
        node_id: str,
        depth: int = 1,
    ) -> AgentContextBundle:
        node = await self._store.get_node(node_id)
        if node is None:
            raise KeyError(f"node not found: {node_id}")

        all_nodes = await self._store.list_nodes_by_root(node.root_id)
        ancestors = self._lineage.get_ancestors(node_id, all_nodes)
        children = self._lineage.get_children(node_id, all_nodes)

        failure_summary: dict[str, Any] | None = None
        cancel_summary: dict[str, Any] | None = None
        if node.status == "FAILED":
            failure_summary = {
                "error_code": node.error_code,
                "error_message": node.error_message,
                "exit_code": node.exit_code,
                "log_tail": node.log_tail,
            }
        elif node.status == "CANCELLED":
            cancel_summary = {"cancel_reason": node.cancel_reason}

        return AgentContextBundle(
            node=node.to_summary(),
            ancestors=ancestors,
            children=children,
            inputs=list(node.inputs),
            outputs=list(node.output_files),
            params=dict(node.params),
            params_fingerprint=node.params_fingerprint,
            failure_summary=failure_summary,
            cancel_summary=cancel_summary,
            metadata=dict(node.metadata),
            output_dir=node.output_dir,
            log_file=node.log_file,
            warnings=list(node.warnings),
            error_code=node.error_code,
            error_message=node.error_message,
            exit_code=node.exit_code,
            duration_seconds=node.duration_seconds,
            log_tail=node.log_tail,
            agent_note=node.agent_note,
        )

    # ── Recovery ─────────────────────────────────────────────────────────────
    #
    # A node is only ever finished one of three ways after its supervision is
    # lost (DEC-012c): from the run's own result record, as CANCELLED when a
    # cancel was pending, or as LOST. "The outputs look complete" is not a way:
    # the exit code is unknown then, and a run that is still going can look it.

    async def recover_jobs(self) -> RecoveryReport:
        """Startup: close out every node an earlier backend left unfinished, book the files
        of those it finished but did not get to book, and sum up the tab runs that were
        under way.
        """
        report = RecoveryReport()
        async with self._recovery_lock:
            async with self._lock:
                active_ids = set(self._active_handles)
            nodes = await self._store.list_non_terminal_nodes()
            for node in nodes:
                if node.node_id in active_ids or node.node_id in self._starting:
                    continue
                try:
                    self._report(report, node.node_id, await self._closeout(node, source="startup"))
                except Exception:  # noqa: BLE001 — one node must not keep the backend from starting
                    logger.exception("close-out of %s failed", node.node_id)
            # Neither step may keep the backend from starting: a damaged record
            # costs that one run its summary, not the whole startup.
            try:
                await self._replay_bookkeeping()
            except Exception:  # noqa: BLE001
                logger.exception("startup bookkeeping replay failed")
            try:
                await self.recover_tab_runs()
            except Exception:  # noqa: BLE001
                logger.exception("startup tab-run recovery failed")
            if hasattr(self._store, "database"):
                try:
                    from topdown_agent.runtime.experimentalist.agent_bridge import reap_dead_autosearch_runs
                    await reap_dead_autosearch_runs(self._store)
                except Exception:  # noqa: BLE001 -- startup reap is best-effort and must not abort boot
                    logger.exception("startup autosearch reap failed")
        return report

    async def interrupt_owned(self, reason: str) -> list[str]:
        """The backend stops (L3 §2.4 step 1, before anything is drained): every run this
        process owns that is queued or running is INTERRUPTED with ``reason``, one whose cancel
        was requested is CANCELLED, in one transaction. Returns the ids of the runs moved."""
        from topdown_agent.runtime import run_table, thread_events
        pid, ctime = supervision.self_owner()
        thread_notices: dict[str, bool] = {}
        async with self._store.transaction() as db:
            moved = await run_table.interrupt_owned(db, pid, ctime, reason)
            if moved:
                thread_notices = await run_table.threads_for_runs(db, moved)
        for tid, kick in thread_notices.items():
            thread_events.publish(tid, "jobs")
            if kick:
                run_table.kick_outbox(tid)
        if moved:
            logger.warning("backend stopping: %d run(s) interrupted or cancelled: %s",
                           len(moved), ", ".join(moved))
        from topdown_agent.runtime import background

        await background.cancel_runs(moved, shutdown=True)
        return moved

    async def cancel_request_jobs(
        self, request_id: str, actor: Literal["user", "goal_end"] = "goal_end",
    ) -> int:
        """Cancel non-final runs for ``request_id``, publish events, and stop live handles/tasks."""
        from topdown_agent.runtime import run_table, thread_events

        if actor not in ("user", "goal_end"):
            raise ValueError(f"invalid cancel actor: {actor!r}")
        placeholders = ", ".join("?" for _ in run_table._CANCEL_TARGET)
        moved = 0
        cancel_groups: list[str] = []
        live_run_ids: list[str] = []
        notices: dict[str, bool] = {}
        async with self._store.transaction() as db:
            async with db.execute(
                f"SELECT run_id, job_group_id, state FROM runs "
                f"WHERE request_id = ? AND state IN ({placeholders}) ORDER BY run_id",
                (request_id, *run_table._CANCEL_TARGET),
            ) as cur:
                rows = list(await cur.fetchall())
            moved = await run_table.cancel_request_jobs(db, request_id, actor, _publish=False)
            cancel_groups = [
                str(r["job_group_id"])
                for r in rows
                if r["state"] in run_table._IN_FLIGHT and r["job_group_id"]
            ]
            live_run_ids = [
                str(r["run_id"])
                for r in rows
                if r["state"] in run_table._IN_FLIGHT and not r["job_group_id"]
            ]
            if moved:
                notices = await run_table.threads_for_runs(db, [str(r["run_id"]) for r in rows])
        for tid, kick in notices.items():
            thread_events.publish(tid, "jobs")
            if kick:
                run_table.kick_outbox(tid)
        for gid in cancel_groups:
            await self.cancel_group(gid, reason=actor)
        from topdown_agent.runtime import background

        await background.cancel_runs(live_run_ids, request_id=request_id)
        return moved

    async def stop_node_for_deletion(self, node_id: str) -> str:
        """Session deletion (P0-11): the close-out of one unfinished node of a
        conversation that is being deleted. A live in-process run is cancelled and
        waited for, a residual process is checked by identity and ended, then the
        node is finished from its record or as LOST (``_closeout``). Returns its
        outcome; the caller decides from the node's ``active_runs`` row whether the
        process is confirmed gone (the row stays when it is not)."""
        node = await self._store.get_node(node_id)
        if node is None:
            return "skipped"
        async with self._lock:
            handle = self._active_handles.get(node_id)
        return await self._closeout(node, source="deletion", handle=handle)

    @staticmethod
    def _report(report: RecoveryReport, node_id: str, outcome: str) -> None:
        if outcome == "lost":
            report.lost.append(node_id)
        elif outcome == "completed":
            report.recovered_completed.append(node_id)
        elif outcome == "closed":
            report.force_failed.append(node_id)

    async def _live_node_ids(self) -> set[str]:
        """Node ids whose watcher coroutine is still actively supervising.

        A node is 'live' only if its watcher task exists and is *not done*.
        A done watcher (normal completion already cleans itself up, but a
        crash or — crucially — an ``asyncio.CancelledError`` bypasses
        ``watch_run``'s ``except Exception`` so neither callback nor
        ``_cleanup_handle`` runs) means the job is no longer supervised even
        though ``_active_handles`` may still hold a stale entry. This is the
        case ``recover_jobs``'s handle-presence predicate misses.
        """
        async with self._lock:
            return {nid for nid, task in self._watchers.items() if not task.done()}

    async def reconcile_orphans(self) -> RecoveryReport:
        """Periodic: close out the non-terminal nodes nothing supervises any more.

        Safe on a timer. A node being submitted or finished in this process is
        left alone (``_starting``), as is one whose watcher is alive. A node
        whose watcher died while its process may still run goes through the same
        close-out as at startup: the process is checked by identity and ended,
        then the result record decides, else LOST. Also ends processes still
        registered for nodes that are already finished.
        """
        report = RecoveryReport()
        async with self._recovery_lock:
            non_terminal = await self._store.list_non_terminal_nodes()
            for node in non_terminal:
                # Judged afresh for every node, with no await between the judgement
                # and the close-out's own first check: the earlier nodes' close-outs
                # take time, and a submit can finish meanwhile.
                if self._supervised_now(node.node_id):
                    continue
                handle = self._active_handles.get(node.node_id)
                try:
                    self._report(report, node.node_id,
                                 await self._closeout(node, source="monitor", handle=handle))
                except Exception:  # noqa: BLE001
                    logger.exception("close-out of %s failed", node.node_id)
            for row in await self._store.list_finished_active_runs():
                if row["node_id"] in self._starting or row["node_id"] in self._closing:
                    continue
                try:
                    await self._release_finished(row, replay_files=False)
                except Exception:  # noqa: BLE001
                    logger.exception("release of %s failed", row["node_id"])
        return report

    def _supervised_now(self, node_id: str) -> bool:
        """Whether this process is being submitted, or watched by a live watcher.
        Synchronous on purpose: both facts change without an await in between, so
        reading them together cannot race."""
        if node_id in self._starting:
            return True
        task = self._watchers.get(node_id)
        return task is not None and not task.done()

    async def _closeout(
        self,
        node: NodeFact,
        *,
        source: Literal["startup", "monitor", "watcher_error", "deletion"],
        handle: Any = None,
        error: BaseException | None = None,
    ) -> str:
        """The one way a node whose supervision was lost is finished (DEC-012c §5).

        Returns ``"completed"`` / ``"closed"`` (finished from its result record),
        ``"lost"``, or ``"skipped"`` (already finished, another backend's, or
        being closed). Order: a process that is still alive and whose identity
        checks out is ended; then the record of *this* run (by the run id the
        database holds) is read — once, after the ending, so a run that finished
        in between is not lost. No record: LOST, naming which case it was.
        """
        if node.node_id in self._closing:
            return "skipped"
        self._closing.add(node.node_id)
        try:
            return await self._closeout_once(node, source=source, handle=handle, error=error)
        finally:
            self._closing.discard(node.node_id)

    async def _closeout_once(self, node, *, source, handle, error) -> str:
        fresh = await self._store.get_node(node.node_id)
        if fresh is None or fresh.status in TERMINAL_STATES:
            return "skipped"
        node = fresh
        row = await self._store.get_active_run(node.node_id)
        if row is not None and supervision.other_live_owner(row["owner_pid"], row["owner_ctime"]):
            logger.info("close-out of %s skipped: its run belongs to another live backend", node.node_id)
            return "skipped"
        # The database's own run id for the node outranks the registration row's.
        exec_run_id = node.run_id or (row or {}).get("run_id")
        identity = (row or {}).get("identity")
        if not identity and handle is not None and getattr(handle, "identity", None):
            identity = dict(handle.identity)

        ended_at: datetime | None = None
        cancelled_here = False
        if handle is not None and not getattr(handle, "done", True):
            # The run is still alive in this process although nothing watches it:
            # stop it first, or it would go on (a local step, a next process) under
            # a node already closed out.
            ended_at = datetime.now(timezone.utc)
            cancelled_here = True
            handle.cancel()
            try:
                await asyncio.wait_for(handle.wait(), timeout=30)
            except Exception:  # noqa: BLE001 — a run that will not stop is ended by identity below
                logger.warning("run of %s did not stop after cancel", node.node_id)
        alive = await supervision.is_alive(identity)
        terminated: dict[str, Any] | None = None
        if alive:
            if source == "monitor" and self._supervised_now(node.node_id):
                return "skipped"          # a watcher or a submit appeared meanwhile
            ended_at = ended_at or datetime.now(timezone.utc)
            terminated = await supervision.terminate_residual(identity)
            logger.warning("close-out of %s (%s): residual process ended: %s",
                           node.node_id, source, terminated)
            alive = await supervision.is_alive(identity)

        state, record, why = await self._read_closeout_result(
            node, exec_run_id, (row or {}).get("receipt_token"))
        if state == "ok" and ended_at is not None and not _finished_before(record, ended_at):
            # Written by a runner of this process once its tool was killed from
            # here: that is the kill's result, not the run finishing.
            state, record, why = "missing", None, "the record was written after the process was ended"

        now = _utcnow()
        if state == "ok":
            result = _result_from_record(record)
            kind = "completed" if result.status == "completed" else "closed"
        elif node.status == "CANCEL_REQUESTED" and state == "missing":
            result = self._synthetic_result(
                node, exec_run_id, status="cancelled", now=now, error_code="CANCELLED",
                error_message=_CANCEL_PENDING[source],
                cancelled_reason=node.cancel_reason or "run cancelled")
            kind = "closed"
        elif source == "watcher_error" and state == "missing" and not identity:
            # Never started (no process identity was ever reported): a failure,
            # with the real reason, not a lost run.
            result = self._synthetic_result(
                node, exec_run_id, status="failed", now=now, error_code="EXECUTION_ERROR",
                error_message=f"{node.tool} 未能启动或监管出错：{error}")
            kind = "closed"
        else:
            result = self._synthetic_result(
                node, exec_run_id, status="failed", now=now, error_code="LOST",
                error_message=_lost_message(source, identity, alive, terminated, state, why, error,
                                              cancelled_here))
            kind = "lost"
        if source == "monitor" and not cancelled_here and self._supervised_now(node.node_id):
            return "skipped"              # a watcher or a submit appeared during the checks
        applied = await self._finalize_node(
            node.node_id, result, expected_run_id=node.run_id, source=source,
            process_gone=(alive is False or not identity))
        if applied:
            logger.warning("node %s closed out (%s): %s%s", node.node_id, source,
                           result.status, f" {result.error_code}" if result.error_code else "")
        return kind if applied else "skipped"

    @staticmethod
    def _synthetic_result(
        node: NodeFact, exec_run_id: str | None, *, status: str, now: str,
        error_code: str, error_message: str, cancelled_reason: str | None = None,
    ) -> ToolResult:
        """A result for a run nothing finished. Keeps what the node knows:
        the parameters, the output directory, when it started (DEC-012b §5)."""
        return ToolResult(
            tool=node.tool,
            run_id=exec_run_id or node.run_id or f"lost-{node.node_id}",
            status=status,  # type: ignore[arg-type]
            output_dir=node.output_dir or "",
            output_files=(),
            params_used=dict(node.params),
            exit_code=None,
            started_at=node.started_at or now,
            finished_at=now,
            duration_seconds=0.0,
            error_code=error_code,
            error_message=error_message,
            log_file=node.log_file,
            log_tail=node.log_tail,
            cancelled_reason=cancelled_reason,
        )

    async def _release_finished(self, row: dict[str, Any], *, replay_files: bool) -> None:
        """A registration whose node is already finished: end its process if it
        is still alive and its identity checks out, book the files when asked
        (idempotent), and delete the row once the process is known gone
        (DEC-012d §10)."""
        if supervision.other_live_owner(row["owner_pid"], row["owner_ctime"]):
            return
        identity = row["identity"]
        alive = await supervision.is_alive(identity)
        if alive:
            logger.warning("finished node %s still has a live process: ended: %s",
                           row["node_id"], await supervision.terminate_residual(identity))
            alive = await supervision.is_alive(identity)
        if replay_files:
            node = await self._store.get_node(row["node_id"])
            if node is not None and node.output_dir:
                await self._book_files(node, settle=True)
        if alive is False or not identity:
            await self._store.delete_active_run(row["node_id"], row["run_id"])

    async def _replay_bookkeeping(self) -> None:
        """Startup: a node frozen but never booked (the process died between the
        database write and the files) gets its files now. The rows that mark
        such nodes are the ``active_runs`` rows left on finished nodes, so the
        scan covers exactly the runs finished since the last clean finish —
        no timestamp of "last clean shutdown" is needed."""
        for row in await self._store.list_finished_active_runs():
            if row["node_id"] in self._starting or row["node_id"] in self._closing:
                continue
            try:
                await self._release_finished(row, replay_files=True)
            except Exception:  # noqa: BLE001 - one node must not stop the scan
                logger.exception("bookkeeping replay failed for %s", row["node_id"])

    def classify_run(self, run: dict[str, Any]) -> str:
        """R1 / R2 / R3 of DEC-072 for a run recorded as active (see :func:`classify_run`)."""
        return classify_run(run, self.pipeline_tables)

    async def recover_tab_runs(self) -> list[str]:
        """Startup: sum up the runs whose runner died with the backend.

        Every active row of ``runs`` is looked at, with or without a tab. A run another live
        backend owns (R1) is skipped, one this process drives (R2) is left; the rest (R3) go
        through :meth:`settle_dead_run`.
        Returns the ids of the runs it finished. Not for the monitor: a run alive in this
        process is, between two steps, indistinguishable from a dead one.
        """
        from topdown_agent.runtime import run_table
        done: list[str] = []
        live_groups = self.pipeline_tables.running_groups()
        for run in await self._store.list_active_run_records():
            if run.get("kind") == "autosearch":
                continue
            try:
                if run.get("state") == run_table.NEEDS_DECISION:
                    # N1/N2: no executor by definition, so not the owner test of R1-R3
                    if await self._settle_waiting_run(run):
                        done.append(run["run_id"])
                    continue
                if run["job_group_id"] in live_groups:
                    continue
                res = await self.reconcile_orphan(run_id=run["run_id"])
                if res["outcome"] == "closed":
                    done.append(run["run_id"])
            except (sqlite3.Error, OSError):
                # A locked database or an unreadable disk is the moment's, not the
                # record's: leave the run open for the next start to sum up (DEC-012c §7).
                logger.exception("recovery of tab run %s failed; left for the next start",
                                 run.get("run_id"))
            except Exception as exc:  # noqa: BLE001 — one damaged run.json must not end the loop
                logger.exception("recovery of tab run %s failed", run.get("run_id"))
                try:    # and the run is not left open for ever
                    await self._store.finish_run(
                        run["run_id"], aggregate_status="FAILED",
                        reason=f"运行记录损坏（{type(exc).__name__}）")
                except Exception:  # noqa: BLE001
                    logger.exception("could not close tab run %s", run.get("run_id"))
        return done

    async def _settle_waiting_run(self, run: dict[str, Any]) -> bool:
        """N1 / N2: a run in NEEDS_DECISION is left as it is when its offer can be read; without
        one (no row, or a payload that does not parse) it is FAILED, ``DECISION_LOST`` — and the
        start-up goes on either way. True when it was closed."""
        from topdown_agent.runtime import run_table
        rows = await self._store.get_decisions(run["run_id"])
        if run_table.pending_offer(rows) is not None:
            return False
        logger.warning("run %s waits for a decision but has no readable offer: closed", run["run_id"])
        return await self._store.transition_run(
            run_id=run["run_id"], to=run_table.FAILED, error_code="DECISION_LOST",
            error_message="待决策记录丢失，运行无法继续", expect=run_table.NEEDS_DECISION)

    @staticmethod
    def _n3_eligible(snap: dict[str, Any]) -> bool:
        """N3, judged on the snapshot alone: RUNNING after a decision whose second pass never
        started (``pass_started_at`` empty), and the offer of that pass is readable."""
        rows = snap.get("decisions") or []
        last = next((r for r in reversed(rows) if r["kind"] == "decided"), None)
        if last is None or last["pass_started_at"] is not None:
            return False
        return any(r["kind"] == "offered" and r["pass_no"] == last["pass_no"]
                   and isinstance(r["payload"], dict) for r in rows)

    async def reconcile_orphan(self, *, run_id: str | None = None, job_group_id: str | None = None,
                               cancelled: bool = False, reason: str | None = None) -> dict[str, Any]:
        """What start-up recovery, a cancel and a same-key replay do about a run that may be an
        orphan, in one place (DEC-102): read ONE snapshot (the row with its ``rev`` and decision
        log), judge R1/R2/R3, N3 and the verdict on it alone, and write only against that
        ``rev``. A run that changed meanwhile is read and judged again, at most three times; if it
        still conflicts nothing is written and the next recovery sees it.

        Returns ``{"outcome": ...}``: ``gone`` (no such run), ``final`` (already ended),
        ``waiting`` (NEEDS_DECISION, left), ``foreign`` (R1: another live backend's),
        ``mine`` (R2: this process runs it), ``reverted`` (N3: waits for a decision again),
        ``closed`` (``status``: what was booked; a cancel of a waiting run books CANCELLED),
        ``left`` (the verdict could not be booked now) or ``contended``."""
        from topdown_agent.runtime import run_table

        for attempt in range(3):
            snap = await self._store.snapshot_run(run_id, job_group_id=job_group_id)
            if snap is None:
                return {"outcome": "gone"}
            run_id = snap["run_id"]
            state = snap["state"]
            if snap.get("kind") == "autosearch" and not cancelled:
                return {"outcome": "left", "state": state}
            if state in run_table.FINAL_STATES:
                return {"outcome": "final", "state": state}
            try:
                if state == run_table.NEEDS_DECISION:
                    if not cancelled:
                        return {"outcome": "waiting", "state": state}
                    if await self._store.transition_run(
                            run_id=run_id, to=run_table.CANCELLED, reason=reason or "cancelled",
                            expect_rev=snap["rev"]):
                        return {"outcome": "closed", "status": "CANCELLED"}
                    logger.warning("run %s changed since it was judged; left as it is, "
                                   "judging again", run_id)
                    continue
                case = classify_run(snap, self.pipeline_tables)
                if case == R1:
                    return {"outcome": "foreign", "state": state}
                if case != R3:
                    return {"outcome": "mine", "state": state}
                if state == run_table.RUNNING and not cancelled and self._n3_eligible(snap):
                    if await self._store.enter_decision(run_id, {}, revert=True,
                                                        expect_rev=snap["rev"]):
                        return {"outcome": "reverted"}
                    continue
                status = await self._settle_once(snap, cancelled=cancelled)
                return {"outcome": "closed", "status": status} if status else {"outcome": "left"}
            except run_table.StaleSnapshot:
                logger.warning("run %s changed since it was judged; left as it is, judging "
                               "again (attempt %d)", run_id, attempt + 1)
        return {"outcome": "contended"}

    async def settle_dead_run(self, run: dict[str, Any], *, cancelled: bool = False) -> str | None:
        """DEC-072's R3 terminal verdict: close a run nothing executes. The one place that
        decides, for start-up recovery, a cancel and a same-key replay alike.

        * a node of the group not final: close the nodes first (P0-3's ``_closeout``), then
          judge; a node this process supervises, or another live backend's, leaves the run
          open (returns None);
        * all nodes final: the verdict of the nodes and the manifest ``<base>/.run/run.json``
          (``recovered_tab_verdict``, L3 §2.3); an interrupted run is INTERRUPTED,
          ``BACKEND_CRASH``;
        * no node: the plan snapshot. 0 steps → COMPLETED; every step reused → COMPLETED when
          each source manifest exists and is valid, else FAILED; an unreadable plan → FAILED;
          otherwise the run never started: INTERRUPTED.

        ``cancelled``: the entry is a cancel (DEC-072 supplement): a COMPLETED verdict stays,
        any other becomes CANCELLED, the reason keeping the evidence.
        DEC-102: the verdict is written against the ``rev`` of the snapshot it was judged on
        (``run`` when it carries one, else a snapshot taken here before anything is awaited), compared
        inside the write's transaction; a run that changed since writes nothing and gives None.
        Returns the status booked, or None when the run was left as it is."""
        from topdown_agent.runtime import run_table

        snap = run if run.get("rev") is not None else (
            await self._store.snapshot_run(run["run_id"]) or run)
        if snap.get("state") == run_table.NEEDS_DECISION and not cancelled:
            return None             # waiting for a decision is nobody's orphan
        try:
            return await self._settle_once(snap, cancelled=cancelled)
        except run_table.StaleSnapshot:
            return None

    async def _settle_once(self, run: dict[str, Any], *, cancelled: bool = False) -> str | None:
        """One attempt of :meth:`settle_dead_run` on ``run`` (a snapshot); raises
        :class:`run_table.StaleSnapshot` when the run changed since."""
        from topdown_agent.runtime import provenance, run_records, run_table
        from topdown_agent.runtime.tab_summary import recovered_tab_verdict

        group = run["job_group_id"]
        busy = self._starting | set(self._active_handles)
        nodes = await self._store.list_nodes_by_job_group(group) if group else []
        if any(n.node_id in busy for n in nodes):
            return None
        for n in nodes:
            if n.status not in (TERMINAL_STATES | {"DRAFT"}):
                await self._closeout(n, source="startup")
        nodes = await self._store.list_nodes_by_job_group(group) if group else []
        if any(n.node_id in busy or n.status not in (TERMINAL_STATES | {"DRAFT"}) for n in nodes):
            return None
        base = next((Path(n.output_dir).parent for n in nodes if n.output_dir), None)
        anc = (await self._trusted_anchor(nodes[0].root_id if nodes else None, base)) if base is not None else None
        # A step can have finished in the database while the workflow runner
        # died before writing it into run.json: settle every finished node
        # of the group first (idempotent), so its slot is not read as unstarted.
        # A second pass (P3-A4) re-runs a label under a new node: only the newest node of a label
        # is the label's state (N4); an older one is superseded and is neither re-entered into the
        # manifest nor allowed to stay there beside its replacement.
        newest: dict[str, str] = {}
        for n in nodes:                                   # oldest first: the last one wins
            lb = (n.metadata or {}).get("workflow_step_id")
            if isinstance(lb, str) and lb:
                newest[lb] = n.node_id
        superseded = {n.node_id for n in nodes
                      if (lb := (n.metadata or {}).get("workflow_step_id"))
                      and newest.get(lb) != n.node_id}
        from topdown_agent.service import beneath_io
        for n in nodes:
            label = (n.metadata or {}).get("workflow_step_id")
            if n.node_id in superseded:
                continue
            if base is not None and n.output_dir and label and n.status in TERMINAL_STATES:
                await asyncio.to_thread(
                    beneath_io.call_with_anchor, anc, run_records.settle_manifest_step, base, group,
                    {"step_id": label, "tool": n.tool, "status": n.status,
                     "node_id": n.node_id, "output_dir": n.output_dir},
                    superseded)
        manifest = None
        damaged = ""
        if base is not None:
            try:
                raw = beneath_io.call_with_anchor(anc, beneath_io.read_text, base, f"{run_records.RUN_SUBDIR}/run.json")
            except OSError:
                raw = None                       # no manifest: the run never wrote one
            if raw is not None:
                try:
                    manifest = json.loads(raw)
                except ValueError:
                    damaged = "run.json 无法解析"
                else:
                    if not isinstance(manifest, dict) or not isinstance(
                            manifest.get("steps", []), list):
                        damaged = "run.json 结构不对"
            if damaged or manifest is None or manifest.get("job_group_id") != group:
                manifest = None
        steps: list[dict[str, Any]] | None = []
        reason: str | None = None
        if damaged:
            # The plan cannot be read, so which steps ran cannot be told: say that,
            # not "all finished" (a missing manifest would read as that).
            status, reason, steps = "FAILED", f"运行记录损坏（{damaged}）", None
        elif nodes:
            status, steps = recovered_tab_verdict(
                manifest, {n.node_id: (n.status, n.error_code) for n in nodes})
        else:
            status, reason = await self._no_node_verdict(run)
        if cancelled and status != "COMPLETED":
            status = "CANCELLED"
        if self.pipeline_tables.registered(run):
            return None         # this process took the run over meanwhile: its end is not ours
        if manifest is not None and base is not None and not manifest.get("finished_at"):
            manifest["steps"] = steps
            manifest["finished_at"] = _utcnow()
            if status != "COMPLETED":
                manifest["interrupted"] = reason or status
            await asyncio.to_thread(beneath_io.call_with_anchor, anc, run_records.write_run_manifest, base, manifest)
            await asyncio.to_thread(beneath_io.call_with_anchor, anc, provenance.write_crate, base)
        step_errors = {
            e["step_id"]: {"tool": e.get("tool"), "status": e.get("status"), "error": e["error"]}
            for e in ((manifest or {}).get("steps") or ())
            if isinstance(e, dict) and e.get("step_id") and not e.get("node_id")
            and e.get("error") and e.get("status") in ("SUBMIT_FAILED", "SKIPPED")}
        if self.pipeline_tables.registered(run):
            return None         # re-checked at the write itself (the manifest writes awaited)
        if await self._store.finish_run(
                run["run_id"], aggregate_status=status, reason=reason,
                error_code=run_table.BACKEND_CRASH if status == run_table.INTERRUPTED else None,
                step_errors=step_errors or None,
                release_key=not nodes and status in ("FAILED", "CANCELLED"),
                expect_rev=run.get("rev")):
            logger.warning("run %s closed (no executor): %s (%s)",
                           run["run_id"], status, reason or "all steps had completed")
            return status
        return None

    async def _no_node_verdict(self, run: dict[str, Any]) -> tuple[str, str | None]:
        """R3 with no node of its own group: what the plan snapshot says (DEC-072)."""
        from topdown_agent.runtime import run_table
        if run.get("kind", "workflow") != "workflow":
            if run.get("state") == run_table.CANCEL_REQUESTED:
                return "CANCELLED", run.get("cancel_reason") or "已取消"
            return run_table.INTERRUPTED, None
        plan = await self._store.get_run_plan(run["run_id"])
        steps = plan.get("steps")
        if not isinstance(steps, list):
            return "FAILED", "未启动：没有可读的计划快照"
        if not steps:
            return "COMPLETED", None
        reused = plan.get("reused")
        reused = reused if isinstance(reused, dict) else {}
        ids = [s.get("step_id") if isinstance(s, dict) else None for s in steps]
        if all(i is not None and i in reused for i in ids):
            for step_id in ids:
                if not await self._reuse_source_valid(reused[step_id]):
                    return "FAILED", f"复用的步骤 {step_id} 的来源运行记录缺失或无效"
            return "COMPLETED", None
        # recorded, never started, and its runner is gone: it can still run (L3 §2.3, rule 4)
        return run_table.INTERRUPTED, None

    async def _reuse_source_valid(self, prior: Any) -> bool:
        """A reused step's source: its node is COMPLETED, and the manifest of the group that
        ran it exists, parses, and lists that node as done."""
        from topdown_agent.runtime import run_records
        node_id = prior.get("node_id") if isinstance(prior, dict) else None
        node = await self._store.get_node(str(node_id)) if node_id else None
        if node is None or node.status != "COMPLETED" or not node.output_dir:
            return False
        from topdown_agent.runtime import integrity_marks
        if await integrity_marks.reuse_refusal(self._store, node):
            return False        # P5-S2: its products were rewritten, or cannot be confirmed
        try:
            from topdown_agent.service import beneath_io
            anc = await self._trusted_anchor(node.root_id, node.output_dir)
            raw = await asyncio.to_thread(
                beneath_io.call_with_anchor, anc,
                beneath_io.read_text, Path(node.output_dir).parent, f"{run_records.RUN_SUBDIR}/run.json",
            )
            manifest = json.loads(raw)
        except (OSError, ValueError):
            return False
        entries = manifest.get("steps") if isinstance(manifest, dict) else None
        return isinstance(entries, list) and any(
            isinstance(e, dict) and e.get("node_id") == node_id
            and e.get("status") in ("COMPLETED", "REUSED") for e in entries)

    # ── JSON sidecar ─────────────────────────────────────────────────────────

    async def export_node_fact_json(self, node_id: str) -> str | None:
        node = await self._store.get_node(node_id)
        if node is None:
            return None

        # Co-locate the sidecar with the node's per-thread output_dir (DB holds
        # an absolute path). Fall back to the deployment-level workspace root
        # when output_dir is unavailable (legacy / bootstrap nodes).
        from topdown_agent.service import beneath_io

        if node.output_dir:
            sidecar_dir = Path(node.output_dir)
        else:
            safe_node_id = Path(node_id).name  # strip any path separators
            sidecar_dir = self._workspace_root / layout.PRODUCT_RUNS_DIR / safe_node_id
        anc = await self._trusted_anchor(node.root_id, sidecar_dir)
        await asyncio.to_thread(beneath_io.call_with_anchor, anc, beneath_io.ensure_root_dir, sidecar_dir)
        sidecar_path = sidecar_dir / ".node_fact.json"

        data: dict[str, Any] = {
            "node_id": node.node_id, "root_id": node.root_id, "parent_node_id": node.parent_node_id,
            "job_group_id": node.job_group_id, "tool": node.tool, "run_id": node.run_id, "status": node.status,
            "submitted_at": node.submitted_at, "started_at": node.started_at, "finished_at": node.finished_at,
            "duration_seconds": node.duration_seconds, "output_dir": node.output_dir,
            "output_files": node.output_files, "params": node.params, "params_fingerprint": node.params_fingerprint,
            "inputs": [{"path": s.path, "input_type": s.input_type.value, "name": s.name,
                        "source_node_id": s.source_node_id, "source_output_name": s.source_output_name,
                        "format": s.format, "is_required": s.is_required} for s in node.inputs],
            "error_code": node.error_code, "error_message": node.error_message, "cancel_reason": node.cancel_reason,
            "exit_code": node.exit_code, "warnings": node.warnings,
            "log_file": node.log_file, "frozen_at": node.frozen_at,
        }
        await asyncio.to_thread(
            beneath_io.call_with_anchor, anc, beneath_io.write_text_atomic,
            sidecar_dir, ".node_fact.json", json.dumps(data, indent=2, ensure_ascii=True),
        )
        return str(sidecar_path)

    # ── Private ──────────────────────────────────────────────────────────────

    async def _trusted_anchor(
        self, root_id: str | None = None, target: str | Path | None = None,
    ) -> str | Path | None:
        import os

        from topdown_agent.repos import threads
        from topdown_agent.service import beneath_io

        cands: list[Path] = []
        tid = (await self._store.get_root_thread(root_id)
               if root_id and callable(getattr(self._store, "get_root_thread", None)) else None)
        if callable(getattr(self._store, "read", None)):
            async with self._store.read() as conn:
                if tid and (rec := await threads.get_thread(conn, tid)) and rec.workspace_root:
                    cands.append(Path(rec.workspace_root))
                elif target is not None:
                    cands.extend(Path(w) for w in (await threads.workspaces(conn)).values() if w)
        if (ws_p := Path(ws_attr) if (ws_attr := getattr(self, "_workspace_root", None)) is not None else None):
            cands.append(ws_p) if ws_p not in cands else None
        if not cands or target is None:
            return beneath_io.pick_anchor(cands[0], ws_attr) if cands else None
        m = beneath_io._best_anchor_match(abs_t := os.path.abspath(str(target)), tuple(cands))
        pool = [ws_p, *cands] if ws_p else cands
        return ws_attr if m is None else next(
            (c for c in pool if beneath_io._best_anchor_match(abs_t, (c,)) == m), ws_attr)

    async def _read_closeout_result(
        self, node: NodeFact, exec_run_id: str | None, token: str | None,
    ) -> tuple[str, dict[str, Any] | None, str]:
        if not node.output_dir:
            return "missing", None, "the node has no output directory"
        from topdown_agent.runtime import run_records
        from topdown_agent.service import beneath_io
        anc = await self._trusted_anchor(node.root_id, node.output_dir)
        return await asyncio.to_thread(
            beneath_io.call_with_anchor, anc, run_records.read_result_record, node.output_dir, exec_run_id, token)

    async def _write_final_records(self, node: NodeFact) -> None:
        if not node.output_dir:
            return
        from topdown_agent.service import beneath_io
        anc = await self._trusted_anchor(node.root_id, node.output_dir)
        await asyncio.to_thread(
            beneath_io.call_with_anchor, anc, beneath_io.write_final_records, node.output_dir,
            (node.metadata or {}).get("execution"),
            {"status": node.status, "tool": node.tool, "node_id": node.node_id,
             "started_at": node.started_at, "finished_at": node.finished_at,
             "duration_seconds": node.duration_seconds, "exit_code": node.exit_code,
             "error_code": node.error_code, "error_message": node.error_message},
        )

    def _finalizer(self, handle: Any):
        """The watcher's completion callback for one run: it finishes the node
        only while the node is still *this* run's (``WHERE node_id = ? AND
        run_id = ?``), so a late callback of an earlier run cannot close a newer
        one (B6)."""
        run_id = handle.run_id

        async def _finish(node_id: str, result: ToolResult) -> None:
            await self._finalize_node(node_id, result, expected_run_id=run_id)

        return _finish

    async def _abort_started(
        self, node_id: str, tool: ToolName, output_dir: str, params: dict[str, Any],
        handle: Any, exc: BaseException, run_row: NodeRun,
    ) -> None:
        """``service.submit`` started the run but recording it failed (say, a
        locked database): nothing watches it and nothing is registered, so it must
        not be left running. Cancel it and wait for its process to end — by its
        identity if it will not — then finish the node as a failed submit
        (DEC-012c §5: the run did start, so the process must go)."""
        logger.error("run of %s started but could not be recorded: %s", node_id, exc)
        try:
            handle.cancel()
            await asyncio.wait_for(handle.wait(), timeout=30)
        except Exception:  # noqa: BLE001
            logger.warning("run of %s did not stop after cancel", node_id)
        identity = getattr(handle, "identity", None)
        if identity and await supervision.is_alive(identity):
            logger.warning("run of %s still alive: ended by identity: %s", node_id,
                           await supervision.terminate_residual(identity))
        try:
            await self._mark_submit_failed(node_id, tool, output_dir, params, exc)
            run_row.status = _cut_status(exc)
            run_row.finished_at = _utcnow()
            run_row.error_code = "SUBMIT_FAILED"
            run_row.error_message = str(exc)
            await self._store.update_node_run(run_row)
            await self._store.delete_active_run(node_id)
            # The runner's heartbeat left status.json at RUNNING: write the end
            # state too, or an agent reading .run/ with bash sees a run in progress.
            failed = await self._store.get_node(node_id)
            if failed is not None:
                await self._write_final_records(failed)
        except Exception:  # noqa: BLE001 — the startup close-out finishes what is left
            logger.exception("could not finish %s after a failed registration", node_id)

    async def _register_run(self, node_id: str, handle: Any, node_run_id: str) -> None:
        """Record the running node in ``active_runs`` — the execution run id
        (``handle.run_id``), the NodeRun's id, this backend as owner — and have
        the process identity written there when the run reports it started."""
        pid, ctime = supervision.self_owner()
        token = getattr(handle, "receipt_token", None)
        await self._store.upsert_active_run(
            node_id, handle.run_id, node_run_id=node_run_id, owner_pid=pid, owner_ctime=ctime,
            **({"receipt_token": token} if token else {}))
        gate = getattr(handle, "receipt_gate", None)
        if gate is not None:
            gate.set()      # the token is committed: the runner may start the tool now (X9)
        listen = getattr(handle, "on_identity", None)
        if listen is None:
            return
        run_id = handle.run_id

        def _record(identity: dict[str, Any]) -> None:
            task = track(asyncio.ensure_future(
                self._store.set_active_run_identity(node_id, run_id, identity)))
            self._background.add(task)

            def _done(t: asyncio.Task[Any]) -> None:
                self._background.discard(t)
                if not t.cancelled() and t.exception() is not None:
                    logger.error("recording the process identity of %s failed: %s",
                                 node_id, t.exception())

            task.add_done_callback(_done)

        listen(_record)

    async def _finalize_node(
        self,
        node_id: str,
        result: ToolResult,
        *,
        expected_run_id: str | None = None,
        source: str = "live",
        process_gone: bool = True,
    ) -> bool:
        """Finish a node: its state and the latest NodeRun row in one
        transaction; then the files, which are
        idempotent and replayable. Returns False when nothing was finished (a
        stale callback, or the node was already closed by another writer).

        ``source`` is ``"live"`` for the watcher; a close-out passes its own and
        then also settles the workflow manifest (no workflow runner is left to)
        and submits no downstream draft (a restart must not start new work).
        ``process_gone``: the run's process is known to be gone, so its
        registration row can go; otherwise the row stays for the monitor.
        """
        self._starting.add(node_id)
        try:
            node_pre = await self._store.get_node(node_id)
            try:
                applied = await self._store.finalize_node(
                    node_id, result, expected_run_id=expected_run_id,
                    mirror_run=True, keep_active_run=True)
            except FrozenNodeError:
                applied = False
            if not applied:
                if expected_run_id is None or (node_pre is not None and node_pre.run_id == expected_run_id):
                    await self._cleanup_handle(node_id)
                return False

            # P5-S2: a run that found its inputs changed marks the upstream nodes behind
            # them (and their readers). Idempotent, so a replayed close-out may do it again.
            if node_pre is not None:
                try:
                    from topdown_agent.runtime import integrity_marks
                    await integrity_marks.apply(self._store, node_pre, result)
                except Exception:  # noqa: BLE001 — the node is finished either way
                    logger.exception("integrity marks not written for %s", node_id)

            # The files. The database already says the node is finished; if the
            # process dies from here on, the row kept in active_runs makes the
            # next start do this again.
            node = await self._store.get_node(node_id)
            if node is not None and node.output_dir:
                await self._book_files(node, settle=(source != "live"))
            if process_gone:
                await self._store.delete_active_run(node_id, expected_run_id)

            # Auto-advance draft chains: when a node completes, submit any
            # DRAFT children whose ancestors are all non-DRAFT. This is how
            # pipelines created via PipelineCreateDialog roll forward —
            # _submit_chain only kicks off the head and relies on this hook
            # for each subsequent step. Non-COMPLETED terminals (FAILED /
            # CANCELLED) intentionally do NOT cascade so the chain stops on
            # error. A close-out after a restart does not cascade either.
            if node is not None and node.status == "COMPLETED" and source == "live":
                try:
                    await self._advance_draft_children(node_id)
                except Exception:
                    logger.exception("draft auto-advance failed for %s", node_id)
            await self._cleanup_handle(node_id)
            return True
        finally:
            self._starting.discard(node_id)

    async def _book_files(self, node: NodeFact, *, settle: bool) -> None:
        """Mirror a finished node into ``<node_dir>/.run/`` (design §10.1), its
        RO-Crate, and — after a restart, when no workflow runner is left to — its
        step in the workflow manifest. Every part is a rewrite of the same
        content, so it can be repeated (DEC-012c §6)."""
        from topdown_agent.runtime import run_records
        from topdown_agent.service import beneath_io
        await self._write_final_records(node)
        anc = await self._trusted_anchor(node.root_id, node.output_dir) if node.output_dir else None
        # A node outside any workflow carries its own RO-Crate (design §10.5);
        # a workflow's crate is written by dag_runner when it ends.
        if not node.job_group_id:
            from topdown_agent.runtime import provenance
            await asyncio.to_thread(beneath_io.call_with_anchor, anc, provenance.write_node_crate, node.output_dir)
        label = (node.metadata or {}).get("workflow_step_id")
        if settle and node.job_group_id and label:
            await asyncio.to_thread(
                beneath_io.call_with_anchor, anc, run_records.settle_manifest_step,
                Path(node.output_dir).parent, node.job_group_id,
                {"step_id": label, "tool": node.tool, "status": node.status,
                 "node_id": node.node_id, "output_dir": node.output_dir})

    async def _advance_draft_children(self, parent_node_id: str) -> None:
        """Submit any DRAFT child of *parent_node_id* whose ancestors are
        all non-DRAFT. Called from _finalize_node after a COMPLETED
        transition. Failures on individual children are logged and
        swallowed — partial auto-advance is better than aborting the
        whole chain because one sibling was invalid.
        """
        children = await self._store.list_children(parent_node_id)
        for child in children:
            if child.status != "DRAFT":
                continue
            ancestors = await self._store.list_ancestors(child.node_id)
            if any(a.status == "DRAFT" for a in ancestors):
                # Still waiting on another upstream branch — don't submit.
                continue
            try:
                await self.submit_from_draft(child.node_id)
            except Exception:
                logger.exception(
                    "auto-advance failed to submit draft %s", child.node_id,
                )

    async def _on_watcher_error(self, node_id: str, exc: Exception) -> None:
        """The watcher failed. Two cases (DEC-012c §5): the run never started —
        failed, with the real reason; or it started and nothing supervises it
        now — the common close-out: end it, then its result record, else LOST."""
        logger.error("watcher error for node %s: %s", node_id, exc)
        try:
            node = await self._store.get_node(node_id)
            if node is not None and node.status not in TERMINAL_STATES:
                async with self._lock:
                    handle = self._active_handles.get(node_id)
                await self._closeout(node, source="watcher_error", handle=handle, error=exc)
        finally:
            await self._cleanup_handle(node_id)

    async def _mark_submit_failed(
        self,
        node_id: str,
        tool: ToolName,
        output_dir: str,
        params: dict[str, Any],
        exc: BaseException,
    ) -> None:
        now = _utcnow()
        # A cancel is not a failure: the node ends CANCELLED (the run's summary
        # then follows tab_summary: CANCELLED unless a step had failed before).
        # The backend's stop is no cancel: the node is FAILED, code INTERRUPTED (L3 §2.2).
        cancelled = isinstance(exc, asyncio.CancelledError) and not task_lifecycle.shutting_down()
        interrupted = isinstance(exc, asyncio.CancelledError) and not cancelled
        fake = ToolResult(
            tool=tool,
            run_id=f"failed-{node_id}",
            status="cancelled" if cancelled else "failed",
            output_dir=output_dir,
            output_files=(),
            params_used=params,
            exit_code=None,
            started_at=now,
            finished_at=now,
            duration_seconds=0.0,
            error_code=(None if cancelled else "INTERRUPTED" if interrupted
                        else "SUBMIT_FAILED"),
            error_message="后端停止，运行中断" if interrupted else str(exc),
        )
        try:
            await self._store.finalize_node(node_id, fake)
        except FrozenNodeError:
            pass

    async def _await_node(self, node_id: str) -> NodeFact:
        async with self._lock:
            task = self._watchers.get(node_id)

        if task is not None:
            # Shielded: cancelling the run that waits here (cancel_group) must
            # not cancel the node's own watcher, which finalises the node.
            await asyncio.shield(task)

        node = await self._store.get_node(node_id)
        if node is None:
            raise KeyError(f"node not found after wait: {node_id}")
        return node

    async def _cleanup_handle(self, node_id: str) -> None:
        async with self._lock:
            self._active_handles.pop(node_id, None)
            self._watchers.pop(node_id, None)


def _primary_input_path(input_specs: list[InputSpec]) -> str:
    primary = next((s for s in input_specs if s.input_type == InputType.PRIMARY), None)
    return primary.path if primary is not None else ""


__all__ = ["JobManager", "JobView", "PipelineTables"]
