from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from contextlib import asynccontextmanager
from typing import Any

from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.db.connection import Database
from topdown_agent.repos import graph_docs, lineage, lineage_queries, node_runs
from topdown_agent.repos._json import dump_json, load_json
from topdown_agent.repos.threads import realpaths
from topdown_agent.runtime import deletion_gate, run_table, task_lifecycle, thread_events
from topdown_agent.runtime.models import (
    VALID_PARENT_STATES,
    NodeFact,
    NodeLineageError,
    NodeRun,
    NodeStatus,
    compute_params_fingerprint,
)
from topdown_agent.service import ToolResult

logger = logging.getLogger(__name__)


class JobStore:
    """Delegate repository operations on the Database shared with ThreadStore."""

    def __init__(self, database: Database) -> None:
        self._database = database
        self._db_path_override: str | None = None

    @property
    def _db_path(self) -> str:
        return self._db_path_override if self._db_path_override is not None else str(self._database.db_path)

    @_db_path.setter
    def _db_path(self, value: str) -> None:
        self._db_path_override = value

    @property
    def database(self) -> Database:
        """The state database this store reads and writes."""
        return self._database

    async def __aenter__(self) -> JobStore:
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the shared state database connection."""
        await self._database.close()

    async def initialize(self) -> None:
        """Open the state database (bootstrap checks, empty-database creation)."""
        await ensure_open(self._database)

    async def ensure_dataset_node(
        self, file_path: str, thread_id: str | None,
        *,
        kind: str | None = None,
        extra_paths: list[str] | None = None,
        return_created: bool = False,
    ) -> str | tuple[str, bool]:
        """Return the DATASET node_id for *file_path* scoped to *thread_id*;
        create one if none yet exists.

        DATASET nodes are frozen-at-creation references to user-provided input
        files. They carry no tool/params/execution — they exist purely to
        serve as the lineage root that downstream tool nodes can reference
        via ``parent_node_id``.

        When ``kind`` is provided, the node's metadata records
        ``dataset_kind`` and ``producing_tool`` per
        :data:`DATASET_KIND_SPEC`. The frontend reads these to drive
        ``allowedChildTools`` directly — e.g. a ``deconv_result`` DATASET
        only offers compatible downstream search engines regardless of its primary file's extension.
        Legacy callers (``ensure_dataset_node(path, thread_id)``) get
        ``dataset_kind`` inferred from the path's extension via
        :func:`infer_dataset_kind_from_path`.

        ``extra_paths`` adds sibling files to the DATASET's ``output_files``
        list (e.g. the ``.feature`` companion to an ``.msalign`` primary).
        ``file_path`` remains the canonical ``root_input_path``.

        Idempotent per (file_path, thread_id): calling twice returns the same
        node_id. Safe from concurrent callers — if a race inserts a sibling
        node between our lookup and insert, we re-query and return the winner.
        """
        import uuid

        effective_kind, producing_tool, extra_paths = lineage_queries.dataset_details(file_path, kind, extra_paths)
        existing = await self.get_dataset_node_by_path(
            file_path, thread_id, kind=effective_kind,
        )
        if existing is not None:
            return (existing.node_id, False) if return_created else existing.node_id

        node_id = str(uuid.uuid4())
        root_id = node_id
        await self.ensure_lineage_root(
            root_id=root_id,
            root_input_path=file_path,
            thread_id=thread_id,
        )

        node = lineage_queries.build_dataset_node(node_id, file_path, effective_kind, producing_tool, extra_paths)
        try:
            await self.insert_node(node)
        except Exception:
            recheck = await self.get_dataset_node_by_path(
                file_path, thread_id, kind=effective_kind,
            )
            if recheck is not None:
                return (recheck.node_id, False) if return_created else recheck.node_id
            raise
        return (node_id, True) if return_created else node_id

    async def get_dataset_node_by_path(
        self, file_path: str, thread_id: str | None,
        *,
        kind: str | None = None,
    ) -> NodeFact | None:
        """Return the DATASET node for *file_path* scoped to *thread_id*.

        Dedup tuple is ``(root_input_path, thread_id, dataset_kind)``:
        the same file path can legitimately back multiple DATASETs in
        the same thread when registered under different kinds (e.g.
        ``demo.pbf`` as ``pbfgen_result`` vs. ``promex_result`` with a
        sibling ``.ms1ft``). When ``kind`` is omitted the lookup matches
        any kind — used by legacy callers (agent auto-mint, tests)
        that don't track kind. Returns None if no match.
        """
        reals = await realpaths([file_path])
        async with self.read() as db:
            nodes = await lineage_queries.get_dataset_node_by_path(db, file_path, thread_id, kind, reals)
        return nodes[0] if nodes else None

    async def get_root_thread(self, root_id: str) -> str | None:
        """The conversation a lineage root belongs to (None: unattributed or unknown)."""
        async with self.read() as db:
            row = await lineage_queries.get_root_thread_row(db, root_id)
        return row[0] if row and row[0] else None

    async def ensure_lineage_root(
        self, root_id: str, root_input_path: str, thread_id: str | None = None,
    ) -> None:
        """Create the lineage root ``root_id`` of ``thread_id`` for the input at ``root_input_path``.

        Raises:
            WorkspaceNotSelectedError: The thread has no workspace.
        """
        reals = await realpaths([root_input_path])
        async with self.transaction() as db:
            await lineage.ensure_lineage_root(db, root_id, root_input_path, thread_id, reals)


    async def list_root_generations_by_thread(
        self, thread_id: str,
    ) -> list[tuple[str, str, int]]:
        """Return [(root_id, input path, tree_generation)] for a thread."""
        async with self.read() as db:
            return await lineage_queries.list_root_generations_by_thread(db, thread_id)

    async def count_nodes_by_thread(self, thread_id: str) -> int:
        """Return the total node count across all lineage roots of a thread."""
        async with self.read() as db:
            return await lineage_queries.count_nodes_by_thread(db, thread_id)

    async def insert_node(self, node: NodeFact) -> None:
        prepared = await lineage.prepare_node_insert(node)
        async with self.transaction() as db:
            await lineage.insert_node(db, node, prepared)

    async def set_node_queued(self, node_id: str, queued: bool) -> None:
        """Set or clear ``metadata.queued`` (a PENDING step waiting for room on the host)."""
        async with self.transaction() as db:
            await lineage.set_node_queued(db, node_id, queued)

    async def mark_integrity(self, invalidated: dict[str, dict[str, Any]],
                             stale: dict[str, list[dict[str, Any]]]) -> None:
        """Record invalidated products and merge stale reasons by code and run."""
        if not invalidated and not stale:
            return
        async with self.transaction() as db:
            await lineage.mark_integrity(db, invalidated, stale)

    async def clear_integrity_marks(self, node_id: str, codes: frozenset[str]) -> None:
        """Drop the integrity reasons ``codes`` from a node's stale_reasons (its products were verified)."""
        async with self.transaction() as db:
            await lineage.clear_integrity_marks(db, node_id, codes)

    async def list_thread_nodes_of(self, node_id: str) -> list[NodeFact]:
        """Every node of the thread ``node_id`` belongs to (by its lineage root); [] when unknown."""
        async with self.read() as db:
            return await lineage_queries.list_thread_nodes_of(db, node_id)

    async def set_reuse_drift_marks(self, marks: dict[str, list[dict] | None]) -> None:
        """The ``metadata.stale_reasons`` of each reused node — the reasons its latest
        reuse found it made with other settings (with the run that found them), or cleared
        (None) when that latest reuse found none."""
        if not marks:
            return
        async with self.transaction() as db:
            await lineage.set_reuse_drift_marks(db, marks)

    async def update_node_running(
        self,
        node_id: str,
        run_id: str,
        started_at: str | None = None,
        log_file: str | None = None,
    ) -> None:
        reals = await realpaths([log_file])
        async with self.transaction() as db:
            await lineage.update_node_running(db, node_id, run_id, started_at, log_file, reals)

    async def update_node_cancel_requested(
        self,
        node_id: str,
        cancel_reason: str | None,
    ) -> None:
        async with self.transaction() as db:
            await lineage.update_node_cancel_requested(db, node_id, cancel_reason)

    async def finalize_node(
        self,
        node_id: str,
        result: ToolResult,
        *,
        expected_run_id: str | None = None,
        mirror_run: bool = False,
        keep_active_run: bool = False,
    ) -> bool:
        """Freeze the node with ``result``. Returns False, writing nothing, when
        ``expected_run_id`` is given and is no longer the node's execution run
        (a stale callback of an earlier run must not close a newer one:
        ``WHERE node_id = ? AND run_id = ?``).

        With ``mirror_run`` the node's latest ``node_runs`` row is brought
        to the same state in this one transaction. ``keep_active_run`` leaves the ``active_runs`` row for the
        caller to delete once the files are booked and the process is known gone.
        """
        prepared = await lineage.prepare_finalization(result)
        async with self.transaction() as db:
            thread_id = await lineage.finalize_node(db, node_id, prepared, expected_run_id)
            if thread_id is None:
                return False
            if mirror_run:
                await node_runs.mirror_latest_run(db, thread_id, node_id, result, prepared.reals)
            if not keep_active_run:
                await node_runs.delete_active_run(db, node_id)
            await lineage.bump_tree_generation_for_node(db, node_id)
        return True


    async def get_node(self, node_id: str) -> NodeFact | None:
        async with self.read() as db:
            return await lineage_queries.get_node(db, node_id)

    async def list_children(self, node_id: str) -> list[NodeFact]:
        async with self.read() as db:
            return await lineage_queries.list_children(db, node_id)

    async def list_ancestors(self, node_id: str) -> list[NodeFact]:
        async with self.read() as db:
            return await lineage_queries.list_ancestors(db, node_id)

    async def list_recent_nodes(self) -> list[NodeFact]:
        """The 200 most recently submitted nodes (newest first) — not every node."""
        async with self.read() as db:
            return await lineage_queries.list_recent_nodes(db)

    async def list_non_terminal_nodes(self) -> list[NodeFact]:
        async with self.read() as db:
            return await lineage_queries.list_non_terminal_nodes(db)

    async def list_thread_unfinished_nodes(self, thread_id: str) -> list[NodeFact]:
        """Every node of ``thread_id`` that is not at rest: pending, running or
        cancel-requested (session deletion has to stop or account for each of
        them; DRAFT and terminal nodes have no process)."""
        async with self.read() as db:
            return await lineage_queries.list_thread_unfinished_nodes(db, thread_id)

    async def list_nodes_by_root(self, root_id: str) -> list[NodeFact]:
        async with self.read() as db:
            return await lineage_queries.list_nodes_by_root(db, root_id)

    async def list_nodes_by_job_group(self, job_group_id: str) -> list[NodeFact]:
        async with self.read() as db:
            return await lineage_queries.list_nodes_by_job_group(db, job_group_id)

    async def list_toolpack_review_nodes(self, job_group_id: str, tools: list[str], limit: int) -> list[NodeFact]:
        """The bounded workflow-node view used for completion-review evidence."""
        names = tuple(dict.fromkeys(tools))[:16]
        count = max(0, min(int(limit), 513))
        if not names or not count:
            return []
        async with self.read() as db:
            return await lineage_queries.list_toolpack_review_nodes(db, job_group_id, names, count)

    @property
    def db_path(self) -> str:
        return self._db_path

    async def get_node_identity(self, node_id: str) -> dict[str, Any] | None:
        """A node's step identity; None for a node that has none (unknown)."""
        async with self.read() as db:
            row = await lineage_queries.get_node_identity_row(db, node_id)
        return load_json(row[0], None) if row and row[0] else None

    async def list_active_runs(
        self, thread_id: str, tool: str, params_fingerprint: str | None,
    ) -> list[NodeFact]:
        """A thread's runs of ``tool`` with these parameters still under way —
        an identical step elsewhere can wait for one instead of starting its own."""
        async with self.read() as db:
            return await lineage_queries.list_active_runs(db, thread_id, tool, params_fingerprint)

    async def thread_has_active_jobs(self, thread_id: str, *, unresolved: bool = False) -> bool:
        """Whether any tool run of ``thread_id`` is still pending or running. ``unresolved``
        also counts every run not final: in flight before its first node, waiting for a
        decision, or interrupted and neither resumed nor given up (L3 §2.2)."""
        async with self.read() as db:
            return await lineage_queries.thread_has_active_jobs(db, thread_id, unresolved=unresolved)

    async def thread_job_activity(self) -> dict[str, dict]:
        """Every thread's tool runs in one query, for the sidebar's activity
        badges: ``{thread_id: {"running": n, "finished_at": ts | None,
        "last_status": status of the most recently finished run | None}}``."""
        async with self.read() as db:
            rows = await lineage_queries.thread_job_activity_rows(db)
        return {
            str(tid): {
                "running": int(running or 0),
                "finished_at": finished,
                "last_status": status if finished else None,
            }
            for tid, running, finished, status in rows
        }

    async def list_completed_runs(
        self, thread_id: str, tool: str, params_fingerprint: str | None,
    ) -> list[NodeFact]:
        """A thread's completed runs of ``tool`` with these parameters (any, when
        ``params_fingerprint`` is None: the step identity decides), newest
        first — the candidates a workflow may reuse instead of running again."""
        async with self.read() as db:
            return await lineage_queries.list_completed_runs(db, thread_id, tool, params_fingerprint)

    async def list_latest_nodes_by_tab(
        self,
        *,
        thread_id: str,
        tab_id: str,
        panel: str,
    ) -> list[NodeFact]:
        """Return the newest execution node for each canvas workflow step.

        A node belongs to ``tab_id`` through either of two links, and we
        UNION them because different submission paths populate different ones:

        * **job_group** — a one-shot DAG run records ``(tab_id, job_group_id)``
          on its ``runs`` row; its nodes carry ``job_group_id`` but, in
          practice, almost never ``metadata.tab_id``. This is the dominant
          path and was missed entirely before — the canvas showed no status.
        * **metadata.tab_id** — single-step repair / re-runs (``job_group_id``
          NULL) tag the node directly so a fresh run of one failed step still
          supersedes the original on the canvas.

        Ranking is per ``workflow_step_id`` (newest ``submitted_at`` wins), so
        a repair node correctly overrides the original one-shot node.
        """
        async with self.read() as db:
            return await lineage_queries.list_latest_nodes_by_tab(db, thread_id=thread_id, tab_id=tab_id, panel=panel)

    async def list_nodes_by_tab_step(
        self,
        *,
        thread_id: str,
        tab_id: str,
        panel: str,
        step_id: str,
        shards: bool = False,
        limit: int = 50,
        offset: int = 0,
        cursor: str | None = None,
    ) -> list[NodeFact] | tuple[list[NodeFact], int, str | None]:
        """Exact-key legacy history, or a bounded page across a step's shards.

        Shard keys use the canvas convention ``step_id[shard]``. LIKE's
        wildcards are escaped; the binary prefix check preserves case.
        """
        query_filter = lineage_queries.tab_step_filter(thread_id, tab_id, panel, step_id, shards)
        async with self.read() as db:
            return await lineage_queries.list_nodes_by_tab_step(db, query_filter, shards, limit, offset, cursor)

    async def get_node_by_output_dir(self, output_dir: str) -> NodeFact | None:
        reals = await realpaths([output_dir])
        async with self.read() as db:
            nodes = await lineage_queries.get_node_by_output_dir(db, output_dir, reals)
        return nodes[0] if nodes else None

    async def list_nodes_by_ids(self, node_ids: list[str]) -> list[NodeFact]:
        if not node_ids:
            return []
        async with self.read() as db:
            return await lineage_queries.list_nodes_by_ids(db, node_ids)

    async def get_root_by_input_path(self, input_path: str) -> str | None:
        reals = await realpaths([input_path])
        async with self.read() as db:
            return await lineage_queries.get_root_by_input_path(db, input_path, reals)

    async def upsert_active_run(
        self,
        node_id: str,
        run_id: str,
        *,
        node_run_id: str | None = None,
        owner_pid: int | None = None,
        owner_ctime: float | None = None,
        receipt_token: str | None = None,
    ) -> None:
        """Register a running node. ``run_id`` is the execution run id; the
        process identity columns start empty (a new run) and are filled by
        :meth:`set_active_run_identity` once the process reports it started."""
        registration = node_runs.ActiveRunRegistration(node_run_id, owner_pid, owner_ctime, receipt_token)
        async with self.transaction() as db:
            await node_runs.upsert_active_run(db, node_id, run_id, registration)

    async def set_active_run_identity(
        self, node_id: str, run_id: str, identity: dict[str, Any],
    ) -> bool:
        """Record the identity a started process reported. Only for the run it
        belongs to (``WHERE node_id = ? AND run_id = ?``): a late report of an
        earlier run changes nothing. Returns whether a row was updated."""
        async with self.transaction() as db:
            return await node_runs.set_active_run_identity(db, node_id, run_id, identity)


    async def get_active_run(self, node_id: str) -> dict[str, Any] | None:
        async with self.read() as db:
            row = await node_runs.get_active_run_row(db, node_id)
        return node_runs.row_to_active_run(row) if row is not None else None

    async def list_finished_active_runs(self) -> list[dict[str, Any]]:
        """Registrations whose node is already terminal — a finish that did not
        get to delete its row (process not confirmed gone, or files not yet
        booked). Each carries the node's ``status`` and ``frozen_at``."""
        async with self.read() as db:
            rows = await node_runs.list_finished_active_runs_rows(db)
        out = []
        for row in rows:
            d = node_runs.row_to_active_run(row)
            d["node_status"] = row["node_status"]
            out.append(d)
        return out

    async def delete_active_run(self, node_id: str, run_id: str | None = None) -> None:
        async with self.transaction() as db:
            await node_runs.delete_active_run(db, node_id, run_id)

    async def update_agent_note(self, node_id: str, note: str) -> bool:
        """Update agent_note on a node. Works on frozen nodes too."""
        async with self.transaction() as db:
            return await lineage.update_agent_note(db, node_id, note)

    async def update_user_tags(self, node_id: str, tags: list[str]) -> bool:
        """Update user_tags on a node. Works on frozen nodes too."""
        async with self.transaction() as db:
            return await lineage.update_user_tags(db, node_id, tags)

    # ── graph docs ───────────────────────────────────────────────────────────
    # The per-(thread, panel) snapshot methods read and write a panel's view of the
    # per-thread v3 graph doc (runtime/graph_doc.py).

    async def get_graph_doc(self, thread_id: str) -> dict | None:
        """Return the thread's v3 graph doc, or None."""
        doc, _version = await self.get_graph_doc_with_version(thread_id)
        return doc

    async def graph_doc_op_digests(self, thread_id: str) -> dict[str, str]:
        """The live op ledger of the thread's document as ``{op_id: digest}`` (a replay is
        answered from it before any check the API layer makes of the op's content)."""
        async with self.read() as db:
            raw = await graph_docs._load_graph_doc_locked(db, thread_id)
        return graph_docs.live_op_digests(raw)

    async def get_graph_doc_with_version(
        self, thread_id: str,
    ) -> tuple[dict | None, int]:
        """The doc plus its optimistic-concurrency version.

        A thread with no document reads as version 0, so a first writer can
        pass ``base_version=0`` and still be protected against a racing
        create."""
        async with self.read() as db:
            return await graph_docs.get_graph_doc_with_version(db, thread_id)

    async def save_graph_doc(
        self, thread_id: str, doc: dict, *, base_version: int | None = None,
        tab_premise: dict | None = None,
    ) -> tuple[str, int]:
        """Validate and store a whole v3 doc (a tab marked ``closed_at`` stays in
        the doc, its run records untouched). Returns ``(updated_at, version)``.

        ``base_version`` is the version the caller read before editing. When it
        no longer matches the stored one somebody else has written in between:
        raise ``GraphDocConflict`` (carrying the current doc and version) and
        leave the transaction rolled back. Passing ``None`` is last-writer-wins
        within a tab, merged per tab in the same transaction: a stored
        tab the doc omits is kept, a stored closed tab keeps its ``closed_at``.
        ``tab_premise`` (``{panel, tab_id, epoch, rev, new}``) is the agent's per-tab
        form: the premise is that one tab only. If the stored tab still has the
        epoch and rev the caller read (``new``: still does not exist), just that tab of
        ``doc`` (plus ``agent_tab_id``) is written into the stored document and every other
        tab is left as it is; otherwise ``GraphDocConflict``. ``base_version`` is then ignored."""
        doc = graph_docs.prepare_graph_doc(doc)
        updated_at = doc["updated_at"]
        async with self.transaction() as db:
            version = await graph_docs.save_graph_doc(
                db, thread_id, doc, base_version=base_version, tab_premise=tab_premise,
            )
        return updated_at, version

    async def save_draft_dag_snapshot(
        self, thread_id: str, panel: str, dag: dict,
    ) -> str:
        """Upsert a canvas draft for (thread_id, panel). Returns updated_at."""
        if panel not in ("top-down", "bottom-up"):
            raise ValueError(f"panel must be 'top-down' or 'bottom-up', got {panel!r}")
        async with self.transaction() as db:
            return await graph_docs.save_draft_dag_snapshot(db, thread_id, panel, dag)

    async def get_draft_dag_snapshot(
        self, thread_id: str, panel: str,
    ) -> dict | None:
        """Return the canvas draft for (thread_id, panel), or None — in the
        shape it was last written (v1 or v2), with ``updated_at``."""
        from topdown_agent.runtime.graph_doc import legacy_panel_view

        async with self.read() as db:
            doc = await graph_docs._load_graph_doc_locked(db, thread_id)
        return None if doc is None else legacy_panel_view(doc, panel)

    async def delete_draft_dag_snapshot(
        self, thread_id: str, panel: str,
    ) -> bool:
        """Drop the panel's tabs from the thread's graph doc; False when it had none."""
        async with self.transaction() as db:
            return await graph_docs.delete_draft_dag_snapshot(db, thread_id, panel)

    async def update_graph_tab(
        self, thread_id: str, panel: str, tab_id: str, fields: dict,
    ) -> bool:
        """Set ``fields`` on one open tab, in one transaction: read, patch, write
        all happen under the same lock, so a close, a reopen or another
        tab's edit landing meanwhile is never undone. False when the thread has no
        doc or the tab is missing or closed. Nothing is written (no version bump)
        when every field already holds the value.

        A tab that references a sample manifest takes its spectra from the manifest, so
        ``raw_paths`` is never written to it here: the tab would
        otherwise be turned back into a list of files the manifest then disagrees with."""
        async with self.transaction() as db:
            return await graph_docs.update_graph_tab(db, thread_id, panel, tab_id, fields)

    async def patch_graph_doc(
        self, thread_id: str, ops: list[dict], *, digests: list[str] | None = None,
        checked: dict | None = None, replays: set[str] | None = None,
    ) -> dict:
        """PATCH /graph-docs (design 2.2): conditional per-tab ops in ONE ``BEGIN IMMEDIATE``
        transaction, premise check and write under the same lock with nothing awaited between.

        Ops run in this order (stable): ``create_tab``, then ``close`` / ``reopen``, then
        ``set_fields`` / ``exclude`` (a tab the user closed stays closed). The first op that
        conflicts makes the later content ops on the same tab ``after_conflict``; other tabs and
        close / reopen go on. 400 (``GraphDocError``) and ``TAB_MISSING`` roll everything back.

        Every op carries an ``op_id``; its outcome (applied or conflict) is kept in the document's
        ledger (``applied_ops``: the last 256 ids, none older than 24 hours), and a repeated id gets
        that outcome back instead of being judged again, so a lost response can be replayed.

        A ledger entry also keeps the sha256 of the op (``digests[i]``, else computed here): the same
        id with other content is ``OP_ID_CONFLICT`` (400, nothing written). ``checked`` (from
        ``doc_stamps``) says what the caller's pre-check read; if any of those tabs changed since,
        ``PatchPrecheckStale`` is raised before anything is written.

        Returns ``{version, applied, conflicts, replayed, doc}`` (indices are positions in ``ops``);
        a conflict carries the tab as the server now has it."""
        ops = graph_docs.check_patch_ops(ops)
        digests = digests if digests is not None else [graph_docs.op_digest(o) for o in ops]
        async with self.transaction() as db:
            result = await graph_docs.patch_graph_doc(
                db, thread_id, ops, digests=digests, checked=checked, replays=replays,
            )
        return result.response(ops)

    # ── runs (every write is in run_table.py) ──────────────────

    async def create_run(
        self, *, run_id: str, thread_id: str, panel: str, tab_id: str | None,
        job_group_id: str, plan: dict, dag_snapshot: dict | None = None,
        plan_hash: str | None = None, tab_version: int | None = None,
        idempotency_key: str | None = None, source: str = "inline",
        metadata: dict | None = None, request_id: str | None = None,
    ) -> None:
        """Record a submission: the ``runs`` row (QUEUED, with the frozen plan and, for a tab
        run, the tab's graph as submitted). Raises ``run_table.IdempotentReplay`` /
        ``run_table.RunActive`` (nothing written), and ``run_table.BackendStopping`` while the
        backend stops: a run recorded then would have nobody to close it (L3 §2.4)."""
        if panel not in ("top-down", "bottom-up"):
            raise ValueError(f"panel must be 'top-down' or 'bottom-up', got {panel!r}")
        from topdown_agent.runtime import task_lifecycle
        async with self.transaction() as db:
            if task_lifecycle.shutting_down():      # judged under the write lock the stop's write takes
                raise run_table.BackendStopping()
            await run_table.insert_run(
                db, run_id=run_id, job_group_id=job_group_id, thread_id=thread_id,
                panel=panel, tab_id=tab_id, plan=plan, plan_hash=plan_hash,
                tab_version=tab_version, idempotency_key=idempotency_key,
                source=source, metadata=metadata, request_id=request_id,
                tab_snapshot=(dag_snapshot if dag_snapshot is not None else plan) if tab_id else None)

    async def create_job_run(
        self, *, run_id: str, kind: str, thread_id: str,
        request_id: str | None = None, options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a non-workflow job run; refuses while shutting down."""
        from topdown_agent.runtime import task_lifecycle
        opts = dict(options or {})
        row: dict[str, Any] | None = None
        async with self.transaction() as db:
            if task_lifecycle.shutting_down():
                raise run_table.BackendStopping()
            await run_table.insert_run(
                db, run_id=run_id, kind=kind, thread_id=thread_id, request_id=request_id,
                job_group_id=opts.get("job_group_id"), panel=opts.get("panel"), tab_id=opts.get("tab_id"),
                plan=opts.get("plan") or {}, idempotency_key=opts.get("idempotency_key"),
                source=str(opts.get("source") or "inline"), metadata=opts.get("metadata"),
                state=str(opts.get("state") or run_table.RUNNING),
                notify=int(bool(opts.get("notify", 0))), backgrounded_at=opts.get("backgrounded_at"),
            )
            row = await run_table.get_run(db, run_id=run_id)
        if row is not None and row["thread_id"]:
            thread_events.publish(row["thread_id"], "jobs")
        assert row is not None
        return row

    async def mark_backgrounded(self, run_id: str, *, at: str | None = None) -> str | None:
        """Set ``notify = 1`` and ``backgrounded_at`` on a run; notify listeners after commit."""
        ts: str | None = None
        after: dict[str, Any] | None = None
        async with self.transaction() as db:
            ts = await run_table.mark_backgrounded(db, run_id, at=at)
            if ts is not None:
                after = await run_table.get_run(db, run_id=run_id)
        if ts is not None and after is not None and after["thread_id"]:
            thread_events.publish(after["thread_id"], "jobs")
            if run_table.notice_event_for(
                after["state"], notify=after["notify"], request_id=after["request_id"],
            ):
                run_table.kick_outbox(after["thread_id"])
        return ts

    async def jobs_in_flight(self, request_id: str) -> list[run_table.RunSummary]:
        """Return the jobs still in flight for this request."""
        async with self.read() as db:
            return await run_table.jobs_in_flight(db, request_id)

    async def count_active_jobs(self, thread_id: str) -> int:
        """Count the jobs in active states across all requests in the thread."""
        async with self.read() as db:
            return await run_table.count_active_jobs(db, thread_id)

    async def get_run(self, *, run_id: str | None = None, job_group_id: str | None = None,
                      thread_id: str | None = None, idempotency_key: str | None = None) -> dict | None:
        async with self.read() as db:
            return await run_table.get_run(
                db, run_id=run_id, job_group_id=job_group_id,
                thread_id=thread_id, idempotency_key=idempotency_key)

    async def snapshot_run(self, run_id: str | None = None, *,
                           job_group_id: str | None = None) -> dict | None:
        """The one snapshot a verdict about a run is judged on (DEC-102): its whole row, ``rev``
        included, and its decision log, read under the one connection's lock, so no write lands
        between the two reads. Every writer that bears on a verdict bumps ``rev`` (triggers in
        schema.sql), so a write that compares it is a write on exactly this snapshot.
        ``decision_gen`` (the last decision id) is for diagnosis."""
        async with self.read() as db:
            row = await run_table.get_run(db, run_id=run_id, job_group_id=job_group_id)
            if row is None:
                return None
            rows = await run_table.decision_rows(db, row["run_id"])
            return {**row, "decisions": rows,
                    "decision_gen": rows[-1]["decision_id"] if rows else 0}

    async def latest_run_for_tab(self, *, thread_id: str, panel: str, tab_id: str) -> dict | None:
        """The tab's newest ``runs`` row (QUEUED included, nodes or not)."""
        async with self.read() as db:
            async with db.execute(
                "SELECT job_group_id, state FROM runs WHERE thread_id = ? AND panel = ? "
                "AND tab_id = ? ORDER BY submitted_at DESC, rowid DESC LIMIT 1",
                (thread_id, panel, tab_id)) as cur:
                row = await cur.fetchone()
        return {"job_group_id": row["job_group_id"], "state": row["state"]} if row else None

    async def has_completed_run(self, *, thread_id: str, panel: str, tab_id: str) -> bool:
        """Whether any run of the tab in this conversation reached COMPLETED."""
        async with self.read() as db:
            async with db.execute(
                "SELECT 1 FROM runs WHERE thread_id = ? AND panel = ? AND tab_id = ? "
                "AND state = ? LIMIT 1", (thread_id, panel, tab_id, run_table.COMPLETED)) as cur:
                return await cur.fetchone() is not None

    async def get_run_metadata(self, run_id: str) -> dict | None:
        async with self.read() as db:
            async with db.execute(
                "SELECT metadata_json FROM runs WHERE run_id = ?", (run_id,)) as cur:
                row = await cur.fetchone()
        return (self._load_json_lenient(row["metadata_json"], {}, f"runs.metadata_json of {run_id}")
                if row and row["metadata_json"] else None)

    async def merge_run_metadata(self, run_id: str, updates: Mapping[str, Any]) -> bool:
        """Merge keys into ``runs.metadata_json`` via :mod:`run_table` single-writer entry."""
        if not updates:
            return False
        async with self.transaction() as db:
            return await run_table.merge_run_metadata(db, run_id, updates)

    async def count_subagent_runs(self, *, request_id: str, tool_name: str) -> int:
        """Count subagent runs recorded under *(request_id, tool_name)*."""
        if not request_id or not tool_name:
            return 0
        sql = (
            "SELECT COUNT(*) FROM runs WHERE kind = 'subagent' AND request_id = ? "
            "AND json_extract(metadata_json, '$.tool_name') = ?"
        )
        async with self.read() as db, db.execute(sql, (request_id, tool_name)) as cur:
            row = await cur.fetchone()
        return int(row[0]) if row is not None else 0

    async def has_active_subagent(self, *, workspace_root: str, tool_name: str) -> bool:
        """Return True when an active subagent run owns *(workspace_root, tool_name)*."""
        if not workspace_root or not tool_name:
            return False
        states = tuple(run_table.ACTIVE_STATES)
        placeholders = ", ".join("?" for _ in states)
        sql = (
            f"SELECT 1 FROM runs WHERE kind = 'subagent' AND state IN ({placeholders}) "
            "AND json_extract(metadata_json, '$.workspace_root') = ? "
            "AND json_extract(metadata_json, '$.tool_name') = ? LIMIT 1"
        )
        async with self.read() as db, db.execute(sql, (*states, workspace_root, tool_name)) as cur:
            return (await cur.fetchone()) is not None

    async def get_run_plan(self, run_id: str) -> dict:
        """The frozen plan snapshot of a run; empty when missing or damaged (logged)."""
        async with self.read() as db:
            async with db.execute("SELECT plan_json FROM runs WHERE run_id = ?", (run_id,)) as cur:
                row = await cur.fetchone()
        plan = self._load_json_lenient(
            row["plan_json"], {}, f"runs.plan_json of {run_id}") if row and row["plan_json"] else {}
        return plan if isinstance(plan, dict) else {}

    async def transition_run(
        self, *, run_id: str | None = None, job_group_id: str | None = None, to: str,
        reason: str | None = None, error_code: str | None = None,
        error_message: str | None = None, expect: str | None = None,
        expect_rev: int | None = None,
    ) -> bool:
        """Move a run along ``run_table.TRANSITIONS`` (by run id or job group id).
        Raises ``run_table.IllegalRunTransition``; False when nothing changed."""
        changed, row = False, None
        async with self.transaction() as db:
            row = await run_table.get_run(db, run_id=run_id, job_group_id=job_group_id)
            if row is not None or run_id is not None:
                changed = await run_table.apply_transition(
                    db, row["run_id"] if row is not None else str(run_id), to,
                    reason=reason, error_code=error_code, error_message=error_message,
                    expect=expect, expect_rev=expect_rev)
        if changed and row is not None and row["thread_id"]:
            thread_events.publish(row["thread_id"], "jobs")
            if run_table.notice_event_for(
                to, notify=row["notify"], request_id=row["request_id"], error_code=error_code,
            ):
                run_table.kick_outbox(row["thread_id"])
        return changed

    async def list_interrupted_runs(self) -> list[dict[str, Any]]:
        """Return every ``INTERRUPTED`` row ordered oldest-first for startup auto-resume."""
        sql = (
            "SELECT run_id, kind, job_group_id, thread_id, request_id, notify, panel, tab_id, "
            "state, attempt, rev, error_code, error_message, plan_json, metadata_json, "
            "owner_pid, owner_ctime FROM runs WHERE state = ? ORDER BY submitted_at, run_id"
        )
        async with self.read() as db, db.execute(sql, (run_table.INTERRUPTED,)) as cur:
            return [dict(r) for r in await cur.fetchall()]

    async def resume_run(
        self, run_id: str, *, expect_rev: int | None = None, auto: bool = False,
        foreground_waiter: bool = True,
    ) -> dict[str, Any] | None:
        """Transition an INTERRUPTED run to RUNNING, respecting deletion_gate and RunActive."""
        async with self.transaction() as db:
            if task_lifecycle.shutting_down():
                raise run_table.BackendStopping()
            existing = await run_table.get_run(db, run_id=run_id)
            if existing is not None and existing["thread_id"]:
                deletion_gate.ensure_not_deleting(existing["thread_id"])
            updated = await run_table.resume_run(
                db, run_id, expect_rev=expect_rev, auto=auto, foreground_waiter=foreground_waiter,
            )
        if updated is not None and updated["thread_id"]:
            thread_events.publish(updated["thread_id"], "jobs")
            if auto:
                run_table.kick_outbox(updated["thread_id"])
        return updated

    # ── run_decisions : the writes live in run_table ──────

    async def enter_decision(self, run_id: str, offered: dict, *, revert: bool = False,
                             expect_rev: int | None = None) -> bool:
        """RUNNING -> NEEDS_DECISION with the offer, in one transaction (``run_table.enter_decision``)."""
        moved, row = False, None
        async with self.transaction() as db:
            row = await run_table.get_run(db, run_id=run_id)
            moved = await run_table.enter_decision(db, run_id, offered, revert=revert,
                                                   expect_rev=expect_rev)
        if moved and row is not None and row["thread_id"]:
            thread_events.publish(row["thread_id"], "jobs")
            if row["notify"]:
                run_table.kick_outbox(row["thread_id"])
        return moved

    async def decide_run(self, run_id: str, action: str, *, exclude: list[str] | None = None,
                         expect_pass: int, valid_keys: set[str] | None = None,
                         actor: str | None = None, entry: str | None = None,
                         reason: str | None = None) -> dict:
        """NEEDS_DECISION -> RUNNING by a decision; raises ``run_table.DecisionError``."""
        row = None
        async with self.transaction() as db:
            row = await run_table.get_run(db, run_id=run_id)
            out = await run_table.decide(
                db, run_id, action, exclude=exclude, expect_pass=expect_pass,
                valid_keys=valid_keys, actor=actor, entry=entry, reason=reason)
        if not out.get("repeat") and row is not None and row["thread_id"]:
            thread_events.publish(row["thread_id"], "jobs")
        return out

    async def mark_pass_started(self, run_id: str) -> None:
        async with self.transaction() as db:
            await run_table.mark_pass_started(db, run_id)

    async def get_decisions(self, run_id: str) -> list[dict]:
        """The decision log of a run, oldest first (empty when there is none)."""
        async with self.read() as db:
            return await run_table.decision_rows(db, run_id)

    async def merge_node_metadata(self, updates: dict[str, dict]) -> None:
        """Merge keys into the metadata of nodes (``{node_id: {key: value}}``); nothing else of a
        node changes (A4: ``superseded_by``, ``partial_resolved``)."""
        if not updates:
            return
        async with self.transaction() as db:
            await lineage.merge_node_metadata(db, updates)

    # ── a tab's run history: the tab's ``runs`` rows (L3 §2.5) ───────────────────────

    def _tab_run(self, r: Any, *, snapshot: bool = False) -> dict:
        """A run as the run history shows it. ``aggregate_status`` is the run's summary word
        (``run_table.summary_word``: None while it is under way or waits for a decision);
        ``dag_snapshot`` (with ``snapshot``) is the tab's graph as submitted. A damaged field
        reads as empty (logged): the start-up reconciliation reads these rows, and must not
        decide a run's verdict by raising."""
        run_id = r["run_id"]
        out = {k: r[k] for k in ("run_id", "thread_id", "panel", "tab_id", "job_group_id",
                                 "submitted_at", "end_reason")}
        out["aggregate_status"] = run_table.summary_word(r["state"], r["error_code"])
        out["finished_at"] = r["finished_at"]
        meta = self._load_json_lenient(r["metadata_json"], {}, f"runs.metadata_json of {run_id}")
        out["metadata"] = meta or None
        errors = (self._load_json_lenient(r["step_errors_json"], None, f"runs.step_errors_json of {run_id}")
                  if r["step_errors_json"] else None)
        out["step_errors"] = errors if isinstance(errors, dict) else None
        if snapshot:
            out["dag_snapshot"] = (self._load_json_lenient(
                r["tab_snapshot_json"], {}, f"runs.tab_snapshot_json of {run_id}")
                if r["tab_snapshot_json"] else {})
        return out

    _TAB_RUN_COLUMNS = ("run_id, thread_id, panel, tab_id, job_group_id, submitted_at, finished_at, "
                        "state, error_code, end_reason, step_errors_json, metadata_json")

    async def list_tab_runs(
        self, *, thread_id: str, panel: str, tab_id: str, limit: int = 20, offset: int = 0,
    ) -> list[dict]:
        """The runs of (thread_id, panel, tab_id), newest first, without the tab's graph
        (``get_tab_run`` has it)."""
        async with self.read() as db:
            async with db.execute(
                f"SELECT {self._TAB_RUN_COLUMNS} FROM runs "
                "WHERE thread_id = ? AND panel = ? AND tab_id = ? "
                "ORDER BY submitted_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (thread_id, panel, tab_id, limit, offset),
            ) as cur:
                rows = await cur.fetchall()
        return [self._tab_run(r) for r in rows]

    async def get_tab_run(self, run_id: str) -> dict | None:
        """A tab run with the tab's graph as submitted, or None (no such run, or no tab)."""
        async with self.read() as db:
            async with db.execute(
                f"SELECT {self._TAB_RUN_COLUMNS}, tab_snapshot_json FROM runs "
                "WHERE run_id = ? AND tab_id IS NOT NULL", (run_id,),
            ) as cur:
                row = await cur.fetchone()
        return self._tab_run(row, snapshot=True) if row is not None else None

    async def get_tab_run_by_group(
        self, job_group_id: str, *, thread_id: str | None = None,
        tab_id: str | None = None, panel: str | None = None,
    ) -> dict | None:
        """The tab run of a job group within the supplied scope (without the tab's graph)."""
        conditions = ["job_group_id = ?", "tab_id IS NOT NULL"]
        args = [job_group_id]
        for key, value in (("thread_id", thread_id), ("tab_id", tab_id), ("panel", panel)):
            if value is not None:
                conditions.append(f"{key} = ?")
                args.append(value)
        async with self.read() as db:
            async with db.execute(
                f"SELECT {self._TAB_RUN_COLUMNS} FROM runs WHERE {' AND '.join(conditions)}", args,
            ) as cur:
                row = await cur.fetchone()
        return self._tab_run(row) if row is not None else None

    async def finish_run(
        self,
        run_id: str,
        *,
        aggregate_status: str,
        reason: str | None = None,
        error_code: str | None = None,
        step_errors: dict[str, dict[str, Any]] | None = None,
        release_key: bool = False,
        expect_rev: int | None = None,
    ) -> bool:
        """Book the end of a run from its summary word (``run_table.finish_with_summary``); True
        when it changed. ``release_key``: the run never started, its submission key may be used
        again. ``reason`` (why it ended, ``end_reason``) and ``step_errors`` — why each step that
        never got a node (SUBMIT_FAILED, SKIPPED) did not run: no node row holds it for
        ``/job-group`` and ``/dag-tab-status`` (PF-3) — go on the run.
        ``expect_rev``: the ``runs.rev`` the verdict was judged on, compared inside this
        transaction; a run that changed since raises :class:`run_table.StaleSnapshot`, nothing written."""
        changed, after = False, None
        async with self.transaction() as db:
            if expect_rev is not None:
                async with db.execute("SELECT rev FROM runs WHERE run_id = ?", (run_id,)) as cur:
                    cur_row = await cur.fetchone()
                if cur_row is not None and cur_row["rev"] != expect_rev:
                    raise run_table.StaleSnapshot(run_id)
            changed = await run_table.finish_with_summary(
                db, run_id, aggregate_status, error_message=reason, error_code=error_code,
                end_reason=reason, step_errors=step_errors, release_key=release_key)
            if changed:
                after = await run_table.get_run(db, run_id=run_id)
        if changed and after is not None and after["thread_id"]:
            thread_events.publish(after["thread_id"], "jobs")
            if run_table.notice_event_for(
                after["state"], notify=after["notify"], request_id=after["request_id"],
            ):
                run_table.kick_outbox(after["thread_id"])
        return changed

    async def list_active_run_records(self) -> list[dict]:
        """Every active non-autosearch ``runs`` row: independent autosearch runners outlive stops."""
        async with self.read() as db:
            async with db.execute(
                "SELECT run_id, kind, job_group_id, state, owner_pid, owner_ctime FROM runs WHERE state IN "
                "('QUEUED','RUNNING','CANCEL_REQUESTED','NEEDS_DECISION') AND kind <> 'autosearch' "
                "ORDER BY submitted_at",
            ) as cur:
                rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def get_root_input_path(self, root_id: str) -> str | None:
        """Get the input path of the lineage root ``root_id``."""
        async with self.read() as db:
            return await lineage_queries.get_root_input_path(db, root_id)

    async def list_roots_by_thread(
        self, thread_id: str, panel: str | None = None
    ) -> list[tuple[str, str]]:
        """Return all (root_id, input path) pairs for a thread, optionally filtered by panel."""
        async with self.read() as db:
            return await lineage_queries.list_roots_by_thread(db, thread_id, panel)

    async def force_node_status(
        self,
        node_id: str,
        status: NodeStatus,
        run_id: str | None = None,
    ) -> None:
        """Override status regardless of frozen_at. Used by rerun + draft submit.

        Clears terminal fields (frozen_at, finished_at, error_*, cancel_reason,
        exit_code) so the node looks "in flight" again. ``started_at`` is
        reset to NULL; the subsequent ``update_node_running`` stamp overwrites
        it.
        """
        async with self.transaction() as db:
            await lineage.force_node_status(db, node_id, status, run_id)

    # ── Draft persistence (BE-1) ─────────────────────────────────────────────

    async def insert_draft_node(self, node: NodeFact) -> None:
        """Insert a DRAFT node. All parents (parent_node_ids) must exist and
        be in VALID_PARENT_STATES.

        Raises NodeLineageError when status is not DRAFT, parent_node_id is
        None, any parent in parent_node_ids is missing, or any parent is in
        a state that does not permit creating a child.
        """
        if node.status != "DRAFT":
            raise NodeLineageError(
                f"insert_draft_node requires status=DRAFT, got {node.status}"
            )
        if node.parent_node_id is None:
            raise NodeLineageError("DRAFT nodes require a parent_node_id")
        # parent_node_ids is the canonical view; _sync_parent_fields keeps it
        # populated even when the caller only set the singular field.
        for pid in node.parent_node_ids:
            parent = await self.get_node(pid)
            if parent is None:
                raise NodeLineageError(f"parent node not found: {pid}")
            if parent.status not in VALID_PARENT_STATES:
                raise NodeLineageError(
                    f"parent {pid} must be in {sorted(VALID_PARENT_STATES)}, "
                    f"got: {parent.status}"
                )
        # Reuse insert_node; states already validated above.
        await self.insert_node(node)

    async def update_node_parents(
        self,
        node_id: str,
        parent_node_ids: list[str],
        parent_versions: list[int],
    ) -> NodeFact:
        """Rewrite a node's parent list.

        Both columns must remain consistent: the JSON arrays for the
        multi-parent canonical view, the legacy singular fields mirror
        list[0]. Callers must have validated state/lineage rules; the
        store only enforces the structural invariant (list length match).

        Spec: docs/design/dag-upgrade.md §2.5.
        """
        if len(parent_node_ids) != len(parent_versions):
            raise NodeLineageError(
                "parent_node_ids/parent_versions length must match"
            )
        if not parent_node_ids:
            raise NodeLineageError("cannot clear all parents")
        ids_json = dump_json(parent_node_ids)
        vers_json = dump_json(parent_versions)
        async with self.transaction() as db:
            await lineage.update_node_parents(db, node_id, parent_node_ids, parent_versions, ids_json, vers_json)
        got = await self.get_node(node_id)
        assert got is not None
        return got

    async def update_node_position(
        self, node_id: str, x: float | None, y: float | None,
    ) -> NodeFact:
        """Write the DAG-editor's canvas position. Both coordinates must
        be set together or both None (null = client applies auto-layout).

        Spec: docs/design/dag-upgrade.md §2.5.
        """
        if (x is None) != (y is None):
            raise NodeLineageError(
                "position_x and position_y must both be set or both be None"
            )
        async with self.transaction() as db:
            await lineage.update_node_position(db, node_id, x, y)
        got = await self.get_node(node_id)
        assert got is not None
        return got

    async def update_draft_params(
        self, node_id: str, params: dict[str, Any],
    ) -> NodeFact:
        """Rewrite params for a DRAFT (or FAILED) node.

        Updates params_json + params_fingerprint in place. Other states are
        rejected with NodeLineageError because they are either pre-run (no
        params to edit) or COMPLETED (frozen history we should not mutate).
        """
        params_json = dump_json(params)
        fingerprint = compute_params_fingerprint(params)
        async with self.transaction() as db:
            await lineage.update_draft_params(db, node_id, params_json, fingerprint)
        updated = await lineage_queries.get_node(db, node_id)
        assert updated is not None
        return updated

    async def update_node_params(
        self, node_id: str, params: dict[str, Any],
    ) -> NodeFact:
        """Unconditionally rewrite params (used by rerun with new params).

        Unlike update_draft_params, this does not gate on status — callers are
        expected to validate state via the JobManager rerun path before calling.
        """
        params_json = dump_json(params)
        fingerprint = compute_params_fingerprint(params)
        async with self.transaction() as db:
            await lineage.update_node_params(db, node_id, params_json, fingerprint)
        updated = await lineage_queries.get_node(db, node_id)
        assert updated is not None
        return updated


    async def delete_node_cascade(self, node_id: str) -> list[str]:
        """Hard delete node + all descendants.

        Returns the list of deleted node_ids in children-first order (the
        order they were deleted). The row for *node_id* itself is included
        and deleted last.

        Callers are responsible for filesystem cleanup — this only touches
        DB rows.
        """
        async with self.transaction() as db:
            order = await lineage_queries.descendant_order(db, node_id)
            if not order:
                return []
            reversed_order = list(reversed(order))
            node_ids = tuple(reversed_order)
            await lineage.delete_node_links(db, node_ids)
            await node_runs.delete_runs_for_nodes(db, node_ids)
            await lineage.delete_nodes(db, node_ids)
        return reversed_order

    async def insert_node_run(self, run: NodeRun) -> None:
        """Persist a NodeRun row + point nodes.latest_run_id at it."""
        reals = await realpaths([run.output_dir, run.log_file, *run.output_files])
        async with self.transaction() as db:
            await node_runs.insert_node_run(db, run, reals)
            await lineage.set_latest_node_run(db, run)

    async def update_node_run(self, run: NodeRun) -> None:
        """Overwrite an existing NodeRun row keyed by run_id.

        Used by the watcher to finalize version rows without bumping version.
        """
        reals = await realpaths([run.output_dir, run.log_file, *run.output_files])
        async with self.transaction() as db:
            await node_runs.update_node_run(db, run, reals)
            await lineage.bump_tree_generation_for_node(db, run.node_id)

    async def list_node_runs(self, node_id: str) -> list[NodeRun]:
        """Return every NodeRun for *node_id* ordered by version ASC."""
        async with self.read() as db:
            rows, roots = await node_runs.list_node_runs_rows(db, node_id)
        return [node_runs.row_to_node_run(row, roots) for row in rows]

    async def get_node_run(
        self, node_id: str, version: int,
    ) -> NodeRun | None:
        async with self.read() as db:
            row, roots = await node_runs.get_node_run_row(db, node_id, version)
        return node_runs.row_to_node_run(row, roots) if row is not None else None


    @asynccontextmanager
    async def transaction(self) -> Any:
        """A write transaction on the state database (``Database.write()``).

        Not re-entrant: calling another store method inside the block raises
        ``DatabaseReentrancyError``; do the work with the yielded handle instead.
        """
        await ensure_open(self._database)
        async with self._database.write() as tx:
            yield tx

    @asynccontextmanager
    async def read(self) -> Any:
        """Read access to the state database (``Database.read()``); a write in it is refused."""
        await ensure_open(self._database)
        async with self._database.read() as conn:
            yield conn


    @staticmethod
    def _load_json_lenient(payload: str | None, default: Any, what: str) -> Any:
        """``_load_json`` for a field a close-out must still get past: a damaged value counts
        as empty (and is logged), it does not stop the run from being booked finished."""
        try:
            value = json.loads(payload) if payload not in (None, "") else default
        except ValueError:
            logger.warning("%s holds damaged JSON; treated as empty", what)
            return default
        if default is not None and not isinstance(value, type(default)):
            logger.warning("%s holds %s, not %s; treated as empty", what,
                           type(value).__name__, type(default).__name__)
            return default
        return value


__all__ = ["JobStore"]
