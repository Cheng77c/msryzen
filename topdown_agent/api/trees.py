"""Tree / node / dataset / tag endpoints.

Consolidates the read paths a frontend needs to render a pipeline tree
(`/trees`, `/nodes`, `/job-group`) alongside the two write paths that create
or annotate nodes (`/datasets/ensure`, `/nodes/{node_id}/tags`).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from topdown_agent.api.deps import get_job_manager, get_job_store, get_thread_store, get_user_ops_log
from topdown_agent.api.serializers import serialize_node
from topdown_agent.runtime.graph_doc import is_closed
from topdown_agent.runtime.node_origin import (
    execution_facts,
    execution_verification,
    node_verification_for,
    resolve_origin_safe,
)
from topdown_agent.service import dag_status, registry_cache, run_summary
from topdown_agent.workspace import WorkspaceNotSelectedError

_log = logging.getLogger(__name__)

router = APIRouter()


async def _workspace_for(thread_id: str | None) -> str | None:
    if not thread_id:
        return None
    store = get_thread_store()
    await store.initialize()
    record = await store.get_thread(thread_id)
    return record.workspace_root if record is not None else None


def _unplaced(run: dict | None) -> dict[str, dict]:
    """Steps of a run that never got a node (a refused submit, a skipped step),
    with why — kept on the run because no node row can hold it (PF-3)."""
    return (run or {}).get("step_errors") or {}


@router.get("/job-group")
async def job_group(job_group_id: str) -> JSONResponse:
    store = get_job_store()
    nodes = await store.list_nodes_by_job_group(job_group_id)
    run = await store.get_tab_run_by_group(job_group_id)
    steps_without_node = [
        {"step_id": step_id, "tool": e.get("tool"), "status": e.get("status"),
         "error_code": e.get("status"), "error_message": e.get("error")}
        for step_id, e in _unplaced(run).items()]
    return JSONResponse({"nodes": [serialize_node(n) for n in nodes],
                         "steps_without_node": steps_without_node})


async def _step_entry(store: Any, node: Any) -> dict[str, object]:
    data = serialize_node(node)
    verification = await node_verification_for(store, node)
    return {
        "reused": bool(node.metadata.get("reused_from")),
        "node_id": data["node_id"],
        "status": data["status"],
        "output_files": data["output_files"],
        "error_code": data["error_code"],
        "error_message": data["error_message"],
        "resolved_inputs": node.metadata.get("resolved_inputs", []),
        **({"stale_reasons": [{k: r.get(k) for k in ("code", "message", "param", "run_id")}
                              for r in node.metadata["stale_reasons"] if isinstance(r, dict)]}
           if isinstance(node.metadata.get("stale_reasons"), list) else {}),
        **({"queued": True} if node.metadata.get("queued") else {}),
        **({"verification": verification} if verification is not None else {}),
    }


@router.get("/dag-tab-status")
async def dag_tab_status(
    thread_id: str,
    tab_id: str,
    panel: str = "bottom-up",
    job_group_id: str | None = None,
) -> JSONResponse:
    """Project execution status onto each bottom-up canvas step.

    Default: the latest node per step (live view). When ``job_group_id`` is
    given, project that specific run's nodes instead — this powers the tab's
    "Run #k of N" selector so a completed run can be reviewed after later runs
    of the same template have superseded it.
    """
    store = get_job_store()
    # A closed tab looks deleted to this (legacy) reader; its nodes stay in the
    # database and come back when the tab is reopened (DEC-027 §1).
    doc = await store.get_graph_doc(thread_id)
    closed = any(t.get("tab_id") == tab_id and t.get("panel") == panel and is_closed(t)
                 for t in (doc or {}).get("tabs") or [])
    run = None
    row = None
    run_layer: dict[str, Any] | None = None     # the runs table's word, QUEUED and node-less included
    if closed:
        nodes = []
    elif job_group_id:
        nodes = await store.list_nodes_by_job_group(job_group_id)
        run = await store.get_tab_run_by_group(
            job_group_id, thread_id=thread_id, tab_id=tab_id, panel=panel)
        row = await store.get_run(job_group_id=job_group_id)
    else:
        nodes = await store.list_latest_nodes_by_tab(
            thread_id=thread_id,
            tab_id=tab_id,
            panel=panel,
        )
        latest_run = await store.latest_run_for_tab(thread_id=thread_id, panel=panel, tab_id=tab_id)
        if latest_run:
            row = await store.get_run(job_group_id=latest_run["job_group_id"])
            run = await store.get_tab_run_by_group(
                latest_run["job_group_id"], thread_id=thread_id, tab_id=tab_id, panel=panel)
    # Validate records before reading their plan/decisions or projecting errors.
    def belongs(record: dict) -> bool:
        return (record.get("thread_id"), record.get("tab_id"), record.get("panel")) == (thread_id, tab_id, panel)

    # runs.job_group_id is unique; a foreign row cannot veto this tab's summary.
    # Incomplete legacy records cannot establish ownership either. In both cases
    # keep looking for evidence on the nodes instead of discarding the history.
    row = row if row is not None and belongs(row) else None
    run = run if run is not None and belongs(run) else None
    if job_group_id and nodes:
        scoped = []
        roots = {}
        for node in nodes:
            if node.root_id not in roots:
                roots[node.root_id] = await store.get_root_thread(node.root_id)
            if roots[node.root_id] != thread_id:
                continue
            # Pre-runs history can only establish tab/panel via node metadata.
            # Legacy tab-tagged nodes belong to bottom-up unless explicitly tagged.
            if row is None and run is None and (
                node.metadata.get("tab_id") != tab_id
                or node.metadata.get("panel", "bottom-up") != panel
            ):
                continue
            scoped.append(node)
        nodes = scoped
    if row:
        run_layer = {"job_group_id": row["job_group_id"], "state": row["state"],
                     "rev": row["rev"], "source": "run_table"}
    steps: dict[str, dict[str, object]] = {}
    for node in nodes:
        if node.status == "DATASET":
            continue
        step_id = node.metadata.get("workflow_step_id")
        if not isinstance(step_id, str) or not step_id:
            continue
        steps[step_id] = await _step_entry(store, node)
    # Steps that never got a node: show why they did not run (PF-3). In the live
    # view a node of an OLDER run does not hide a newer run's refusal.
    submitted = {n.metadata.get("workflow_step_id"): n.submitted_at for n in nodes}
    for step_id, e in _unplaced(run).items():
        seen = submitted.get(step_id)
        if seen is not None and not (run and (not job_group_id)
                                     and str(run.get("submitted_at") or "") > str(seen or "")):
            continue
        steps[step_id] = {
            "node_id": None, "status": e.get("status"), "output_files": [],
            "error_code": e.get("status"), "error_message": e.get("error"),
            "resolved_inputs": [],
        }
    # The registry revision rides along so the canvas notices a new or
    # changed workspace pack without polling /api/tools on its own.
    try:
        service = get_job_manager()._service  # type: ignore[attr-defined]
    except RuntimeError:  # bare API process: the plain registry revision, no availability claim
        service = None
    rev = await registry_cache.revision(await _workspace_for(thread_id), service)
    from topdown_agent.runtime import run_table
    rows = await store.get_decisions(row["run_id"]) if row else []
    plan = dag_status.valid_plan(await store.get_run_plan(row["run_id"]) if row else {})
    if run_layer and run_layer.get("state") == "NEEDS_DECISION" and run_layer.get("job_group_id"):
        # P3-A4: the summary the canvas needs to show the decision entry; the detail is
        # GET /dag/runs/{job_group_id}/decision
        offer = run_table.pending_offer(rows)
        run_layer = {**run_layer, "decision": {
            "pass": run_table.current_pass(rows),
            "failed_count": len((offer or {}).get("payload", {}).get("failed", []))}}
    draft_keys = set()
    if not closed:
        # Historical views use their frozen plan, never the current edited graph.
        tab = next((t for t in (doc or {}).get("tabs", [])
                    if t.get("tab_id") == tab_id and t.get("panel") == panel), {})
        definitions = (plan or (run or {}).get("dag_snapshot") or {}).get("steps", []) if job_group_id else tab.get("steps", [])
        bases = {dag_status.shard_key(k)[0] if dag_status.shard_key(k) else k for k in steps}
        for definition in definitions if isinstance(definitions, list) else []:
            if not isinstance(definition, dict):
                continue
            key = definition.get("step_id")
            if isinstance(key, str) and key and key not in bases:
                draft_keys.add(key)
                steps[key] = {"node_id": None, "status": "DRAFT", "output_files": [],
                              "error_code": None, "error_message": None, "resolved_inputs": []}
    excluded = run_table.excluded_so_far(rows)
    excluded_steps = {n.metadata.get("workflow_step_id") for n in nodes
                      if n.metadata.get("sample_key") in excluded}
    body = dag_status.project(steps, run_layer, run, closed=closed, plan=plan,
                              excluded=excluded, excluded_steps=excluded_steps)
    dag_status.note_inconsistent(body, (thread_id, panel, tab_id, job_group_id))
    # Old clients treat the presence of a steps entry as execution evidence.
    # Keep placeholders exclusively in an additive field; project still hashes them.
    if draft_keys:
        body["draft_steps"] = {key: {"state": steps[key]["state"]} for key in sorted(draft_keys)}
        for key in draft_keys:
            del body["steps"][key]
    body["run_summary"] = await _run_summary(
        store, body, doc=doc, plan=plan, run=run, thread_id=thread_id, tab_id=tab_id,
        panel=panel, workspace=await _workspace_for(thread_id))
    return JSONResponse({**body, "rev": rev, "registry_rev": rev})


async def _run_summary(store, body: dict, *, doc: dict | None, plan: dict, run: dict | None,
                       thread_id: str, tab_id: str, panel: str, workspace: str | None) -> dict | None:
    """``body["run_summary"]`` (design tab-session-naming-a §2.4); additive, never raises."""
    try:
        tab = next((t for t in (doc or {}).get("tabs") or []
                    if t.get("tab_id") == tab_id and t.get("panel") == panel), {})
        defs = [s for s in (plan.get("steps") or tab.get("steps") or []) if isinstance(s, dict)]
        runs = await store.list_tab_runs(
            thread_id=thread_id, panel=panel, tab_id=tab_id, limit=1000)
        ids = [r.get("run_id") for r in reversed(runs)]      # oldest first: the run's own ordinal
        index = ids.index(run["run_id"]) + 1 if run and run.get("run_id") in ids else 0
        labels: dict[str, str] = {}
        if any(s.get("state") == "failed" for s in body.get("steps", {}).values()):
            from topdown_agent.service import registry
            tools = (await asyncio.to_thread(registry.view, workspace)).tools
            for s in defs:
                spec = tools.get(s.get("tool"))
                labels[s.get("step_id")] = (s.get("title") or s.get("label")
                                            or getattr(spec, "label", None) or s.get("tool")
                                            or s.get("step_id"))
        return run_summary.summarize(
            body=body, run_row=run, run_index=index, run_count=len(runs),
            order=run_summary.step_order(defs, plan.get("edges") or tab.get("edges") or []),
            label_of=lambda sid: labels.get(sid) or sid,
            run_steps=plan.get("steps") or None, tab_steps=tab.get("steps") if tab else None)
    except Exception:  # noqa: BLE001 - an extra field must not take the status away
        _log.exception("run_summary failed for %s/%s", thread_id, tab_id)
        return None


@router.get("/nodes")
async def nodes(node_ids: str) -> JSONResponse:
    """Return full NodeFact for a comma-separated list of node_ids."""
    ids = [nid.strip() for nid in node_ids.split(",") if nid.strip()]
    if not ids:
        return JSONResponse({"nodes": []})
    store = get_job_store()
    found = await store.list_nodes_by_ids(ids)
    out = []
    for node in found:
        data = serialize_node(node)
        origin = await resolve_origin_safe(store, node)
        data["via"] = origin.via
        data["origin_node_id"] = origin.node.node_id if origin.node is not None else None
        if origin.via == "alias":
            # an alias holds no products of its own: its result facts are its origin's
            facts = execution_facts(origin.node) if origin.node is not None else None
            if facts is not None:
                data["facts"] = facts
        source_node = origin.node if origin.via == "alias" else node
        verification = execution_verification(source_node) if source_node is not None else None
        if verification is not None:
            data["verification"] = verification
        out.append(data)
    return JSONResponse({"nodes": out})


@router.get("/trees")
async def trees(
    thread_id: str = "", root_ids: str = "", panel: str | None = None
) -> JSONResponse:
    """Return all pipeline trees for a thread and/or explicit root_ids.

    Versioned-children extension: each node carries ``parent_version``
    (which version of `parent_node_id` it belongs to) and
    ``available_versions`` (sorted list of NodeRun versions the node
    has). The frontend uses these to filter the canvas by the user's
    currently-selected active version per node — see
    docs/superpowers/specs/2026-05-04-versioned-children-design.md (removed in X-TIDY1; see git history).
    """
    from topdown_agent.runtime.tree_builder import TreeBuilder

    store = get_job_store()
    builder = TreeBuilder(store)

    all_root_ids: set[str] = set()
    if thread_id:
        roots = await store.list_roots_by_thread(thread_id, panel=panel)
        all_root_ids.update(r[0] for r in roots)
    if root_ids:
        all_root_ids.update(
            rid.strip() for rid in root_ids.split(",") if rid.strip()
        )

    built = (
        await builder.build_frontend_trees_for_roots(list(all_root_ids))
        if all_root_ids
        else []
    )

    # Collect per-node parent_version + latest_run_id via one NodeFact pass
    # per root. list_nodes_by_root is already hot (the builder just ran it)
    # but we want fields the TreeNodeDTO doesn't carry, so re-read cheaply.
    node_extras: dict[str, dict[str, object]] = {}
    for root_id in all_root_ids:
        for nf in await store.list_nodes_by_root(root_id):
            node_extras[nf.node_id] = {
                "parent_version": int(nf.parent_version),
                "latest_run_id": nf.latest_run_id,
            }

    # run_count + latest_run (version/run_id/status/finished_at) +
    # available_versions all come from node_runs. One batch per node; the
    # set of nodes is bounded by the returned tree size.
    run_info: dict[str, dict[str, object]] = {}
    for t in built:
        for n in t.nodes:
            runs = await store.list_node_runs(n.node_id)
            latest_run: dict[str, object] | None = None
            if runs:
                latest_id = node_extras.get(n.node_id, {}).get("latest_run_id")
                picked = next((r for r in runs if r.run_id == latest_id), runs[-1])
                latest_run = {
                    "version": picked.version,
                    "run_id": picked.run_id,
                    "status": picked.status,
                    "finished_at": picked.finished_at,
                }
            # Versions surfaced as a sorted ascending int list. DATASET
            # nodes (no NodeRun rows) get [1] so the frontend can treat
            # version-aware logic uniformly.
            available = sorted({r.version for r in runs}) if runs else [1]
            run_info[n.node_id] = {
                "run_count": len(runs),
                "latest_run": latest_run,
                "available_versions": available,
            }

    return JSONResponse(
        {
            "trees": [
                {
                    "root_id": t.root_id,
                    "root_input_path": t.root_input_path,
                    "display_name": t.display_name,
                    "updated_at": t.updated_at,
                    "nodes": [
                        {
                            "node_id": n.node_id,
                            "parent_node_id": n.parent_node_id,
                            # DAG upgrade (docs/design/dag-upgrade.md):
                            # parent_node_ids / parent_versions are the
                            # canonical multi-parent representation. For
                            # single-parent nodes len==1; for merge nodes
                            # len>=2. parent_node_id above mirrors [0].
                            "parent_node_ids": list(n.parent_node_ids),
                            "parent_versions": list(n.parent_versions),
                            # Versioned-children fields. parent_version is
                            # the version of parent_node_id this child
                            # belongs to; available_versions are this
                            # node's own NodeRun versions.
                            "parent_version": int(
                                node_extras.get(n.node_id, {}).get(
                                    "parent_version", 1
                                ) or 1
                            ),
                            "available_versions": run_info.get(
                                n.node_id, {}
                            ).get("available_versions", [1]),
                            "tool": n.tool,
                            "status": n.status,
                            "params": n.params,
                            "param_defaults": n.param_defaults,
                            "result_summary": n.result_summary,
                            "agent_note": n.agent_note,
                            "user_tags": n.user_tags,
                            "submitted_at": n.submitted_at,
                            "started_at": n.started_at,
                            "finished_at": n.finished_at,
                            "output_dir": n.output_dir,
                            "log_file": n.log_file,
                            "warnings": n.warnings,
                            "error_message": n.error_message,
                            "output_files": n.output_files,
                            "input_files": n.input_files,
                            "dataset_kind": n.dataset_kind,
                            "producing_tool": n.producing_tool,
                            # DAG editor (Track 3) — user-defined position
                            # on the canvas. null when the client should
                            # apply auto-layout.
                            "position_x": n.position_x,
                            "position_y": n.position_y,
                            "run_count": run_info.get(n.node_id, {}).get(
                                "run_count", 0
                            ),
                            "latest_run": run_info.get(n.node_id, {}).get(
                                "latest_run"
                            ),
                        }
                        for n in t.nodes
                    ],
                }
                for t in built
            ]
        }
    )


def _workspace_not_selected(exc: Exception) -> JSONResponse:
    """The refusal of a write the conversation's workspace must hold, as /dag/submit gives it (L9 §2)."""
    return JSONResponse(
        {"ok": False, "error_code": "WORKSPACE_NOT_SELECTED",
         "message": f"[WORKSPACE_NOT_SELECTED] {exc}", "codes": ["WORKSPACE_NOT_SELECTED"]},
        status_code=400)


@router.post("/datasets/ensure")
async def datasets_ensure(request: Request) -> JSONResponse:
    """Register a user-provided file (or file group) as a DATASET node.

    Two request shapes are accepted:

    * **Legacy single-file**: ``{"path": "...", "thread_id": "..."}``.
      The backend infers ``dataset_kind`` from the path's extension.
      Used by the agent's auto-mint path and any pre-typed-upload caller.

    * **Typed**: ``{"kind": "deconv_result", "paths": ["a.msalign", "a.feature"],
      "thread_id": "..."}``. The backend validates extensions + stems
      against :data:`DATASET_KIND_SPEC`, then stores all paths in the
      DATASET's ``output_files`` (first = root_input_path). Subsequent
      child derivations key off ``producing_tool`` to decide which tools
      can run on this dataset.
    """
    from topdown_agent.runtime.models import validate_dataset_kind_paths

    body = await request.json()
    thread_id = body.get("thread_id") or None
    if thread_id is not None and not isinstance(thread_id, str):
        return JSONResponse({"error": "thread_id must be a string"}, status_code=400)

    kind = body.get("kind")
    paths = body.get("paths")
    legacy_path = body.get("path")

    if kind is not None:
        if not isinstance(kind, str):
            return JSONResponse({"error": "kind must be a string"}, status_code=400)
        if not isinstance(paths, list) or not all(
            isinstance(p, str) and p for p in paths
        ):
            return JSONResponse({"error": "paths must be a non-empty list of strings"}, status_code=400)
        try:
            kind, ordered = validate_dataset_kind_paths(kind, list(paths))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        primary = ordered[0]
        extras = ordered[1:]
    elif isinstance(legacy_path, str) and legacy_path:
        primary = legacy_path
        extras = []
        kind = None  # ensure_dataset_node infers from extension
    else:
        return JSONResponse(
            {"error": "either kind+paths or legacy path is required"},
            status_code=400,
        )

    store = get_job_store()
    try:
        node_id, created = await store.ensure_dataset_node(
            primary, thread_id, kind=kind, extra_paths=extras,
            return_created=True,
        )
    except WorkspaceNotSelectedError as exc:      # a dataset is lineage of a workspace
        return _workspace_not_selected(exc)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": str(exc)}, status_code=500)

    # Only log genuinely new imports; idempotent re-registration of an
    # existing DATASET isn't a user "operation" worth surfacing.
    if created:
        await get_user_ops_log().record(
            thread_id or None,
            "dataset_import",
            node_id,
            {"kind": kind, "path": primary, "file_count": 1 + len(extras)},
        )
    return JSONResponse(
        {
            "node_id": node_id,
            "path": primary,
            "paths": [primary, *extras],
            "kind": kind,
            "thread_id": thread_id,
            # False ⇢ the (primary_path, thread_id) DATASET already
            # existed; we returned its node_id idempotently. The
            # frontend uses this to distinguish "added" from "switched
            # to existing tab".
            "created": created,
        }
    )


@router.patch("/nodes/{node_id}/tags")
async def update_node_tags(node_id: str, request: Request) -> JSONResponse:
    """Update user tags on a node."""
    body = await request.json()
    tags = body.get("tags", [])
    if not isinstance(tags, list):
        return JSONResponse({"error": "tags must be a list"}, status_code=400)
    thread_id = body.get("thread_id") or ""

    store = get_job_store()
    success = await store.update_user_tags(node_id, tags)
    if not success:
        return JSONResponse({"error": "Node not found"}, status_code=404)

    await get_user_ops_log().record(
        thread_id or None,
        "node_tag",
        node_id,
        {"tags": list(tags)},
    )
    return JSONResponse({"ok": True, "node_id": node_id, "tags": tags})


@router.patch("/nodes/{node_id}/position")
async def update_node_position(node_id: str, request: Request) -> JSONResponse:
    """Persist the DAG-editor canvas position for a node.

    Body: ``{"x": float, "y": float}`` to set; ``{"x": null, "y": null}``
    to clear (auto-layout). Both fields must be present and either both
    numeric or both null.

    Spec: docs/design/dag-upgrade.md §2.5.
    """
    body = await request.json()
    if "x" not in body or "y" not in body:
        return JSONResponse(
            {"error": "x and y are required"}, status_code=400,
        )
    x = body["x"]
    y = body["y"]
    # Allow ints in addition to floats; reject bool (truthy ints) explicitly.
    def _num_or_none(v: object) -> bool:
        return v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))
    if not _num_or_none(x) or not _num_or_none(y):
        return JSONResponse(
            {"error": "x and y must both be numeric or both null"},
            status_code=400,
        )
    if (x is None) != (y is None):
        return JSONResponse(
            {"error": "x and y must both be set or both null"},
            status_code=400,
        )

    store = get_job_store()
    try:
        node = await store.update_node_position(
            node_id,
            float(x) if x is not None else None,
            float(y) if y is not None else None,
        )
    except KeyError:
        return JSONResponse({"error": "Node not found"}, status_code=404)
    return JSONResponse({
        "ok": True,
        "node_id": node.node_id,
        "position_x": node.position_x,
        "position_y": node.position_y,
    })
