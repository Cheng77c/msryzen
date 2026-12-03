"""Dual-panel canvas endpoints (dual_panel_design §3.3, §6, deferred #7).

REST surface backing the React Flow canvas:

Snapshots (persistent draft per thread+panel):
- `GET    /dag-snapshots`  → restore
- `POST   /dag-snapshots`  → upsert
- `DELETE /dag-snapshots`  → clear

Direct execution (#7 deferred — frontend skips chat-as-bus):
- `POST /dag/submit`       → submit_dag_oneshot (ephemeral DAG run)

The agent-side tools write the same store; this REST
surface lets the browser drive directly without forcing an LLM
round-trip per click. Submit returns the pre_ref immediately; clients
poll /trees or /nodes for status.
"""
from __future__ import annotations

import asyncio
import copy
import logging
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from topdown_agent.api.dag_normaliser import (
    flatten_to_v1,
    normalise_draft_dag,
)
from topdown_agent.api.deps import get_job_store, get_user_ops_log

logger = logging.getLogger(__name__)

router = APIRouter()


_PANELS = ("top-down", "bottom-up")


class SnapshotBody(BaseModel):
    thread_id: str
    panel: str
    steps: list[dict] = Field(default_factory=list)
    edges: list[dict] = Field(default_factory=list)
    selection: list[str] = Field(default_factory=list)
    source: str = Field(default="user")


class SnapshotV2Body(BaseModel):
    """Full v2 snapshot write — used by `useTabbedDraftSync` so multi-tab
    state (tabs array, active_tab_id, per-tab positions) round-trips
    losslessly. Backward-compat is on `POST /dag-snapshots` (v1 body)
    which the v1-only legacy hooks still use."""
    thread_id: str
    panel: str
    snapshot: dict  # validated lightly below; opaque storage


class SubmitDagBody(BaseModel):
    thread_id: str
    steps: list[dict] = Field(default_factory=list)
    edges: list[dict] = Field(default_factory=list)
    raw_paths: list[str] = Field(default_factory=list)
    fasta_path: str | None = None
    overrides: dict = Field(default_factory=dict)
    panel: str = "bottom-up"
    idempotency_key: str | None = None
    tab_id: str | None = None  # Phase A: optional; UI passes active tab
    annotation_path: str | None = None
    dataset_context: dict = Field(default_factory=dict)
    # Scoped runs (C2b): the step the run is anchored on and what to keep
    # around it. `seed_overrides` feeds a step a pinned version's products
    # instead of whatever its upstream most recently completed.
    target_step_id: str | None = None
    scope: str = "forward"
    seed_overrides: dict[str, list[str]] = Field(default_factory=dict)
    template_id: str | None = None  # see DagPreflightBody.template_id
    # Run every step afresh: reuse no earlier run and wait for none under way.
    force_rerun: bool = False
    # The graph-document version the caller meant to run; a different current
    # version is refused (409 STALE_TAB_VERSION). With a tab_id and no steps the
    # run is the tab as stored at that version.
    tab_version: int | None = None


class DagPreflightBody(BaseModel):
    thread_id: str = ""
    steps: list[dict] = Field(default_factory=list)
    edges: list[dict] = Field(default_factory=list)
    raw_paths: list[str] = Field(default_factory=list)
    fasta_path: str | None = None
    annotation_path: str | None = None
    dataset_context: dict = Field(default_factory=dict)
    panel: str = "bottom-up"
    tab_id: str | None = None
    tab_version: int | None = None  # see SubmitDagBody.tab_version
    target_step_id: str | None = None
    scope: str = "forward"
    overrides: dict = Field(default_factory=dict)  # as SubmitDagBody: checked like a run's
    # The template this graph was loaded from, when it was: its data
    # requirements apply to the graph (PF-6).
    template_id: str | None = None
    # True (the default) judges the graph as a submit would; False judges it as a
    # draft, where a tool that cannot run here is a warning, not an error (PF-29).
    submitting: bool = True


@router.get("/dag-snapshots")
async def get_snapshot(
    thread_id: str, panel: str, schema: str | None = None,
) -> JSONResponse:
    """Return a draft snapshot.

    Default shape is v1-flattened (Phase A backward-compat for the existing
    `useDraftSync` hook). Pass `?schema=v2` to receive the multi-tab v2
    shape — used by the upcoming `useTabbedDraftSync` hook.
    """
    if panel not in _PANELS:
        raise HTTPException(400, f"panel must be one of {_PANELS}")
    store = get_job_store()
    raw = await store.get_draft_dag_snapshot(thread_id, panel)
    if schema == "v2":
        return JSONResponse({"snapshot": normalise_draft_dag(raw)})
    return JSONResponse({"snapshot": flatten_to_v1(raw, panel=panel)})


@router.post("/dag-snapshots")
async def upsert_snapshot(body: SnapshotBody) -> JSONResponse:
    if body.panel not in _PANELS:
        raise HTTPException(400, f"panel must be one of {_PANELS}")
    if body.source not in ("user", "agent"):
        raise HTTPException(400, "source must be 'user' or 'agent'")
    from topdown_agent.runtime.graph_doc import note_legacy_write
    note_legacy_write("dag_snapshots_v1")
    store = get_job_store()
    dag = {
        "panel": body.panel,
        "steps": body.steps,
        "edges": body.edges,
        "selection": body.selection,
        "source": body.source,
    }
    updated_at = await store.save_draft_dag_snapshot(body.thread_id, body.panel, dag)
    return JSONResponse({"ok": True, "updated_at": updated_at})


@router.delete("/dag-snapshots")
async def delete_snapshot(thread_id: str, panel: str) -> JSONResponse:
    if panel not in _PANELS:
        raise HTTPException(400, f"panel must be one of {_PANELS}")
    from topdown_agent.runtime.graph_doc import note_legacy_write
    note_legacy_write("dag_snapshots_delete")
    store = get_job_store()
    deleted = await store.delete_draft_dag_snapshot(thread_id, panel)
    return JSONResponse({"ok": True, "deleted": deleted})


@router.post("/dag-snapshots/v2")
async def upsert_snapshot_v2(body: SnapshotV2Body) -> JSONResponse:
    """Store a full v2 multi-tab snapshot verbatim. Server only validates
    shape minimally and deletes no run records."""
    if body.panel not in _PANELS:
        raise HTTPException(400, f"panel must be one of {_PANELS}")
    snap = body.snapshot
    if not isinstance(snap, dict):
        raise HTTPException(400, "snapshot must be an object")
    if snap.get("schema_version") != 2:
        raise HTTPException(400, "snapshot.schema_version must be 2")
    if not isinstance(snap.get("tabs"), list) or not snap["tabs"]:
        raise HTTPException(400, "snapshot.tabs must be a non-empty list")
    if "active_tab_id" not in snap:
        raise HTTPException(400, "snapshot.active_tab_id is required")
    from topdown_agent.runtime.graph_doc import GraphDocError, check_snapshot_tabs

    try:
        check_snapshot_tabs(snap["tabs"])
    except GraphDocError as exc:
        return JSONResponse({"detail": str(exc), "code": exc.code}, status_code=400)
    # A tab missing from the snapshot loses nothing: its run records stay
    # (DEC-027 §1: closing never deletes; only deleting the session does).
    from topdown_agent.runtime.graph_doc import note_legacy_write
    note_legacy_write("dag_snapshots_v2")
    store = get_job_store()
    updated_at = await store.save_draft_dag_snapshot(body.thread_id, body.panel, snap)
    return JSONResponse({"ok": True, "updated_at": updated_at})


# ── graph_docs (migration 013) — one v3 graph document per thread ───────────


class GraphDocBody(BaseModel):
    thread_id: str
    doc: dict
    #: The version the client read before editing (migration 015). Optional
    #: for now — the agent-side writers do not carry one and the old browser
    #: build does not either; see design §6.3 and §10 P4 for the tightening.
    base_version: int | None = None
    #: The parameter keys the user edited in this write, ``{tab_id: {step_id: [key, ...]}}`` (P2-E,
    #: DEC-079 supplement). Labelled ``user`` even when the value equals the stored one. Only read,
    #: never validated: whatever is malformed in it is ignored.
    edited_keys: Any = None


def _parse_if_match(raw: str | None) -> int | None:
    """`If-Match: "3"` / `W/"3"` / `3` → 3. `*` and absence → no precondition."""
    if raw is None:
        return None
    token = raw.strip()
    if token in ("", "*"):
        return None
    if token.startswith("W/"):
        token = token[2:]
    token = token.strip('"')
    if not token.isdigit():
        raise HTTPException(400, f"If-Match must be a version number, got {raw!r}")
    return int(token)


async def _templates_for(tab: Any, thread_id: str | None) -> Any:
    """``{source_template_id: template}`` for a tab taken from a template (parameter labels need it).

    The tab's ``source_template_scope`` picks the user template or the official one, so a user template
    that shares an official id is the one its tab was taken from.
    """
    tid = tab.get("source_template_id") if isinstance(tab, dict) else None
    if not tid:
        return None
    try:
        adapter = _get_adapter()
    except Exception:  # noqa: BLE001 - no live manager: labels fall back to `user`
        return None
    from topdown_agent.agent.adapter import source_template
    from topdown_agent.api.presets import workspace_of
    from topdown_agent.service import registry

    ws_root = await workspace_of(thread_id)
    # in a thread, and outside any guard: a blocking read must fail loudly
    official = await asyncio.to_thread(adapter._get_workflow_templates)
    specs = await asyncio.to_thread(lambda: registry.view(ws_root).tools)
    tpl = await asyncio.to_thread(source_template, official, tid, tab.get("source_template_scope"), ws_root, specs)
    return {tid: tpl} if tpl is not None else None


async def _tag_labels(prev: dict | None, doc: dict, thread_id: str | None, edited: Any) -> None:
    """Label what the browser changed ``user``, resolving each tab's own template."""
    from topdown_agent.runtime import param_record

    for tab in doc.get("tabs") or []:
        templates = await _templates_for(tab, thread_id)
        param_record.tag_user_doc(prev, {"tabs": [tab]}, templates, edited=edited)


@router.get("/graph-docs")
async def get_graph_doc(thread_id: str) -> JSONResponse:
    doc, version = await get_job_store().get_graph_doc_with_version(thread_id)
    return JSONResponse(
        {"doc": doc, "version": version}, headers={"ETag": f'"{version}"'},
    )


@router.put("/graph-docs")
async def put_graph_doc(
    body: GraphDocBody,
    if_match: str | None = Header(default=None, alias="If-Match"),
) -> JSONResponse:
    """Store a whole v3 document.

    Optimistic concurrency (design §6.3): pass the version last read as
    `base_version` (or `If-Match`). A stale one means somebody — the agent,
    or this thread in another tab — has written since, and the whole write is
    refused with 409 **carrying the current document**, so the client can
    merge and retry without a second GET (and without the race that re-GET
    would open). Without a version, PUT is refused with 428; use PATCH /graph-docs.
    """
    from topdown_agent.runtime.graph_doc import GraphDocConflict, GraphDocError

    header_version = _parse_if_match(if_match)
    if (
        body.base_version is not None
        and header_version is not None
        and body.base_version != header_version
    ):
        raise HTTPException(
            400,
            f"base_version {body.base_version} and If-Match {header_version} disagree",
        )
    base_version = body.base_version if body.base_version is not None else header_version
    if base_version is None:
        return JSONResponse(
            {"detail": "PUT /graph-docs requires base_version or If-Match; use PATCH /graph-docs",
             "code": "PRECONDITION_REQUIRED"},
            status_code=428,
        )
    doc = body.doc
    # what the browser changed in a step's parameters is labelled `user` (Q4)
    try:
        await _tag_labels(await get_job_store().get_graph_doc(body.thread_id), doc, body.thread_id,
                          body.edited_keys)
    except Exception:  # noqa: BLE001 - labels are a record; a write must not fail for damaged data in it
        logger.warning("parameter labels not written", exc_info=True)
    from topdown_agent.runtime import sample_manifest
    try:
        await sample_manifest.check_doc_refs(
            get_job_store(), doc, await get_job_store().get_graph_doc(body.thread_id))
    except sample_manifest.ManifestError as exc:
        return JSONResponse({"detail": exc.message, "code": exc.code}, status_code=400)
    try:
        updated_at, version = await get_job_store().save_graph_doc(
            body.thread_id, doc, base_version=base_version,
        )
    except GraphDocError as exc:
        return JSONResponse({"detail": str(exc), "code": exc.code}, status_code=400)
    except GraphDocConflict as exc:
        return JSONResponse(
            {"ok": False, "error": "conflict", "version": exc.version, "doc": exc.doc},
            status_code=409,
            headers={"ETag": f'"{exc.version}"'},
        )
    return JSONResponse(
        {"ok": True, "updated_at": updated_at, "version": version},
        headers={"ETag": f'"{version}"'},
    )


_PRECHECK_RETRIES = 5
#: Test seam (rule 17): switching it off must turn the same-request-new-tab test red. Never changed in production.
_CHECK_NEW_TABS = True


class GraphDocPatchBody(BaseModel):
    thread_id: str
    #: Per-tab operations (design 2.2): ``set_fields`` / ``create_tab`` / ``close`` / ``reopen`` /
    #: ``exclude``, each with the client's ``op_id``. Shape is checked by the store.
    ops: list[Any]


@router.patch("/graph-docs")
async def patch_graph_doc(body: GraphDocPatchBody) -> JSONResponse:
    """Conditional per-tab writes (design 2.2). 200 when every op was applied or replayed; 409 when
    some conflict — both carry the current document, so the client never needs a second GET.
    400 for a malformed op, a bad sample reference or an invalid document; 404 ``TAB_MISSING``
    for an op on a tab that does not exist (nothing is applied then)."""
    from topdown_agent.repos.graph_docs import PATCH_ORDER, PatchPrecheckStale, check_patch_ops, doc_stamps, op_digest
    from topdown_agent.runtime import sample_manifest
    from topdown_agent.runtime.graph_doc import GraphDocError

    store = get_job_store()
    try:
        raw_ops = check_patch_ops(body.ops)
        digests = [op_digest(o) for o in raw_ops]      # of the op as sent, before labels are added below
        for _attempt in range(_PRECHECK_RETRIES):
            ops = copy.deepcopy(raw_ops)
            # P5-W2: a replay (same op_id, same content) is answered from the ledger; its content is
            # not checked again (a sample reference may have gone bad since it was applied)
            seen = await store.graph_doc_op_digests(body.thread_id)
            replays = {o["op_id"] for o, d in zip(raw_ops, digests) if seen.get(o["op_id"]) == d}
            # what a PUT does before it writes, for the one tab each op names (never a second tab, never the whole doc)
            prev = await store.get_graph_doc(body.thread_id)
            checked = doc_stamps(prev, [o for o in ops if o["op_id"] not in replays])
            # B1: the document the ops will produce, in apply order: a tab made earlier in the same request is
            # a tab like any other (create_tab first, as the store runs them)
            tabs = {(t.get("panel"), t.get("tab_id")): t for t in (prev or {}).get("tabs") or [] if isinstance(t, dict)}
            for i in sorted(range(len(ops)), key=lambda i: PATCH_ORDER[ops[i]["op"]]):
                o = ops[i]
                if o["op_id"] in replays:
                    continue
                if o["op"] == "create_tab":
                    if _CHECK_NEW_TABS:
                        tabs.setdefault((o["panel"], o["tab"]["tab_id"]), {**copy.deepcopy(o["tab"]), "panel": o["panel"]})
                    if o["tab"].get("samples") is not None:
                        await sample_manifest.check_doc_refs(store, {"tabs": [o["tab"]]}, prev)
                    continue
                tab = tabs.get((o["panel"], o.get("tab_id")))
                if o["op"] == "set_fields" and tab is not None:
                    pseudo = {"tabs": [{**copy.deepcopy(tab), **copy.deepcopy(o["fields"])}]}
                    if "steps" in o["fields"]:
                        try:
                            await _tag_labels(prev, pseudo, body.thread_id, o.get("edited_keys"))
                            o["fields"]["steps"] = pseudo["tabs"][0]["steps"]
                        except Exception:  # noqa: BLE001 - labels are a record; a write must not fail for damaged data in it
                            logger.warning("parameter labels not written", exc_info=True)
                    if "samples" in o["fields"]:
                        await sample_manifest.check_doc_refs(store, pseudo, prev)
                    tabs[(o["panel"], o["tab_id"])] = pseudo["tabs"][0]
            try:
                # N2: the write re-checks, inside its transaction, that the tabs read above are still as read
                res = await store.patch_graph_doc(body.thread_id, ops, digests=digests, checked=checked,
                                                  replays=replays)
                break
            except PatchPrecheckStale:
                continue
        else:
            return JSONResponse({"detail": "the document keeps changing; retry", "code": "BUSY"}, status_code=503)
    except sample_manifest.ManifestError as exc:
        return JSONResponse({"detail": exc.message, "code": exc.code}, status_code=400)
    except GraphDocError as exc:
        return JSONResponse({"detail": str(exc), "code": exc.code},
                            status_code=404 if exc.code == "TAB_MISSING" else 400)
    return JSONResponse(
        {"ok": not res["conflicts"], **res},
        status_code=409 if res["conflicts"] else 200,
        headers={"ETag": f'"{res["version"]}"'},
    )


# ── per-tab run history: the tab's runs rows ────────────────────────────────


@router.get("/dag-tab-runs")
async def list_tab_runs(
    thread_id: str,
    tab_id: str,
    panel: str = "bottom-up",
    limit: int = 20,
    offset: int = 0,
) -> JSONResponse:
    """List run history for a (thread, panel, tab) — newest first."""
    if panel not in _PANELS:
        raise HTTPException(400, f"panel must be one of {_PANELS}")
    if limit < 1 or limit > 100:
        raise HTTPException(400, "limit must be 1..100")
    if offset < 0:
        raise HTTPException(400, "offset must be ≥ 0")
    store = get_job_store()
    runs = await store.list_tab_runs(
        thread_id=thread_id, panel=panel, tab_id=tab_id,
        limit=limit, offset=offset,
    )
    return JSONResponse({"runs": await _with_run_summaries(store, runs)})


async def _with_run_summaries(store, runs: list[dict]) -> list[dict]:
    """Each run item gets ``steps_total/steps_completed/steps_failed/first_failure`` (design
    tab-session-naming-a §2.4). Additive; an item whose counts cannot be read keeps its old shape."""
    from topdown_agent.service import registry, run_summary
    out: list[dict] = []
    snaps: list[dict] = []          # each item's frozen steps, parallel to ``out``
    for r in runs:
        try:
            nodes = await store.list_nodes_by_job_group(r["job_group_id"])
            full = await store.get_tab_run(r["run_id"])
            item = run_summary.run_item(nodes, r.get("step_errors"),
                                        (full or {}).get("dag_snapshot"), lambda sid: sid)
            out.append({**run_summary.history_row(r), **item})
            snaps.append((full or {}).get("dag_snapshot") or {})
        except Exception:  # noqa: BLE001
            out.append(run_summary.history_row(r))
            snaps.append({})
    if any(i.get("first_failure") for i in out):
        tools = (await asyncio.to_thread(registry.view, None)).tools
        for item, snap in zip(out, snaps):
            ff = item.get("first_failure")
            if ff:
                step = next((s for s in snap.get("steps") or []
                             if isinstance(s, dict) and s.get("step_id") == ff["step_id"]), {})
                ff["label"] = (step.get("title") or step.get("label")
                               or getattr(tools.get(step.get("tool")), "label", None)
                               or step.get("tool") or ff["step_id"])
    return out


@router.get("/dag-tab-runs/steps/{step_id}")
async def list_step_runs(
    step_id: str,
    thread_id: str,
    tab_id: str,
    panel: str = "bottom-up",
    shards: Literal["all"] | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    cursor: str | None = Query(None, max_length=4096),
) -> JSONResponse:
    """One canvas step's version history — every run of it, newest first.

    Carries each run's params and result facts, which the latest-per-step
    `/dag-tab-status` does not: pinning a version and spotting a stale step
    both need to compare against what a particular run actually used.
    """
    if panel not in _PANELS:
        raise HTTPException(400, f"panel must be one of {_PANELS}")
    from topdown_agent.runtime.node_origin import execution_facts, resolve_origin_safe

    store = get_job_store()
    try:
        result = await store.list_nodes_by_tab_step(
            thread_id=thread_id, tab_id=tab_id, panel=panel, step_id=step_id,
            shards=shards == "all", limit=limit, offset=offset, cursor=cursor,
        )
    except ValueError as exc:
        raise HTTPException(422, "invalid history cursor") from exc
    if shards == "all":
        nodes, total, next_cursor = result
        origin_ids = list({str(n.metadata["reused_from"]) for n in nodes
                           if not n.output_dir and n.status == "COMPLETED"
                           and n.metadata.get("reused_from")})
        origins = {n.node_id: n for n in await store.list_nodes_by_ids(origin_ids)}

        class PageOrigins:
            async def get_node(self, node_id):
                return origins.get(node_id)

        origin_store = PageOrigins()
    else:
        nodes = result
        origin_store = store
    runs = []
    for node in nodes:
        # a step that reused an earlier run's products has no execution record of its
        # own: its facts are its origin's (P4-A2)
        origin = await resolve_origin_safe(origin_store, node)
        facts = execution_facts(origin.node) if origin.node is not None else None
        runs.append({
            "node_id": node.node_id,
            **({"step_key": node.metadata.get("workflow_step_id")} if shards == "all" else {}),
            "status": node.status,
            "submitted_at": node.submitted_at,
            "finished_at": node.finished_at,
            "duration_seconds": node.duration_seconds,
            "output_files": list(node.output_files),
            "params": dict(node.params or {}),
            "via": origin.via,
            **({"facts": facts} if facts is not None else {}),
        })
    if shards == "all":
        next_offset = offset + len(runs)
        return JSONResponse({"runs": runs, "total": total,
                             "next_cursor": next_cursor,
                             "next_offset": next_offset if cursor is None and next_offset < total else None})
    return JSONResponse({"runs": runs})


@router.get("/dag-compare")
async def dag_compare(
    thread_id: str,
    tab_ids: str | None = None,
    node_ids: str | None = None,
    runs: str | None = None,
    baseline: str | None = None,
    write: bool = True,
) -> JSONResponse:
    """Compare 2-6 tabs (or same-tool nodes) of one conversation: metrics (a difference only
    where the definitions agree), parameter differences, product overlap (P4-B1).

    With ``write`` (the default) the answer is also kept as ``compare.json`` / ``compare.md``
    under the baseline's run directory, where an agent reads it with bash."""
    from topdown_agent.runtime import compare as compare_mod, deletion_gate

    def names(raw: str | None) -> list[str] | None:
        return [x.strip() for x in raw.split(",")] if raw else None

    if write:
        try:
            deletion_gate.ensure_not_deleting(thread_id)
        except deletion_gate.SessionDeletingError as exc:
            # the shape thread_gate's middleware answers with, which the front end tells apart by `code`
            return JSONResponse({"code": exc.error_code, "message": str(exc), "details": []},
                                status_code=409)
    # "g1,,g3": an empty slot means that tab's live view
    run_list = [r or None for r in raw] if (raw := names(runs)) is not None else None
    try:
        doc = await compare_mod.compare(
            get_job_store(), thread_id, tab_ids=names(tab_ids), node_ids=names(node_ids),
            runs=run_list, baseline=baseline, write=write)
    except compare_mod.CompareError as exc:
        return JSONResponse({"ok": False, "error_code": exc.code, "message": exc.message},
                            status_code=exc.status)
    return JSONResponse(doc)


@router.get("/dag-tab-runs/{run_id}")
async def get_tab_run(run_id: str) -> JSONResponse:
    store = get_job_store()
    row = await store.get_tab_run(run_id)
    if row is None:
        raise HTTPException(404, f"run {run_id} not found")
    from topdown_agent.service.run_summary import history_row
    return JSONResponse({"run": history_row(row)})


@router.delete("/dag-tab-runs/{run_id}")
async def delete_tab_run(run_id: str) -> JSONResponse:
    """Gone (D10, DEC-043 §1): run records are deleted only together with their
    session. Nothing in the front end called this."""
    return JSONResponse(
        {"ok": False, "error_code": "GONE",
         "message": "run records are removed only when their session is deleted"},
        status_code=410,
    )


# ── #7 Direct execution endpoints ───────────────────────────────────────────


def _get_adapter():
    """Resolve an AgentAdapter bound to the live JobManager.

    Mirrors how studio_entry wires the agent: we reuse the same JobManager
    set via api.deps.set_job_manager so REST + chat see one process. Tests
    that don't wire a manager will fall through to 503 — by design.
    """
    from pathlib import Path

    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.api.deps import get_job_manager, get_thread_store
    from topdown_agent.workspace import WorkspaceResolver

    jm = get_job_manager()
    svc = jm._service  # type: ignore[attr-defined]
    workspace_root = Path(jm._workspace_root)  # type: ignore[attr-defined]
    resolver = WorkspaceResolver(get_thread_store())
    return AgentAdapter(jm, svc, workspace_root, resolver=resolver)


@router.post("/dag/preflight")
async def preflight_dag(body: DagPreflightBody) -> JSONResponse:
    """Validate semantic/data constraints and expose implicit runtime wiring."""
    if body.panel not in _PANELS:
        raise HTTPException(400, f"panel must be one of {_PANELS}")
    try:
        report = await _get_adapter().preview_dag_execution(
            steps=body.steps,
            edges=body.edges,
            thread_id=body.thread_id,
            panel=body.panel,
            tab_id=body.tab_id,
            raw_paths=body.raw_paths,
            fasta_path=body.fasta_path,
            annotation_path=body.annotation_path,
            dataset_context=body.dataset_context,
            submitting=body.submitting,
            target_step_id=body.target_step_id,
            scope=body.scope,
            source_template_id=body.template_id,
            by_user=True,
            tab_version=body.tab_version,
            overrides=body.overrides,
        )
        return JSONResponse(report, status_code=200 if report["valid"] else 400)
    except Exception as exc:  # noqa: BLE001
        logger.exception("/dag/preflight failed")
        return JSONResponse(
            {
                "valid": False,
                "errors": [{
                    "severity": "error",
                    "code": "INVALID_DAG",
                    "field": "$dag",
                    "message": str(exc),
                }],
                "warnings": [],
                "execution_plan": {
                    "requires_confirmation": False,
                    "implicit_dependencies": [],
                },
            },
            status_code=400,
        )


@router.post("/dag/submit")
async def submit_dag(body: SubmitDagBody) -> JSONResponse:
    """Fire-and-forget one-shot DAG submission. Returns pre_ref immediately."""
    if body.panel not in _PANELS:
        raise HTTPException(400, f"panel must be one of {_PANELS}")
    if body.thread_id and body.tab_id:
        from topdown_agent.runtime.graph_doc import is_closed

        doc = await get_job_store().get_graph_doc(body.thread_id)
        if any(isinstance(t, dict) and t.get("tab_id") == body.tab_id and t.get("panel") == body.panel
               and is_closed(t) for t in (doc or {}).get("tabs") or []):
            return JSONResponse(
                {"ok": False, "error_code": "TAB_CLOSED",
                 "message": f"tab {body.tab_id!r} is closed; reopen it before running it"},
                status_code=409,
            )
    try:
        adapter = _get_adapter()
        pre_ref, _task = await adapter.submit_dag_oneshot(
            steps=body.steps,
            edges=body.edges,
            raw_paths=body.raw_paths,
            fasta_path=body.fasta_path,
            overrides=body.overrides,
            idempotency_key=body.idempotency_key,
            thread_id=body.thread_id,
            panel=body.panel,
            tab_id=body.tab_id,
            annotation_path=body.annotation_path,
            target_step_id=body.target_step_id,
            scope=body.scope,
            seed_overrides=body.seed_overrides,
            dataset_context=body.dataset_context,
            source_template_id=body.template_id,
            force_rerun=body.force_rerun,
            tab_version=body.tab_version,
            by_user=True,       # the workbench: the user's own decision (DEC-176)
        )
        # The run is already going: a bookkeeping failure here (PF-25: "database
        # is locked") must not turn into a 500 that makes the client believe
        # nothing started.
        try:
            await get_user_ops_log().record(
                body.thread_id or None,
                "dag_submit",
                None,
                {
                    "panel": body.panel,
                    "step_count": len(body.steps),
                    "tab_id": body.tab_id,
                },
            )
        except Exception:  # noqa: BLE001
            logger.exception("/dag/submit: user-ops log failed after the run started")
        return JSONResponse({"ok": True, "pre_ref": pre_ref})
    except Exception as exc:  # noqa: BLE001
        logger.exception("/dag/submit failed")
        from topdown_agent.workspace import WorkspaceNotSelectedError, WorkspacePathNotFoundError
        if isinstance(exc, WorkspaceNotSelectedError):
            # 400, not 409: same code and status as the sibling refusal in POST /autosearch and
            # the other /dag/submit refusals, which the client already handles as "fix the
            # request, then resubmit". The fix is to pick a workspace for the thread.
            return JSONResponse(
                {"ok": False, "error_code": "WORKSPACE_NOT_SELECTED",
                 "message": f"[WORKSPACE_NOT_SELECTED] {exc}", "codes": ["WORKSPACE_NOT_SELECTED"]},
                status_code=400,
            )
        if isinstance(exc, WorkspacePathNotFoundError):
            # An input that is not there is a refusal with a code, not a crash (PF-30).
            return JSONResponse(
                {"ok": False, "error_code": "INPUT_NOT_FOUND",
                 "message": f"[INPUT_NOT_FOUND] {exc}", "codes": ["INPUT_NOT_FOUND"]},
                status_code=400,
            )
        # Validation errors get INVALID_DAG; runtime issues bubble through
        from topdown_agent.agent.adapter import ReuseMismatchError
        from topdown_agent.runtime import run_table
        from topdown_agent.runtime.plan_run import StaleTabVersion
        from topdown_agent.templates.loader import TemplateValidationError
        if isinstance(exc, run_table.RunRecordFailed):
            # Nothing was started: say so, and let the client retry.
            return JSONResponse(
                {"ok": False, "error_code": exc.code, "message": str(exc), "codes": exc.codes},
                status_code=503,
            )
        if isinstance(exc, (run_table.RunActive, StaleTabVersion)):
            # The tab already has a run going, or was edited since the caller read it.
            # RUN_ACTIVE names the run that is going, so the client can offer to cancel it.
            extra = ({"job_group_id": exc.job_group_id}
                     if isinstance(exc, run_table.RunActive) else {})
            return JSONResponse(
                {"ok": False, "error_code": exc.code, "message": str(exc), "codes": exc.codes,
                 **extra},
                status_code=409,
            )
        if isinstance(exc, ReuseMismatchError):
            code = exc.code
        else:
            code = (
                "INVALID_DAG"
                if isinstance(exc, TemplateValidationError) else "RUNTIME_ERROR"
            )
        extra = {"codes": exc.codes} if getattr(exc, "codes", None) else {}
        extra.update(getattr(exc, "refusal", None) or {})     # PD-2: bad_files / ok_files
        return JSONResponse(
            {"ok": False, "error_code": code, "message": str(exc), **extra},
            status_code=500 if code == "RUNTIME_ERROR" else 400,
        )


@router.get("/dag/runs/{run_id}/params")
async def run_params(run_id: str) -> JSONResponse:
    """What a run did with each parameter: template, graph, effective, who wrote it, and why it
    was overridden (Q4). ``run_id`` or the ``job_group_id`` of the submission.

    The effective values are the nodes' own: what the run was started with, and what the tool
    changed while building its command (``params_effective``). A reused step shows the node it
    reuses, not this run's plan; a step with several nodes (shards) shows each one."""
    from topdown_agent.runtime import param_record
    from topdown_agent.service.specs import TOOL_SPECS

    store = get_job_store()
    row = await store.get_run(run_id=run_id) or await store.get_run(job_group_id=run_id)
    if row is None:
        raise HTTPException(404, f"run {run_id} not found")
    snapshot = await store.get_run_plan(row["run_id"])
    plan = snapshot.get("params")
    plan_steps = (plan or {}).get("steps") or {}
    nodes = await store.list_nodes_by_job_group(row["job_group_id"])

    async def entry(node_id: str, step: str, shard: str | None, reused: bool, source_id: str | None,
                    source_node) -> dict:
        meta = (source_node.metadata or {}) if source_node is not None else {}
        rec = meta.get("param_record") if isinstance(meta.get("param_record"), dict) else None
        out = {"node_id": node_id, "step": step, "shard": shard, "reused": reused,
               "source_node_id": source_id, "recorded": rec is not None, "effective": None, "overrides": []}
        if rec is not None:
            used = (meta.get("execution") or {}).get("params_effective") if isinstance(
                meta.get("execution"), dict) else None
            values = dict(rec.get("effective") or {})
            adjusted = param_record.tool_adjustments(
                values, used, set(getattr(TOOL_SPECS.get(source_node.tool), "param_defs", None) or ()),
                rec.get("overrides"),
                heap=(meta.get("execution") or {}).get("heap") if isinstance(meta.get("execution"), dict) else ())
            values.update({a["k"]: a["to"] for a in adjusted})
            out.update(effective=values, overrides=list(rec.get("overrides") or []) + adjusted)
        return out

    entries: list[dict] = []
    for n in nodes:
        meta = n.metadata or {}
        step, shard = param_record.split_step_label(str(meta.get("workflow_step_id") or ""), plan_steps)
        if step not in plan_steps:
            continue
        origin = meta.get("reused_from")
        entries.append(await entry(
            n.node_id, step, shard, bool(origin), str(origin) if origin else None,
            (await store.get_node(str(origin))) if origin else n))
    # a step the run carried over from an earlier one (scoped rerun) has no node of its own here;
    # a sharded one is read shard by shard, each from the node that ran it
    have = {e["step"] for e in entries}
    for step, prior in (snapshot.get("reused") or {}).items():
        if step not in plan_steps or step in have or not isinstance(prior, dict):
            continue
        shards = prior.get("shards") if isinstance(prior.get("shards"), dict) else {}
        origins = [(str(key), sp.get("node_id")) for key, sp in shards.items() if isinstance(sp, dict)]
        for shard, node_id in origins or [(None, prior.get("node_id"))]:
            if node_id:
                entries.append(await entry(str(node_id), step, shard, True, str(node_id),
                                           await store.get_node(str(node_id))))
    return JSONResponse({"run_id": row["run_id"], "recorded": plan is not None,
                         "tags_inferred": bool((plan or {}).get("tags_inferred")),
                         "effective_hash": (plan or {}).get("effective_hash"),
                         "steps": param_record.assemble_run_view(plan_steps, entries)})


class DecisionBody(BaseModel):
    action: str
    exclude: list[str] | None = None
    expect_pass: int
    actor: str | None = None        # who the caller says it is; no authentication (D14)
    reason: str | None = None


def _decision_error(exc: Any) -> HTTPException:
    return HTTPException(exc.status, detail={"code": exc.code, "message": exc.message})


@router.get("/dag/runs/{job_group_id}/decision")
async def get_run_decision(job_group_id: str) -> JSONResponse:
    """The decision a run waits for (P3-A4): what failed, what may be done, and the log. A run
    that waits for nothing answers its state and the log with an empty ``offered``."""
    from topdown_agent.api.deps import get_job_manager
    from topdown_agent.runtime import run_table

    try:
        store = get_job_manager()._store
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    run = await store.get_run(job_group_id=job_group_id)
    if run is None:
        raise HTTPException(404, f"run {job_group_id} not found")
    rows = await store.get_decisions(run["run_id"])
    offer = run_table.pending_offer(rows) if run["state"] == run_table.NEEDS_DECISION else None
    history = [{"kind": r["kind"], "pass": r["pass_no"], "action": r["action"],
                "at": r["created_at"], "pass_started_at": r["pass_started_at"],
                "detail": r["payload"] if r["kind"] != "offered" else {
                    "failed_count": len((r["payload"] or {}).get("failed", [])),
                    # which shards failed in that pass (no messages): the screen counts how often
                    # the same shard has failed (P3-D2)
                    "failed": [{"step_id": f.get("step_id"), "sample_key": f.get("sample_key")}
                               for f in (r["payload"] or {}).get("failed", []) if isinstance(f, dict)]}}
               for r in rows]
    # the manifest version this run was made from (its frozen plan): what an exclusion written to
    # the graph has to be bound to (P3-D2)
    snap = (await store.get_run_plan(run["run_id"])).get("samples") or {}
    return JSONResponse({"state": run["state"], "pass": run_table.current_pass(rows),
                         "offered": offer["payload"] if offer else None, "history": history,
                         "samples": ({"manifest_id": snap.get("manifest_id"), "version": snap.get("version")}
                                     if snap.get("manifest_id") else None)})


@router.post("/dag/runs/{job_group_id}/decision")
async def post_run_decision(job_group_id: str, body: DecisionBody) -> JSONResponse:
    """Decide a run that waits (P3-A4): ``retry_failed`` runs only the failed samples again;
    ``exclude_and_continue`` leaves the samples in ``exclude`` out (it must name every failed
    one) and goes on. 400 ``DECISION_INCOMPLETE`` / ``DECISION_EMPTY`` / ``DECISION_INVALID``;
    409 ``DECISION_ALREADY_TAKEN`` / ``DECISION_NOT_PENDING``."""
    from topdown_agent.runtime import run_table

    try:
        out = await _get_adapter().decide_run(
            job_group_id, body.action, exclude=body.exclude, expect_pass=body.expect_pass,
            actor=body.actor or "user", entry="rest", reason=body.reason)
    except run_table.DecisionError as exc:
        raise _decision_error(exc) from exc
    return JSONResponse({"ok": True, **out})


class CancelRunBody(BaseModel):
    reason: str | None = None


@router.post("/dag/runs/{job_group_id}/cancel")
async def cancel_run(job_group_id: str, body: CancelRunBody | None = None) -> JSONResponse:
    """Cancel a whole run: every step still going and every step still queued.

    ``job_group_id`` is the ``pre_ref.job_group_id`` a submission returned.
    The run's summary becomes CANCELLED, or stays FAILED when a step had failed
    before the cancel (``tab_summary``). 404 when this process knows no such run.
    """
    from topdown_agent.api.deps import get_job_manager

    try:
        jm = get_job_manager()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    out = await jm.cancel_group(job_group_id, body.reason if body else None)
    if not out["found"]:
        raise HTTPException(404, f"run {job_group_id} not found")
    body_out: dict = {
        "ok": True,
        "job_group_id": job_group_id,
        "nodes_cancelled": out["nodes"],
        "task_cancelled": out["task_cancelled"],
    }
    if "outcome" in out:
        body_out["outcome"] = out["outcome"]
        if out["outcome"] in ("contended", "left", "error"):
            # nothing booked the cancel: not the success the same body would otherwise claim
            body_out["ok"] = False
            body_out["message"] = "取消未能完成，运行仍未结束，请稍后重试"
            return JSONResponse(body_out, status_code=409)
    if out.get("foreign_owner"):
        body_out["foreign_owner"] = True
        body_out["message"] = "该运行由另一个后端进程执行，已登记取消请求，本进程未终止它"
    return JSONResponse(body_out)
