"""Approval workflow logic extracted from graph.py.

Contains approval-payload construction, approval response validation, and
job-ref extraction from tool results.  These are pure business-logic functions
that the graph nodes delegate to, keeping the graph layer focused on
orchestration.

There are three flavours of approval:

* **Runner approvals** — ``run_workflow``. The steps that would run, after tab
  resolution and scope pruning, so what the card shows is what executes. Built
  by :func:`build_run_workflow_approval` on the canonical payload
  :func:`build_runner_pending`.
* **Graph-change approvals** — ``edit_workflow`` when the batch does something
  destructive. What the call changes, plus the preflight of the graph it would
  leave behind. Built by :func:`build_edit_workflow_approval`.
* **Generic permission asks** — workspace-boundary elevation, quota gating, and
  any other risk-based ask. Built by :func:`build_generic_approval`.

The *decision* of whether a given tool call needs an ask/deny (the mode ×
risk × hardline matrix, keyed on the operation) lives in
:mod:`topdown_agent.agent.permissions` (``decide()``); this module no longer
decides — it only constructs the pending-approval payloads once the gate has
determined an ask is required, and validates the user's response.
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path, PureWindowsPath
from typing import Any

from langchain_core.messages import ToolMessage

from topdown_agent.agent import approval_summary
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools._shared import error_envelope, exception_to_error, own_message, tool_error
from topdown_agent.workspace import WorkspaceError

_NEXT_REAPPROVE = "Issue the operation again; the user is asked to approve it afresh."

# ── ID generation ─────────────────────────────────────────────────────────────

def compute_idempotency_key(thread_id: str, tool_name: str, args: dict) -> str:
    payload = f"{thread_id}:{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=True)}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def compute_approval_id(thread_id: str, tool_name: str, args: dict,
                       *, graph: str = "") -> str:
    """The identity of "this operation", as the turn's denial record uses it.

    ``graph`` is what the operation would act on, for the two tools whose args
    do not describe it: ``run_workflow`` takes a tab id and a scope, and
    ``edit_workflow`` an op list — neither says what the flow chart holds. A
    rejected run therefore kept its id after the agent rebuilt the graph the
    user had just objected to, and the gate answered the new submission with
    "该操作本轮已被拒绝" instead of showing a new card (B6).
    """
    payload = f"{thread_id}:{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=True)}"
    if graph:
        payload = f"{payload}:{graph}"
    short = hashlib.sha256(payload.encode()).hexdigest()[:8]
    return f"approval:{thread_id}:{short}"


def graph_fingerprint(tab: dict) -> str:
    """A tab's content, normalised: what runs, with what, wired how.

    Layout is deliberately out: moving a node on the canvas must not turn a
    re-submission of the very same run into a new approval, or the turn's
    denial record would never match anything again.
    """
    steps = [
        {"step_id": s.get("step_id"), "tool": s.get("tool"),
         "params": s.get("params") or {}, "inputs": s.get("inputs") or {},
         "map_over": s.get("map_over"), "pinned_run": s.get("pinned_run")}
        for s in (tab or {}).get("steps") or []
    ]
    # Which sample manifest version the tab runs on, and which samples it leaves out (a set).
    samples = (tab or {}).get("samples")
    if isinstance(samples, dict):
        samples = {"manifest_id": samples.get("manifest_id"), "version": samples.get("version"),
                   "excluded": sorted(str(k) for k in samples.get("excluded") or [])}
    edges = sorted(
        (str(e.get("from") or e.get("src") or ""), str(e.get("to") or e.get("dst") or ""))
        for e in (tab or {}).get("edges") or []
    )
    payload = json.dumps({"steps": steps, "edges": edges, "samples": samples},
                         sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


#: What the tools node tells a run it was approved as: ``{tab_id: core fingerprint}`` (DEC-112).
#: Read by ``run_workflow._start`` and carried into ``plan_run``, which compares it against the
#: very read that decides what runs.
EXPECTED_RUN_FPS: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "approval_expected_run_fps", default=None)

STALE_MESSAGE = ("The workflow changed after it was approved, so this run was not started. "
                 "Issue run_workflow again; the user will be shown the run as it is now.")


def stale_message(changed: list[str] | None = None) -> str:
    """STALE_MESSAGE, naming the tabs that changed when the start covered several."""
    tabs = [t for t in (changed or []) if t]
    if len(tabs) < 1:
        return STALE_MESSAGE
    return (f"{STALE_MESSAGE} Changed since the approval: tab {', '.join(tabs)}. "
            "A multi-tab start is all or nothing: no tab was started.")


#: A fingerprint nothing can equal: a failed read must not switch the recheck off.
UNREADABLE_FPS = {"": "unreadable"}


def reuse_signature(reused: dict[str, dict] | None) -> Any:
    """Where each reused step's products come from, as ``plan_run`` resolves it:
    ``{step: [source, node_id]}``. ``None`` when the plan could not be made."""
    if reused is None:
        return None
    return {k: [(r or {}).get("source"), (r or {}).get("node_id")] for k, r in sorted(reused.items())}


def _reused_of(preview: dict) -> dict[str, list]:
    """``{step: [source, node_id]}`` from ``preview_scoped_run`` (a preview that only has the
    source labels gives no node id)."""
    nodes = preview.get("reused_nodes")
    if nodes is not None:
        return {k: list(v) for k, v in nodes.items()}
    return {k: [v, None] for k, v in (preview.get("reused") or {}).items()}


def run_core_fingerprint(
    tab: dict, *, raw_paths: list[str], fasta_path: str | None, scope: str,
    target_step_id: str | None, annotation_path: str | None,
    dataset_context: dict | None, reused: Any,
    draft_tools: list[str] | tuple[str, ...] | None = None,
) -> str:
    """What one run would run and on what — the part an approval is bound to.

    The inputs are taken the way ``plan_run`` takes them (plan_run.py, step 2): the spectra and the
    protein library each from the call, else from the tab (a tab that points at a sample manifest
    reads its spectra from the manifest, which the graph part already covers). The thread's exposed
    files are deliberately not here: they decide whether a file can be read, not which file is
    read, and the first run of a batch changes them.
    """
    tab = tab or {}
    raw = [str(p) for p in raw_paths]
    if not raw and tab.get("raw_paths") and tab.get("samples") is None:
        raw = [str(p) for p in tab["raw_paths"]]
    fasta = fasta_path or (str(tab["fasta_path"]) if tab.get("fasta_path") else "")
    body: dict[str, Any] = {
        "graph": graph_fingerprint(tab), "tab_id": tab.get("tab_id"),
        "scope": scope, "target": target_step_id, "raw": raw, "fasta": str(fasta or ""),
        "annotation_path": annotation_path or "",
        "dataset_context": dict(dataset_context or tab.get("dataset_context") or {}),
        "reused": reused,
    }
    clean_drafts = sorted({str(n).strip() for n in (draft_tools or ()) if isinstance(n, str) and str(n).strip()})
    if clean_drafts:
        body["draft_tools"] = clean_drafts
    payload = json.dumps(body, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


async def run_core_fingerprints(adapter: AgentAdapter, thread_id: str, tc_args: dict) -> dict[str, str]:
    """``{tab_id: core fingerprint}`` for a ``run_workflow`` start, from the tab as it is now.

    One entry per planned run: a single start names one tab, a multi-tab start (``tab_ids``)
    one entry per tab; the tools node, ``run_workflow`` and ``plan_run`` compare them tab by tab.
    """
    from topdown_agent.agent.tools.run_workflow import (
        _FASTA_EXTS, SCOPES, _pick_tab, batch_tab_ids)

    try:
        batch_ids = batch_tab_ids(tc_args.get("tab_ids"), tc_args.get("tab_id"))
        doc = await adapter._jm._store.get_graph_doc(thread_id)
        tabs: dict[str, dict] = {}
        if batch_ids:
            for tid in batch_ids:
                try:
                    tabs[tid] = _pick_tab(doc, tid)
                except ValueError:
                    tabs[tid] = {}      # a tab that is not there: its entry says so (below)
        else:
            tab = _pick_tab(doc, tc_args.get("tab_id"))
            tabs[tab["tab_id"]] = tab
    except ValueError:      # a call the tool itself refuses (bad tab_ids), or no such tab
        return {"": "no-tab"}
    runner_scope = SCOPES.get(str(tc_args.get("scope") or "all"))
    target = tc_args.get("step_id") if runner_scope else None
    datasets = [str(p) for p in (tc_args.get("datasets") or [])]
    draft_tools = [str(x).strip() for x in (tc_args.get("draft_tools") or ()) if isinstance(x, str) and str(x).strip()]
    draft_kw = {"draft_tools": draft_tools} if draft_tools else {}
    raw = [p for p in datasets if not p.lower().endswith(_FASTA_EXTS)]
    fasta = next((p for p in datasets if p.lower().endswith(_FASTA_EXTS)), None)
    out: dict[str, str] = {}
    for tid, tab in tabs.items():
        if not tab:
            out[tid] = "no-tab"
            continue
        try:
            preview = await adapter.preview_scoped_run(
                [], [], thread_id=thread_id, panel=tab.get("panel") or "bottom-up",
                tab_id=tab["tab_id"], target_step_id=target, scope=runner_scope or "forward",
                **draft_kw)
            reused: Any = _reused_of(preview)
        except ValueError:
            reused = None
        out[tid] = run_core_fingerprint(
            tab, raw_paths=raw, fasta_path=fasta, scope=runner_scope or "forward",
            target_step_id=target, annotation_path=tc_args.get("annotation_path"),
            dataset_context=tc_args.get("dataset_context"), reused=reused, **draft_kw)
    return out


def stale_tabs(approved: dict[str, str], now: dict[str, str] | None) -> list[str]:
    """The tabs whose run is not what the approval covered (a tab in only one of the two counts).
    ``now`` None (the re-read failed) names every approved tab. Sorted, so the answer is stable."""
    if now is None:
        return sorted(approved)
    return sorted(t for t in set(approved) | set(now) if approved.get(t) != now.get(t))


async def run_fingerprint(adapter: AgentAdapter, thread_id: str, tc_args: dict) -> str:
    """What a ``run_workflow`` start would run, and on what — the identity of the operation, for
    the denial record and the session grant.

    The graph alone was not enough (P6): the same chart re-run on other inputs went through on
    the earlier approval. The core (:func:`run_core_fingerprint`) takes the inputs the way the run
    does, so other inputs make another identity.
    """
    payload = json.dumps({
        "core": await run_core_fingerprints(adapter, thread_id, tc_args),
        "step_id": tc_args.get("step_id"),
    }, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def exclusion_key(tc_args: dict) -> str:
    """What an ``exclude_and_continue`` acts on: this run and exactly this exclusion set (P4). The
    session grant is narrowed to it, so one approval never covers another run or another set."""
    payload = json.dumps({"id": str(tc_args.get("id") or ""),
                          "exclude": sorted({str(k) for k in (tc_args.get("exclude") or ())})},
                         sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


async def approval_graph_key(
    adapter: AgentAdapter, thread_id: str, tool_name: str, tc_args: dict,
) -> str:
    """The ``graph`` part of an operation's approval id, computed exactly as its
    card computes it — so the gate's per-turn denial record and the session
    grant recognise the operation the user actually saw. Empty for every tool
    whose args already say what it acts on (and for a cancel)."""
    if tool_name == "run_workflow":
        if tc_args.get("action") == "exclude_and_continue":
            return exclusion_key(tc_args)
        if tc_args.get("action") in ("cancel", "retry_failed", "accept_and_continue", "resume"):
            return ""
        return await run_fingerprint(adapter, thread_id, tc_args)
    if tool_name == "edit_workflow":
        from topdown_agent.agent.tools.edit_workflow import OpError, plan_ops
        try:
            plan = await plan_ops(adapter, thread_id, tc_args.get("tab_id"),
                                  list(tc_args.get("ops") or []),
                                  new_tab=bool(tc_args.get("new_tab")),
                                  title=tc_args.get("title"))
        except (OpError, ValueError):
            return ""
        return graph_fingerprint(plan["tab"])
    return ""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _now_iso_plus_hours(n: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=n)).isoformat()


# ── Runner approvals ─────────────────────────────────────────────────────────
# A run executes a *set* of steps rather than one editable tool. The canonical
# payload — ``runner: {steps: [...], **meta}`` — is rendered by one frontend
# body (StepListBody).

def _validate_step(tool: str | None, params: dict | None,
                   spec: Any = None) -> tuple[bool, list[dict]]:
    """(valid, errors) for one step, via the same JSON-Schema validation the
    draft plane uses — so run steps flag blocks before anything is submitted.

    ``spec`` is the tool as this thread's registry sees it. A workspace or user
    pack ships no schema file, and without the spec the card called every one
    of its steps invalid with "schema missing" (B9).
    """
    from topdown_agent.runtime.draft_manager import _validate_params, ParamValidationError
    if not tool:
        return False, [{"field": "$tool", "message": "missing tool"}]
    try:
        _validate_params(tool, params or {}, spec)
        return True, []
    except ParamValidationError as exc:
        return False, exc.field_errors


def build_runner_pending(
    action: str, approval_id: str, steps: list[dict], **meta: Any,
) -> dict:
    """Canonical pending payload for a runner approval. ``steps`` is the unified
    step list (each ``{id?/node_id?, tool, display_params, valid, errors}``);
    ``meta`` carries action-specific context (scope, target step, …) for the
    header."""
    return {
        "approval_id": approval_id,
        "action": action,
        "tool_names": [action],
        "rationale": approval_summary.summarize_runner(action, steps, meta),
        "runner": {"steps": steps, **meta},
        "created_at": _now_iso(),
        "expires_at": _now_iso_plus_hours(24),
    }


# ── Meta-tool approvals (edit_workflow / run_workflow) ──────────────────────
# Risk is a property of the operation, not of the tool: one edit_workflow call
# only sets a parameter, the next deletes a step. So the card has to say which
# operation this call performs — and, for a graph change, what it changes and
# what the graph would then do. The preflight is where a binding override or a
# missing input becomes visible while there is still time to say no.


async def _runner_inputs(
    adapter: AgentAdapter, thread_id: str, tab_id: str, panel: str, *,
    raw_paths: list[str], fasta_path: str | None, annotation_path: str | None,
    dataset_context: dict, target_step_id: str | None, scope: str,
) -> dict | None:
    """Describe the inputs resolved by planning in the deployment's display context."""
    from topdown_agent.path_bounds import str_within
    from topdown_agent.runtime.plan_run import RunRequest, plan_run
    from topdown_agent.workspace.paths import classify_user_path, resolve_host

    try:
        plan = await plan_run(adapter, RunRequest(
            thread_id=thread_id, tab_id=tab_id, panel=panel, raw_paths=raw_paths,
            fasta_path=fasta_path, annotation_path=annotation_path,
            dataset_context=dataset_context, target_step_id=target_step_id, scope=scope,
        ), submitting=False)
        if plan.graph is None:
            return None
        graph = plan.graph
        workspace = await asyncio.to_thread(resolve_host, Path(graph.ws_root or adapter._workspace_root))
        setting = os.environ.get
        demo = bool(setting("STUDIO_DEMO_PRESETS"))
        demo_roots = None
        if demo:
            from topdown_agent.workspace.read_roots import demo_path_allowed, demo_read_roots

            try:
                demo_roots = await demo_read_roots(thread_id, setting)
            except Exception:  # noqa: BLE001 - an unavailable root must not expose a path
                pass

        async def group(values: list[str]) -> dict:
            async def display(value: str) -> tuple[str, str] | None:
                resolved = None
                try:
                    ctx = await adapter.path_context(thread_id)
                    resolved = await classify_user_path(value, ctx, purpose="read")
                except Exception:  # noqa: BLE001 - an unavailable path still counts as an input
                    pass
                if resolved is None and demo and Path(value).is_absolute():
                    try:
                        resolved = await asyncio.to_thread(resolve_host, Path(value))
                    except (OSError, RuntimeError, ValueError):
                        pass
                if resolved is not None:
                    if str_within(str(workspace), str(resolved)):
                        return "workspace", resolved.relative_to(workspace).as_posix()
                    if not demo:
                        return "local", str(resolved)
                    if demo_roots is not None and demo_path_allowed(resolved, demo_roots):
                        matches = [root for root in demo_roots[0] if str_within(str(root), str(resolved))]
                        if matches:
                            shared = max(matches, key=lambda root: len(root.parts))
                            return "shared", resolved.relative_to(shared).as_posix()
                name = (resolved.name if resolved is not None else
                        PureWindowsPath(value).name if "\\" in value else Path(value).name)
                return ("unknown", name) if name and name not in {".", ".."} else None

            paths = await asyncio.gather(*(display(value) for value in values))
            visible = [item for item in paths if item is not None]
            result = {"paths": [path for kind, path in visible if kind == "workspace"], "count": len(values)}
            locations = [{"kind": kind, "path": path} for kind, path in visible if kind != "workspace"]
            if locations:
                result["locations"] = locations
            return result

        data, fasta, annotation = await asyncio.gather(
            group(list(graph.raw_paths)),
            group([graph.fasta_path] if graph.fasta_path else []),
            group([annotation_path] if annotation_path else []),
        )
        return {"data": data, "fasta": fasta, "annotation": annotation}
    except Exception:  # noqa: BLE001 - display-only enrichment must not change approval
        return None


async def build_edit_workflow_approval(
    adapter: AgentAdapter, tc_args: dict, thread_id: str, tc_id: str,
) -> tuple[dict | None, dict | None]:
    """Card for a gated ``edit_workflow`` batch (today: ``remove_step``).

    The plan is computed without writing anything — the user has not said yes.
    """
    from topdown_agent.agent.tools.edit_workflow import OpError, plan_ops

    try:
        plan = await plan_ops(
            adapter, thread_id, tc_args.get("tab_id"),
            list(tc_args.get("ops") or []),
            config={"configurable": {"thread_id": thread_id}},
            new_tab=bool(tc_args.get("new_tab")), title=tc_args.get("title"),
        )
    except OpError as exc:
        return None, _make_validation_error(
            [{"field": exc.field, "message": exc.message}], tc_id, "edit_workflow")
    except ValueError as exc:
        return None, _make_validation_error(
            [{"field": "$ops", "message": str(exc)}], tc_id, "edit_workflow")

    pending = {
        "approval_id": compute_approval_id(
            thread_id, "edit_workflow", tc_args,
            graph=graph_fingerprint(plan["tab"])),
        "action": "edit_workflow",
        "tool_names": ["edit_workflow"],
        "rationale": approval_summary.summarize_workflow_edit(plan),
        "workflow_edit": {
            # A tab the call opens has its id minted when the approved call
            # runs — the one this preview drew would never be the one written
            # (D6). Say "new tab" instead of an id.
            "tab_id": None if plan["opened"] else plan["tab_id"],
            "new_tab": plan["opened"],
            "ops": plan["applied"],
            "before": plan["before"],
            "after": plan["after"],
            "preflight": plan["preflight"],
            **({"preset_issuance": plan["preset_issuance"]} if plan.get("preset_issuance") else {}),
        },
        "created_at": _now_iso(),
        "expires_at": _now_iso_plus_hours(24),
    }
    return pending, None


async def build_run_workflow_approval(
    adapter: AgentAdapter, tc_args: dict, thread_id: str, tc_id: str,
) -> tuple[dict | None, dict | None]:
    """Card for ``run_workflow`` — the steps a start would run, or what a cancel
    stops.

    The preflight is scoped like the run itself: an unrelated step's problem
    must not block a run that never reaches it.
    """
    from topdown_agent.agent.tools.run_workflow import (
        _FASTA_EXTS, SCOPES, _pick_tab, batch_tab_ids,
    )

    if tc_args.get("action") == "cancel":
        # 取消停的是一次已经在跑的运行，与流程图现在长什么样无关。它有自己的
        # action：沿用 "run_workflow" 时前端把它画成了运行卡（P12）。
        return {
            "approval_id": compute_approval_id(thread_id, "run_workflow", tc_args),
            "action": "cancel_workflow",
            "tool_names": ["run_workflow"],
            "rationale": approval_summary.summarize_cancel_target(tc_args.get("target"), tc_args.get("id")),
            "cancel_target": {"target": tc_args.get("target"), "id": tc_args.get("id")},
            "created_at": _now_iso(),
            "expires_at": _now_iso_plus_hours(24),
        }, None

    if tc_args.get("action") == "exclude_and_continue":
        # a decision of a waiting run (P3-A4), not a start: the user approves leaving samples out
        return build_generic_approval(
            "run_workflow", tc_args, thread_id, tc_id,
            category=f"op:run_workflow.exclude_and_continue:{exclusion_key(tc_args)}",
            reason="排除失败样本后继续：结果将不再覆盖这些样本")
    if tc_args.get("action") == "resume":
        return build_generic_approval(
            "run_workflow", tc_args, thread_id, tc_id,
            category="op:run_workflow.resume",
            reason="继续运行被中断的工作流")
    scope = str(tc_args.get("scope") or "all")
    if scope not in SCOPES:
        return None, _make_validation_error(
            [{"field": "scope", "message": f"scope must be one of: {', '.join(SCOPES)}"}],
            tc_id, "run_workflow")
    runner_scope = SCOPES[scope]
    target_step = tc_args.get("step_id") if runner_scope else None
    if runner_scope and not target_step:
        return None, _make_validation_error(
            [{"field": "step_id", "message": f"scope={scope} needs a step_id"}],
            tc_id, "run_workflow")

    try:
        batch_ids = batch_tab_ids(tc_args.get("tab_ids"), tc_args.get("tab_id"))
    except ValueError as exc:
        return None, _make_validation_error([{"field": "tab_ids", "message": own_message(exc)}], tc_id, "run_workflow")
    if batch_ids:
        return await _build_batch_card(adapter, tc_args, thread_id, tc_id, batch_ids, scope, target_step)

    datasets = [str(p) for p in (tc_args.get("datasets") or [])]
    draft_tools = [str(x).strip() for x in (tc_args.get("draft_tools") or ()) if isinstance(x, str) and str(x).strip()]
    draft_kw = {"draft_tools": draft_tools} if draft_tools else {}
    raw_paths = [p for p in datasets if not p.lower().endswith(_FASTA_EXTS)]
    fasta = next((p for p in datasets if p.lower().endswith(_FASTA_EXTS)), None)
    try:
        doc = await adapter._jm._store.get_graph_doc(thread_id)
        tab = _pick_tab(doc, tc_args.get("tab_id"))
        panel = tab.get("panel") or "bottom-up"
        raw_steps = await adapter.preview_dag_steps(
            [], [], thread_id=thread_id, panel=panel, tab_id=tab["tab_id"],
            target_step_id=target_step, scope=runner_scope or "forward", **draft_kw,
        )
        preflight = await adapter.preview_dag_execution(
            [], [], thread_id=thread_id, panel=panel, tab_id=tab["tab_id"],
            raw_paths=raw_paths, fasta_path=fasta,
            annotation_path=tc_args.get("annotation_path") or None,
            dataset_context=dict(tc_args.get("dataset_context") or {}),
            submitting=False,
            target_step_id=target_step, scope=runner_scope or "forward", **draft_kw,
        )
    except WorkspaceError as exc:
        return None, json.loads(exception_to_error(exc, "run_workflow", {"datasets": " ".join(datasets)}))
    except ValueError as exc:
        return None, _make_validation_error([{"field": "$dag", "message": own_message(exc)}], tc_id, "run_workflow")
    if not preflight["valid"]:
        return None, _make_validation_error(
            [{"field": issue["field"], "message": issue["message"]}
             for issue in preflight["errors"]],
            tc_id, "run_workflow")

    from topdown_agent.service import registry
    ws_root = await adapter._workspace_root_for(thread_id)
    view = await asyncio.to_thread(registry.draft_view, ws_root, **draft_kw)

    # Where the reused steps' products come from: part of what the approval is bound to.
    try:
        _prev = await adapter.preview_scoped_run(
            [], [], thread_id=thread_id, panel=panel, tab_id=tab["tab_id"],
            target_step_id=target_step, scope=runner_scope or "forward", **draft_kw)
        reused_cards = [{"step_id": k, "source": v[0], "node_id": v[1]}
                        for k, v in _reused_of(_prev).items()]
    except ValueError:
        reused_cards = []

    steps: list[dict] = []
    for s in raw_steps:
        tool = s.get("tool")
        params = dict(s.get("params") or {})
        valid, errors = _validate_step(tool, params, view.tools.get(tool))
        steps.append({
            "id": s.get("step_id"), "tool": tool, "display_params": params,
            "valid": valid, "errors": errors,
        })

    pending = build_runner_pending(
        "run_workflow",
        compute_approval_id(thread_id, "run_workflow", tc_args,
                            graph=await run_fingerprint(adapter, thread_id, tc_args)),
        steps,
        tab_id=tab["tab_id"], scope=scope, target_step_id=target_step,
        execution_plan=preflight["execution_plan"],
        semantic_warnings=preflight["warnings"],
        reused=reused_cards,
        inputs=await _runner_inputs(
            adapter, thread_id, tab["tab_id"], panel, raw_paths=raw_paths, fasta_path=fasta,
            annotation_path=tc_args.get("annotation_path") or None,
            dataset_context=dict(tc_args.get("dataset_context") or {}),
            target_step_id=target_step, scope=runner_scope or "forward"),
    )
    return pending, None


async def _build_batch_card(
    adapter: AgentAdapter, tc_args: dict, thread_id: str, tc_id: str, tab_ids: list[str],
    scope: str, target_step: str | None,
) -> tuple[dict | None, dict | None]:
    """One card for a multi-tab start (P4-B3): ``runner.plans[]`` has one plan per tab.

    Every tab is checked first, as its submission will check it; one that would not start
    ends the card here with a reason per tab, so the user is never asked to approve a batch
    that is refused afterwards. ``runner.steps`` is every plan's steps in one list, each
    marked with its tab, for a card that does not know ``plans`` yet."""
    from topdown_agent.agent.tools.run_workflow import _FASTA_EXTS, SCOPES, precheck_batch
    from topdown_agent.service import registry

    runner_scope = SCOPES.get(scope)
    draft_tools = [str(x).strip() for x in (tc_args.get("draft_tools") or ()) if isinstance(x, str) and str(x).strip()]
    draft_kw = {"draft_tools": draft_tools} if draft_tools else {}
    kw = dict(scope=scope, step_id=target_step,
              datasets=[str(p) for p in (tc_args.get("datasets") or [])],
              annotation_path=tc_args.get("annotation_path") or "",
              dataset_context=dict(tc_args.get("dataset_context") or {}),
              **draft_kw)
    entries = await precheck_batch(adapter, thread_id, tab_ids, **kw)
    bad = [{"field": f"tab_ids[{e['tab_id']}]", "message": msg}
           for e in entries for msg in e["errors"]]
    if bad:
        return None, _make_validation_error(bad, tc_id, "run_workflow")
    ws_root = await adapter._workspace_root_for(thread_id)
    view = await asyncio.to_thread(registry.draft_view, ws_root, **draft_kw)
    plans: list[dict] = []
    flat: list[dict] = []
    for e in entries:
        steps = []
        for st in e["raw_steps"]:
            tool = st.get("tool")
            params = dict(st.get("params") or {})
            valid, errors = _validate_step(tool, params, view.tools.get(tool))
            steps.append({"id": st.get("step_id"), "tool": tool, "display_params": params,
                          "valid": valid, "errors": errors})
        try:        # where each reused step's products come from, as on a single tab's card
            _prev = await adapter.preview_scoped_run(
                [], [], thread_id=thread_id, panel=e["tab"].get("panel") or "bottom-up",
                tab_id=e["tab_id"], target_step_id=target_step if runner_scope else None,
                scope=runner_scope or "forward", **draft_kw)
            reused_cards = [{"step_id": k, "source": v[0], "node_id": v[1]}
                            for k, v in _reused_of(_prev).items()]
        except ValueError:
            reused_cards = []
        datasets = kw["datasets"]
        inputs = await _runner_inputs(
            adapter, thread_id, e["tab_id"], e["tab"].get("panel") or "bottom-up",
            raw_paths=[p for p in datasets if not p.lower().endswith(_FASTA_EXTS)],
            fasta_path=next((p for p in datasets if p.lower().endswith(_FASTA_EXTS)), None),
            annotation_path=kw["annotation_path"] or None,
            dataset_context=kw["dataset_context"] or e["tab"].get("dataset_context") or {},
            target_step_id=target_step if runner_scope else None, scope=runner_scope or "forward")
        plans.append({"tab_id": e["tab_id"], "title": e["tab"].get("title"), "steps": steps,
                      "execution_plan": e["preflight"]["execution_plan"],
                      "semantic_warnings": e["preflight"]["warnings"], "reused": reused_cards,
                      "inputs": inputs})
        flat += [{**st, "tab_id": e["tab_id"]} for st in steps]
    return build_runner_pending(
        "run_workflow",
        compute_approval_id(thread_id, "run_workflow", tc_args,
                            graph=await run_fingerprint(adapter, thread_id, tc_args)),
        flat, tab_ids=list(tab_ids), scope=scope, target_step_id=target_step, plans=plans,
    ), None


async def build_register_toolpack_approval(
    adapter: AgentAdapter, tc_args: dict, thread_id: str, tc_id: str,
) -> tuple[dict | None, dict | None]:
    """Card for ``register_toolpack``: what would become a global tool.

    The folder is inspected first. A path outside the workspace, a failed
    inspection or a name already taken is answered here, without a card — there
    is nothing for the user to approve. The card carries structured fields only
    (no prose from the backend), so the frontend words all of it in its own
    dictionary.
    """
    from pydantic import ValidationError

    from topdown_agent.agent.tools.toolpack import (
        RegisterToolpackSchema,
        check_draft,
        check_reopen,
        register_target_scope,
    )

    try:
        parsed = RegisterToolpackSchema.model_validate(tc_args)
    except ValidationError as exc:
        return None, json.loads(exception_to_error(exc, "register_toolpack", tc_args))
    action = parsed.action
    replace = parsed.replace
    cfg = {"configurable": {"thread_id": thread_id}}
    raw_path = parsed.path
    try:
        scope = await register_target_scope(adapter, cfg)
        if action == "reopen" and replace:
            return None, error_envelope("INVALID_ARGS", "replace=true cannot be combined with action='reopen'.",
                                        "Drop replace, or use action='register'.", field="replace")
        if action == "reopen":
            checked_reopen = await check_reopen(adapter, cfg, raw_path)
            if isinstance(checked_reopen, dict):
                return None, checked_reopen
            _inst, _dest, rel, _name, _root, meta = checked_reopen
            return {
                "approval_id": compute_approval_id(thread_id, "register_toolpack", tc_args),
                "action": "register_toolpack",
                "tool_names": ["register_toolpack"],
                "rationale": "",
                "toolpack": {
                    "name": meta["name"], "label": meta["label"], "version": meta["version"],
                    "family": list(meta["family"]), "params_count": meta["params_count"],
                    "inputs": [{"role": i["role"],
                                "extensions": list(dict.fromkeys(e.lower() for e in i["extensions"]))}
                               for i in meta["inputs"]],
                    "outputs": list(meta["outputs"]),
                    "has_example": meta["has_example"],
                    "available": True,
                    "availability_verified": False,
                    "availability_reasons": [],
                    "path": rel,
                    "scope": scope,
                    "operation": "reopen",
                },
                "created_at": _now_iso(),
                "expires_at": _now_iso_plus_hours(24),
            }, None
        checked = await check_draft(adapter, cfg, raw_path, replace=replace)
    except Exception as exc:  # noqa: BLE001 — a card that cannot be built must not crash the gate
        return None, json.loads(exception_to_error(exc, "register_toolpack", tc_args))
    if isinstance(checked, dict):
        return None, checked
    _draft, rel, found = checked
    r = found.report
    card_pack = {
        "name": r["name"], "label": r["label"], "version": r["version"],
        "family": list(r["family"]), "params_count": r["params_count"],
        # A pack often lists `.mzML` and `.mzml` both; the card shows each once.
        "inputs": [{"role": i["role"],
                    "extensions": list(dict.fromkeys(e.lower() for e in i["extensions"]))}
                   for i in r["inputs"]],
        "outputs": [o["pattern"] for o in r["outputs"]],
        "has_example": r["has_example"],
        "available": r["availability"]["available"],
        # The card used to carry the boolean alone, which cannot say
        # whether the check found a problem or could not see the program
        # at all (D116). A person approving a pack whose dependencies
        # could not be confirmed needs the reason and the fix, not an
        # unexplained "unavailable".
        "availability_verified": r["availability"].get("verified", True),
        "availability_reasons": list(r["availability"].get("reasons", ())),
        "path": rel,
        "scope": scope,
    }
    if replace:
        card_pack["replace"] = True
    return {
        "approval_id": compute_approval_id(thread_id, "register_toolpack", tc_args),
        "action": "register_toolpack",
        "tool_names": ["register_toolpack"],
        "rationale": "",
        "toolpack": card_pack,
        "created_at": _now_iso(),
        "expires_at": _now_iso_plus_hours(24),
    }, None


_NO_PRODUCTS = "has no completed products to reuse"
_CLONE_FIX = (" If this tab was made with edit_workflow clone_tab, only the steps above the one named in "
              "share_upstream_of were shared: clone again naming the step after the one you want reused "
              "(that step needs its own downstream step on the source tab, and must have finished there).")


def _with_clone_fix(error: Any) -> Any:
    """Agent-side fix for a resume refusal; the plain text stays what the workbench shows a person."""
    if isinstance(error, dict) and _NO_PRODUCTS in str(error.get("message")):
        return {**error, "message": str(error["message"]) + _CLONE_FIX}
    return error


def _make_validation_error(errors: list, tc_id: str, tc_name: str) -> dict:
    """The envelope a failed pre-flight answers with.

    An envelope, not a ``ToolMessage``: since M2 §3.2 the gate only issues
    verdicts and the tools node is the single place that turns one into a
    message — which is how the *siblings* of a gated call stopped being left
    unanswered (缺陷 B). ``tc_id`` / ``tc_name`` are kept in the signature
    because callers identify the call they are refusing by them.
    """
    errors = [_with_clone_fix(e) for e in errors]
    envelope = error_envelope("VALIDATION_FAILED", "Pre-flight validation failed.",
                              "Fix the fields listed in data.errors and send the call again.", data={"errors": errors})
    if tc_name in {"edit_workflow", "run_workflow"}:
        from topdown_agent.agent.capabilities import with_integration_route
        return with_integration_route(envelope)
    return envelope


def build_generic_approval(
    tc_name: str, tc_args: dict, thread_id: str, tc_id: str,
    *, category: str, reason: str, workspace_root: str | None = None,
    code: str | None = None, code_args: dict | None = None,
) -> tuple[dict, None]:
    """通用权限 ask 的 pending payload（文件提权/配额/非运行非编排的 risk ask）。
    无可编辑参数；审批通过后调用直接以原参数 patch + 执行。

    ``code`` / ``code_args`` 是理由的稳定代码与参数（permissions.ASK_REASONS），
    卡片据此按界面语言渲染；``reason`` 是中文原文，只给不认识代码的旧前端。"""
    approval_id = compute_approval_id(thread_id, tc_name, tc_args)
    # Carry the call's args so the form can show WHAT is being approved. A
    # generic gated tool has no submit-style framing to hide, so pass the args
    # as-is (the frontend drops null/empty).
    reason = approval_summary.nonempty_rationale(tc_name, reason, code)
    pending = {
        "approval_id": approval_id,
        "action": "permission",
        "tool_names": [tc_name],
        "rationale": reason,
        "permission": {"category": category, "reason": reason, "tool": tc_name,
                       "code": code, "args": dict(code_args or {})},
        "params": dict(tc_args),
        "created_at": _now_iso(),
        "expires_at": _now_iso_plus_hours(24),
    }
    if tc_name == "bash":
        payload = _bash_payload(tc_args, workspace_root, category)
        if payload is not None:
            pending["bash"] = payload
    return pending, None


def _bash_payload(tc_args: dict, workspace_root: str | None, category: str) -> dict | None:
    """审批卡上的 bash 明细：逐条简单命令 + 命中的规则 + 三个按钮的语义。

    一次 bash 调用可能是七条命令，其中一条要人点头。卡上只显示原始字符串的话，
    用户得自己在一行 `a && b | c` 里找出是哪一段触发的——规则 id 与理由就是为了
    省掉这一步。旧渲染器不认识这个键也没关系：`params.commands` 与 `rationale`
    仍然是原来那两样，纯文本降级不丢信息。
    """
    from topdown_agent.agent import bash_rules

    command = tc_args.get("commands")
    if not isinstance(command, str):
        return None
    verdict = bash_rules.evaluate(command, workspace_root=workspace_root)
    return {
        "parsed": verdict.parsed,
        "reason": verdict.reason,
        "commands": [
            {
                "text": c.text, "rule_id": c.rule_id, "decision": c.decision,
                "justification": c.reason or c.justification,
                "read_only": c.read_only, "network": c.network,
                "redirects": list(c.redirects), "grant": c.grant,
            }
            for c in verdict.commands
        ],
        # 「本会话允许这个前缀」按钮要记的字符串；「只这一次」在审批回复里带
        # remember=False，「拒绝」走既有的拒绝路径。
        "grant": category,
        "choices": ["once", "session_prefix", "reject"],
    }


# ── Approval response validation ─────────────────────────────────────────────

def validate_approval_response(
    pending: dict,
    approval_response: dict,
) -> tuple[bool, ToolMessage | None, dict]:
    """Validate an approval response against the pending payload.

    Returns:
        (True, None, confirmed_params) on approval.
        (False, error_tool_message, {}) on rejection/expiry/mismatch.
    """
    approved = bool(approval_response.get("approved", False))
    confirmed_params = dict(approval_response.get("confirmed_params") or {})
    response_id = approval_response.get("approval_id", "")
    expected_id = pending.get("approval_id", "")

    if not response_id or response_id != expected_id:
        msg = ToolMessage(
            content=tool_error("APPROVAL_EXPIRED", "The approval does not match this operation or has expired.",
                               _NEXT_REAPPROVE),
            tool_call_id="approval-check",
            name="review_params",
        )
        return False, msg, {}

    expires_at_str = pending.get("expires_at", "")
    if expires_at_str:
        try:
            if datetime.now(timezone.utc) > datetime.fromisoformat(expires_at_str):
                msg = ToolMessage(
                    content=tool_error("APPROVAL_EXPIRED", "The approval window (24 hours) has expired.",
                                       _NEXT_REAPPROVE),
                    tool_call_id=response_id,
                    name="review_params",
                )
                return False, msg, {}
        except ValueError:
            pass

    if not approved:
        msg = ToolMessage(
            content=tool_error("APPROVAL_REJECTED",
                               approval_response.get("reason") or "The user rejected this operation.",
                               "Do not resend the same call: change the arguments, or ask the user what to do instead.",
                               needs_human=True),
            tool_call_id=response_id or "approval-rejected",
            name="review_params",
        )
        return False, msg, {}

    return True, None, confirmed_params


# ── Job ref extraction ────────────────────────────────────────────────────────

def extract_job_ref(result_str: str) -> dict | None:
    """Parse tool result JSON and return a lightweight job_ref dict if submission."""
    try:
        parsed = json.loads(result_str)
    except Exception:
        return None
    if parsed.get("ok") and parsed.get("kind") == "submission" and parsed.get("job_ref"):
        ref = parsed["job_ref"]
        return {
            "kind": ref.get("kind"),
            "job_id": ref.get("job_id"),
            "node_id": ref.get("node_id"),
            "root_id": ref.get("root_id"),
            "tool": ref.get("tool"),
            "input_display_name": ref.get("input_display_name"),
        }
    return None
