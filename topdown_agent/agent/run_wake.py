"""Start the agent again when background work finishes or pauses (D152).

Notifications are persisted durably in SQLite ``wake_outbox`` and delivered by
``agent/wake_delivery.py`` once the conversation thread has no active run or
pending approval card.
"""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
import re
import sqlite3
import stat
import sys
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from topdown_agent.agent import wake
from topdown_agent.repos import agent_requests, wake_outbox
from topdown_agent.runtime import deletion_gate, run_table
from topdown_agent.runtime.state_db import get_job_store
from topdown_agent.runtime.verify_step import apply_wake_verify

logger = logging.getLogger(__name__)

AUTOSEARCH_POLL_SECONDS = 2.0
#: The chat UI hides messages whose id starts with ``do-not-render-``
#: (agent-chat-ui/src/lib/ensure-tool-responses.ts); the rest of the prefix
#: tells an automatic notice apart from the synthetic tool responses that use
#: the same hiding prefix.
NOTICE_ID_PREFIX = "do-not-render-run-wake-"
#: Only these travel from the turn that started the run to the one that
#: reports it; the rest of what the chat UI sends lives in the thread's state.
_CARRIED = ("ui_lang", "model_id")
_ENDED_WORDS = frozenset({"COMPLETED", "FAILED", "SUBMIT_FAILED", "CANCELLED"})
_ENDED_FAILED = _ENDED_WORDS - {"COMPLETED"}
_LOG_CHARS = 2000
#: A run still going this long after it started wakes the agent once with its progress and a
#: projected finish (G6 batch O). The one place the interval is defined.
MIDRUN_WAKE_SECONDS = 1800.0
#: At most this many progress wakes per run: a long run must not fill the thread with notices.
MIDRUN_MAX_WAKES = 1
#: How much of a running step's log is read for a progress percentage.
_PROGRESS_TAIL_BYTES = 16384
#: The desktop token gate's variable and header (``topdown_agent/api/desktop_token.py``;
#: named here because agent/ does not import from api/, as remote_store does).
_TOKEN_ENV = "STUDIO_DESKTOP_TOKEN"
_TOKEN_HEADER = "x-topdown-token"
#: The gate also accepts only a literal loopback Host; the in-process client's base URL is
#: ``http://api``, so the Host it would send on its own is refused.
_LOOPBACK_HOST = "127.0.0.1"
#: Progress watchers by job id (not durable across restarts).
_watchers: dict[str, tuple[str, asyncio.Task]] = {}


def available() -> bool:
    """True inside a LangGraph API server, the only place a run can be started."""
    return "langgraph_api.server" in sys.modules


def is_notice(message: Any) -> bool:
    """An automatic run-end notice rather than something the user wrote."""
    mid = getattr(message, "id", None)
    if mid is None and isinstance(message, dict):
        mid = message.get("id")
    return isinstance(mid, str) and mid.startswith(NOTICE_ID_PREFIX)


def notice_id(job_id: str) -> str:
    return f"{NOTICE_ID_PREFIX}{job_id}"


def _arm_request_id(thread_id: str, configurable: dict[str, Any]) -> str:
    if req_id := configurable.get("request_id"):
        return str(req_id)
    from topdown_agent.agent.request_scope import segments

    seg = segments.for_thread(thread_id)
    return seg.request_id if seg is not None else ""


def _carried_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only serializable carried keys from a live RunnableConfig."""
    configurable = (config or {}).get("configurable") or {}
    if not isinstance(configurable, Mapping):
        return {"configurable": {}}
    return {"configurable": {k: configurable[k] for k in _CARRIED if configurable.get(k)}}


def notice_text(envelope_json: str, *, lang: str = "en") -> str:
    """The message a run's end starts the agent with (hidden in the chat UI)."""
    plan = wake.WakePlan(deliver="run", mode="continue", objective=False)
    rendered = wake.render_wake_message(
        plan, {"envelope_json": envelope_json}, lang=lang, objective=None,
    )
    return rendered["content"]


# ── synchronous pending check ────────────────────────────────────────────────


def _db_path_for_pending() -> Path | None:
    from topdown_agent.agent import wake_delivery
    from topdown_agent.runtime import state_db

    active = wake_delivery.current_db_path()
    if active is not None:
        return active
    shared = state_db._shared_database()
    if shared is not None and Path(shared.db_path).is_file():
        return Path(shared.db_path)
    store = get_job_store()
    if store is not None and hasattr(store, "_db_path"):
        return Path(store._db_path)
    return None


def pending_for(thread_id: str) -> bool:
    """Whether any undelivered wake notice exists in ``wake_outbox`` for ``thread_id``."""
    db_path = _db_path_for_pending()
    if db_path is None or not db_path.is_file():
        return False
    try:
        with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=2.0) as conn:
            row = conn.execute(
                "SELECT 1 FROM wake_outbox WHERE thread_id = ? AND delivered_at IS NULL LIMIT 1",
                (thread_id,),
            ).fetchone()
            return row is not None
    except sqlite3.Error:
        return False


# ── talking to the server ────────────────────────────────────────────────────


def _client_headers() -> dict[str, str] | None:
    """Headers the desktop gate needs on in-process calls, or None when the gate is off."""
    token = os.environ.get(_TOKEN_ENV)
    if not token:
        return None
    return {_TOKEN_HEADER: token, "host": _LOOPBACK_HOST}


def _client() -> Any:
    from langgraph_sdk import get_client

    # The in-process transport still goes through the app's middleware, the
    # desktop token gate included: it needs the token and a loopback Host.
    return get_client(headers=_client_headers())


def _status_code(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    return getattr(resp, "status_code", None)


def _text(m: dict) -> str:
    c = m.get("content")
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)


#: The last line bash adds to a command that succeeded (tools/bash_ops.py).
_BASH_OK_FOOTER = "[Command succeeded with exit code 0]"


def _manifest_end_state(manifest: dict) -> str:
    """The run's end state from its ``run.json`` as the workflow runner closes it, or "".

    The file has no status of its own: ``finished_at`` is set once the run has ended, and its
    steps, ``failed_at`` and ``interrupted`` say how, by the tab summary's rule (a reused step
    counts as completed, a step the user excluded is left out, a cancel recorded as
    ``interrupted: cancelled`` ends a run that did not complete as CANCELLED)."""
    from topdown_agent.runtime.tab_summary import aggregate_tab_status

    if not manifest.get("finished_at"):
        return ""
    steps = [e for e in manifest["steps"] if isinstance(e, dict)]
    judged = [e for e in steps if not e.get("excluded")]
    status = aggregate_tab_status(
        ("COMPLETED" if e.get("status") == "REUSED" else str(e.get("status") or "SKIPPED") for e in judged),
        failed_at=None if len(judged) < len(steps) else manifest.get("failed_at"))
    if manifest.get("interrupted") == "cancelled" and status != "COMPLETED":
        status = "CANCELLED"
    return status if status in _ENDED_WORDS else ""


def _own_end_state(content: str, keys: set[str]) -> str:
    """The end state a tool result states for the run itself, or "".

    Only a result that parses as one JSON object counts (a bash command that succeeded may
    add its footer line), and only its own ``status`` (or the ``status`` in its ``data``), or,
    for the run's ``run.json``, the end state its closing keys give: a step listing, a
    truncated preview or a run.json not yet closed carries step words but not the run's."""
    text = content.rstrip() if isinstance(content, str) else content
    if isinstance(text, str) and text.endswith(_BASH_OK_FOOTER):
        text = text[:-len(_BASH_OK_FOOTER)]
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return ""
    if not isinstance(obj, dict) or not any(k in content for k in keys):
        return ""
    if "status" not in obj and isinstance(obj.get("steps"), list) and "job_group_id" in obj:
        return _manifest_end_state(obj) if obj["job_group_id"] in keys else ""
    data = obj.get("data")
    for st in (obj.get("status"), data.get("status") if isinstance(data, dict) else None):
        if isinstance(st, str) and st in _ENDED_WORDS:
            return st
    return ""


def _model_reply(message: dict) -> bool:
    if message.get("type") != "ai" or message.get("tool_calls") or message.get("invalid_tool_calls"):
        return False
    if str(message.get("id") or "").startswith(("do-not-render-", "model-fallback-")):
        return False
    metadata = message.get("response_metadata") or {}
    if not isinstance(metadata, dict):
        return False
    stops = {"waiting_approval", "user_stopped"}
    return not (
        metadata.get("task_continuation_stopped")
        or metadata.get("llm_error")
        or metadata.get("system_generated")
        or metadata.get("reason_code") in stops
    )


def _already_reported(msgs: list, job_id: str, terminal: str = "") -> bool:
    """The agent read this run's own end state and then answered about this run.

    Doubt means send the notice. All three must hold: (1) a tool result other than a
    receipt holds the run's id (or its 8-character directory prefix) and states the run's
    own end state, the same one this notice carries (``terminal``): a step's completion
    word, a saved preview or a partly written run.json is not that; (2) a later reply
    without tool calls (3) names the run: its id, prefix or tab id. A promise to report
    later, a reply about other runs, or an end state other than the notice's does not count.
    Conversion notices are delivered separately so that each task remains in the history."""
    if (not job_id or job_id.startswith((BATCH_JOB_PREFIX, CONVERSION_JOB_PREFIX))
            or terminal not in _ENDED_WORDS):
        return False
    keys = {job_id, job_id[:8]}
    receipt = next((i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("type") == "tool"
                    and m.get("name") == "run_workflow" and job_id in _text(m)), None)
    if receipt is None:
        return False
    tab = re.search(r'"tab_id":\s*"([^"]+)"', _text(msgs[receipt]))
    names = keys | ({tab.group(1)} if tab else set())
    seen = False
    for m in msgs[receipt + 1:]:
        if not isinstance(m, dict):
            continue
        if m.get("type") == "tool" and m.get("name") != "run_workflow":
            seen = seen or _own_end_state(_text(m), keys) == terminal
        elif seen and _model_reply(m):
            if any(n in _text(m) for n in names):
                return True
    return False


def _result_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _conversion_result(message: dict) -> dict:
    try:
        result = json.loads(_text(message))
    except (TypeError, ValueError):
        metadata = message.get("response_metadata") or {}
        result = metadata.get("conversion_order") if isinstance(metadata, dict) else None
    if not isinstance(result, dict):
        return {}
    if isinstance(result.get("data"), dict):
        result = {**result, **result["data"]}
    return result


def _same_conversion_target(original: dict, result: dict) -> bool:
    output = original.get("output_path")
    same_output = bool(output and result.get("output_path") == output)
    step = original.get("step_id")
    scopes = [key for key in ("tab_id", "workflow_id") if original.get(key)]
    same_step = bool(step and result.get("step_id") == step and scopes
                     and all(result.get(key) == original.get(key) for key in scopes))
    return same_output or same_step


def _newer_conversion_result(msgs: list, original: dict) -> dict | None:
    """Find a later completed task for the same target or scoped step."""
    task_id = original.get("task_id")
    submitted, completed = _result_time(original.get("submitted_at")), _result_time(original.get("completed_at"))
    if not task_id or not (original.get("output_path") or original.get("step_id")) or not submitted or not completed:
        return None
    newest = None
    newest_time = completed
    for message in msgs:
        if not isinstance(message, dict) or message.get("type") != "tool" or message.get("name") != "convert_library":
            continue
        result = _conversion_result(message)
        result_submitted = _result_time(result.get("submitted_at"))
        result_completed = _result_time(result.get("completed_at"))
        if (result.get("task_id") and result["task_id"] != task_id and _same_conversion_target(original, result)
                and result.get("status") in {"converted", "failed", "cancelled", "interrupted"}
                and result_submitted and result_submitted > submitted
                and result_completed and result_completed > newest_time):
            newest = {k: result.get(k) for k in ("task_id", "submitted_at", "completed_at", "output_path", "status",
                                                 "step_id", "tab_id", "workflow_id") if result.get(k)}
            newest_time = result_completed
    return newest


def _conversion_notice(
    ob: dict,
    newer: dict | None,
    *,
    lang: str = "en",
    plan: wake.WakePlan | None = None,
    objective: str | None = None,
) -> str:
    data = ob.get("data") or {}
    task_id = data.get("task_id") or ob.get("job_id") or "unknown"
    submitted = data.get("submitted_at") or "unknown"
    completed = data.get("completed_at") or "unknown"
    result = ob.get("conversion_result")
    if result is None:
        old_report = str(ob.get("report") or "")
        payload = old_report.partition("\n")[2] or old_report
        try:
            result = json.loads(payload)
        except ValueError:
            result = {"previous_notice": payload}
    effective_plan = plan if plan is not None else wake.WakePlan(deliver="run", mode="continue", objective=False)
    facts = {
        "event": "final",
        "job_id": str(task_id),
        "job_kind": "conversion",
        "task_id": task_id,
        "submitted_at": submitted,
        "completed_at": completed,
        "status": str(ob.get("terminal") or ""),
        "result": result,
        "newer_result": newer,
    }
    return wake.render_wake_message(effective_plan, facts, lang=lang, objective=objective)["content"]


def _conversion_result_followed_by_reply(msgs: list, newer: dict) -> bool:
    seen = False
    for message in msgs:
        if not isinstance(message, dict):
            continue
        if message.get("type") == "tool" and message.get("name") == "convert_library":
            result = _conversion_result(message)
            if (result.get("task_id") == newer.get("task_id")
                    and result.get("completed_at") == newer.get("completed_at")
                    and result.get("status") == newer.get("status")
                    and _same_conversion_target(newer, result)):
                seen = True
        elif seen and _model_reply(message):
            content = _text(message)
            if any(str(newer.get(key) or "") in content for key in ("task_id", "output_path") if newer.get(key)):
                return True
    return False


def _parse_autosearch_tool_msg(message: dict, run_id: str) -> tuple[dict, dict, dict] | None:
    if message.get("type") != "tool" or message.get("name") not in {
        "start_autosearch", "control_autosearch", "inspect_autosearch",
    }:
        return None
    try:
        result = json.loads(_text(message))
    except (TypeError, ValueError):
        return None
    if not isinstance(result, dict) or result.get("ok") is not True:
        return None
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    job_ref = result.get("job_ref") if isinstance(result.get("job_ref"), dict) else {}
    rec_id = data.get("run_id") or (job_ref.get("id") if job_ref.get("kind") == "autosearch" else None)
    return (result, data, job_ref) if rec_id == run_id else None


def _autosearch_already_reported(msgs: list, run_id: str, finished_at: str = "") -> bool:
    """Match a terminal inspection followed by a named reply; reset on new background receipt."""
    if not finished_at:
        return False
    seen = reported = False
    for message in msgs:
        if not isinstance(message, dict):
            continue
        if (parsed := _parse_autosearch_tool_msg(message, run_id)) is None:
            if seen and _model_reply(message) and any(key in _text(message) for key in {run_id, run_id[:8]}):
                reported = True
            continue
        result, data, job_ref = parsed
        is_bg = result.get("status") == "background" and job_ref.get("kind") == "autosearch"
        if is_bg or result.get("kind") in {"autosearch_started", "autosearch_resumed"}:
            seen = reported = False
            continue
        if message.get("name") == "inspect_autosearch":
            seen = (result.get("kind") == "autosearch_report"
                    and data.get("state") in {"COMPLETED", "ABORTED", "INTERRUPTED"}
                    and data.get("finished_at") == finished_at
                    and data.get("finalized") is True and data.get("results") is not None)
            reported = False if data.get("state") in {"CREATED", "RUNNING", "PAUSED"} else reported
    return reported


async def has_waiting_approval(thread_id: str, state: dict[str, Any]) -> bool:
    """Match the checkpoint's interrupt to a request still waiting for approval."""
    tasks = state.get("tasks") or []
    if not state.get("interrupts") and not any(isinstance(t, dict) and t.get("interrupts") for t in tasks):
        return False
    request_id = (state.get("values") or {}).get("request_id")
    if not isinstance(request_id, str) or not request_id:
        logger.warning("Approval checkpoint for %s has no request_id", thread_id)
        return False
    store = await asyncio.to_thread(get_job_store)
    async with store.read() as conn:
        request = await agent_requests.get(conn, request_id)
    if request is None:
        logger.warning("Approval checkpoint request %s for %s is missing", request_id, thread_id)
        return False
    if request["state"] == "error":
        logger.warning("Approval checkpoint request %s for %s is in error state", request_id, thread_id)
        return False
    return request["thread_id"] == thread_id and request["state"] == "waiting_approval"


async def _check(client: Any, thread_id: str, mid: str) -> str:
    """Delegate thread busy/delivered check to wake_delivery (E-1)."""
    from topdown_agent.agent import wake_delivery

    return await wake_delivery._check(client, thread_id, mid)


# ── building the report after a restart ──────────────────────────────────────


BATCH_JOB_PREFIX = "batch_"
#: A background library conversion's obligation (tools/library.py).
CONVERSION_JOB_PREFIX = "conversion_"
_DRAFT_NOTICE_RE = re.compile(
    r"Draft registration notice:.*?to register it\.|Trial result check:.*?registration is not blocked\.")


async def _workspace_root_for_envelope(
    ob: dict, nodes: list, detail: dict, store: Any,
) -> str | None:
    """Resolve the run's workspace root from the obligation, persisted run metadata, or node paths."""
    ws_root = (
        ob.get("workspace_root")
        or (ob.get("data") or {}).get("workspace_root")
        or detail.get("workspace_root")
    )
    if ws_root:
        return str(ws_root)
    for n in nodes:
        params = getattr(n, "params", None)
        cand = params.get("_workspace_root") or params.get("workspace_root") if isinstance(params, dict) else None
        if cand:
            return str(cand)
    if callable(getattr(store, "get_run", None)) and callable(getattr(store, "get_run_metadata", None)):
        with contextlib.suppress(Exception):
            run = await store.get_run(job_group_id=ob.get("job_id"))
            meta = await store.get_run_metadata(run["run_id"]) if run and run.get("run_id") else None
            if isinstance(meta, dict) and meta.get("workspace_root"):
                return str(meta["workspace_root"])
    from topdown_agent.service.toolpacks import WORKSPACE_SUBDIR
    from topdown_agent.workspace import layout

    want = Path(layout.PRODUCT_RUNS_DIR).parts
    n_want = len(want)
    for raw_out in [getattr(n, "output_dir", None) for n in nodes] + [detail.get("output_dir")]:
        p = Path(str(raw_out)).resolve() if raw_out else None
        idx = next((i for i in range(1, len(p.parts) - n_want + 1) if p.parts[i:i + n_want] == want), 0) if p else 0
        if idx and (Path(*p.parts[:idx]) / WORKSPACE_SUBDIR).is_dir():
            return str(Path(*p.parts[:idx]))
    return None


async def _compute_batch_compare(
    store: Any, thread_id: str, tab_ids: list[str], runs: list[str], label: str, *, timeout: float = 10.0,
) -> tuple[dict[str, Any], str]:
    data: dict[str, Any] = {}
    if len(runs) < 2:
        return data, ""
    try:
        from topdown_agent.runtime import compare as _compare

        out = await asyncio.wait_for(
            _compare.compare(store, thread_id, tab_ids=tab_ids, runs=runs, write=True),
            timeout=timeout,
        )
        files = out.get("files") or {}
        if files.get("md"):
            data["compare_file"] = files["md"]
            data["compare_json"] = files.get("json")
            return data, f" The tabs are compared in {files['md']} (machine form: {files.get('json')})."
        data["compare_error"] = "no comparison file could be written"
        return data, ""
    except Exception as exc:  # noqa: BLE001 - comparison failure must not block wake delivery
        logger.warning("run_wake: comparison of batch %s not made", label, exc_info=True)
        data["compare_error"] = f"{type(exc).__name__}: {exc}"[:300]
        return data, " The comparison of the tabs could not be made."


async def _attach_batch_compare(
    facts: dict[str, Any],
    get_store: Callable[[], Any] | None,
    thread_id: str,
    notice_id: str,
    *,
    fact_keys: tuple[str, ...],
) -> None:
    siblings = facts.get("sibling_jobs")
    if not isinstance(siblings, list) or len(siblings) < 2:
        return
    store = get_store() if callable(get_store) else None
    tab_ids = [str(s["tab_id"]) for s in siblings if s.get("tab_id")]
    run_groups = [str(s["job_group_id"]) for s in siblings if s.get("job_group_id")]
    if store is not None and len(run_groups) >= 2:
        cmp_data, _ = await _compute_batch_compare(
            store, thread_id, tab_ids, run_groups, str(facts.get("job_id") or notice_id),
        )
        facts.update(cmp_data)
    if "envelope_json" not in facts:
        payload = {k: facts[k] for k in fact_keys if k in facts and facts[k] is not None}
        for k in ("sibling_jobs", "compare_file", "compare_json", "compare_error"):
            if facts.get(k) is not None:
                payload[k] = facts[k]
        facts["envelope_json"] = json.dumps(payload, ensure_ascii=False)


async def batch_envelope(*, batch_id: str, thread_id: str, store: Any, runs: list[dict],
                         not_started: list[dict], submitted: str = "") -> dict:
    """One notice for a multi-tab start (P4-B3): every tab's end state, and the comparison file.

    ``runs`` holds ``{tab_id, job_group_id, envelope}``, ``envelope`` being that tab's own
    terminal answer. The comparison is an addition: when it cannot be made, the notice says
    so and still reports the runs."""
    from topdown_agent.agent.tools._shared import _make_envelope

    titles: dict[str, str] = {}
    try:
        doc = await store.get_graph_doc(thread_id)
        titles = {str(t.get("tab_id")): str(t.get("title") or "")
                  for t in (doc or {}).get("tabs") or () if isinstance(t, dict)}
    except Exception:  # noqa: BLE001 - labels are a help; the notice does not wait on them
        logger.warning("run_wake: tab titles of batch %s not read", batch_id, exc_info=True)
    per_run = []
    for r in runs:
        env = r["envelope"] or {}
        d = env.get("data") or {}
        per_run.append({
            "tab_id": r["tab_id"], "job_group_id": r["job_group_id"],
            **({"tab_title": titles[r["tab_id"]]} if titles.get(r["tab_id"]) else {}),
            # no status: the runner task raised (an error envelope), which is a failure
            "status": env.get("status") or "FAILED", "message": env.get("message"),
            **{k: d[k] for k in ("output_dir", "failed_at", "facts_batch", "identification_rate", "key_parameters")
               if d.get(k)}})
    statuses = [p["status"] for p in per_run]
    if not not_started and all(st == "COMPLETED" for st in statuses):
        status = "COMPLETED"
    elif any(st in ("FAILED", "SUBMIT_FAILED") for st in statuses) or not_started:
        status = "FAILED"
    elif "NEEDS_DECISION" in statuses:
        status = "NEEDS_DECISION"
    else:
        status = "CANCELLED"
    data: dict[str, Any] = {"batch_id": batch_id, "status": status, "runs": per_run}
    if not_started:
        data["not_started"] = not_started
    message = (f"{submitted or 'The multi-tab start'}. All {len(per_run)} runs have ended: "
               + "; ".join(f"{p['tab_id']}" + (f" ({p['tab_title']})" if p.get("tab_title") else "")
                           + f" {p['status']}" for p in per_run) + ".")
    cmp_data, cmp_note = await _compute_batch_compare(
        store, thread_id, [p["tab_id"] for p in per_run], [p["job_group_id"] for p in per_run], batch_id,
    )
    data.update(cmp_data)
    message += cmp_note
    actions = ["run_workflow", "bash"]
    draft_notices: list[str] = []
    for r in runs:
        env = r.get("envelope") or {}
        if "register_toolpack" in (env.get("allowed_actions") or ()) and "register_toolpack" not in actions:
            actions.append("register_toolpack")
        for note in _DRAFT_NOTICE_RE.findall(str(env.get("message") or "")):
            if note not in draft_notices:
                draft_notices.append(note)
    if draft_notices:
        message += " " + " ".join(draft_notices)
    return _make_envelope(ok=status == "COMPLETED", kind="run_result", status=status,
                          message=message, allowed_actions=actions, data=data)


_COUNT_STEPS = 8        # steps named in the receipt
_COUNT_KEYS = 4         # counts per step
_COUNT_CHARS = 600      # the counts line, whole


async def _step_counts(nodes: list) -> dict[str, dict]:
    """Each finished step's headline counts, from the facts it recorded.

    A filtered count keeps its threshold and level. Each workflow step/sample
    keeps its own answer; a few steps and keys keep the receipt short.
    """
    from topdown_agent.runtime.facts_batch import _read_disk_facts
    from topdown_agent.runtime.node_origin import execution_facts
    from topdown_agent.service.facts import count_summary

    out: dict[str, dict] = {}
    for n in nodes:
        if getattr(n, "status", None) != "COMPLETED":
            continue
        facts = execution_facts(n)
        if facts is None:
            facts = await asyncio.to_thread(_read_disk_facts, getattr(n, "output_dir", None))
        for key, f in (facts or {}).items():
            if not isinstance(f, dict):
                continue
            v = next((f[k] for k in ("count", "rows", "proteins")
                      if isinstance(f.get(k), (int, float)) and not isinstance(f.get(k), bool)), None)
            if v is None:
                continue
            tool = str((getattr(n, "metadata", None) or {}).get("workflow_step_id")
                       or getattr(n, "tool", "") or "step")
            if tool not in out and len(out) >= _COUNT_STEPS:
                continue
            slot = out.setdefault(tool, {})
            if key in slot or len(slot) < _COUNT_KEYS:
                if any(k in f for k in ("target_at_q", "scope", "per_file", "proteins")):
                    slot[str(key)] = count_summary(str(key), f)
                else:
                    slot[str(key)] = v
    return out


def _counts_text(counts: dict[str, dict]) -> str:
    def value(v):
        if not isinstance(v, dict):
            return str(v)
        if "target_at_q" in v:
            return f"target_at_q={v['target_at_q']} (q<={v.get('q_threshold')}, level={v.get('level')}; rows={v.get('rows')})"
        if v.get("count_unit") == "report_rows":
            number = (f"report_rows={v['count']}" if "count" in v
                      else f"quantified_proteins={v.get('proteins')}")
            return (number + f", distinct={v.get('distinct_proteins')}, common={v.get('in_all_reports')}"
                    + (f" ({v['column']} > 0)" if v.get("column") else "")
                    + ", per_file="
                    + str([("/".join(str(p).replace("\\", "/").rsplit("/", 2)[-2:]),
                            r.get("proteins", r.get("count")))
                           for p, r in v.get("per_file", {}).items()])
                    )
        number = v.get("count", v.get("rows", v.get("proteins")))
        context = ", ".join(f"{k}={v[k]}" for k in ("level", "scope", "fdr")
                            if v.get(k) is not None)
        return f"{number} ({context})" if context else str(number)

    text = "; ".join(f"{t}: " + ", ".join(f"{k}={value(v)}" for k, v in kv.items())
                     for t, kv in counts.items())
    return text[:_COUNT_CHARS]


async def _envelope_from_store(get_store: Callable[[], Any], ob: dict) -> dict:
    """The run's terminal state from the job store, once every step is terminal."""
    from topdown_agent.agent.tools._shared import _make_envelope

    if ob.get("source") == "autosearch":
        return await _autosearch_envelope(get_store, ob)

    if ob.get("source") == "conversion":
        # A library conversion runs inside the backend process: a restart ended it unfinished.
        data = ob.get("data") or {}
        out = data.get("output_path") or ""
        return _make_envelope(
            ok=False, kind="conversion_result", status="interrupted",
            message=(f"{ob.get('submitted') or 'The library conversion'} did not finish: the backend restarted "
                     "while it ran, so it was interrupted. convert_library(action='status', output_path="
                     f"'{out}') shows where it stopped; it is resumable with action='start', "
                     "resume=true and the same source and parameters."),
            allowed_actions=["convert_library", "bash"],
            data={**data, "status": "interrupted", "resumable": True,
                  "completed_at": datetime.now(timezone.utc).isoformat()})

    if ob.get("batch"):
        # a multi-tab start the backend lost track of: each tab as it stands, then the notice
        runs = []
        for item in ob["batch"]:
            sub = {"job_id": item["job_group_id"], "data": item.get("data"),
                   "job_ref": item.get("job_ref"), "submitted": item.get("submitted"),
                   **({"workspace_root": ob["workspace_root"]} if ob.get("workspace_root") else {})}
            runs.append({"tab_id": item["tab_id"], "job_group_id": item["job_group_id"],
                         "envelope": await _envelope_from_store(get_store, sub)})
        return await batch_envelope(
            batch_id=ob["job_id"][len(BATCH_JOB_PREFIX):], thread_id=ob["thread_id"],
            store=get_store(), runs=runs, not_started=list(ob.get("not_started") or ()),
            submitted=ob.get("submitted") or "")

    store = get_store()
    raw_nodes = list(await store.list_nodes_by_job_group(ob["job_id"])) if store is not None else []
    nodes = [n for n in raw_nodes if getattr(n, "status", None) != "DRAFT" and not (
        (m := (getattr(n, "metadata", None) or {})).get("superseded_by") or m.get("verify_accepted"))]
    steps = [{"node_id": n.node_id, "tool": n.tool, "status": n.status,
              "error": n.error_message, "output_files": list(n.output_files or ())}
             for n in nodes]
    from topdown_agent.runtime.tab_summary import aggregate_tab_status

    # a real failure is the one to name, ahead of a cancelled step
    failed = sorted((n for n in nodes if n.status in _ENDED_FAILED), key=lambda n: n.status == "CANCELLED")
    if not nodes:
        status = "UNKNOWN"
    elif all(getattr(n, "status", None) in _ENDED_WORDS for n in nodes):
        status = aggregate_tab_status(n.status for n in nodes)
    elif failed:
        status = "CANCELLED" if all(n.status == "CANCELLED" for n in failed) else "FAILED"
    else:
        status = "RUNNING"
    detail = {**(ob.get("data") or {}), "status": status, "steps": steps}
    from topdown_agent.agent.tools._shared import key_run_parameters

    parameters = await key_run_parameters(nodes, store, str(detail.get("output_dir") or ""), str(ob["job_id"]))
    if parameters:
        detail["key_parameters"] = parameters
    message = f"{ob.get('submitted') or 'The run'}. It finished as {status}"
    if not nodes:
        message += " (the job store holds no steps for it)."
    elif failed:
        n = failed[0]
        detail["log_tail"] = (n.log_tail or "")[-_LOG_CHARS:]
        message += (f": step {n.tool} ended {n.status}"
                    + (f": {n.error_message}" if n.error_message else "") + ".")
        if n.error_code == "LOST":
            message += " The backend restarted while it ran, so its outcome was not seen."
    else:
        message += "."
        from topdown_agent.agent.tools._shared import (
            error_rate_scope_hint, identification_diagnosis, input_changes_note, library_check_hint)

        rate = await identification_diagnosis(nodes, store)
        if rate is not None:
            detail["identification_rate"] = rate
            if rate.get("note"):
                message += " " + rate["note"]
        check = await library_check_hint(nodes, store)
        if check:
            message += " " + check
        scope_hint = await error_rate_scope_hint(nodes, store)
        if scope_hint:
            message += " " + scope_hint
        changes = await input_changes_note(nodes, store)
        if changes:
            message += " " + changes
        counts = await _step_counts(nodes)
        if counts:
            detail["counts"] = counts
            message += (" Headline counts recorded by the steps (remaining facts are in each step's "
                        f".run/facts.json): {_counts_text(counts)}.")
        from topdown_agent.runtime.facts_batch import batch_path_for_nodes

        batch = await batch_path_for_nodes(
            nodes, str((ob.get("data") or {}).get("output_dir") or ""), str(ob.get("job_id") or ""))
        if batch:
            detail["facts_batch"] = batch
            message += f" The run's counts summed over its samples: {batch}"
    actions = ["run_workflow", "bash"]
    ws_root = await _workspace_root_for_envelope(ob, nodes, detail, store) if status == "COMPLETED" else None
    if status == "COMPLETED":
        from topdown_agent.agent.tools._shared import (
            trial_result_plausibility_hint, unregistered_draft_registration_hint)

        message = apply_wake_verify(nodes, status, detail, message)
        draft_note = await unregistered_draft_registration_hint(nodes, ws_root, store=store)
        if draft_note:
            message += draft_note
            message += await trial_result_plausibility_hint(nodes, store)
            actions.append("register_toolpack")
    return _make_envelope(ok=status == "COMPLETED", kind="run_result", status=status,
                          job_ref=ob.get("job_ref"), message=message,
                          allowed_actions=actions, data=detail)


async def _read_autosearch_terminal(
    get_store: Callable[[], Any], run_id: str, thread_id: str, outputs_dir: str | None,
) -> tuple[dict[str, Any], Any] | None:
    from topdown_agent.runtime.experimentalist import agent_bridge as bridge
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    if (js := get_store()) is None:
        return None
    store = ExperimentalistStore(js)
    if (row := await store.get_run(run_id)) is None:
        return None
    if row.get("thread_id") != thread_id:
        raise ValueError("AutoSearch report owner differs from its conversation")
    root = Path(outputs_dir).parent if outputs_dir else Path(js._db_path).parent
    manager = bridge.SweepManager(store, Path(js._db_path), root)
    done = {"COMPLETED", "ABORTED", "INTERRUPTED"}
    status = await manager.get_status(run_id)
    if (status or {}).get("state") not in done:
        return None
    if status["state"] != "INTERRUPTED" and await asyncio.to_thread(
            bridge._runner_pid_state, Path(status["outputs_dir"])) == "alive":
        return None
    final_status = await manager.get_status(run_id)
    if (final_status or {}).get("state") not in done:
        return None
    return final_status, await manager.get_results(run_id)


async def _autosearch_envelope(get_store: Callable[[], Any], ob: dict) -> dict:
    """AutoSearch has its own durable state; empty workflow job groups say nothing about it."""
    from topdown_agent.agent.tools._shared import _make_envelope
    from topdown_agent.runtime.experimentalist.notifications import (
        autosearch_comparison_paths, autosearch_comparison_sentence, drop_missing_trial_paths,
    )

    data = ob.get("data") or {}
    run_id = str(data.get("run_id") or ob.get("job_id") or "")
    thread_id = str(ob.get("thread_id") or "")
    out_dir = data.get("outputs_dir")
    while (ready := await _read_autosearch_terminal(get_store, run_id, thread_id, out_dir)) is None:
        await asyncio.sleep(AUTOSEARCH_POLL_SECONDS)
    status, results = ready
    ok = status["state"] == "COMPLETED" and results is not None and not status.get("failure_reason")
    payload = {**status, "results": results, "finalized": results is not None}
    drop_missing_trial_paths(payload)
    if (comparison_paths := autosearch_comparison_paths(payload)) is not None:
        payload["comparison_paths"] = comparison_paths
    fact_sentence = autosearch_comparison_sentence(comparison_paths)
    reason = status.get("stop_reason") or status.get("interrupt_reason") or "unknown"
    detail = status.get("failure_reason") or "Recorded results are stored in the run outputs."
    msg = (f"AutoSearch {run_id} ended as {status['state']}; stop_reason={reason}. {detail}"
           + (f" {status['outcome_note']}" if status.get("outcome_note") else "")
           + (f" {fact_sentence}" if fact_sentence else ""))
    return _make_envelope(ok=ok, kind="autosearch_result", status=status["state"], message=msg,
                          data=payload, allowed_actions=["inspect_autosearch", "control_autosearch", "bash"])


# ── progress wake while a run is still going (G6 batch O) ─────────────────────


_PERCENT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
# Count-style progress, accepted only in explicit forms: a bracketed "[ 12/400]" alone at the start
# of a line, or "processing"/"progress" directly governing "12/400" or "12 of 400" (an optional
# "scan(s)" style noun between). A date, "[2/3 retries]", "3 of 5 failed" or "2 of 40 bytes" is not.
_FRACTION = re.compile(
    r"^[ \t]*\[\s*(\d{1,9})\s*/\s*(\d{1,9})\s*\][ \t]*(?=$|[A-Za-z:])(?!retr|attempt)"
    r"|\b(?:processing|progress)\b[:\s]*(?:(?:scans?|spectra|spectrum|items?|files?)\s+)?"
    r"(\d{1,9})\s*(?:/|of)\s*(\d{1,9})(?![\d/.%])(?!\s*(?:bytes?|[kmgt]i?b\b|failed|failures?|retr|errors?))",
    re.IGNORECASE | re.MULTILINE)
# A month/day date ("01/12", "12/31") is not a count; a failure word on the same line is not progress (a zeroed one is).
_DATE_LIKE = re.compile(r"(?:0[1-9]|1[0-2])/(?:0[1-9]|[12]\d|3[01])")
_FAILURE_WORD = re.compile(r"(?<!\b0 )(?<!\bno )(?<!\bzero )(?:fail|error|retr)", re.IGNORECASE)


def _last_percent(text: str) -> float | None:
    """The latest progress figure in ``text`` (an engine's own progress output), 0..100: a
    percentage ("Processing 61.6% of mass bins ...") or a done/total count ("[12/400]")."""
    found: list[tuple[int, float]] = []
    for m in _PERCENT.finditer(text or ""):
        if 0.0 <= float(m.group(1)) <= 100.0:
            found.append((m.start(), float(m.group(1))))
    for m in _FRACTION.finditer(text or ""):
        line_end = (text or "").find("\n", m.end())
        line = (text or "")[(text or "").rfind("\n", 0, m.start()) + 1:None if line_end < 0 else line_end]
        if _FAILURE_WORD.search(line) or _DATE_LIKE.fullmatch(m.group(0).split()[-1] if m.group(3) else ""):
            continue
        done, total = (int(g) for g in (m.group(1, 2) if m.group(1) else m.group(3, 4)))
        if total > 0 and done <= total:
            found.append((m.start(), 100.0 * done / total))
    return max(found)[1] if found else None


def _log_percent(node: Any) -> float | None:
    """The progress a step's log reports. The stored tail is tried first; when it holds no
    figure (it is short and may miss the progress line) the log file's own tail is read."""
    tail = getattr(node, "log_tail", None) or ""
    pct = _last_percent(tail.replace("\r", "\n"))
    path = getattr(node, "log_file", None)
    if pct is None and path:
        try:
            with open(path, "rb") as handle:
                handle.seek(0, 2)
                handle.seek(max(0, handle.tell() - _PROGRESS_TAIL_BYTES))
                tail = handle.read().decode("utf-8", "replace")
        except OSError:
            return None
        pct = _last_percent(tail.replace("\r", "\n"))
    return pct


def _seconds_running(node: Any, nodes: list, elapsed_seconds: float, now: Any) -> float | None:
    """How long a running step has itself been running: from its own start time, else the
    run's elapsed time less the durations of the finished steps when this is the only running
    step and every finished one recorded its duration. ``None``: not known."""
    from datetime import datetime, timezone

    started = getattr(node, "started_at", None)
    if started:
        try:
            t0 = datetime.fromisoformat(str(started))
            if t0.tzinfo is None:
                t0 = t0.replace(tzinfo=timezone.utc)
            return max(0.0, ((now or datetime.now(timezone.utc)) - t0).total_seconds())
        except ValueError:
            pass
    if sum(1 for n in nodes if getattr(n, "status", None) == "RUNNING") != 1:
        return None
    spent = 0.0
    for n in nodes:
        if getattr(n, "status", None) in _ENDED_WORDS:
            d = getattr(n, "duration_seconds", None)
            if not isinstance(d, (int, float)):
                return None
            spent += d
    return max(0.0, elapsed_seconds - spent)


def progress_snapshot(nodes: list, elapsed_seconds: float, now: Any = None) -> dict | None:
    """Where a run stands: finished steps of all steps and, for each running step, the percentage
    its log reports. A finish time is projected only for a running step that reports a percentage
    below 100 and whose own running time is known: own time x (1-p)/p. The steps not yet started
    are not estimated; steps are never weighted equally. ``None`` when every step has ended."""
    if not nodes or all(getattr(n, "status", None) in _ENDED_WORDS for n in nodes):
        return None
    running = [n for n in nodes if getattr(n, "status", None) == "RUNNING"]
    steps: list[dict] = []
    remaining: list[float] = []
    totals: list[float] = []
    for n in running:
        pct = _log_percent(n)
        entry: dict[str, Any] = {"tool": str(getattr(n, "tool", "") or "step")}
        if getattr(n, "node_id", None):
            entry["node_id"] = str(n.node_id)
        if pct is not None:
            entry["log_progress_percent"] = pct
            own = _seconds_running(n, nodes, elapsed_seconds, now)
            if 0.0 < pct < 100.0 and own is not None and own > 0:
                left = own * (100.0 - pct) / pct
                remaining.append(left)
                totals.append(own + left)
                entry["running_minutes"] = round(own / 60.0)
        steps.append(entry)
    snap: dict[str, Any] = {
        "steps_finished": sum(1 for n in nodes if getattr(n, "status", None) in _ENDED_WORDS),
        "steps_total": len(nodes), "steps_running": steps,
        "elapsed_minutes": round(elapsed_seconds / 60.0),
    }
    if remaining:
        snap["projected_running_step_remaining_minutes"] = max(1, round(max(remaining) / 60.0))
        snap["projected_running_step_total_minutes"] = round(max(totals) / 60.0)
        snap["projection"] = ("only the running step(s): the step's own running time x (1-p)/p from the "
                              "percentage its log reports; steps that have not started are not "
                              "included, and a log percentage can belong to a sub-stage, so this is "
                              "an estimate that may rise")
    else:
        snap["projection"] = ("no finish time is projected: no running step reports a percentage below "
                              "100 with a known running time (a 100% in a log can be a sub-stage; "
                              "the step is still running)")
    return snap


_SIZE_BAND = 0.7          # a past step's input counts as comparable within 0.7x..1/0.7x of this one's
_MIN_HISTORY = 2          # fewer comparable finished steps than this give no range
_DIR_SCAN_CAP = 1000


def _dir_bytes(path: str) -> int:
    total = 0
    files = (os.path.join(base, n) for base, _d, names in os.walk(path) for n in names)
    for f in itertools.islice(files, _DIR_SCAN_CAP):
        with contextlib.suppress(OSError):
            total += os.path.getsize(f)
    return total


def _path_bytes(path: str) -> int | None:
    """Size of a file, or of the files under a directory (at most ``_DIR_SCAN_CAP`` files, one
    stat each); ``None`` when unreadable."""
    try:
        if os.path.isfile(path):
            return os.path.getsize(path)
        return _dir_bytes(path) if os.path.isdir(path) else None
    except OSError:
        return None


def _inputs_bytes(paths: list[str]) -> int | None:
    sizes = [_path_bytes(p) for p in paths]
    if not sizes or any(s is None for s in sizes):
        return None
    return sum(s for s in sizes if s is not None)


def _minutes(seconds: float) -> int:
    return max(1, round(seconds / 60.0))


def apply_history_reference(snap: dict, history: list[dict]) -> dict:
    """Add a historical reference range to each running step that reports no percentage.

    ``history`` is :func:`_step_duration_history` for the run. A finished step of the
    same tool counts when its total input size is within a band of this step's. The range is the
    median and min..max of those durations; it is an estimate from past runs, not a promise,
    and the basis is stated in ``projection``. No comparable history leaves the snapshot as is."""
    import statistics

    steps = snap.get("steps_running") or []
    notes: list[str] = []
    by_id = {h.get("node_id"): h for h in history}
    for entry in steps:
        past = by_id.get(entry.get("node_id"))
        if past is None or "log_progress_percent" in entry or past.get("tool") != entry.get("tool"):
            continue
        mine = _inputs_bytes(past.get("inputs") or [])
        if not mine:
            continue
        durations: list[float] = []
        for done in past.get("completed") or []:
            theirs = _inputs_bytes(done.get("inputs") or [])
            if theirs and mine * _SIZE_BAND <= theirs <= mine / _SIZE_BAND:
                durations.append(float(done["duration_seconds"]))
        if len(durations) < _MIN_HISTORY:
            continue
        ref = {"completed_similar_steps": len(durations),
               "median_minutes": _minutes(statistics.median(durations)),
               "min_minutes": _minutes(min(durations)), "max_minutes": _minutes(max(durations))}
        entry["historical_reference"] = ref
        notes.append(f"{entry.get('tool')}: median {ref['median_minutes']} min, range "
                     f"{ref['min_minutes']}-{ref['max_minutes']} min over {ref['completed_similar_steps']}")
    if notes:
        snap["projection"] = (str(snap.get("projection") or "") +
                              "; historical reference for step(s) with no log percentage, from finished "
                              "steps of the same tool in this conversation whose total input size is "
                              "within about 30% of this one's (" + "; ".join(notes) + "): past durations "
                              "only, a rough guide and not a promise, since this run's data and load can differ")
    return snap


async def _step_duration_history(
    db: Any, job_group_id: str, *, per_tool_limit: int = 20,
) -> list[dict[str, Any]]:
    """For each RUNNING step of a job group, in submission order: its tool and input paths, and
    the completed steps of the same tool in the same thread (newest first, at most
    ``per_tool_limit``) with their recorded duration and input paths. Paths are absolute.
    One query for the running steps, one per (thread, tool), one for all the input paths."""
    async with db.execute(
        "SELECT n.node_id, n.tool, l.thread_id FROM nodes n JOIN lineage_roots l ON l.root_id = n.root_id "
        "WHERE n.job_group_id = ? AND n.status = 'RUNNING' ORDER BY n.submitted_at, n.node_id", (job_group_id,),
    ) as cur:
        running = [(str(r[0]), r[1], str(r[2])) for r in await cur.fetchall()]
    finished: dict[tuple[str, str], list[tuple[str, float]]] = {}
    for _nid, tool, thread_id in running:
        if tool and (thread_id, tool) not in finished:
            async with db.execute(
                "SELECT n.node_id, n.duration_seconds FROM nodes n JOIN lineage_roots l ON l.root_id = n.root_id "
                "WHERE l.thread_id = ? AND n.tool = ? AND n.status = 'COMPLETED' AND n.duration_seconds > 0 "
                "ORDER BY n.finished_at DESC, n.node_id LIMIT ?", (thread_id, tool, per_tool_limit),
            ) as cur:
                finished[(thread_id, tool)] = [(str(r[0]), float(r[1])) for r in await cur.fetchall()]
    ids = sorted({nid for nid, _t, _th in running} | {i for rows in finished.values() for i, _d in rows})
    inputs: dict[str, list[str]] = {i: [] for i in ids}
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        async with db.execute(
            "SELECT i.node_id, r.abs_path, i.input_rel FROM node_inputs i JOIN roots r ON r.root_id = i.input_root_id "
            f"WHERE i.node_id IN ({','.join('?' * len(chunk))}) ORDER BY i.node_id, i.ordinal", chunk,
        ) as cur:
            for nid, base, rel in await cur.fetchall():
                inputs[str(nid)].append(os.path.normpath(os.path.join(str(base), str(rel))))
    return [{"node_id": nid, "tool": tool, "inputs": inputs[nid],
             "completed": [{"duration_seconds": d, "inputs": inputs[i]}
                           for i, d in finished.get((thread_id, tool), [])]}
            for nid, tool, thread_id in running]


async def attach_history_reference(conn: Any, job_group_id: str, snap: dict) -> dict:
    """Best effort: a lookup failure leaves the snapshot as it was."""
    import asyncio

    try:
        history = await _step_duration_history(conn, job_group_id)
        return await asyncio.to_thread(apply_history_reference, snap, history)
    except Exception:
        logger.exception("run_wake: history reference for %s failed", job_group_id)
        return snap


async def _with_history(ob: dict, snap: dict) -> dict:
    from topdown_agent.agent import wake_delivery

    try:
        db = await wake_delivery.resolve_database(None, str(ob["thread_id"]))
        async with db.read() as conn:
            return await attach_history_reference(conn, str(ob["job_id"]), snap)
    except Exception:  # the progress wake goes out without the reference
        logger.exception("run_wake: history lookup for %s failed", ob.get("job_id"))
        return snap


def midrun_text(snapshot: dict, *, lang: str = "en") -> str:
    """The hidden message a long run's progress wake starts the agent with."""
    plan = wake.WakePlan(deliver="history")
    rendered = wake.render_wake_message(
        plan, {"event": "progress", "job_kind": "workflow", "status": "RUNNING", "snapshot": snapshot},
        lang=lang, objective=None,
    )
    return rendered["content"]


async def _emit_progress_notice(
    ob: dict, index: int, snap: dict, client: Any = None,
) -> None:
    from topdown_agent.agent import wake_delivery

    wake_delivery.ensure_started(client=client)
    thread_id = str(ob["thread_id"])
    job_id = str(ob["job_id"])
    progress_id = f"{job_id}-progress-{index}"
    db = await wake_delivery.resolve_database(None, thread_id)
    req_id = str(ob.get("request_id") or "") or None
    run_id = None
    async with db.read() as conn:
        run_row = await run_table.get_run(conn, job_group_id=job_id)
    if run_row is not None:
        run_id = run_row["run_id"]
        req_id = req_id or run_row["request_id"]
    facts = {
        "event": "progress", "job_id": progress_id, "parent_job_id": job_id, "job_kind": "workflow",
        "status": "RUNNING", "name": progress_id, "count": index, "is_last": False,
        "request_id": req_id, "config": ob.get("config"), "assistant_id": ob.get("assistant_id"), **snap,
    }
    async with db.write() as tx:
        await wake_outbox.enqueue(
            tx, notice_id=progress_id, thread_id=thread_id, event="progress",
            request_id=req_id, run_id=run_id, facts_json=json.dumps(facts),
        )
    run_table.kick_outbox(thread_id)


async def _watch_progress(
    ob: dict, task: asyncio.Future, progress: Callable[[float], Awaitable[dict | None]], client: Any,
) -> None:
    """Wake the thread once (up to MIDRUN_MAX_WAKES) while ``task`` is still running."""
    waited = 0.0
    try:
        for n in range(MIDRUN_MAX_WAKES):
            done, _ = await asyncio.wait({task}, timeout=MIDRUN_WAKE_SECONDS)
            waited += MIDRUN_WAKE_SECONDS
            if done:
                return
            snap = await progress(waited)
            if snap is None:
                return
            if any("log_progress_percent" not in e for e in snap.get("steps_running") or []):
                snap = await _with_history(ob, snap)
            await _emit_progress_notice(ob, n + 1, snap, client)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("run_wake: progress wake of %s failed", ob.get("job_id"))


# ── watchers & outbox enrollment ─────────────────────────────────────────────


async def _cancel_task(task: asyncio.Task | None) -> None:
    if task is None or task.done():
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task


async def _arm_notify_in_store(
    store: Any, group_ids: list[str], thread_id: str, *, ui_lang: str | None = None,
) -> bool:
    if store is None or not hasattr(store, "transaction") or not group_ids:
        return False
    backfilled = False
    found_run = False
    async with store.transaction() as tx:
        last_idx = len(group_ids) - 1
        for idx, gid in enumerate(group_ids):
            if await run_table.get_run(tx, job_group_id=gid) is not None:
                found_run = True
            if await run_table.mark_notify(
                tx, job_group_id=gid, include_siblings=(idx == last_idx), ui_lang=ui_lang,
            ):
                backfilled = True
    if backfilled and thread_id:
        run_table.kick_outbox(thread_id)
    return found_run


def _start_progress_watcher(
    ob: dict,
    task: asyncio.Future | None,
    progress: Callable[[float], Awaitable[dict | None]] | None,
    client: Any,
) -> None:
    job_id = str(ob["job_id"])
    thread_id = str(ob["thread_id"])
    if progress is None or task is None:
        return
    w = asyncio.get_running_loop().create_task(
        _watch_progress(ob, task, progress, client), name=f"run-wake-progress-{job_id}",
    )
    _watchers[job_id] = (thread_id, w)
    w.add_done_callback(
        lambda _t: _watchers.pop(job_id, None) if (_watchers.get(job_id) or (None, None))[1] is _t else None,
    )


async def arm(task: asyncio.Future | None, *, job_id: str, thread_id: str, config: dict | None,
              report: Callable[[], Awaitable[dict]] | None, data: dict | None = None,
              job_ref: dict | None = None, submitted: str = "",
              client: Any = None, batch: list[dict] | None = None,
              not_started: list[dict] | None = None, source: str = "workflow",
              get_store: Callable[[], Any] | None = None,
              progress: Callable[[float], Awaitable[dict | None]] | None = None,
              workspace_root: str | Path | None = None) -> bool:
    """Promise wake delivery through ``runs`` + ``wake_outbox`` and attach progress watcher."""
    from topdown_agent.agent import wake_delivery

    _ = report
    if not thread_id or source != "workflow":
        return False
    wake_delivery.ensure_started(get_store, client=client)
    configurable = (config or {}).get("configurable") or {}
    req_id = _arm_request_id(thread_id, configurable)
    raw_lang = configurable.get("ui_lang")
    ui_lang = raw_lang if isinstance(raw_lang, str) and raw_lang else None
    wake_delivery.remember_config(
        thread_id, job_id, config,
        extra={"workspace_root": str(workspace_root) if workspace_root else None, "submitted": submitted},
    )
    ob = {
        "job_id": job_id, "thread_id": thread_id,
        "assistant_id": str(configurable.get("assistant_id") or "topdown_agent"),
        "config": _carried_config(config),
        "data": data or {}, "job_ref": job_ref, "submitted": submitted, "source": source,
        **({"request_id": req_id} if req_id else {}),
        **({"workspace_root": str(workspace_root)} if workspace_root else {}),
        **({"batch": batch} if batch else {}),
        **({"not_started": not_started} if not_started else {}),
    }
    group_ids = [x["job_group_id"] for x in batch if x.get("job_group_id")] if batch else [job_id]
    store = get_store() if get_store is not None else None
    if await _arm_notify_in_store(store, group_ids, thread_id, ui_lang=ui_lang):
        _start_progress_watcher(ob, task, progress, client)
        return True
    return False


async def arm_samples_confirmed(*, thread_id: str, manifest_id: str, version: int, n_samples: int,
                                config: dict | None = None, client: Any = None) -> bool:
    """Enqueue a sample-manifest confirmation wake into wake_outbox (idempotent per version)."""
    from topdown_agent.agent import wake_delivery

    job_id = "samples_" + re.sub(r"[^A-Za-z0-9_.-]", "_", f"{manifest_id}_v{version}")
    wake_delivery.ensure_started(client=client)
    wake_delivery.remember_config(thread_id, job_id, config)
    configurable = (config or {}).get("configurable") or {}
    req_id = _arm_request_id(thread_id, configurable) or None
    ui_lang = configurable.get("ui_lang")
    facts = {
        "event": "samples_confirmed",
        "request_id": req_id,
        "job_id": job_id,
        "job_kind": "workflow",
        "status": "CONFIRMED",
        "manifest_id": manifest_id,
        "version": version,
        "n_samples": n_samples,
        "name": f"{manifest_id} v{version}",
        "config": _carried_config(config),
        "assistant_id": str(configurable.get("assistant_id") or "topdown_agent"),
        "is_last": True,
        **({"ui_lang": ui_lang} if isinstance(ui_lang, str) and ui_lang else {}),
    }
    db = await wake_delivery.resolve_database(None, thread_id)
    async with db.write() as tx:
        inserted = await wake_outbox.enqueue(
            tx, notice_id=job_id, thread_id=thread_id, event="samples_confirmed",
            request_id=req_id, run_id=None, facts_json=json.dumps(facts),
        )
    if inserted:
        run_table.kick_outbox(thread_id)
    return inserted


_CONV_TERMINAL_STATES = {
    "COMPLETED": "converted", "FAILED": "failed", "CANCELLED": "cancelled", "INTERRUPTED": "interrupted",
}


async def _run_row_meta(db: Any, run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if not run_id:
        return {}, {}
    async with db.read() as conn:
        row = await (await conn.execute(
            "SELECT metadata_json, finished_at, error_code, error_message, state FROM runs WHERE run_id = ?",
            (run_id,),
        )).fetchone()
    if row is None:
        return {}, {}
    meta: dict[str, Any] = {}
    with contextlib.suppress(ValueError, TypeError):
        parsed = json.loads(row["metadata_json"] or "{}")
        if isinstance(parsed, dict):
            meta = parsed
    return meta, dict(row)


async def _read_conv_progress(output_abs: str | None) -> dict[str, Any] | None:
    if not output_abs:
        return None
    from topdown_agent.agent.tools.library import _status

    with contextlib.suppress(OSError, ValueError, RuntimeError):
        res = await asyncio.to_thread(_status, Path(output_abs))
        if isinstance(res, dict) and res.get("status") != "not_started":
            return res
    return None


async def _enrich_conversion_facts(facts: dict[str, Any], db: Any, run_row: Any) -> dict[str, Any]:
    if "conversion_result" in facts and "terminal" in facts:
        return facts
    run_id = str(facts.get("job_id") or (run_row or {}).get("run_id") or "")
    meta, extra = await _run_row_meta(db, run_id)
    raw_prog = await _read_conv_progress(meta.get("output_abs")) or {}
    prog = raw_prog if not (raw_prog.get("task_id") and run_id and raw_prog.get("task_id") != run_id) else {}
    conv_data = {**meta, **{k: v for k, v in prog.items() if v is not None}, **(facts.get("data") or {})}
    conv_data.setdefault("task_id", conv_data.get("task_id") or run_id or "unknown")
    conv_data.setdefault("submitted_at", "unknown")
    state = str(facts.get("status") or extra.get("state") or (run_row or {}).get("state") or "")
    prog_status = prog.get("status") if prog.get("status") in {"converted", "failed", "cancelled", "interrupted"} else None
    terminal = str(facts.get("terminal") or prog_status or _CONV_TERMINAL_STATES.get(state, "interrupted"))
    completed = conv_data.get("completed_at") or extra.get("finished_at") or "unknown"
    conv_data["completed_at"] = completed
    enriched = {**facts, "data": conv_data, "terminal": terminal}
    if meta.get("ui_lang") and not enriched.get("ui_lang"):
        enriched["ui_lang"] = meta["ui_lang"]
    if "conversion_result" not in enriched:
        err = prog.get("error") or extra.get("error_message")
        code = prog.get("error_code") or extra.get("error_code")
        enriched["conversion_result"] = {
            "ok": terminal == "converted", "status": terminal, "task_id": conv_data["task_id"],
            **({k: conv_data[k] for k in ("output_path", "source_path", "submitted_at", "completed_at") if conv_data.get(k)}),
            **({"error": err} if err else {}), **({"error_code": code} if code else {}),
        }
    return enriched


async def _enrich_autosearch_facts(
    facts: dict[str, Any], get_store: Callable[[], Any] | None, db: Any, run_row: Any, *, timeout: float = 2.0,
) -> dict[str, Any]:
    if facts.get("envelope_json") is not None or facts.get("report") is not None:
        return facts
    from topdown_agent.agent.tools._shared import _json

    run_id = str(facts.get("run_id") or (run_row or {}).get("run_id") or facts.get("job_id") or "")
    if not run_id:
        return facts
    meta, extra = await _run_row_meta(db, run_id)
    sweep_id = str(meta.get("sweep_run_id") or run_id)
    enriched = {**facts, "run_id": sweep_id}
    if meta.get("ui_lang") and not enriched.get("ui_lang"):
        enriched["ui_lang"] = meta["ui_lang"]
    async with db.read() as conn:
        has_sweep = await (await conn.execute("SELECT 1 FROM sweep_runs WHERE run_id = ?", (sweep_id,))).fetchone()
    if has_sweep is not None and callable(get_store) and get_store() is not None:
        ob = {"job_id": sweep_id, "thread_id": enriched.get("thread_id"), "data": {**meta, **(enriched.get("data") or {}), "run_id": sweep_id}}
        with contextlib.suppress(Exception):
            env = await asyncio.wait_for(_autosearch_envelope(get_store, ob), timeout=timeout)
            data = env.get("data") or {}
            status = str(env.get("status") or data.get("state") or enriched.get("status") or "COMPLETED")
            fin = str(data.get("finished_at") or "") or extra.get("finished_at")
            return {**enriched, "status": status, "data": data, "envelope_json": _json(env), **({"finished_at": fin} if fin else {})}
    if extra.get("finished_at"):
        enriched.setdefault("finished_at", extra["finished_at"])
    for key in ("error_code", "error_message"):
        if extra.get(key):
            enriched.setdefault(key, extra[key])
    return enriched


def _read_safe_subagent_result(ws_root: str, rel: str) -> dict[str, Any] | None:
    parts = [p for p in Path(rel).parts if p not in ("", ".")] if rel and not Path(rel).is_absolute() else []
    if not ws_root or not parts or any(p == ".." for p in parts):
        return None
    flags, odir, dfd = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), getattr(os, "O_DIRECTORY", 0), -1
    try:
        dfd = os.open(os.path.realpath(ws_root), flags | odir)
        for part in parts[:-1]:
            dfd, prev = os.open(part, flags | odir, dir_fd=dfd), dfd
            os.close(prev)
        with os.fdopen(os.open(parts[-1], flags, dir_fd=dfd), "rb") as fh:
            raw = fh.read(512 * 1024) if stat.S_ISREG(os.fstat(fh.fileno()).st_mode) else b""
        obj = json.loads(raw.decode("utf-8")) if raw else None
        return obj if isinstance(obj, dict) and ("kind" in obj or "data" in obj) else None
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    finally:
        if dfd >= 0:
            os.close(dfd)


async def _enrich_subagent_facts(facts: dict[str, Any], db: Any, run_row: Any) -> dict[str, Any]:
    if facts.get("envelope_json") is not None:
        return facts
    row_d = dict(run_row) if run_row is not None else {}
    raw_m = row_d.get("metadata") if isinstance(row_d.get("metadata"), dict) else row_d.get("metadata_json")
    meta: dict[str, Any] = dict(raw_m) if isinstance(raw_m, dict) else {}
    if not meta and isinstance(raw_m, str):
        with contextlib.suppress(ValueError, TypeError):
            meta = parsed if isinstance(parsed := json.loads(raw_m), dict) else {}
    if not meta and db is not None and hasattr(db, "read"):
        meta, _ = await _run_row_meta(db, str(facts.get("job_id") or ""))
    ws, rel = str(meta.get("workspace_root") or facts.get("workspace_root") or ""), str(meta.get("result_path") or "")
    env = await asyncio.to_thread(_read_safe_subagent_result, ws, rel) if ws and rel else None
    if env is None:
        return facts
    return {**facts, "envelope_json": json.dumps(env, ensure_ascii=False),
            **({"data": env["data"]} if isinstance(env.get("data"), dict) else {})}


async def _enrich_delivery_facts(
    facts: dict[str, Any], get_store: Callable[[], Any] | None, db: Any, run_row: Any,
    *, cached_job_cfg: dict[str, Any] | None = None, timeout: float = 2.0,
) -> dict[str, Any]:
    kind = facts.get("job_kind") or facts.get("source")
    if kind == "conversion":
        return await _enrich_conversion_facts(facts, db, run_row)
    if kind == "autosearch" and (run_row is None or run_row["state"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED")):
        return await _enrich_autosearch_facts(facts, get_store, db, run_row, timeout=timeout)
    if kind == "subagent" and (run_row is None or run_row["state"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED")):
        return await _enrich_subagent_facts(facts, db, run_row)
    if kind == "workflow" and (run_row is None or run_row["state"] in ("COMPLETED", "FAILED", "CANCELLED", "NEEDS_DECISION")):
        return await _enrich_workflow_facts(facts, get_store, run_row, cached_job_cfg=cached_job_cfg, timeout=timeout)
    return facts


async def _enrich_workflow_facts(
    facts: dict[str, Any], get_store: Callable[[], Any] | None, run_row: Any,
    *, cached_job_cfg: dict[str, Any] | None = None, timeout: float = 2.0,
) -> dict[str, Any]:
    job_id = str(facts.get("job_group_id") or (run_row or {}).get("job_group_id") or facts.get("job_id") or "")
    enriched, store = dict(facts), (get_store() if callable(get_store) else None)
    if run_row is not None and run_row["state"] == "NEEDS_DECISION":
        from topdown_agent.runtime import verify_step
        return await verify_step.enrich_decision_wake(store, run_row, enriched)
    if not job_id or enriched.get("report") is not None or enriched.get("counts") is not None:
        return enriched
    if not hasattr(store, "list_nodes_by_job_group"):
        return enriched
    cached = cached_job_cfg or {}
    ob = {
        "job_id": job_id, "thread_id": enriched.get("thread_id"), "data": enriched.get("data") or {},
        "workspace_root": enriched.get("workspace_root") or cached.get("workspace_root"),
        "submitted": enriched.get("submitted") or cached.get("submitted") or "",
    }
    try:
        env = await asyncio.wait_for(_envelope_from_store(lambda: store, ob), timeout=timeout)
    except Exception:  # noqa: BLE001 — fall back to DB facts when optional store enrichment fails or times out
        return enriched
    if env.get("status") and not enriched.get("status"):
        enriched["status"] = str(env["status"])
    data = env.get("data") if isinstance(env, dict) else {}
    if isinstance(data, dict):
        for k in ("output_dir", "counts", "key_parameters", "verify_warnings", "error", "error_code"):
            if k in data:
                enriched.setdefault(k, data[k])
        if data.get("error"):
            enriched.setdefault("error_message", data["error"])
    if env.get("allowed_actions"):
        enriched.setdefault("allowed_actions", env["allowed_actions"])
    return enriched


async def resume(get_store: Callable[[], Any], client: Any = None) -> int:
    """Reap dead autosearch runners if any and start outbox wake delivery."""
    from topdown_agent.agent import wake_delivery

    store = get_store() if callable(get_store) else None
    if store is not None and hasattr(store, "database"):
        try:
            from topdown_agent.runtime.experimentalist.agent_bridge import reap_dead_autosearch_runs
            await reap_dead_autosearch_runs(store)
        except Exception:  # noqa: BLE001 -- best-effort startup autosearch reap must not block outbox recovery
            logger.exception("run_wake: failed reaping dead autosearch runs on resume")
    db = await wake_delivery.resolve_database(get_store)
    async with db.read() as conn:
        deleting = {str(r[0]) for r in await (await conn.execute("SELECT thread_id FROM pending_deletions")).fetchall()}
        rows = await wake_outbox.pending(conn)
        pending_count = sum(
            1 for r in rows if str(r["thread_id"]) not in deleting and not deletion_gate.is_deleting(r["thread_id"])
        )
        has_outbox = await (await conn.execute("SELECT 1 FROM wake_outbox WHERE delivered_at IS NULL LIMIT 1")).fetchone() is not None
    wake_delivery.ensure_started(get_store, client=client, poll_immediately=has_outbox)
    return pending_count


async def suspend_thread(thread_id: str) -> list[str]:
    """Cancel in-process progress watchers for ``thread_id`` and wait for in-flight delivery."""
    from topdown_agent.agent import wake_delivery

    cancelled: list[str] = []
    for key in [k for k, (tid, _) in list(_watchers.items()) if tid == thread_id]:
        entry = _watchers.pop(key, None)
        if entry is not None:
            await _cancel_task(entry[1])
            cancelled.append(key)
    async with wake_delivery.thread_lock(thread_id):
        pass
    return cancelled


async def shutdown() -> None:
    """Stop outbox delivery first, cancel watchers, and drain delivery workers."""
    from topdown_agent.agent import wake_delivery

    wake_delivery.begin_shutdown()
    tasks = [t for _, t in _watchers.values()]
    _watchers.clear()
    for t in tasks:
        await _cancel_task(t)
    await wake_delivery.shutdown()
