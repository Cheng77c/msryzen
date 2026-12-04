"""``GET /thread-digest`` — the aggregates the chat UI used to compute by
walking every message of the thread (design ``long-thread-loading.md`` §3, §4.2-B).

    GET /thread-digest?thread_id=<tid>
      → 200 {tip, total, last_message_id, title, title_by, job_submissions, artifacts,
             analyzed_nodes, token, registrations, has_terminal, has_plan_result}
      → 501 {"error": "unsupported"}   (no checkpoints.db — Standalone)

Every field is a **Python port of a frontend pure function** and must keep
giving the same answer on the same messages — the parity test
(``tests/api/test_thread_digest_parity.py`` against
``agent-chat-ui/src/lib/thread-digest-parity.test.ts``) runs both over one
fixture. When the frontend rule changes, change it here too:

=================  =========================================================
``title``          ``lib/thread-digest.ts`` ``titleFromMessages``
``job_submissions``  ``providers/Stream.tsx`` ``buildJobNodeStatesMap``
``artifacts``      ``artifacts/lib/collect-artifacts.ts`` ``collectArtifacts``
``analyzed_nodes`` ``lib/thread-digest.ts`` ``extractAnalyzedNodes``
``token``          ``lib/token-usage.ts`` ``summarizeTokenUsage`` (calls part)
``registrations``  ``lib/tool-registry/useRefreshOnRegistration.ts``
``has_terminal``   ``shell/dock-registry.ts`` ``hasTerminalSession``
``has_plan_result``  ``shell/dock-registry.ts`` ``hasPlanResult``
=================  =========================================================

Artifacts come from the **message envelopes**, not from ``ArtifactStore``: the
store also holds rows no tool result ever announced (uploads, reverts) and
carries per-version fields the envelope does not, so only the envelope source
reproduces what the chat shows today.

The messages are the ones ``/thread-messages`` replays, through the same cache.

``title`` is the exception to "a port of the frontend": when the conversation has a stored name
(``runtime.thread_title``, set by the user or by the title hook) that wins and ``title_by`` says
whose it is; a stored fallback is identified by ``fallback``. Without a stored title,
``title`` stays this first-line cut and ``title_by`` is ``""``.
"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from topdown_agent.api import thread_messages as tm
from topdown_agent.obs.usage import effective_input_tokens, read_usage

router = APIRouter()

RECENT_CALLS = 20
TITLE_LEN = 60

_cache: OrderedDict[tuple[str, str], dict] = OrderedDict()
_CACHE_SIZE = 32

_MISSING = object()


# ── title ────────────────────────────────────────────────────────────────


def _content_string(content: Any) -> str:
    """``getContentString``: text blocks joined by a space; non-text blocks
    contribute nothing."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    texts = [
        c["text"]
        for c in content
        if isinstance(c, dict)
        and c.get("type") == "text"
        and isinstance(c.get("text"), str)
    ]
    return " ".join(texts)


def _utf16_prefix(text: str, units: int) -> str:
    """``text.slice(0, units)`` — JS counts UTF-16 code units, so an emoji is 2.
    A cut through a surrogate pair drops the half character (JS would keep a
    lone surrogate, which no JSON consumer can use)."""
    out, used = [], 0
    for ch in text:
        width = 2 if ord(ch) > 0xFFFF else 1
        if used + width > units:
            break
        out.append(ch)
        used += width
    return "".join(out)


def _is_title_excluded_human(message: dict) -> bool:
    if message.get("type") != "human":
        return True
    msg_id = message.get("id")
    if isinstance(msg_id, str) and msg_id.startswith("do-not-render-"):
        return True
    extra = message.get("additional_kwargs")
    if not isinstance(extra, dict):
        return False
    if extra.get("skill_invocation"):
        return True
    return isinstance(extra.get("system_event"), dict) or isinstance(extra.get("platform_context"), dict)


def title_of(messages: list[dict]) -> str:
    """Return the first-line title of the first visible human message."""
    first = next((m for m in messages if not _is_title_excluded_human(m)), None)
    if first is None:
        return ""
    extra = first.get("additional_kwargs")
    display_text = extra.get("display_text") if isinstance(extra, dict) else None
    raw = display_text if isinstance(display_text, str) else _content_string(first.get("content"))
    line = raw.strip().split("\n")[0]
    return _utf16_prefix(line, TITLE_LEN)


# ── tool-message envelope ────────────────────────────────────────────────


def _envelope(message: dict) -> dict | None:
    """The tool message's content parsed as a JSON object, else ``None`` —
    the ``JSON.parse`` + "object only" the frontend does implicitly (property
    reads on a non-object are ``undefined`` there)."""
    content = message.get("content")
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except ValueError:
            return None
    else:
        parsed = content  # JSON.stringify → JSON.parse is the identity
    return parsed if isinstance(parsed, dict) else None


def _truthy(v: Any) -> bool:
    return v is not _MISSING and v not in (None, False, 0, "")


# ── job_submissions ──────────────────────────────────────────────────────


def job_submissions(messages: list[dict]) -> list[dict]:
    """``buildJobNodeStatesMap``: later submissions of one node merge over the
    earlier ones, a field the later one lacks keeps the earlier value. Absent
    keys stay absent (``undefined`` in JS); an explicit ``null`` is kept."""
    nodes: dict[Any, dict] = {}
    for m in messages:
        if m.get("type") != "tool":
            continue
        env = _envelope(m)
        if env is None:
            continue
        job_ref = env.get("job_ref")
        if not isinstance(job_ref, dict):
            continue
        if env.get("kind") != "submission":
            continue
        data = env.get("data") if isinstance(env.get("data"), dict) else {}
        job_refs = data.get("job_refs")
        if data.get("job_group_id") is None and isinstance(job_refs, list) and len(job_refs) > 0:
            raw_refs = job_refs
        else:
            raw_refs = [job_ref]
        for ref in raw_refs:
            if not isinstance(ref, dict) or not _truthy(ref.get("node_id", _MISSING)):
                continue
            node_id = ref["node_id"]
            patch: dict[str, Any] = {"node_id": node_id}
            # `data?.job_group_id ?? undefined`: null counts as absent here only.
            group_id = data.get("job_group_id")
            if group_id is None:
                group_id = ref.get("job_group_id")
            if (
                group_id is None
                and ref.get("kind") in ("workflow", "pipeline")
                and isinstance(ref.get("job_id"), str)
                and ref.get("job_id")
            ):
                group_id = ref["job_id"]
            if group_id is not None:
                patch["job_group_id"] = group_id
            for key, src in (
                ("root_id", ref), ("tool", ref), ("status", env),
                ("submitted_at", data),
            ):
                if key in src:
                    patch[key] = src[key]
            if ref.get("output_dir") is not None:
                patch["output_dir"] = ref["output_dir"]
            elif "output_dir" in data:
                patch["output_dir"] = data["output_dir"]
            elif "output_dir" in ref:
                patch["output_dir"] = ref["output_dir"]
            nodes.setdefault(node_id, {}).update(patch)
    return list(nodes.values())


# ── artifacts ────────────────────────────────────────────────────────────


def _version_ge(a: Any, b: Any) -> bool:
    """JS ``a >= b`` for the values a version can take: numbers, null, absent."""
    if a is _MISSING or b is _MISSING:
        return False  # undefined >= anything is false
    try:
        return (0 if a is None else a) >= (0 if b is None else b)
    except TypeError:
        return False


def artifacts(messages: list[dict]) -> list[dict]:
    """``collectArtifacts``: by artifact_id, newest version wins, first-seen order."""
    by_id: dict[Any, dict] = {}
    for m in messages:
        if m.get("type") != "tool" or not isinstance(m.get("content"), str):
            continue
        env = _envelope(m)
        data = env.get("data") if env else None
        if not isinstance(data, dict) or not _truthy(data.get("artifact_id", _MISSING)):
            continue
        seen = by_id.get(data["artifact_id"])
        if seen is None or _version_ge(
            data.get("version", _MISSING), seen.get("version", _MISSING),
        ):
            by_id[data["artifact_id"]] = data
    return list(by_id.values())


# ── token ────────────────────────────────────────────────────────────────


def _call_of(m: dict) -> tuple[dict, bool] | None:
    if m.get("type") != "ai":
        return None
    usage = read_usage(m)
    inp = effective_input_tokens(usage)
    out = max(0, usage.output_tokens)
    if not inp and not out:
        return None
    cached = min(max(0, usage.cache_read_tokens), inp)
    return {"input": inp, "cached": cached, "output": out}, bool(usage.cache_supported)


def token(messages: list[dict]) -> dict:
    parsed = [entry for entry in map(_call_of, messages) if entry]
    calls = [c for c, _ in parsed]
    return {
        "latest": calls[-1] if calls else None,
        "recent": calls[-RECENT_CALLS:],
        "totals": {
            "input": sum(c["input"] for c in calls),
            "cached": sum(c["cached"] for c in calls),
            "output": sum(c["output"] for c in calls),
            "calls": len(calls),
        },
        "calls": len(calls),
        "cache_supported": None if not parsed else any(sup for _, sup in parsed),
    }


# ── whole digest ─────────────────────────────────────────────────────────


def analyzed_nodes(messages: list[dict]) -> list[str]:
    """Return unique node IDs targeted by ``analyze_node`` platform actions in order."""
    seen: dict[str, None] = {}
    for message in messages:
        if message.get("type") != "human":
            continue
        extra = message.get("additional_kwargs")
        action = extra.get("platform_action") if isinstance(extra, dict) else None
        if not isinstance(action, dict) or action.get("kind") != "analyze_node":
            continue
        node_id = action.get("node_id")
        if isinstance(node_id, str) and node_id:
            seen.setdefault(node_id, None)
    return list(seen)


def _count_named(messages: list[dict], name: str) -> int:
    return sum(1 for m in messages if m.get("type") == "tool" and m.get("name") == name)


def digest_of(messages: list[dict]) -> dict:
    """Everything but ``tip`` — a pure function of the messages."""
    return {
        "total": len(messages),
        # The newest message the digest covers (matches `tip`): the frontend
        # merges only the live messages after it, or totals and counts double.
        "last_message_id": messages[-1].get("id") if messages else None,
        "title": title_of(messages),
        "job_submissions": job_submissions(messages),
        "artifacts": artifacts(messages),
        "analyzed_nodes": analyzed_nodes(messages),
        "token": token(messages),
        "registrations": _count_named(messages, "register_toolpack"),
        "has_terminal": _count_named(messages, "terminal") > 0,
        "has_plan_result": _count_named(messages, "update_plan") > 0,
    }


@router.get("/thread-digest")
async def get_thread_digest(thread_id: str) -> JSONResponse:
    if not tm._checkpoints_db().exists():
        return JSONResponse({"error": "unsupported"}, status_code=501)

    t0 = time.perf_counter()
    timing: dict = {}
    tip, messages = await tm.thread_messages_with_tip(thread_id, timing)
    if tip is None:
        body = {"tip": None, **digest_of([])}
    else:
        body = _cache.get((thread_id, tip))
        if body is None:
            body = {"tip": tip, **digest_of(messages)}
            _cache[(thread_id, tip)] = body
            while len(_cache) > _CACHE_SIZE:
                _cache.popitem(last=False)
        _cache.move_to_end((thread_id, tip))
    # The stored name (user's or model's) wins over the first-line cut; the cached body is shared
    # between callers, so it is copied, never edited.
    from topdown_agent.runtime import thread_title
    stored = await thread_title.read(thread_id)
    if stored and stored["title"] and stored["title_by"]:
        body = {**body, "title": stored["title"], "title_by": stored["title_by"]}
    else:
        body = {**body, "title_by": ""}
    response = JSONResponse(body)
    response.headers["Server-Timing"] = (
        f"total;dur={(time.perf_counter() - t0) * 1000:.0f}, "
        f'cache;desc="{timing.get("cache", "none")}"'
    )
    return response
