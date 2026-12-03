"""Message-history healer — repair damage that came from OUTSIDE this process.

Since M2 §3.2 the running graph does not produce broken histories any more:
``tools`` is the single place tool results are written and it answers every
call in the batch, cancellation included. What this node repairs is what the
process could not have prevented — a SIGKILL / OOM / container restart between
the call and its answer, checkpoints written by older versions, histories an
editor forked, and rows an external ``update_state`` wrote. It runs once per
run at START and **logs a warning whenever it finds anything**: a tail-orphan
(shape 1) in the log now means an exit path slipped past ``tools``, not that
the agent is doing its usual clean-up.

Providers require that a ``ToolMessage`` **immediately follow** the
``AIMessage`` whose ``tool_calls`` it answers; anything else earns a
DeepSeek/OpenAI 400 (``Messages with role 'tool' must be a response to a
preceding message with 'tool_calls'``). Three shapes reach us broken:

  1. **Orphan tool_calls at the tail** (``AIMessage(tool_calls=[X])`` last in
     history, no response). Used to be the normal shape of a user-cancelled
     turn; ``tools`` now absorbs ``CancelledError`` and answers the batch, so
     what is left here is the process dying outright (SIGKILL / OOM / power
     loss) between the call and its answer. Mitigated MemGPT/Claude.ai style by
     synthesizing a ``ToolMessage(status="error")`` for each missing id —
     legal only here, because appending lands them adjacent.

  2. **Orphan tool_calls already cut off by a later message** (``AI(tc)`` →
     ``Human`` → …). Editing a history message forks the thread at a
     checkpoint whose tail still holds an unanswered ``AI(tool_calls)``, and
     the new ``Human`` message lands behind it. Synthesizing here is what
     *produced* the illegal ``AI(tc) / Human / Tool`` ordering — ``add_messages``
     appends to the end, never adjacent. Repaired instead by stripping the
     unanswered calls off the ``AIMessage`` (same id ⇒ ``add_messages``
     replaces it); an ``AIMessage`` left with neither content nor calls is
     deleted outright.

  3. **Orphan / misplaced ToolMessage** (``tool_call_id`` no ``AIMessage``
     emitted, a duplicate response, or one separated from its parent).
     Caused by external state edits, buggy mid-history slicing, or legacy
     data. Repaired by deleting them via ``RemoveMessage(id=...)``.

Topology: ``START → heal_messages → compact → reason``. ``tools`` routes itself
back to ``compact`` (or to END when the user cancelled), skipping heal — a tool
node that has returned never leaves orphan tool_calls.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, ToolMessage


_log = logging.getLogger(__name__)

_CANCELLED_CONTENT = "Tool execution was cancelled before completion."


def _tc_id(tc: Any) -> str | None:
    if isinstance(tc, dict):
        return tc.get("id")
    return getattr(tc, "id", None)


def _tc_name(tc: Any) -> str | None:
    if isinstance(tc, dict):
        return tc.get("name")
    return getattr(tc, "name", None)


@dataclass(slots=True)
class _CallSite:
    """One ``AIMessage(tool_calls=...)`` and the response block behind it."""

    message: AIMessage
    #: ids answered by the contiguous ToolMessage run directly after it
    answered: set[str] = field(default_factory=set)
    #: ``(tool_call, id)`` pairs with no adjacent response
    unanswered: list[tuple[Any, str]] = field(default_factory=list)
    #: index one past that response block — ``== len(messages)`` means the
    #: call site sits at the tail, so appending responses keeps them adjacent
    block_end: int = 0


def _scan(
    messages: list[BaseMessage],
) -> tuple[list[_CallSite], set[int]]:
    """Return the call sites plus the indexes of correctly-placed ToolMessages.

    A ToolMessage counts as correctly placed only when it appears in the
    contiguous run right after the ``AIMessage`` that emitted its
    ``tool_call_id``, and is the first response for that id. Every other
    ToolMessage index is absent from the returned set and must be deleted.
    """
    sites: list[_CallSite] = []
    placed: set[int] = set()
    n = len(messages)
    i = 0
    while i < n:
        msg = messages[i]
        calls = getattr(msg, "tool_calls", None) or [] if isinstance(msg, AIMessage) else []
        if not calls:
            i += 1
            continue

        emitted = {tid for tid in (_tc_id(tc) for tc in calls) if tid}
        answered: set[str] = set()
        j = i + 1
        while j < n and isinstance(messages[j], ToolMessage):
            tid = messages[j].tool_call_id
            if tid in emitted and tid not in answered:
                answered.add(tid)
                placed.add(j)
            j += 1

        sites.append(_CallSite(
            message=msg,
            answered=answered,
            unanswered=[
                (tc, tid)
                for tc, tid in ((tc, _tc_id(tc)) for tc in calls)
                if tid and tid not in answered
            ],
            block_end=j,
        ))
        i = j
    return sites, placed


def find_orphan_tool_calls(
    messages: list[BaseMessage],
) -> list[tuple[Any, str]]:
    """Return ``(tool_call_struct, tool_call_id)`` for unanswered tool_calls.

    A tool_call is "orphan" when no ``ToolMessage`` **directly behind** its
    ``AIMessage`` carries that id. Adjacency is the point: a response that
    exists somewhere later in the history does not satisfy the provider.
    """
    sites, _ = _scan(messages)
    return [item for site in sites for item in site.unanswered]


def find_orphan_tool_messages(
    messages: list[BaseMessage],
) -> list[BaseMessage]:
    """Return ToolMessages that are not a valid response to the AIMessage
    immediately before them.

    Covers ids no ``AIMessage`` ever emitted, duplicate responses, and
    responses stranded away from their call site. Returned messages should be
    deleted via ``RemoveMessage(id=...)`` — they can't be repaired in place
    because no adjacent ``AIMessage(tool_calls)`` exists to claim them.
    """
    _, placed = _scan(messages)
    return [
        msg
        for idx, msg in enumerate(messages)
        if isinstance(msg, ToolMessage) and idx not in placed
    ]


def _strip_calls(message: AIMessage, keep_ids: set[str]) -> BaseMessage | None:
    """Re-emit ``message`` carrying only ``keep_ids``, or delete it outright.

    ``add_messages`` replaces by id, so returning an ``AIMessage`` with the
    same id rewrites the original in place. ``additional_kwargs["tool_calls"]``
    is dropped as well — it holds the raw provider-format copy of the same
    calls and would otherwise resurrect the stripped ones downstream.
    """
    mid = getattr(message, "id", None)
    if not mid:
        return None                       # unidentifiable — cannot rewrite
    kept = [tc for tc in message.tool_calls if _tc_id(tc) in keep_ids]
    if not kept and not message.content:
        return RemoveMessage(id=mid)
    return AIMessage(
        id=mid,
        content=message.content,
        tool_calls=kept,
        name=message.name,
        additional_kwargs={
            k: v
            for k, v in (message.additional_kwargs or {}).items()
            if k != "tool_calls"
        },
        response_metadata=message.response_metadata,
    )


def _explicit_skill_updates(messages: list[BaseMessage]) -> list[HumanMessage]:
    """Return hidden skill-invocation messages for the latest message when it opens a user turn."""
    if not messages or not isinstance(messages[-1], HumanMessage):
        return []
    from topdown_agent.agent.prompts import explicit_skill_messages

    return explicit_skill_messages(messages[-1])


async def _finalize_heal_updates(
    messages: list[BaseMessage],
    updates: list[BaseMessage],
    n_tail: int,
    n_cut_off: int,
    n_misplaced: int,
) -> dict[str, Any]:
    if updates:
        # Loud on purpose: the in-process paths cannot produce these any more,
        # so every hit is damage from outside this process or a normalization hole.
        _log.warning(
            "heal_messages repaired the history: %d tail orphan tool_call(s), "
            "%d cut-off tool_call(s), %d misplaced tool message(s)",
            n_tail, n_cut_off, n_misplaced,
        )
    skill_msgs = await asyncio.to_thread(_explicit_skill_updates, messages)
    combined = [*updates, *skill_msgs]
    return {"messages": combined} if combined else {}


def make_heal_node():
    """Return a graph node that repairs message history and appends explicit skill invocations.

    Returns ``{}`` when the history is well-formed and the latest message
    introduces no explicit skill mentions; otherwise returns ``{"messages": [...]}``
    containing any structural repairs (synthetic ``ToolMessage`` for
    tail-anchored orphan calls, rewritten ``AIMessage`` for cut-off calls,
    ``RemoveMessage`` for misplaced tool messages or emptied AI shells) followed
    by hidden ``skill_invocation`` ``HumanMessage`` entries for mentions in the
    latest opening user message. Routing to the next node follows the static
    ``heal_messages → compact`` edge.
    """

    async def heal(state: dict[str, Any]) -> dict[str, Any]:
        messages = list(state.get("messages") or [])
        sites, placed = _scan(messages)

        updates: list[BaseMessage] = []
        n_tail = n_cut_off = 0
        for site in sites:
            if not site.unanswered:
                continue
            if site.block_end == len(messages):
                n_tail += len(site.unanswered)
                # Tail: nothing follows, so appended responses land adjacent.
                for tc, tc_id in site.unanswered:
                    updates.append(
                        ToolMessage(
                            tool_call_id=tc_id,
                            name=_tc_name(tc) or "unknown_tool",
                            content=_CANCELLED_CONTENT,
                            status="error",
                        )
                    )
            else:
                # Already cut off by a later message — appending would only
                # build the illegal AI(tc) / Human / Tool ordering. Drop the
                # calls instead, keeping any that were answered adjacently.
                n_cut_off += len(site.unanswered)
                repaired = _strip_calls(site.message, site.answered)
                if repaired is not None:
                    updates.append(repaired)

        n_misplaced = 0
        for idx, msg in enumerate(messages):
            if isinstance(msg, ToolMessage) and idx not in placed:
                n_misplaced += 1
                if getattr(msg, "id", None):
                    updates.append(RemoveMessage(id=msg.id))

        return await _finalize_heal_updates(messages, updates, n_tail, n_cut_off, n_misplaced)

    return heal


__all__ = [
    "make_heal_node",
    "find_orphan_tool_calls",
    "find_orphan_tool_messages",
]
