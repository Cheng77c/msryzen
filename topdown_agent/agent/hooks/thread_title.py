"""Conversation-name hook: once a conversation has said what it is about, give it a short
title with the cheap auxiliary model (design tab-session-naming-a §4.1).

on_turn_end observer, same shape as ``annotate``: one ``bg_model.ainvoke``, errors contained.
It reads the messages and writes only the thread's metadata (``runtime.thread_title``); it adds
nothing to the message list, so what the agent sees is unchanged.
"""
from __future__ import annotations

import logging

from langchain_core.messages import AIMessage

from topdown_agent.agent.compaction import is_user_message
from topdown_agent.runtime import thread_title as tt

from . import HookContext, _TITLE_MODEL_UNSET

_log = logging.getLogger(__name__)

#: Conversations known to need nothing more (named, or out of attempts): skips the read.
_settled: set[str] = set()
#: Conversations with a generation in flight, so two turn ends do not both call the model.
_inflight: set[str] = set()


def reset_for_tests() -> None:
    _settled.clear()
    _inflight.clear()


def forget(thread_id: str) -> None:
    """The name was changed from outside the hook (renamed, withdrawn, regenerated): look again."""
    _settled.discard(thread_id)


def _first_user_text(messages: list) -> str:
    for m in messages:
        if is_user_message(m):
            text = tt.visible_text(m.content).strip()
            if text:
                return text
    return ""


def _first_reply_text(ctx: HookContext) -> str:
    for m in ctx.messages:
        if isinstance(m, AIMessage) and not m.tool_calls and tt._text_of(m).strip():
            return tt._text_of(m)
    r = ctx.ai_response
    return tt._text_of(r) if r is not None and not r.tool_calls else ""


async def thread_title_observe(ctx: HookContext) -> None:
    """Name the conversation with at most ``MAX_TRIES`` automatic model calls."""
    tid = ctx.thread_id
    if not ctx.is_turn_final or not tid or tid in _settled or tid in _inflight:
        return
    user_text = _first_user_text(ctx.messages)
    if not user_text:
        return
    model = ctx.bg_model if ctx.title_model is _TITLE_MODEL_UNSET else ctx.title_model
    if model is not None and not tt.is_nameable(user_text):
        return                                  # retain the model naming conditions
    _inflight.add(tid)
    try:
        stored = await tt.read(tid)
        if stored is None:
            return                              # nowhere to keep a name here
        if stored["title_by"] in (tt.BY_MODEL, tt.BY_USER):
            _settled.add(tid)
            return
        fallback = tt.fallback_title(user_text)
        if model is None or stored["title_tries"] >= tt.MAX_TRIES:
            saved = await tt.write_automatic(tid, title=fallback, title_by=tt.BY_FALLBACK)
            if saved and stored["title_tries"] >= tt.MAX_TRIES:
                _settled.add(tid)
            return
        tries = stored["title_tries"] + 1
        try:
            title = await tt.generate(model, user_text, _first_reply_text(ctx))
        except Exception as exc:  # noqa: BLE001 - best-effort side channel
            _log.warning("thread title generation failed for %s: %s", tid, exc)
            title = None
        saved = await tt.write_automatic(
            tid, title=title or fallback, title_by=tt.BY_MODEL if title else tt.BY_FALLBACK, tries=tries)
        if saved and (title or tries >= tt.MAX_TRIES):
            _settled.add(tid)
    except Exception as exc:  # noqa: BLE001
        _log.warning("thread title hook failed for %s: %s", tid, exc)
    finally:
        _inflight.discard(tid)
