"""The one reader of a tool result (L2 §4.4).

Every caller that asks "did this call fail?" asks :func:`outcome`: the tools node (to set
``ToolMessage.status``), continuation, compaction and the capability capture. Only the outer
``status`` and the flat envelope of L2 §4.1 are read; text prefixes are not failure shapes.
"""
from __future__ import annotations

import json
from enum import StrEnum

from langchain_core.messages import ToolMessage


class Outcome(StrEnum):
    OK = "ok"
    FAILED = "failed"
    PENDING_DECISION = "pending_decision"
    BACKGROUND = "background"


def _envelope(content: object) -> dict | None:
    if not isinstance(content, str) or not content.lstrip().startswith("{"):
        return None
    try:
        body = json.loads(content)
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def outcome(msg: ToolMessage) -> Outcome:
    """What a tool result says about its call.

    A bash command that exited non-zero is ``OK`` here: the tool ran the command and reported
    its exit code, which only continuation's "was the request fulfilled" check reads.
    """
    if msg.status == "error":
        return Outcome.FAILED
    body = _envelope(msg.content) or {}
    if body.get("ok") is False:
        return Outcome.PENDING_DECISION if body.get("status") == "NEEDS_DECISION" else Outcome.FAILED
    if body.get("status") == "background":
        return Outcome.BACKGROUND
    return Outcome.OK


def with_status(msg: ToolMessage) -> ToolMessage:
    """``msg`` with ``status="error"`` when its outcome is a failure."""
    if msg.status != "error" and outcome(msg) is Outcome.FAILED:
        return msg.model_copy(update={"status": "error"})
    return msg
