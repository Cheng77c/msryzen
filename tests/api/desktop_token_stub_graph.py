"""Stub graph for the desktop-token server tests (tests/api/test_desktop_token_server.py).

Mirrors the shape the real agent's approval gate has (graph.py ``await_approval``):
the pending approval id sits in thread state, the run pauses on ``interrupt``, and a
resume is accepted only when it carries that exact id. That is the whole attack the
token closes — read the id from the state endpoint, resume with it — so the test
needs no LLM and no tools, only this round trip.
"""
from __future__ import annotations

import uuid
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt


class State(TypedDict, total=False):
    request: str
    approval_id: str
    approved: bool


def prepare(state: State) -> State:
    return {"approval_id": uuid.uuid4().hex}


def await_approval(state: State) -> State:
    response = interrupt({"approval_id": state["approval_id"]})
    ok = bool(response.get("approved")) and response.get("approval_id") == state["approval_id"]
    return {"approved": ok}


_builder = StateGraph(State)
_builder.add_node("prepare", prepare)
_builder.add_node("await_approval", await_approval)
_builder.add_edge(START, "prepare")
_builder.add_edge("prepare", "await_approval")
_builder.add_edge("await_approval", END)
graph = _builder.compile()
