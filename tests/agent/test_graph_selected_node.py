"""Tests for _parse_selected_node_id (Phase 5)."""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from topdown_agent.agent.graph import _parse_selected_node_id


def test_no_messages_returns_none() -> None:
    assert _parse_selected_node_id([]) is None


def test_no_marker_returns_none() -> None:
    msgs = [HumanMessage(content="plain question without marker")]
    assert _parse_selected_node_id(msgs) is None


def test_parses_marker_from_latest_human() -> None:
    marker = "[context: user selected node 7b0a1c2d-1234-5678-9abc-def012345678 (topfd, COMPLETED)]\n你好"
    msgs = [HumanMessage(content=marker)]
    assert _parse_selected_node_id(msgs) == "7b0a1c2d-1234-5678-9abc-def012345678"


def test_returns_none_when_latest_human_has_no_marker() -> None:
    # Earlier message has a marker but the latest human message doesn't
    # → we scope to "this turn only" and return None.
    marker = "[context: user selected node 7b0a1c2d-1234-5678-9abc-def012345678 (topfd, COMPLETED)]\nolder"
    msgs = [
        HumanMessage(content=marker),
        AIMessage(content="reply"),
        HumanMessage(content="follow-up without marker"),
    ]
    assert _parse_selected_node_id(msgs) is None


def test_ignores_system_and_ai_messages() -> None:
    marker = "[context: user selected node abc12345-abcd-abcd-abcd-123456789abc (msconvert, RUNNING)]\nq"
    msgs = [
        SystemMessage(content="system"),
        HumanMessage(content=marker),
        AIMessage(content="noop"),
    ]
    assert _parse_selected_node_id(msgs) == "abc12345-abcd-abcd-abcd-123456789abc"


def test_non_string_content_safe() -> None:
    msgs = [HumanMessage(content=[{"type": "text", "text": "hello"}])]  # type: ignore[list-item]
    assert _parse_selected_node_id(msgs) is None
