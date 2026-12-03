"""ChatAnthropic renders ToolMessage.status as tool_result.is_error and merges parallel results (L10 §7.3).

Guards the official class's behavior; ``_get_request_payload`` is only called read-only to inspect it.
"""
from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from tests.models.conftest import ANTHROPIC_RECORD, record_dict
from topdown_agent.models import factory
from topdown_agent.models.config import ModelRecord

TURN_BLOCK = "[platform context, not user input]\nturn block"


def conversation(first_status: str) -> list[BaseMessage]:
    return [
        HumanMessage("go"),
        AIMessage(content="", tool_calls=[{"name": "a", "args": {}, "id": "toolu_1"},
                                          {"name": "b", "args": {}, "id": "toolu_2"}]),
        ToolMessage(content='{"ok": false, "error_code": "TIMEOUT"}', tool_call_id="toolu_1", status=first_status),
        ToolMessage(content='{"ok": true}', tool_call_id="toolu_2"),
        HumanMessage(TURN_BLOCK),
    ]


def last_user_blocks(first_status: str) -> list[dict[str, Any]]:
    model = factory.get_model("main").bound
    payload = model._get_request_payload(conversation(first_status))
    assert len(payload["messages"]) == 3
    last = payload["messages"][-1]
    assert last["role"] == "user"
    return last["content"]


def assert_rendering(blocks: list[dict[str, Any]]) -> None:
    assert [b["type"] for b in blocks] == ["tool_result", "tool_result", "text"]
    flags = [b["is_error"] for b in blocks if b["type"] == "tool_result"]  # key must exist, also when false
    assert flags == [True, False]
    assert blocks[-1]["text"] == TURN_BLOCK


def test_error_status_maps_to_is_error_and_results_merge(activate_records: Any) -> None:
    activate_records({"main": ModelRecord.model_validate(record_dict(ANTHROPIC_RECORD))})
    assert_rendering(last_user_blocks("error"))


def test_without_error_status_the_assertion_fails(activate_records: Any) -> None:
    activate_records({"main": ModelRecord.model_validate(record_dict(ANTHROPIC_RECORD))})
    blocks = last_user_blocks("success")
    assert [b["is_error"] for b in blocks if b["type"] == "tool_result"] == [False, False]
    with pytest.raises(AssertionError):
        assert_rendering(blocks)
