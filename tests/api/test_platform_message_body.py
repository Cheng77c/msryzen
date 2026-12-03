"""GET /thread-messages and /thread-state-lite strip content on platform messages."""
from __future__ import annotations

import copy

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.api.test_thread_messages import _seed
from topdown_agent.api import thread_messages as tm
from topdown_agent.api import thread_state_lite as lite


def _platform_turn(_state: dict) -> dict:
    return {
        "messages": [
            AIMessage(
                id="a-call",
                content="",
                tool_calls=[{"name": "ls", "args": {}, "id": "tc-1"}],
            ),
            ToolMessage(
                id="tm-1",
                content="file.txt",
                name="ls",
                tool_call_id="tc-1",
            ),
            HumanMessage(
                id="sys-run_wake-1",
                content="[Automatic notice] internal wake facts",
                additional_kwargs={
                    "system_event": {
                        "v": 1,
                        "kind": "run_wake",
                        "event": "final",
                        "status": "COMPLETED",
                    },
                },
                response_metadata={"source": "wake"},
            ),
            HumanMessage(
                id="ctx-1",
                content="[Platform context] internal turn block",
                additional_kwargs={
                    "platform_context": {"v": 1, "items": [{"kind": "goal"}]},
                },
                response_metadata={"source": "context"},
            ),
            AIMessage(id="a-final", content="Visible reply"),
        ],
    }


def _assert_tool_pairing(messages: list[dict]) -> None:
    call_idx = next(i for i, m in enumerate(messages) if m.get("id") == "a-call")
    tool_msg = messages[call_idx + 1]
    assert tool_msg["type"] == "tool"
    assert tool_msg["tool_call_id"] == "tc-1"
    assert tool_msg["name"] == "ls"
    assert tool_msg["content"] == "file.txt"


def test_platform_message_content_empty(api_client: TestClient, monkeypatch) -> None:
    _seed(api_client, "t-plat", 1, node=_platform_turn)

    resp = api_client.get("/thread-messages?thread_id=t-plat&limit=50")
    assert resp.status_code == 200
    messages = resp.json()["messages"]
    by_id = {m["id"]: m for m in messages}

    assert by_id["sys-run_wake-1"]["content"] == ""
    assert by_id["sys-run_wake-1"]["type"] == "human"
    assert by_id["sys-run_wake-1"]["additional_kwargs"]["system_event"]["kind"] == "run_wake"
    assert by_id["sys-run_wake-1"]["response_metadata"] == {"source": "wake"}

    assert by_id["ctx-1"]["content"] == ""
    assert by_id["ctx-1"]["type"] == "human"
    assert by_id["ctx-1"]["additional_kwargs"]["platform_context"]["v"] == 1
    assert by_id["ctx-1"]["response_metadata"] == {"source": "context"}

    assert messages[0]["content"] == "ask 0"
    assert by_id["a-final"]["content"] == "Visible reply"
    _assert_tool_pairing(messages)

    raw_snapshot = copy.deepcopy(messages)
    # Restore non-empty platform bodies to prove /thread-state-lite strips them itself.
    for msg in raw_snapshot:
        if msg["id"] in ("sys-run_wake-1", "ctx-1"):
            msg["content"] = "secret upstream body"

    async def fake_history(_request, _thread_id, _states):
        return [{"values": {"messages": raw_snapshot}, "next": [], "tasks": []}]

    monkeypatch.setattr(lite, "_fetch_history", fake_history)
    lite_resp = api_client.get("/thread-state-lite?thread_id=t-plat&tail=40&states=1")
    assert lite_resp.status_code == 200
    [state] = lite_resp.json()
    lite_msgs = state["values"]["messages"]
    lite_by_id = {m["id"]: m for m in lite_msgs}

    assert lite_by_id["sys-run_wake-1"]["content"] == ""
    assert lite_by_id["sys-run_wake-1"]["additional_kwargs"]["system_event"]["kind"] == "run_wake"
    assert lite_by_id["sys-run_wake-1"]["response_metadata"] == {"source": "wake"}
    assert lite_by_id["ctx-1"]["content"] == ""
    assert lite_by_id["ctx-1"]["additional_kwargs"]["platform_context"]["v"] == 1
    assert lite_by_id["ctx-1"]["response_metadata"] == {"source": "context"}
    assert lite_by_id["a-final"]["content"] == "Visible reply"
    _assert_tool_pairing(lite_msgs)


def test_dump_and_slim_messages_preserve_structured_fields_and_tool_pairing() -> None:
    wake = HumanMessage(
        id="sys-1",
        content="secret wake",
        additional_kwargs={"system_event": {"v": 1, "kind": "run_wake"}},
        response_metadata={"trace": "w"},
    )
    dumped_wake = tm._dump(wake)
    assert dumped_wake["content"] == ""
    assert dumped_wake["id"] == "sys-1"
    assert dumped_wake["additional_kwargs"] == {"system_event": {"v": 1, "kind": "run_wake"}}
    assert dumped_wake["response_metadata"] == {"trace": "w"}

    raw_ctx = {
        "id": "ctx-raw",
        "type": "human",
        "content": "secret ctx",
        "additional_kwargs": {"platform_context": {"v": 1}},
        "response_metadata": {"trace": "c"},
    }
    raw_human = {"id": "u-raw", "type": "human", "content": "user question", "additional_kwargs": {}}
    slimmed = lite.slim_messages([raw_ctx, raw_human], tail=5)
    assert slimmed[0]["content"] == ""
    assert slimmed[0]["additional_kwargs"] == {"platform_context": {"v": 1}}
    assert slimmed[0]["response_metadata"] == {"trace": "c"}
    assert slimmed[1]["content"] == "user question"
    assert raw_ctx["content"] == "secret ctx"
