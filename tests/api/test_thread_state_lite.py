"""GET /thread-state-lite — the tail cut, the tool_calls strip, the cache.

The upstream (`POST /threads/{id}/history` on the same server) is replaced by
a stub here; the real round trip is covered by the smoke run in the PR notes.
"""
from __future__ import annotations

import copy

from fastapi.testclient import TestClient

from tests.api.test_thread_messages import _seed
from topdown_agent.api import thread_state_lite as lite


def _msg(i: int, kind: str = "human", **extra) -> dict:
    return {"type": kind, "id": f"m{i}", "content": f"c{i}", "additional_kwargs": {}, **extra}


def _ai_with_raw_fragments(i: int, calls: bool = True) -> dict:
    return _msg(
        i, "ai",
        tool_calls=[{"name": "ls", "args": {}, "id": f"c{i}"}] if calls else [],
        additional_kwargs={"tool_calls": [{"arguments": '{"', "name": None}], "reasoning_content": "r"},
    )


def test_tail_start_moves_back_past_tool_messages() -> None:
    msgs = [_msg(0), _ai_with_raw_fragments(1), _msg(2, "tool"), _msg(3, "tool"), _msg(4, "ai"), _msg(5)]
    # tail=3 would start at m3 (a tool result) → back to the AI that made the call
    assert [m["id"] for m in lite.slim_messages(msgs, 3)] == ["m1", "m2", "m3", "m4", "m5"]
    assert [m["id"] for m in lite.slim_messages(msgs, 2)] == ["m4", "m5"]
    assert [m["id"] for m in lite.slim_messages(msgs, 99)] == [f"m{i}" for i in range(6)]


def test_raw_tool_call_fragments_go_only_when_parsed_calls_exist() -> None:
    with_calls, without = _ai_with_raw_fragments(1), _ai_with_raw_fragments(2, calls=False)
    a, b = lite.slim_messages([with_calls, without], 5)
    assert a["additional_kwargs"] == {"reasoning_content": "r"}
    assert b["additional_kwargs"]["tool_calls"], "nothing parsed → the raw copy is all there is"
    # the input is not mutated (it may be the cached upstream object)
    assert "tool_calls" in with_calls["additional_kwargs"]


def test_everything_else_in_a_state_is_untouched() -> None:
    state = {
        "values": {"messages": [_msg(i) for i in range(10)], "plan": {"x": 1}, "context": {}},
        "next": ["gate"], "tasks": [{"id": "t", "interrupts": [{"value": 1}]}],
        "checkpoint": {"checkpoint_id": "c2"}, "parent_checkpoint": {"checkpoint_id": "c1"},
        "metadata": {"step": 3}, "interrupts": [],
    }
    before = copy.deepcopy(state)
    [out] = lite.slim_states([state], 4)
    assert [m["id"] for m in out["values"]["messages"]] == ["m6", "m7", "m8", "m9"]
    assert {k: v for k, v in out.items() if k != "values"} == {k: v for k, v in before.items() if k != "values"}
    assert out["values"]["plan"] == {"x": 1}
    assert state == before


def test_a_state_without_messages_passes_through() -> None:
    assert lite.slim_states([{"values": {}, "next": []}], 5) == [{"values": {}, "next": []}]


def test_no_checkpoints_db_is_501(api_client: TestClient) -> None:
    r = api_client.get("/thread-state-lite?thread_id=t-1")
    assert r.status_code == 501 and r.json() == {"error": "unsupported"}


def test_bounds(api_client: TestClient) -> None:
    _seed(api_client, "t-b", 1)
    assert api_client.get("/thread-state-lite?thread_id=t-b&tail=0").status_code == 400
    assert api_client.get("/thread-state-lite?thread_id=t-b&states=11").status_code == 400


def test_endpoint_slims_and_caches_per_tip(api_client: TestClient, monkeypatch) -> None:
    _seed(api_client, "t-l", 2)
    calls: list[tuple[str, int]] = []

    async def fake_history(request, thread_id, states):
        calls.append((thread_id, states))
        return [{"values": {"messages": [_msg(i) for i in range(30)]}, "tasks": [{"id": "t"}], "next": []}]

    monkeypatch.setattr(lite, "_fetch_history", fake_history)
    first = api_client.get("/thread-state-lite?thread_id=t-l&tail=5&states=2")
    assert first.status_code == 200
    [state] = first.json()
    assert [m["id"] for m in state["values"]["messages"]] == [f"m{i}" for i in range(25, 30)]
    assert state["tasks"] == [{"id": "t"}]
    assert 'cache;desc="miss"' in first.headers["server-timing"]
    second = api_client.get("/thread-state-lite?thread_id=t-l&tail=5&states=2")
    assert 'cache;desc="hit"' in second.headers["server-timing"]
    assert second.json() == first.json() and calls == [("t-l", 2)]
    # other window → other entry
    api_client.get("/thread-state-lite?thread_id=t-l&tail=6&states=2")
    assert len(calls) == 2
    # the thread advances → the tip moves → fetched again
    _seed(api_client, "t-l", 1)
    api_client.get("/thread-state-lite?thread_id=t-l&tail=5&states=2")
    assert len(calls) == 3


def test_upstream_failure_is_a_502(api_client: TestClient, monkeypatch) -> None:
    import httpx

    _seed(api_client, "t-f", 1)

    async def boom(request, thread_id, states):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(lite, "_fetch_history", boom)
    assert api_client.get("/thread-state-lite?thread_id=t-f").status_code == 502
