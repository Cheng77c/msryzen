"""GET /thread-messages — paged conversation history (design §7.3–§7.5).

The fixture builds a *real* checkpoint database by running a tiny graph
through `TopdownSqliteSaver`, because the whole point of the endpoint is that
it reads what the agent actually wrote: `DeltaChannel` deltas in `writes`,
a full snapshot every N updates, and the same message id written more than
once when a turn is replayed.
"""
from __future__ import annotations

import typing
from pathlib import Path

import aiosqlite
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.channels.delta import DeltaChannel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import _messages_delta_reducer

import topdown_agent.agent.checkpointer as ckpt


def _graph(node, snapshot_frequency: int):
    state_schema = typing.TypedDict(
        "S",
        {
            "messages": typing.Annotated[
                list,
                DeltaChannel(
                    _messages_delta_reducer, snapshot_frequency=snapshot_frequency
                ),
            ]
        },
        total=False,
    )
    builder = StateGraph(state_schema)
    builder.add_node("echo", node)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    return builder


async def _run(db_path: Path, thread_id: str, turns: int, *, node, snapshot=4) -> None:
    conn = await aiosqlite.connect(str(db_path))
    saver = ckpt.TopdownSqliteSaver(conn)
    await saver.setup()
    app = _graph(node, snapshot).compile(checkpointer=saver)
    config = {"configurable": {"thread_id": thread_id}}
    for i in range(turns):
        await app.ainvoke({"messages": [HumanMessage(content=f"ask {i}")]}, config)
    await conn.close()


def _echo(state: dict) -> dict:
    return {"messages": [AIMessage(content=f"reply {len(state['messages'])}")]}


def _echo_rewriting_one_id(state: dict) -> dict:
    """What the approval loop does: rewrite an existing message in place."""
    return {"messages": [AIMessage(content=f"reply {len(state['messages'])}",
                                   id="the-same-ai")]}


def _seed(client: TestClient, thread_id: str, turns: int, *, node=_echo, snapshot=4):
    """Write a real thread into the state data directory's checkpoints.db.

    On the TestClient's portal loop, which lives as long as the test: a loop
    of our own (`asyncio.run`) closes the moment the seeding coroutine
    returns, and anything langgraph still had in flight then reports onto a
    closed loop from aiosqlite's worker thread.
    """
    from topdown_agent.agent.checkpointer import _checkpoints_db_path

    db = Path(_checkpoints_db_path())
    db.parent.mkdir(parents=True, exist_ok=True)

    async def go() -> None:
        await _run(db, thread_id, turns, node=node, snapshot=snapshot)

    client.portal.call(go)


def test_no_checkpoints_db_is_501(api_client: TestClient) -> None:
    """Standalone keeps checkpoints in Postgres; the frontend falls back to
    the pass-through window instead of showing an error (§7.5)."""
    r = api_client.get("/thread-messages?thread_id=t-1&limit=40")
    assert r.status_code == 501
    assert r.json() == {"error": "unsupported"}


def test_unknown_thread_is_an_empty_page(api_client: TestClient) -> None:
    _seed(api_client, "seeded", 1)
    r = api_client.get("/thread-messages?thread_id=t-never-ran&limit=40")
    assert r.status_code == 200
    assert r.json() == {
        "messages": [], "next_before": None, "has_more": False, "total": 0,
    }


def test_one_page_holds_the_whole_short_thread(api_client: TestClient) -> None:
    _seed(api_client, "t-short", 3)
    body = api_client.get("/thread-messages?thread_id=t-short&limit=40").json()
    assert body["total"] == 6  # 3 turns × (human + ai)
    assert [m["type"] for m in body["messages"]] == ["human", "ai"] * 3
    assert [m["content"] for m in body["messages"]][:2] == ["ask 0", "reply 1"]
    assert body["next_before"] is None and body["has_more"] is False
    assert all(m["id"] for m in body["messages"]), "every message needs an id"


def test_paging_backwards_walks_the_whole_thread(api_client: TestClient) -> None:
    _seed(api_client, "t-long", 11)  # 22 messages, snapshots every 4 updates
    seen: list[dict] = []
    cursor, pages = None, 0
    while True:
        url = f"/thread-messages?thread_id=t-long&limit=5"
        if cursor:
            url += f"&before={cursor}"
        body = api_client.get(url).json()
        assert body["total"] == 22
        seen = body["messages"] + seen
        pages += 1
        cursor = body["next_before"]
        if cursor is None:
            break
        assert body["has_more"] is True
        assert len(body["messages"]) == 5
    assert pages == 5  # 5+5+5+5+2
    assert [m["content"] for m in seen] == [
        c for i in range(11) for c in (f"ask {i}", f"reply {2 * i + 1}")
    ]
    assert len({m["id"] for m in seen}) == 22


def test_pages_join_without_overlap_or_gap(api_client: TestClient) -> None:
    _seed(api_client, "t-join", 6)
    first = api_client.get("/thread-messages?thread_id=t-join&limit=4").json()
    older = api_client.get(
        f"/thread-messages?thread_id=t-join&limit=4&before={first['next_before']}"
    ).json()
    assert older["messages"][-1]["id"] != first["messages"][0]["id"]
    whole = api_client.get("/thread-messages?thread_id=t-join&limit=40").json()
    ids = [m["id"] for m in whole["messages"]]
    assert [m["id"] for m in older["messages"] + first["messages"]] == ids[-8:]


def test_a_rewritten_message_is_returned_once(api_client: TestClient) -> None:
    """307 writes → 204 messages on the real thread the design measured: the
    approval loop rewrites the same id two or three times. Paging raw `writes`
    rows would hand the browser duplicates (§7.2)."""
    _seed(api_client, "t-dup", 5, node=_echo_rewriting_one_id)
    body = api_client.get("/thread-messages?thread_id=t-dup&limit=40").json()
    ids = [m["id"] for m in body["messages"]]
    assert len(ids) == len(set(ids))
    assert ids.count("the-same-ai") == 1
    assert body["total"] == 6  # 5 human + the one AI message rewritten 5 times
    # …and it holds the newest content, exactly like `get_state`.
    [ai] = [m for m in body["messages"] if m["id"] == "the-same-ai"]
    assert ai["content"] == "reply 6"  # 最后一轮重写的内容


def test_unknown_cursor_is_400(api_client: TestClient) -> None:
    _seed(api_client, "t-cursor", 2)
    r = api_client.get("/thread-messages?thread_id=t-cursor&limit=2&before=nope")
    assert r.status_code == 400
    assert "unknown cursor" in r.json()["detail"]


def test_limit_is_bounded(api_client: TestClient) -> None:
    _seed(api_client, "t-limit", 1)
    assert api_client.get("/thread-messages?thread_id=t-limit&limit=0").status_code == 400
    assert api_client.get("/thread-messages?thread_id=t-limit&limit=201").status_code == 400
    assert api_client.get("/thread-messages?thread_id=t-limit&limit=200").status_code == 200


def test_server_timing_tells_a_cold_replay_from_a_cached_one(api_client: TestClient) -> None:
    # Measurement only: the browser's network panel can then tell "the server
    # replayed the thread" from "the wire was slow". The body is unchanged.
    _seed(api_client, "t-timing", 3)
    first = api_client.get("/thread-messages", params={"thread_id": "t-timing", "limit": 5})
    second = api_client.get("/thread-messages", params={"thread_id": "t-timing", "limit": 5})
    assert 'cache;desc="miss"' in first.headers["server-timing"]
    assert "replay;dur=" in first.headers["server-timing"]
    assert 'cache;desc="hit"' in second.headers["server-timing"]
    assert "total;dur=" in second.headers["server-timing"]
    assert first.json() == second.json()


def _terminal_then_other(state: dict) -> dict:
    """Per turn: an AI calling `terminal` + its result, then an AI calling
    `ls` + its result, then a plain AI reply."""
    from langchain_core.messages import ToolMessage

    n = len(state["messages"])
    return {"messages": [
        AIMessage(content="", tool_calls=[{"name": "terminal", "args": {}, "id": f"t{n}"}]),
        ToolMessage(content=f"term {n}", name="terminal", tool_call_id=f"t{n}"),
        AIMessage(content="", tool_calls=[{"name": "ls", "args": {}, "id": f"l{n}"}]),
        ToolMessage(content=f"ls {n}", name="ls", tool_call_id=f"l{n}"),
        AIMessage(content=f"done {n}"),
    ]}


def test_tool_filter_keeps_calls_and_their_results(api_client: TestClient) -> None:
    _seed(api_client, "t-tool", 3, node=_terminal_then_other)
    body = api_client.get("/thread-messages?thread_id=t-tool&limit=50&tool=terminal").json()
    kinds = [(m["type"], m.get("name") or m["tool_calls"][0]["name"]) for m in body["messages"]]
    assert kinds == [("ai", "terminal"), ("tool", "terminal")] * 3
    assert body["total"] == 6 and body["has_more"] is False
    # without the filter nothing changes
    whole = api_client.get("/thread-messages?thread_id=t-tool&limit=50").json()
    assert whole["total"] == 3 * 6


def test_tool_filter_pages_by_id_cursor(api_client: TestClient) -> None:
    _seed(api_client, "t-toolpage", 3, node=_terminal_then_other)
    seen, cursor = [], None
    while True:
        url = "/thread-messages?thread_id=t-toolpage&limit=4&tool=terminal"
        if cursor:
            url += f"&before={cursor}"
        body = api_client.get(url).json()
        seen = body["messages"] + seen
        cursor = body["next_before"]
        if cursor is None:
            break
        assert body["total"] == 6
    full = api_client.get("/thread-messages?thread_id=t-toolpage&limit=50&tool=terminal").json()
    assert [m["id"] for m in seen] == [m["id"] for m in full["messages"]]


def test_tool_filter_matches_a_result_without_a_name_by_call_id() -> None:
    from topdown_agent.api.thread_messages import filter_by_tool

    msgs = [
        {"type": "ai", "id": "a", "tool_calls": [{"name": "terminal", "id": "c1"}]},
        {"type": "tool", "id": "t", "tool_call_id": "c1"},
        {"type": "tool", "id": "u", "tool_call_id": "other", "name": "ls"},
        {"type": "human", "id": "h"},
    ]
    assert [m["id"] for m in filter_by_tool(msgs, "terminal")] == ["a", "t"]
    assert filter_by_tool(msgs, "nope") == []


def test_tool_filter_unknown_tool_is_an_empty_page(api_client: TestClient) -> None:
    _seed(api_client, "t-notool", 2, node=_terminal_then_other)
    body = api_client.get("/thread-messages?thread_id=t-notool&tool=nope").json()
    assert body == {"messages": [], "next_before": None, "has_more": False, "total": 0}
