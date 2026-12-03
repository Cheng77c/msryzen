"""Threads written before the DeltaChannel switch, and the shape of the switch.

`docs/design/m9-session-state.md` §5 lists five compatibility scenarios; one
test each. Plus E2/E3/E4 from §1.4, which need no server.

All of these drive a two-line graph through a real `AsyncSqliteSaver` — the
point is the storage round-trip, not the agent's behaviour.
"""
from __future__ import annotations

import asyncio
import shutil
import typing
from pathlib import Path

import aiosqlite
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.channels.delta import DeltaChannel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import _messages_delta_reducer, add_messages

from topdown_agent.agent.checkpointer import TopdownSqliteSaver

SNAPSHOT_EVERY = 4


def _delta_reducer() -> DeltaChannel:
    return DeltaChannel(_messages_delta_reducer, snapshot_frequency=SNAPSHOT_EVERY)


def _echo(state: dict) -> dict:
    return {"messages": [AIMessage(content=f"reply {len(state['messages'])}")]}


def _compile(reducer: typing.Any, saver):
    schema = typing.TypedDict(
        "S", {"messages": typing.Annotated[list, reducer]}, total=False
    )
    builder = StateGraph(schema)
    builder.add_node("echo", _echo)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    return builder.compile(checkpointer=saver)


async def _open(path: Path) -> tuple[aiosqlite.Connection, TopdownSqliteSaver]:
    conn = await aiosqlite.connect(str(path))
    await conn.execute("PRAGMA busy_timeout=10000")
    saver = TopdownSqliteSaver(conn)
    await saver.setup()
    return conn, saver


async def _turns(app, thread_id: str, n: int, start: int = 0) -> None:
    config = {"configurable": {"thread_id": thread_id}}
    for i in range(start, start + n):
        await app.ainvoke({"messages": [HumanMessage(content=f"ask {i}")]}, config)


async def _blob_sizes(conn, thread_id: str) -> dict[str, int]:
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT checkpoint_id, LENGTH(checkpoint) FROM checkpoints "
            "WHERE thread_id = ?",
            (thread_id,),
        )
        return {row[0]: row[1] for row in await cur.fetchall()}


@pytest.fixture
async def db(tmp_path: Path):
    path = tmp_path / "checkpoints.db"
    conn, saver = await _open(path)
    try:
        yield path, conn, saver
    finally:
        await conn.close()


# ── §5 compatibility table ──────────────────────────────────────────────────


async def test_a_pre_switch_thread_still_reads_back(db) -> None:
    """Scenario 1 — open a thread written by `add_messages`, read only."""
    _, conn, saver = db
    await _turns(_compile(add_messages, saver), "legacy", 6)
    legacy = (await _compile(add_messages, saver).aget_state(
        {"configurable": {"thread_id": "legacy"}}
    )).values["messages"]

    now = (await _compile(_delta_reducer(), saver).aget_state(
        {"configurable": {"thread_id": "legacy"}}
    )).values["messages"]

    assert [m.content for m in now] == [m.content for m in legacy]
    assert len(now) == 12


async def test_a_pre_switch_thread_can_be_continued(db) -> None:
    """Scenario 2 — the old full blob seeds the channel, new steps go delta."""
    _, conn, saver = db
    await _turns(_compile(add_messages, saver), "legacy", 6)

    app = _compile(_delta_reducer(), saver)
    await _turns(app, "legacy", 8, start=6)
    messages = (await app.aget_state(
        {"configurable": {"thread_id": "legacy"}}
    )).values["messages"]

    assert len(messages) == 28
    assert [m.content for m in messages[:2]] == ["ask 0", "reply 1"]
    assert messages[-2].content == "ask 13"


async def test_continuing_rewrites_nothing_and_grows_more_slowly(db, tmp_path) -> None:
    """Scenario 3 — an old thread does not get smaller; only its slope changes.

    The old checkpoints keep their full-size blobs byte for byte. What changes
    is the slope: the same four extra turns cost far fewer new bytes than they
    would have under `add_messages`.
    """
    _, conn, saver = db
    await _turns(_compile(add_messages, saver), "legacy", 6)
    before = await _blob_sizes(conn, "legacy")

    await _turns(_compile(_delta_reducer(), saver), "legacy", 4, start=6)
    after = await _blob_sizes(conn, "legacy")
    assert {k: after[k] for k in before} == before, "an existing checkpoint was rewritten"
    delta_growth = sum(v for k, v in after.items() if k not in before)

    control_conn, control_saver = await _open(tmp_path / "control.db")
    try:
        control = _compile(add_messages, control_saver)
        await _turns(control, "legacy", 6)
        control_before = await _blob_sizes(control_conn, "legacy")
        await _turns(control, "legacy", 4, start=6)
        control_after = await _blob_sizes(control_conn, "legacy")
    finally:
        await control_conn.close()
    control_growth = sum(
        v for k, v in control_after.items() if k not in control_before
    )
    assert delta_growth < control_growth


async def test_the_switch_is_a_one_way_door(db) -> None:
    """Scenario 4 — a reverted `state.py` cannot read a delta-written thread.

    Not a wish, a fact to plan around: `messages` is not in `channel_values`
    at all, and `add_messages` never looks at `writes`. The rollback window
    closes the first time a thread passes its first snapshot.
    """
    _, conn, saver = db
    await _turns(_compile(_delta_reducer(), saver), "new", 6)
    config = {"configurable": {"thread_id": "new"}}
    assert len((await _compile(_delta_reducer(), saver).aget_state(config))
               .values["messages"]) == 12

    rolled_back = (await _compile(add_messages, saver).aget_state(config)).values
    assert len(rolled_back.get("messages", [])) < 12


async def test_copying_the_database_file_carries_the_whole_thread(db, tmp_path) -> None:
    """Scenario 5 — `writes` lives in the same file as `checkpoints`.

    One caveat the switch makes sharper: `AsyncSqliteSaver.setup()` puts the
    database in WAL mode, so the recent tail of a thread can still be sitting
    in the `-wal` sidecar. Copy the sidecars too, or checkpoint the WAL first
    (as here) — under DeltaChannel a lost tail is lost *messages*, not just
    lost history.
    """
    path, conn, saver = db
    await _turns(_compile(_delta_reducer(), saver), "portable", 6)
    await conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    await conn.commit()

    copy_path = tmp_path / "copy.db"
    shutil.copy(path, copy_path)
    copy_conn, copy_saver = await _open(copy_path)
    try:
        messages = (await _compile(_delta_reducer(), copy_saver).aget_state(
            {"configurable": {"thread_id": "portable"}}
        )).values["messages"]
    finally:
        await copy_conn.close()

    assert len(messages) == 12


# ── §1.4 E2 / E3 / E4 (the ones that need no server) ────────────────────────


async def test_e2_concurrent_runs_behave_exactly_as_they_did_before(db, tmp_path) -> None:
    """E2 — two runs racing on one thread_id.

    Worth stating plainly: LangGraph already resolves this as last-writer-wins
    — both runs branch off the same parent checkpoint and the slower one's
    message is dropped. That is *not* something DeltaChannel introduced, so
    the assertion is equality with the `add_messages` control, not a union.
    Reaching for a union here would have written a test that has never passed.
    """
    _, conn, saver = db
    delta_app = _compile(_delta_reducer(), saver)
    config = {"configurable": {"thread_id": "busy"}}
    await _turns(delta_app, "busy", 6)
    await asyncio.gather(
        delta_app.ainvoke({"messages": [HumanMessage(content="race A")]}, config),
        delta_app.ainvoke({"messages": [HumanMessage(content="race B")]}, config),
    )
    messages = (await delta_app.aget_state(config)).values["messages"]

    control_conn, control_saver = await _open(tmp_path / "control.db")
    try:
        control_app = _compile(add_messages, control_saver)
        await _turns(control_app, "busy", 6)
        await asyncio.gather(
            control_app.ainvoke({"messages": [HumanMessage(content="race A")]}, config),
            control_app.ainvoke({"messages": [HumanMessage(content="race B")]}, config),
        )
        control = (await control_app.aget_state(config)).values["messages"]
    finally:
        await control_conn.close()

    assert [m.content for m in messages] == [m.content for m in control]
    ids = [m.id for m in messages]
    assert len(ids) == len(set(ids)), "a message was written twice"
    assert all(ids), "a message reached storage without an id"


async def test_e3_update_state_replaces_one_message_in_place(db) -> None:
    """E3 — hand-editing history by re-sending an existing id."""
    _, conn, saver = db
    app = _compile(_delta_reducer(), saver)
    config = {"configurable": {"thread_id": "edited"}}
    await _turns(app, "edited", 6)
    before = (await app.aget_state(config)).values["messages"]
    target = before[4]

    await app.aupdate_state(
        config, {"messages": [AIMessage(content="edited in place", id=target.id)]}
    )

    after = (await app.aget_state(config)).values["messages"]
    assert [m.id for m in after] == [m.id for m in before]
    assert after[4].content == "edited in place"
    assert [m.content for m in after[:4]] == [m.content for m in before[:4]]
    assert [m.content for m in after[5:]] == [m.content for m in before[5:]]


async def test_e4_a_fork_shares_its_prefix_and_never_crosses_branches(db) -> None:
    """E4 — time travel: replaying a branch must not pick up the sibling's writes."""
    _, conn, saver = db
    app = _compile(_delta_reducer(), saver)
    config = {"configurable": {"thread_id": "forked"}}
    await _turns(app, "forked", 8)

    history = [snap async for snap in app.aget_state_history(config)]
    original_tip_config = history[0].config
    original_tip = (await app.aget_state(config)).values["messages"]
    branch = history[6]
    prefix = len(branch.values["messages"])
    assert 0 < prefix < len(original_tip)

    await app.ainvoke({"messages": [HumanMessage(content="down the fork")]},
                      branch.config)

    fork_tip = (await app.aget_state(config)).values["messages"]
    assert [m.id for m in fork_tip[:prefix]] == [m.id for m in original_tip[:prefix]]
    assert "down the fork" in [m.content for m in fork_tip]
    assert "down the fork" not in [m.content for m in original_tip]

    # the old branch still reads back as it was — no sibling contamination
    replayed = (await app.aget_state(original_tip_config)).values["messages"]
    assert [m.id for m in replayed] == [m.id for m in original_tip]
