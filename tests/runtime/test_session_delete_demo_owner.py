"""Deleting a conversation also forgets which demo visitor owned it."""
from __future__ import annotations

from tests.runtime import test_session_delete as common
from topdown_agent.api import demo_owner
from topdown_agent.runtime import session_data as sd
from topdown_agent.runtime import session_delete as sdel

A, B = common.A, common.B
env = common.env
store = common.store
services = common.services
OWNER = "visitor-token-0123456789"


async def test_delete_removes_only_the_deleted_threads_demo_owner_row(env, store):
    common.seed(env, A, tag="a")
    await demo_owner.record_thread(A, OWNER)
    await demo_owner.record_thread(B, OWNER)
    assert await demo_owner.owned_threads(OWNER) == {A, B}

    out = await sdel.delete(services(store, client=common._Client(common.FakeLG()), inline_wait=10), A)

    assert out.status == "deleted", out
    assert await demo_owner.owned_threads(OWNER) == {B}


async def test_delete_without_a_demo_owner_table_still_succeeds(env, store):
    common.seed(env, A, tag="a")
    out = await sdel.delete(services(store, client=common._Client(common.FakeLG()), inline_wait=10), A)
    assert out.status == "deleted", out


def test_the_state_dir_note_says_the_row_goes_with_the_conversation():
    note = sd.STATE_DIR_USERS["api/demo_owner.py"]
    assert "removed with the conversation" in note
    assert "no longer exists" not in note


async def test_delete_with_an_empty_demo_owner_database_still_succeeds(env, store):
    import sqlite3

    common.seed(env, A, tag="a")
    env.state.mkdir(parents=True, exist_ok=True)
    sqlite3.connect(env.state / sd.DEMO_OWNER_DB).close()
    out = await sdel.delete(services(store, client=common._Client(common.FakeLG()), inline_wait=10), A)
    assert out.status == "deleted", out
