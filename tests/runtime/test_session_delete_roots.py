"""Deleting a conversation keeps ``roots`` and ``projects``: they are shared by path (L8 §7.1)."""
from __future__ import annotations

import sqlite3

from tests.runtime import test_session_delete as _sd
from tests.runtime._session_seed import NOW, ins, root
from tests.runtime.test_session_delete import A, B, FakeLG, _Client, rows_of, seed, services
from topdown_agent.runtime import session_delete as sdel

# The deletion suite's fixtures, used here under their own names.
env = _sd.env
store = _sd.store


def _table(db, table: str) -> list[tuple]:
    c = sqlite3.connect(db)
    rows = sorted(c.execute(f"SELECT * FROM {table}").fetchall())
    c.close()
    return rows


async def test_delete_keeps_roots(env, store):
    a = seed(env, A, tag="a")
    seed(env, B, tag="b")
    c = sqlite3.connect(env.db)
    c.execute("PRAGMA foreign_keys=ON")
    ins(c, "projects", root_id=a["ws_root"], added_at=NOW)
    root(c, "x-a-data", env.tmp / "data", a["ws_root"], origin="user")
    c.commit(); c.close()
    before = {t: _table(env.db, t) for t in ("roots", "projects")}
    before_b = rows_of(env.db, B)

    out = await sdel.delete(services(store, client=_Client(FakeLG())), A)

    assert out.status == "deleted", out
    assert rows_of(env.db, A) == {}
    assert {t: _table(env.db, t) for t in ("roots", "projects")} == before
    assert rows_of(env.db, B) == before_b
