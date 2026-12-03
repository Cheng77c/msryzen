"""P4-B1: the compare files live where session deletion already reaches (design 3.5)."""
from __future__ import annotations

from tests.runtime.test_session_delete import (  # noqa: F401  (fixtures)
    A, FakeLG, _Client, assert_session_gone, env, seed, services, store,
)
from topdown_agent.runtime import compare
from topdown_agent.runtime import session_delete as sdel


async def test_deleting_the_conversation_removes_its_compare_files(env, store):
    info = seed(env, A, tag="a")
    # production shape: <run dir>/<group dir>/<step dir>; the files go under the group dir
    group = info["out_dirs"][0] / "g1"
    group.mkdir()                       # the group directory exists when its run's files are compared
    doc = {"schema": 1, "compare_id": "cmp_0123456789ab", "metrics": [], "steps": [], "overlap": [],
           "warnings": [], "members": [], "baseline": "a", "dataset_check": {"detail": "x"}}
    files = compare.write_files(doc, group)
    assert all(p.startswith(str(group)) for p in files.values())
    assert (group / ".run" / "compare" / "cmp_0123456789ab" / "compare.json").is_file()

    out = await sdel.delete(services(store, client=_Client(FakeLG())), A)

    assert out.status == "deleted"
    assert not group.exists() and not (group / ".run" / "compare").exists()
    assert_session_gone(env, info)
