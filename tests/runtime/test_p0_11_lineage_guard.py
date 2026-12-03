"""P0-11 / DEC-016 item 8: a child node takes its parent's lineage root and with it
its parent's conversation, so a node must never be attached to a parent of another
conversation. Uses only code that exists before P0-11 (red on the baseline)."""
from __future__ import annotations

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, make_thread_store, state_db_file, state_env
from tests.runtime._session_seed import seed_session, write

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"


@pytest_asyncio.fixture
async def env(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    s = await make_job_store(tmp_path)
    t = await make_thread_store(tmp_path)
    await t.close()
    import types
    yield types.SimpleNamespace(tmp=tmp_path, db=state_db_file(tmp_path), store=s,
                                raw=write(tmp_path / "raw" / "s.raw"), uploads=tmp_path / "uploads")
    await s.close()


def seed(env, thread_id, **kw):
    return seed_session(env.db, thread_id, env.tmp / "files", uploads=env.uploads, raw=env.raw, **kw)


async def test_s10_submit_cannot_attach_a_child_to_another_conversations_parent(env):
    """The read-only guard behind DEC-016 item 8: a child takes its parent's lineage
    root, so without this check a node submitted for B would land in A's tree."""
    from tests.runtime.test_job_manager import FakeRunHandle, FakeToolService, make_tool_result
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.runtime.models import InputSpec, InputType, NodeLineageError

    a = seed(env, A, tag="a")
    svc = FakeToolService()
    h = FakeRunHandle(make_tool_result(tool="toppic", run_id="x1"))
    h.complete()
    svc.register("toppic", h)
    jm = JobManager(svc, env.tmp, env.store, LineageStore())
    with pytest.raises(NodeLineageError, match="another conversation"):
        await jm.submit_step(tool="toppic", thread_id=B, parent_node_id=a["node_ids"][0],
                             output_dir=str(env.tmp / "o"), params={},
                             input_specs=[InputSpec(path="/x", input_type=InputType.PRIMARY, name="s")])
    # same conversation is fine
    await jm.submit_step(tool="toppic", thread_id=A, parent_node_id=a["node_ids"][0],
                         output_dir=str(env.tmp / "o2"), params={},
                         input_specs=[InputSpec(path="/x", input_type=InputType.PRIMARY, name="s")])


