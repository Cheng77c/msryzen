"""L9-F5: a start into an existing runs/<run_id> directory must not overwrite it."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.runtime.experimentalist import agent_bridge as bridge
from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

GOAL = {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 99999}}


@pytest.fixture
async def env(tmp_path: Path, monkeypatch):
    js = await make_job_store(tmp_path)
    await seed_thread(js, "t")
    root = tmp_path / "runs"
    root.mkdir()
    sm = SweepManager(store=ExperimentalistStore(js), db_path=state_db_file(tmp_path), outputs_root=root)
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:1")
    launched: list[Path] = []

    async def fake_launch(*, outputs_dir, log_path, log_mode, cmd, cwd):
        log_path.write_bytes(b"new runner log")
        launched.append(outputs_dir)
        return 4242

    async def fake_registered(*a, **k):
        return None

    monkeypatch.setattr(bridge, "_launch_runner", fake_launch)
    monkeypatch.setattr(sm, "_await_registered", fake_registered)
    ds = tmp_path / "d.msalign"
    ds.write_bytes(b"x")
    fa = tmp_path / "d.fasta"
    fa.write_bytes(b">p\nAAA\n")
    yield sm, root, launched, dict(dataset_path=str(ds), mode="toppic", fasta_path=str(fa), goal=GOAL,
                                   max_cpu_hours=1.0, max_wall_clock_hours=1.0, thread_id="t")
    await js.close()


async def test_same_run_id_dir_is_not_overwritten(env):
    sm, root, launched, kw = env
    d = root / "shared"
    d.mkdir()
    (d / "config.yaml").write_text("OLD CONFIG", encoding="utf-8")
    (d / "runner.log").write_text("OLD LOG", encoding="utf-8")
    with pytest.raises(ValueError, match="already has an output directory"):
        await sm.start_run(run_id="shared", **kw)
    assert (d / "config.yaml").read_text(encoding="utf-8") == "OLD CONFIG"
    assert (d / "runner.log").read_text(encoding="utf-8") == "OLD LOG"
    assert launched == []


async def test_fresh_run_id_still_starts(env):
    sm, root, launched, kw = env
    res = await sm.start_run(run_id="fresh", **kw)
    assert res.pid == 4242 and launched == [root / "fresh"]
    assert "run_id: fresh" in (root / "fresh" / "config.yaml").read_text(encoding="utf-8")
    assert (root / "fresh" / "runner.log").read_bytes() == b"new runner log"


async def test_missing_parent_root_is_still_created(env, tmp_path):
    sm, root, launched, kw = env
    res = await sm.start_run(run_id="nested", outputs_root=tmp_path / "a" / "b", **kw)
    assert (tmp_path / "a" / "b" / "nested" / "config.yaml").is_file() and res.pid == 4242
