"""L9-F5: start_autosearch with a run_id whose run directory exists is INVALID_ARGUMENT and keeps its files."""
from __future__ import annotations

import json

from tests.agent import test_run_workflow
from tests.agent.test_run_workflow import CFG
from tests.helpers.state import seed_thread
from topdown_agent.agent.tools.sweep import build_sweep_tools
from topdown_agent.runtime.experimentalist import agent_bridge as bridge

adapter = test_run_workflow.adapter


async def test_colliding_run_id_receipt_is_invalid_argument(adapter, tmp_path, monkeypatch):
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:1")

    async def fake_launch(*, outputs_dir, log_path, log_mode, cmd, cwd):
        log_path.write_bytes(b"first runner log")
        return 1

    async def fake_registered(self, *a, **k):
        return None

    monkeypatch.setattr(bridge, "_launch_runner", fake_launch)
    monkeypatch.setattr(bridge.SweepManager, "_await_registered", fake_registered)
    await seed_thread(adapter._jm._store, CFG["configurable"]["thread_id"], adapter._workspace_root)
    for name, data in (("db.fasta", b">p\nAAA\n"), ("in_ms2.msalign", b"x")):
        (adapter._workspace_root / name).write_bytes(data)
    tool = next(t for t in build_sweep_tools(adapter) if t.name == "start_autosearch")
    args = {"fasta_path": "db.fasta", "mode": "toppic", "dataset_path": "in_ms2.msalign", "goal_value": 10,
            "run_id": "same-id"}
    first = json.loads(await tool.ainvoke(args, CFG))
    assert first["ok"], first
    run_dir = adapter._workspace_root / ".msryzen" / "runs" / "same-id"
    before = (run_dir / "config.yaml").read_text(encoding="utf-8")
    second = json.loads(await tool.ainvoke(args, CFG))
    assert second["ok"] is False and second["error_code"] == "INVALID_ARGUMENT", second
    assert "already has an output directory" in json.dumps(second)
    assert (run_dir / "config.yaml").read_text(encoding="utf-8") == before
    assert (run_dir / "runner.log").read_bytes() == b"first runner log"
