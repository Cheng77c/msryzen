"""L9-F5: POST /autosearch with a run_id whose run directory exists answers 400 and keeps its files."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.api import deps as _deps
from topdown_agent.runtime.experimentalist import agent_bridge as bridge


@pytest.fixture(autouse=True)
def _reset_sweep_manager():
    _deps.clear_sweep_manager()
    yield
    _deps.clear_sweep_manager()


def test_colliding_run_id_is_400_with_a_clear_message(api_client, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:1")

    async def fake_launch(*, outputs_dir, log_path, log_mode, cmd, cwd):
        log_path.write_bytes(b"first runner log")
        return 1

    async def fake_registered(self, *a, **k):
        return None

    monkeypatch.setattr(bridge, "_launch_runner", fake_launch)
    monkeypatch.setattr(bridge.SweepManager, "_await_registered", fake_registered)
    (tmp_path / "d.msalign").write_bytes(b"x")
    (tmp_path / "d.fasta").write_bytes(b">p\nAAA\n")
    body = {"mode": "toppic", "dataset_path": str(tmp_path / "d.msalign"), "fasta_path": str(tmp_path / "d.fasta"),
            "goal_value": 10, "run_id": "same-id"}
    first = api_client.post("/autosearch", json=body)
    assert first.status_code == 200, first.text
    cfg = Path(first.json()["outputs_dir"]) / "config.yaml"
    before = cfg.read_text(encoding="utf-8")
    second = api_client.post("/autosearch", json=body)
    assert second.status_code == 400, second.text
    assert "run_id 'same-id' already has an output directory" in second.json()["detail"]
    assert cfg.read_text(encoding="utf-8") == before
    assert (cfg.parent / "runner.log").read_bytes() == b"first runner log"
