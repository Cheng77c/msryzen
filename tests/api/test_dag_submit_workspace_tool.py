"""End to end through the canvas route: a workspace pack runs with its workspace."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from tests import _trust_doubles
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.api.deps import get_job_manager, get_thread_store

# A program that exists here. Windows has no /bin/true; the tests only need *a*
# real binary, and the interpreter running them is one.
_TRUE = sys.executable if sys.platform == "win32" else "/bin/true"

PACK = {
    "schema_version": 1,
    "name": "ws-demo",
    "version": "1.0",
    "default_binary": _TRUE,
    "supported_input_extensions": [".fasta"],
    "expected_output_patterns": ["*_out.fasta"],
    "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                "description": "threads"}],
    "command": {
        "param_style": "openms",
        "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
        "output": {"flag": "-out", "name": "{stem}_out.fasta"},
    },
}


@pytest.fixture(autouse=True)
def _confirmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pack's program exists and is confirmed, as on a user's Windows machine
    (§5.1 rule 1; tests/_trust_doubles.py). The matrix itself stays on there."""
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _TRUE)


def test_a_workspace_pack_runs_through_dag_submit(api_client: TestClient, tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    d = ws / ".msryzen" / "toolpacks" / "ws-demo"
    d.mkdir(parents=True)
    write_tool_yaml(d, yaml.safe_dump(PACK, sort_keys=False))
    fasta = ws / "db.fasta"
    fasta.write_text(">p1\nPEPTIDE\n")

    async def _seed() -> None:
        store = get_thread_store()
        await store.initialize()
        await store.set_workspace("t-ws", str(ws))

    api_client.portal.call(_seed)
    resp = api_client.post("/dag/submit", json={
        "thread_id": "t-ws",
        "steps": [{"step_id": "s1", "tool": "ws-demo", "params": {}}],
        "edges": [],
        "fasta_path": str(fasta),
        "panel": "bottom-up",
    })
    assert resp.status_code == 200, resp.text
    svc = get_job_manager()._service
    for _ in range(200):
        if any(c["tool"] == "ws-demo" for c in svc.calls):
            break
        time.sleep(0.02)
    call = next(c for c in svc.calls if c["tool"] == "ws-demo")
    assert call["workspace"] == str(ws.resolve())
