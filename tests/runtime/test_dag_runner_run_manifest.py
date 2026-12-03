"""A workflow lists its steps in <group_dir>/.run/run.json (design §10.1)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import pytest_asyncio
import yaml

from tests import _trust_doubles
from tests.helpers.state import make_job_store, seed_thread
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.service import registry
from topdown_agent.service.models import ToolResult
from topdown_agent.templates.loader import validate

TH = "t-test"

PACK = {
    "schema_version": 1,
    "name": "ws-demo",
    "version": "1.0",
    "default_binary": _trust_doubles.STAND_IN,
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
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)


DAG = {
    "id": "t", "label": "t", "description": "t", "schema_version": 1,
    "steps": [{"step_id": "s1", "tool": "ws-demo", "params": {"threads": 2}},
              {"step_id": "s2", "tool": "ws-demo", "params": {"threads": 1}}],
    "edges": [],
}


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    d = ws / ".msryzen" / "toolpacks" / "ws-demo"
    d.mkdir(parents=True)
    write_tool_yaml(d, yaml.safe_dump(PACK, sort_keys=False))
    return ws


class _Handle:
    def __init__(self, result: ToolResult) -> None:
        self._result = result
        self.run_id = result.run_id
        self.log_file: str | None = None

    @property
    def done(self) -> bool:
        return True

    @property
    def status(self) -> str:
        return self._result.status

    def cancel(self) -> bool:
        return False

    async def wait(self, timeout: float | None = None) -> ToolResult:
        return self._result

    def get_progress(self) -> None:
        return None

    @property
    def result(self) -> ToolResult:
        return self._result


class _Svc:
    def __init__(self, statuses: list[str]) -> None:
        self._statuses = statuses
        self.calls = 0

    async def submit(self, tool, input_specs, output_dir, params=None, **kwargs):
        status = self._statuses[self.calls]
        self.calls += 1
        now = _utcnow()
        return _Handle(ToolResult(
            tool=tool, run_id=f"run-{self.calls}", status=status,
            output_dir=output_dir, output_files=(), params_used={},
            exit_code=0 if status == "completed" else 1,
            started_at=now, finished_at=now, duration_seconds=0.1,
        ))


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


async def _submit(tmp_path: Path, store: JobStore, statuses: list[str]):
    ws = _workspace(tmp_path)
    view = registry.view(ws)
    template = validate(DAG, origin="user", specs=view.tools)
    jm = JobManager(service=_Svc(statuses), workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    ref = await submit_workflow(
        jm, template=template, raw_files=[], fasta_path=str(tmp_path / "db.fasta"),
        output_root=tmp_path / "out", specs=view.tools, workspace=str(ws), thread_id=TH
    )
    manifest = json.loads((Path(ref.output_dir) / ".run" / "run.json").read_text(encoding="utf-8"))
    return ref, manifest


@pytest.mark.asyncio
async def test_after_a_two_step_run_both_steps_are_terminal_with_their_node(tmp_path: Path, store: JobStore) -> None:
    ref, manifest = await _submit(tmp_path, store, ["completed", "completed"])
    assert ref.ok, ref.steps
    assert manifest["job_group_id"] == ref.job_group_id
    assert manifest["template_id"] == "t"
    assert manifest["started_at"] and manifest["finished_at"]
    assert manifest["failed_at"] is None
    by_step = {s.step_id: s for s in ref.steps}
    assert [s["step_id"] for s in manifest["steps"]] == ["s1", "s2"]
    for entry in manifest["steps"]:
        assert entry["status"] == "COMPLETED"
        assert entry["tool"] == "ws-demo"
        assert entry["node_id"] == by_step[entry["step_id"]].node_id
        assert entry["output_dir"] == by_step[entry["step_id"]].output_dir


@pytest.mark.asyncio
async def test_a_failed_step_does_not_stop_an_independent_one(tmp_path: Path, store: JobStore) -> None:
    # s1 and s2 share no edge. The walk used to stop at s1's failure and leave
    # s2 PENDING forever — seven independent per-file steps once never ran
    # because the first file was corrupt.
    ref, manifest = await _submit(tmp_path, store, ["failed", "completed"])
    assert ref.failed_at == "s1" and ref.ok is False
    assert manifest["failed_at"] == "s1" and manifest["finished_at"]
    first, second = manifest["steps"]
    assert first["status"] == "FAILED" and first["node_id"] == ref.steps[0].node_id
    assert second["status"] == "COMPLETED" and second["node_id"] == ref.steps[1].node_id
