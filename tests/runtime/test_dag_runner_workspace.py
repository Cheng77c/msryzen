"""A pack in a thread's workspace runs through the DAG path (design §9.4)."""
from __future__ import annotations

import asyncio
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
from topdown_agent.templates.loader import TemplateValidationError, validate
from topdown_agent.templates.semantic_preflight import preflight_template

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
    "steps": [{"step_id": "s1", "tool": "ws-demo", "params": {"threads": 2}}],
    "edges": [],
}


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    d = ws / ".msryzen" / "toolpacks" / "ws-demo"
    d.mkdir(parents=True)
    write_tool_yaml(d, yaml.safe_dump(PACK, sort_keys=False))
    return ws


def test_the_loader_resolves_a_workspace_tool_only_through_the_view(tmp_path: Path) -> None:
    with pytest.raises(TemplateValidationError, match="unknown tool"):
        validate(DAG, origin="user")
    view = registry.view(_workspace(tmp_path))
    assert validate(DAG, origin="user", specs=view.tools).steps[0].tool == "ws-demo"


def test_preflight_uses_the_view_and_asks_spectra_only_of_tools_that_read_them(tmp_path: Path) -> None:
    view = registry.view(_workspace(tmp_path))
    template = validate(DAG, origin="user", specs=view.tools)
    report = preflight_template(template, fasta_path="/db.fasta", submitting=True,
                                specs=view.tools)
    assert report.valid, report.errors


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
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def submit(self, tool, input_specs, output_dir, params=None, **kwargs):
        self.calls.append({"tool": tool, "inputs": [s.path for s in input_specs], **kwargs})
        now = _utcnow()
        return _Handle(ToolResult(
            tool=tool, run_id=f"run-{len(self.calls)}", status="completed",
            output_dir=output_dir, output_files=(), params_used={}, exit_code=0,
            started_at=now, finished_at=now, duration_seconds=0.1,
        ))


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    # aiosqlite runs each connection on a non-daemon thread; a store a failed
    # test left open (its traceback keeps it alive) blocks interpreter exit.
    await s.close()


@pytest.mark.asyncio
async def test_submit_workflow_runs_a_workspace_tool_and_passes_the_workspace_down(tmp_path: Path, store: JobStore) -> None:
    ws = _workspace(tmp_path)
    view = registry.view(ws)
    template = validate(DAG, origin="user", specs=view.tools)
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    ref = await submit_workflow(
        jm, template=template, raw_files=[], fasta_path=str(tmp_path / "db.fasta"),
        output_root=tmp_path / "out", specs=view.tools, workspace=str(ws), thread_id=TH
    )
    assert ref.ok, ref.steps
    assert svc.calls == [{"tool": "ws-demo", "inputs": [str(tmp_path / "db.fasta")],
                          "workspace": str(ws)}]
