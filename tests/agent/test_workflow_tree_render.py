"""dag_runner 提交的工作流应在 tree_builder 的 YAML 中渲染为带模板标签的子树。

覆盖三种形态：
- 正常完成的 workflow → full YAML 含 ``template`` / ``job_group_id`` / ``steps``
- collapsed (hybrid) 形态 → 只暴露 ``template`` / ``status`` / ``step_count``
- failed_at workflow → 同样渲染，``status`` 反映 FAILED
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import pytest_asyncio
import yaml

from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.tree_builder import TreeBuilder
from topdown_agent.service.models import ToolResult
from tests.helpers.state import make_job_store, seed_thread


# ── 最小化的 template / FakeToolService（与 test_dag_runner 同构） ───────────


@dataclass
class _Step:
    step_id: str
    tool: str
    params: dict = field(default_factory=dict)


@dataclass
class _Edge:
    src: str
    dst: str


@dataclass
class _Template:
    id: str
    steps: list
    edges: list


def _result(tool: str, status: str = "completed",
            outs: tuple[str, ...] = ()) -> ToolResult:
    now = _utcnow()
    return ToolResult(
        tool=tool, run_id=f"run-{tool}", status=status,
        output_dir="/out", output_files=outs, params_used={},
        exit_code=0 if status == "completed" else 1,
        started_at=now, finished_at=now, duration_seconds=0.1,
    )


class _FakeRunHandle:
    def __init__(self, result: ToolResult) -> None:
        self._result = result
        self.run_id = result.run_id
        self.log_file: str | None = None
        self._done = asyncio.Event()
        self._done.set()

    @property
    def done(self) -> bool: return self._done.is_set()
    @property
    def status(self) -> str: return self._result.status
    def cancel(self) -> bool: return False
    async def wait(self, timeout: float | None = None) -> ToolResult:
        await self._done.wait()
        return self._result
    def get_progress(self) -> None: return None
    @property
    def result(self) -> ToolResult: return self._result


class _FakeToolService:
    def __init__(self) -> None:
        self._results: dict[str, ToolResult] = {}

    def set(self, tool: str, result: ToolResult) -> None:
        self._results[tool] = result

    async def submit(self, tool: str, input_specs: list, output_dir: str,
                     params: dict | None = None):
        r = self._results.get(tool)
        if r is None:
            raise RuntimeError(f"no result configured for {tool}")
        return _FakeRunHandle(r)


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


@pytest_asyncio.fixture
async def manager(tmp_path: Path, store: JobStore) -> tuple[JobManager, _FakeToolService]:
    svc = _FakeToolService()
    mgr = JobManager(
        service=svc, workspace_root=tmp_path,
        store=store, lineage_store=LineageStore(),
    )
    return mgr, svc


# ── 测试 ───────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_completed_workflow_renders_as_template_tree(
    manager: tuple[JobManager, _FakeToolService],
    store: JobStore,
    tmp_path: Path,
) -> None:
    await seed_thread(store, "t1")
    mgr, svc = manager
    svc.set("msconvert", _result("msconvert", outs=("/out/a.mzML",)))
    svc.set("topfd", _result("topfd", outs=("/out/a_ms2.msalign",)))

    tpl = _Template(
        id="fragpipe-test",
        steps=[_Step("convert", "msconvert"), _Step("deconv", "topfd")],
        edges=[_Edge("convert", "deconv")],
    )
    ref = await submit_workflow(
        mgr, template=tpl, raw_files=["/data/a.raw"],
        fasta_path=None, output_root=tmp_path, thread_id="t1",
    )
    assert ref.ok and ref.failed_at is None

    builder = TreeBuilder(store)
    text = await builder.build_agent_context_by_thread("t1")
    data = yaml.safe_load(text)
    assert "trees" in data and len(data["trees"]) == 1
    tree = data["trees"][0]
    assert tree["template"] == "fragpipe-test"
    assert tree["job_group_id"] == ref.job_group_id
    assert tree["status"] == "2 COMPLETED"
    # 步骤按 dag_runner 的 topo 顺序，step_id 与原模板一致
    assert [s["step_id"] for s in tree["steps"]] == ["convert", "deconv"]
    assert tree["steps"][0]["tool"] == "msconvert"
    assert tree["steps"][1]["tool"] == "topfd"
    assert all(s["status"] == "COMPLETED" for s in tree["steps"])
    # 每步带 node_id 方便 LLM 引用
    assert tree["steps"][0]["id"] == ref.steps[0].node_id


@pytest.mark.asyncio
async def test_collapsed_workflow_shows_template_status_step_count(
    manager: tuple[JobManager, _FakeToolService],
    store: JobStore,
    tmp_path: Path,
) -> None:
    """hybrid 模式下非活跃、非聚焦的工作流应折叠为 template+status+step_count。"""
    await seed_thread(store, "t1")
    mgr, svc = manager
    svc.set("msconvert", _result("msconvert", outs=("/out/a.mzML",)))
    svc.set("topfd", _result("topfd", outs=("/out/a_ms2.msalign",)))

    tpl = _Template(
        id="fragpipe-test",
        steps=[_Step("convert", "msconvert"), _Step("deconv", "topfd")],
        edges=[_Edge("convert", "deconv")],
    )
    ref = await submit_workflow(
        mgr, template=tpl, raw_files=["/data/a.raw"],
        fasta_path=None, output_root=tmp_path, thread_id="t1",
    )

    builder = TreeBuilder(store)
    # 取的是 root id：根步骤挂在它所读数据的 DATASET 锚点下，所以这棵 lineage
    # 的 root 是那个锚点，不再是头节点自己。
    head = await store.get_node(ref.head_node_id)
    assert head is not None
    # focus_root_id=None 且 workflow 已全部 COMPLETED → 折叠分支
    text = await builder.build_agent_context_hybrid(
        [head.root_id], focus_root_id=None,
    )
    data = yaml.safe_load(text)
    entry = data["trees"][0]
    assert entry["collapsed"] is True
    assert entry["template"] == "fragpipe-test"
    assert entry["status"] == "2 COMPLETED"
    assert entry["step_count"] == 2
    # collapsed 不暴露 steps / output_files
    assert "steps" not in entry
    assert "output_files" not in entry


@pytest.mark.asyncio
async def test_failed_workflow_still_renders_with_failed_status(
    manager: tuple[JobManager, _FakeToolService],
    store: JobStore,
    tmp_path: Path,
) -> None:
    """工作流中途失败也应渲染为模板子树，status 反映失败计数。"""
    await seed_thread(store, "t1")
    mgr, svc = manager
    svc.set("msconvert", _result("msconvert", outs=("/out/a.mzML",)))
    svc.set("topfd", _result("topfd", status="failed", outs=()))

    tpl = _Template(
        id="fragpipe-test",
        steps=[_Step("convert", "msconvert"), _Step("deconv", "topfd")],
        edges=[_Edge("convert", "deconv")],
    )
    ref = await submit_workflow(
        mgr, template=tpl, raw_files=["/data/a.raw"],
        fasta_path=None, output_root=tmp_path, thread_id="t1",
    )
    assert ref.failed_at == "deconv"

    builder = TreeBuilder(store)
    text = await builder.build_agent_context_by_thread("t1")
    data = yaml.safe_load(text)
    tree = data["trees"][0]
    assert tree["template"] == "fragpipe-test"
    # 模板渲染仍然命中，status 含 1 FAILED 字样
    assert "FAILED" in tree["status"]
    # 两步都存在；第一个 COMPLETED，第二个 FAILED
    statuses = [s["status"] for s in tree["steps"]]
    assert statuses == ["COMPLETED", "FAILED"]
