"""执行前核验：跑之前重新对一次证据，而不是沿用打开详情时拿到的结论。

放在自己的文件里而不是并进 `test_dag_oneshot_and_sync.py`：这里要改
`STUDIO_WORKSPACE`，那份文件的 25 条现在全绿，不值得让一次环境变更淌进去。

夹具走的是真链路，不是打桩 `verify_installed`：
`registry.view` 的 user pack 目录由 `tool_settings.registry_root()` 决定，
而它读 `STUDIO_WORKSPACE`（`registry.py:74` → `tool_settings.py:30`）；
`view()` 没有缓存，`tests/` 也没有 conftest 钉死那个变量——三件都核过，
只要其中一件不成立，下面的红绿就会由夹具而不是被测行为决定。
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
import yaml

from tests.helpers.state import make_job_store, seed_thread
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.runtime.store import JobStore
from topdown_agent.service import pack_verification as pv
from topdown_agent.templates.loader import TemplateValidationError

PACK = "gatedemo"


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


@pytest_asyncio.fixture
async def adapter(tmp_path: Path, store: JobStore) -> AgentAdapter:  # type: ignore[misc]
    jm = MagicMock()
    jm._store = store
    svc = MagicMock()
    svc.locate = lambda spec: ("/bin/true", None)   # the product asks ToolService.locate (tool_status)
    return AgentAdapter(jm, svc, tmp_path / "ws")


def _install_pack(workspace: Path) -> Path:
    """一个 `load_user_pack` 收得下的包，装在它注册后该在的位置。

    Laid straight into `$STUDIO_WORKSPACE/.msryzen/state/registry/toolpacks/`, bypassing
    `user_packs.register()`：这两条用例要证的是**执行前**那道闸，而注册本身
    另有自己的测试。手工铺进去也不是取巧——`registry._scan` 本来就把这个目录
    里的任何东西扫成工具，那正是记录与包脱节的可达路径之一。
    """
    d = workspace / ".msryzen/state/registry" / "toolpacks" / PACK
    (d / "scripts").mkdir(parents=True)
    (d / "scripts" / "run.py").write_text("pass\n")
    write_tool_yaml(d, yaml.safe_dump({
        "schema_version": 1, "name": PACK, "version": "0.1",
        "label": "Gate Demo", "summary": "a pack that loads",
        "family": ["utility"], "default_binary": "python3",
        "supported_input_extensions": [".tsv"],
        "expected_output_patterns": ["out.tsv"],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": [{"name": "threshold", "type": "float", "default": 0.5,
                    "primary": True, "description": "a knob"}],
        "adapter": {
            "kind": "steps",
            "inputs": {"tables": {"suffixes": [".tsv"]}},
            "steps": [{"args": ["binary", "script:scripts/run.py",
                                "input:tables", "output_dir"]}],
        },
    }, sort_keys=False))
    return d


async def _tab_with_one_step(store: JobStore, tid: str, tab_id: str) -> None:
    await store.save_draft_dag_snapshot(tid, "bottom-up", {
        "schema_version": 2,
        "active_tab_id": tab_id,
        "tabs": [{
            "tab_id": tab_id, "title": "t",
            "steps": [{"step_id": "S", "tool": PACK, "params": {}}],
            "edges": [],
        }],
    })


def _patch_capture(monkeypatch) -> dict:
    """与 `test_dag_oneshot_and_sync.py` 同一手法，故意照抄而不是另造。

    桩换掉的是 `templates.loader.validate` —— 它在被测的那道闸**之后**才调用，
    所以闸照常执行。`get_thread_store` 换成 no-op，避免碰进程级 SQLite。
    """
    captured: dict = {}

    def _fake_validate(dag_dict, origin="user", specs=None):
        captured["dag_dict"] = dag_dict
        tmpl = MagicMock()
        tmpl.steps = []
        tmpl.edges = list(dag_dict.get("edges", []))
        return tmpl

    async def _fake_submit_workflow(*args, **kwargs):
        ref = MagicMock()
        ref.failed_at = None
        ref.steps = []
        return ref

    monkeypatch.setattr("topdown_agent.templates.loader.validate", _fake_validate)
    monkeypatch.setattr(
        "topdown_agent.runtime.dag_runner.submit_workflow", _fake_submit_workflow)
    return captured


@pytest.mark.asyncio
async def test_a_pack_that_changed_since_it_was_verified_does_not_run(
    adapter: AgentAdapter, store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    """有过结论、而结论已经不属于现在这份字节——这一次不跑。

    这是本闸唯一拒绝的情形，也是唯一可达的那个：`registry._scan` 把丢进包目录的
    任何东西扫成工具，所以「同名、换了内容」不需要重新注册就能发生。

    记录写的是一个不可能对上的摘要。`state_of` 因此返回 `skipped`，而
    `basis.recorded_digest` 非空——「曾经有结论」与「从来没有」就是在这里分开的。
    """
    ws = tmp_path / "studio"
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    pack_dir = _install_pack(ws)
    pv.record(PACK, state="passed", digest="0" * 64,
              install_path=str(pack_dir), reasons=())

    tid, tab_id = "thr-moved", "tab-moved"
    await _tab_with_one_step(store, tid, tab_id)
    _patch_capture(monkeypatch)

    with pytest.raises(TemplateValidationError) as got:
        await adapter.submit_dag_oneshot(
            steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
            idempotency_key=None, thread_id=tid, panel="bottom-up", tab_id=tab_id,
        )
    # 报错要点名是哪个工具：一张画布上可能不止一个包。
    assert PACK in str(got.value)


@pytest.mark.asyncio
async def test_a_pack_that_never_ran_an_example_still_runs(
    adapter: AgentAdapter, store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    """没有任何记录 —— 照跑。这条是阴性里的阴性，不能省。

    「注册成功」与「验证完成」是分开计账的：允许一个没有 `example/` 的包注册，
    是**明确做过的产品决定**，而不是疏漏。如果这道闸顺手把「没有记录」也拒掉，
    那道被否决的「示例必须有」的门就从侧门装了回来——一个产品决策被一行校验条件
    悄悄推翻，比缺一道校验危险得多，因为它绕开了当初做那个决定的全部理由。

    所以这条守的不是某个函数的行为，是一个决定不会被实现细节反悔。
    """
    await seed_thread(store, "thr-fresh")
    ws = tmp_path / "studio"
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    _install_pack(ws)          # 装了包，但一条记录都不写

    tid, tab_id = "thr-fresh", "tab-fresh"
    await _tab_with_one_step(store, tid, tab_id)
    captured = _patch_capture(monkeypatch)

    _ref, task = await adapter.submit_dag_oneshot(
        steps=[], edges=[], raw_paths=[], fasta_path=None, overrides=None,
        idempotency_key=None, thread_id=tid, panel="bottom-up", tab_id=tab_id,
    )
    await task

    assert {s["step_id"] for s in captured["dag_dict"]["steps"]} == {"S"}
