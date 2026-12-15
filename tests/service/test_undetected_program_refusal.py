"""A registered tool whose program is not resolved must not start a run.

While detection has not landed, the program of a tool that is not shipped in the
package is only the bare default name; starting it can only fail at the first
step. Submission refuses that up front, and the catalog says why the tool is not
usable instead of leaving the model to guess.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.service import registry, tool_status, tool_supply, trust
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.service import ToolService

CFG = {"configurable": {"thread_id": "t-undetected"}}
TOOL = "topfd"
_MZML = (b'<?xml version="1.0"?>\n<mzML><run id="r"><spectrumList count="1">'
         b'<spectrum index="0" id="scan=1"><binary>AAAA</binary></spectrum>\n</spectrumList></run></mzML>\n')


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    monkeypatch.setenv(trust.ENV_TRUST_DIR, str(tmp_path / "trust"))
    monkeypatch.delenv(tool_supply.ENV_BUNDLE_JSON, raising=False)
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    yield
    tool_supply._reset_for_tests()


def _service() -> ToolService:
    # Nothing is shipped: the program can only come from detection, which has not run.
    return ToolService(ToolServiceConfig(binaries={}, bundled_tools=frozenset()))


def _spec(tmp_path: Path) -> Any:
    return registry.view(tmp_path).tools[TOOL]


def test_undetected_program_stays_unverified_but_blocks_submission(tmp_path: Path) -> None:
    st = tool_status.status(_spec(tmp_path), _service())
    assert st.state == tool_status.UNVERIFIED and not st.blocks_run
    assert st.blocks_submit and not st.located


@pytest.mark.asyncio
async def test_validate_refuses_undetected_program(tmp_path: Path) -> None:
    raw = tmp_path / "a.mzML"
    raw.write_bytes(_MZML)
    result = await _service().validate(TOOL, [str(raw)], {}, workspace=tmp_path)
    assert "TOOL_UNAVAILABLE" in {e.code for e in result.errors}


@pytest_asyncio.fixture
async def adapter(tmp_path: Path) -> AgentAdapter:  # type: ignore[misc]: pytest_asyncio fixture return type is not an AgentAdapter until awaited
    store = await make_job_store(tmp_path)
    await seed_thread(store, CFG["configurable"]["thread_id"], tmp_path)
    svc = _service()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    yield AgentAdapter(jm, svc, tmp_path)
    await store.close()


@pytest.mark.asyncio
async def test_run_workflow_start_refused_before_any_run_exists(adapter: AgentAdapter, tmp_path: Path) -> None:
    raw = tmp_path / "a.mzML"
    raw.write_bytes(_MZML)
    tools = {t.name: t for t in build_agent_tools(adapter)}
    edit = json.loads(await tools["edit_workflow"].ainvoke(
        {"ops": [{"op": "add_step", "step_id": "deconv", "tool": TOOL}]}, CFG))
    assert edit["ok"] is True, edit
    out = json.loads(await tools["run_workflow"].ainvoke(
        {"action": "start", "datasets": [str(raw)]}, CFG))
    assert out["ok"] is False
    assert "TOOL_UNAVAILABLE" in json.dumps(out)
    assert out["next_step"] and out["message"]
    assert not await adapter._jm._store.thread_has_active_jobs(
        CFG["configurable"]["thread_id"], unresolved=True)


def test_catalog_states_why_an_unlocated_pack_is_not_usable(tmp_path: Path) -> None:
    from topdown_agent.agent.tools.toolpack_catalog import _catalog_items_sync

    items = _catalog_items_sync(tmp_path, _service(), {}, {"suite": None, "tool": TOOL, "status": None})
    (item,) = items
    assert item["state"] == tool_status.UNVERIFIED
    assert "DETECTION_PENDING" in item["reason"] and "检测" in item["reason"]


def test_catalog_reports_missing_once_detection_has_finished(tmp_path: Path) -> None:
    from topdown_agent.agent.tools.toolpack_catalog import _catalog_items_sync

    tool_supply.detect(source=_NoPrograms(), root=tmp_path / "scan")
    (item,) = _catalog_items_sync(tmp_path, _service(), {}, {"suite": None, "tool": TOOL, "status": None})
    assert item["state"] == tool_status.MISSING
    assert item["reason"]


class _NoPrograms:
    def uninstall_entries(self):
        return ()

    def app_paths(self):
        return ()

    def path_dirs(self):
        return []

    def common_dirs(self):
        return []


# ── a scan that finished without locating the program ────────────────────────

def _finish_partial_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from topdown_agent.service import tool_discovery

    report = {"root": str(tmp_path), "stop_reason": "limit", "limit": "entries", "visited": 1,
              "results": 0, "unreadable": 0, "vanished": 0, "pruned": 0, "elapsed_seconds": 0.1}
    monkeypatch.setattr(tool_discovery, "discover",
                        lambda *_a, **_k: tool_discovery.DiscoveryResults([], [report]))
    tool_supply.detect(root=tmp_path / "scan", budget=5.0)
    for t in list(threading.enumerate()):
        if t.name.startswith("tool-detect"):
            t.join(timeout=15.0)
    tool_status.invalidate()


def test_partial_scan_without_the_program_says_it_was_not_located_and_still_refuses(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _finish_partial_scan(tmp_path, monkeypatch)
    st = tool_status.status(_spec(tmp_path), _service())
    assert st.state == tool_status.UNVERIFIED
    assert st.blocks_submit
    assert st.reason_code == tool_supply.PROGRAM_NOT_LOCATED
    assert "还没有完成" not in st.reason and "自动更新" not in st.reason


def test_before_any_scan_the_reason_is_that_detection_is_pending(tmp_path: Path) -> None:
    st = tool_status.status(_spec(tmp_path), _service())
    assert st.reason_code == tool_supply.DETECTION_PENDING and st.blocks_submit


def test_template_and_per_turn_views_agree_with_submission(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _finish_partial_scan(tmp_path, monkeypatch)
    svc, view = _service(), registry.view(tmp_path)
    issue = tool_status.unavailable_among([TOOL], {TOOL: tool_status.status(view.tools[TOOL], svc)})
    assert not tool_status.runnable(issue)
    only_it = dataclasses.replace(view, tools={TOOL: view.tools[TOOL]})
    assert TOOL in tool_status.build_unavailable_block(only_it, svc)


def test_catalog_reason_is_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from topdown_agent.agent.tools.toolpack_catalog import _catalog_items_sync

    _finish_partial_scan(tmp_path, monkeypatch)
    real = tool_status.status_for_view

    def long_reasons(*a: Any, **k: Any) -> dict[str, tool_status.ToolStatus]:
        # A user pack may carry a long label; its reason then runs past one line.
        return {n: dataclasses.replace(st, reason=(st.reason or "") * 3) for n, st in real(*a, **k).items()}

    monkeypatch.setattr(tool_status, "status_for_view", long_reasons)
    full = long_reasons(registry.view(tmp_path), _service())[TOOL].reason_with_code()
    assert len(full) > tool_status.UNAVAILABLE_ITEM_CHARS
    (item,) = _catalog_items_sync(tmp_path, _service(), {}, {"suite": None, "tool": TOOL, "status": None})
    assert len(item["reason"]) == tool_status.UNAVAILABLE_ITEM_CHARS
    assert item["reason"].endswith("…") and full.startswith(item["reason"][:-1])


async def _start_refusal(adapter: AgentAdapter, tmp_path: Path) -> dict[str, Any]:
    raw = tmp_path / "a.mzML"
    raw.write_bytes(_MZML)
    tools = {t.name: t for t in build_agent_tools(adapter)}
    await tools["edit_workflow"].ainvoke({"ops": [{"op": "add_step", "step_id": "deconv", "tool": TOOL}]}, CFG)
    out = json.loads(await tools["run_workflow"].ainvoke({"action": "start", "datasets": [str(raw)]}, CFG))
    assert out["error_code"] == "TOOL_UNAVAILABLE", out
    assert "Fix the argument" not in out["next_step"]
    return out


def _points_at_locating(next_step: str) -> bool:
    """The way out of a program nobody found: point at it or widen the scan first, install last."""
    low = next_step.lower()
    return all(w in low for w in ("settings", "scan locations", "re-detect", "another")) and \
        low.index("settings") < low.index("install")


@pytest.mark.asyncio
async def test_refusal_next_step_points_at_installing_or_setting_the_program(
        adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _finish_partial_scan(tmp_path, monkeypatch)
    out = await _start_refusal(adapter, tmp_path)
    assert tool_supply.PROGRAM_NOT_LOCATED in out["message"]
    assert _points_at_locating(out["next_step"]), out["next_step"]


@pytest.mark.asyncio
async def test_refusal_while_detection_runs_says_to_wait_not_to_install(
        adapter: AgentAdapter, tmp_path: Path) -> None:
    out = await _start_refusal(adapter, tmp_path)
    assert tool_supply.DETECTION_PENDING in out["message"]
    low = out["next_step"].lower()
    assert "install" not in low and "settings" not in low, out["next_step"]
    assert "detection" in low and "run_workflow again" in low, out["next_step"]


@pytest.mark.asyncio
async def test_refusal_of_a_missing_program_points_at_locating_it(
        adapter: AgentAdapter, tmp_path: Path) -> None:
    tool_supply.detect(source=_NoPrograms(), root=tmp_path / "scan")
    tool_status.invalidate()
    out = await _start_refusal(adapter, tmp_path)
    assert _points_at_locating(out["next_step"]), out["next_step"]


def test_not_located_reason_puts_pointing_at_the_program_before_installing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _finish_partial_scan(tmp_path, monkeypatch)
    reason = tool_status.status(_spec(tmp_path), _service()).reason
    assert "指定程序路径" in reason and "扫描位置" in reason and "重新检测" in reason, reason
    assert reason.index("指定程序路径") < reason.index("请先安装"), reason
    longest = max((s.label or s.name for s in registry.view(tmp_path).tools.values()), key=len)
    with_code = reason.replace(_spec(tmp_path).label, longest) + f"（原因码：{tool_supply.PROGRAM_NOT_LOCATED}）"
    assert len(with_code) <= tool_status.UNAVAILABLE_ITEM_CHARS, len(with_code)


@pytest.mark.asyncio
async def test_draft_refusal_carries_its_codes_and_maps_to_tool_unavailable(
        adapter: AgentAdapter, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from topdown_agent.agent.tools.run_workflow_refusal import tool_unavailable_envelope
    from topdown_agent.service.models import InputError

    with pytest.raises(InputError) as caught:
        await adapter._jm._refuse_unready_draft(SimpleNamespace(tool=TOOL, output_dir=str(tmp_path / "out")))
    assert caught.value.codes == ["TOOL_UNAVAILABLE"]
    env = tool_unavailable_envelope(caught.value)
    assert env is not None and env["error_code"] == "TOOL_UNAVAILABLE"
    assert "detection" in env["next_step"].lower() and "install" not in env["next_step"].lower()
