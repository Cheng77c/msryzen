"""L2b-F30: auto-resume must not fire on shutdown, timeout, cancel or a held workspace lock."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from topdown_agent.agent.tools import task_subagent_job as sj
from topdown_agent.runtime import task_lifecycle


def _loop_ctx(tmp_path):
    return SimpleNamespace(
        ws_real_str=str(tmp_path),
        tracker=SimpleNamespace(draft_dir=tmp_path / "draft", draft_modified_after_check=False),
    )


def _spec(tmp_path):
    return SimpleNamespace(
        config={"configurable": {"thread_id": "t", "request_id": "r"}},
        req=SimpleNamespace(tool_name="demo-tool", task_id="task-x"),
        loop_ctx=_loop_ctx(tmp_path),
        auto_resume_count=0,
    )


class _Store:
    def __init__(self, count: int = 1, active: bool = False) -> None:
        self.count, self.active = count, active

    async def count_subagent_runs(self, **_kw: Any) -> int:
        return self.count

    async def has_active_subagent(self, **_kw: Any) -> bool:
        return self.active


def test_should_auto_resume_baseline_is_true(tmp_path) -> None:
    assert sj._should_auto_resume(_loop_ctx(tmp_path), {"status": "partial"}, "budget") is True


@pytest.mark.parametrize("stop", ["timeout", "exec_timeout", "cancelled", "interrupted", "blocked"])
def test_should_auto_resume_false_on_error_outcomes(tmp_path, stop: str) -> None:
    assert sj._should_auto_resume(_loop_ctx(tmp_path), {"status": "partial"}, stop) is False


def test_should_auto_resume_false_during_shutdown(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(task_lifecycle, "shutting_down", lambda: True)
    assert sj._should_auto_resume(_loop_ctx(tmp_path), {"status": "partial"}, "budget") is False


async def _boom(*_a: Any, **_k: Any) -> Any:
    raise AssertionError("reserve must not be reached")


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["_cancelled", "_interrupted"])
async def test_cancel_or_interrupt_never_reserves_background_resume(tmp_path, monkeypatch, flag: str) -> None:
    monkeypatch.setattr(sj, "_reserve_auto_resume", _boom)
    job = sj.SubagentJob(_spec(tmp_path), store=_Store())
    setattr(job, flag, True)
    assert await job._prepare_bg_auto_resume({"status": "partial"}, "budget") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["_cancelled", "_interrupted"])
async def test_cancel_or_interrupt_never_reserves_foreground_resume(tmp_path, monkeypatch, flag: str) -> None:
    monkeypatch.setattr(sj, "_reserve_auto_resume", _boom)
    job1 = sj.SubagentJob(_spec(tmp_path), store=_Store())
    job1._final_contract, job1._final_stop_reason = {"status": "partial"}, "budget"
    setattr(job1, flag, True)
    assert await sj._maybe_fg_auto_resume(job1, store=_Store()) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["timeout", "exec_timeout"])
async def test_timeout_never_reserves_resume(tmp_path, monkeypatch, stop: str) -> None:
    monkeypatch.setattr(sj, "_reserve_auto_resume", _boom)
    job = sj.SubagentJob(_spec(tmp_path), store=_Store())
    assert await job._prepare_bg_auto_resume({"status": "partial"}, stop) is None
    job._final_contract, job._final_stop_reason = {"status": "partial"}, stop
    assert await sj._maybe_fg_auto_resume(job, store=_Store()) is None


@pytest.mark.asyncio
async def test_manual_and_auto_resume_exclude_each_other(tmp_path, monkeypatch) -> None:
    spec = _spec(tmp_path)
    key = (spec.loop_ctx.ws_real_str, "demo-tool")
    sentinel = object()
    monkeypatch.setattr(sj, "_build_resume_spec", lambda *a, **k: sentinel)
    monkeypatch.setattr(sj, "_ACTIVE_WS_TOOLS", set())
    kw = {"prior_run_id": "p", "contract": {}}
    first = await sj._reserve_auto_resume(spec, store=_Store(), require_free_lock=True, **kw)
    assert first is sentinel and key in sj._ACTIVE_WS_TOOLS
    # A manual resume already holds the lock: a second foreground reservation is refused.
    assert await sj._reserve_auto_resume(spec, store=_Store(), require_free_lock=True, **kw) is None
    # A DB-visible active run blocks it too, even without the in-process lock.
    sj._ACTIVE_WS_TOOLS.clear()
    assert await sj._reserve_auto_resume(spec, store=_Store(active=True), require_free_lock=True, **kw) is None
    assert key not in sj._ACTIVE_WS_TOOLS


@pytest.mark.asyncio
async def test_rebuild_failure_is_logged_not_silent(tmp_path, monkeypatch, caplog) -> None:
    def _fail(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("model rebinding failed")

    monkeypatch.setattr(sj, "_build_resume_spec", _fail)
    monkeypatch.setattr(sj, "_ACTIVE_WS_TOOLS", set())
    with caplog.at_level(logging.WARNING, logger=sj.__name__):
        res = await sj._reserve_auto_resume(
            _spec(tmp_path), store=_Store(), prior_run_id="p", contract={}, require_free_lock=True)
    assert res is None and not sj._ACTIVE_WS_TOOLS
    assert any("model rebinding failed" in r.getMessage() or r.exc_info for r in caplog.records), caplog.records
