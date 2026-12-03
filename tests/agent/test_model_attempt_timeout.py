"""A stalled logical model call is cut off by ``total`` timeout in every mode."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import StreamChunkTimeoutError

from tests.helpers.state import state_env
from tests.models.conftest import ANTHROPIC_RECORD, FAKE_KEY, env_getter, record_dict, scaled
from topdown_agent.agent import graph, thread_stop
from topdown_agent.models import factory
from topdown_agent.models.config import ModelRecord, ModelsConfig
from topdown_agent.models.errors import ModelCallError
from topdown_agent.models.secrets import write_secret
from topdown_agent.runtime import state_db

TID = "44444444-4444-4444-4444-444444444444"
PROMPT = [HumanMessage(content="hi", id="u1")]


class HangingModel:
    """Hangs on the first ``hangs`` calls, then answers."""

    def __init__(self, hangs: int):
        self.hangs, self.calls, self.cancelled = hangs, 0, 0

    async def ainvoke(self, messages, config=None, **kwargs):
        self.calls += 1
        if self.calls <= self.hangs:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        return AIMessage(content="done")


def _activate_timeout(tmp_path: Path, total_s: float) -> Path:
    state_dir = tmp_path / "state"
    write_secret(state_dir, "anthropic-main", FAKE_KEY)
    rec = scaled(ModelRecord.model_validate(record_dict(ANTHROPIC_RECORD)), connect=0.5, idle=1.0, total=total_s)
    cfg = ModelsConfig.model_construct(version=1, models={"main": rec})
    factory.activate(cfg, state_dir=state_dir, env_getter=env_getter)
    return state_dir


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "state").mkdir(exist_ok=True)
    state_env(monkeypatch, tmp_path)
    state_db.get_job_store.cache_clear()
    state_db.get_thread_store.cache_clear()
    state_dir = _activate_timeout(tmp_path, 0.25)
    yield
    factory.activate(None, state_dir=state_dir, env_getter=env_getter)
    state_db.get_job_store.cache_clear()
    state_db.get_thread_store.cache_clear()


async def _call(model, **kw):
    return await asyncio.wait_for(
        graph._llm_ainvoke_with_retry(model, PROMPT, {}, thread_id=TID, **kw), timeout=5)


async def test_read_timeout_then_success_is_retried_within_total_timeout(tmp_path: Path):
    _activate_timeout(tmp_path, 2.0)
    calls = 0

    class _IdleThenOk:
        async def ainvoke(self, messages, config=None, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise StreamChunkTimeoutError(0.5)
            return AIMessage(content="done")

    stats, accounting = {}, {}
    resp = await _call(_IdleThenOk(), stats=stats, accounting=accounting)
    assert resp.content == "done"
    assert calls == 2
    assert stats["retries"] == 1 and accounting["attempts"] == 2
    assert accounting["failure_kind"] == "read_timeout"


async def test_total_timeout_cuts_off_stalled_call_without_retry():
    model, accounting = HangingModel(hangs=99), {}
    with pytest.raises(ModelCallError) as caught:
        await _call(model, accounting=accounting)
    assert caught.value.kind == "total_timeout"
    assert model.calls == 1 and model.cancelled == 1
    assert accounting["failure_kind"] == "total_timeout"


async def test_user_stop_still_wins_over_the_cap(tmp_path: Path):
    _activate_timeout(tmp_path, 60.0)
    model = HangingModel(hangs=99)
    task = asyncio.create_task(_call(model))
    for _ in range(100):
        if model.calls:
            break
        await asyncio.sleep(0.01)
    thread_stop.cancel_active(TID)
    with pytest.raises(thread_stop.RunStoppedByUser):
        await asyncio.wait_for(task, timeout=2)
    assert model.calls == 1 and model.cancelled == 1
