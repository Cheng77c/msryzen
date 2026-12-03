"""G26 M1: a user's confirmation of a sample manifest wakes the agent through run_wake."""
from __future__ import annotations

import asyncio
from pathlib import Path

from tests.agent.test_run_wake import _Client, _isolated, _until  # noqa: F401
from topdown_agent.agent import run_wake


async def _notice(client: _Client, **kw) -> bool:
    return await run_wake.arm_samples_confirmed(
        thread_id="t1", manifest_id="sm-abc", version=2, n_samples=3, config=None, client=client, **kw)


async def test_an_idle_thread_gets_one_hidden_notice_with_id_version_and_count(_isolated: Path) -> None:
    client = _Client()
    assert await _notice(client) is True
    await _until(lambda: not run_wake.pending_for("t1"))
    assert client.created == []
    assert len(client.state_updates) == 1
    [msg] = client.state_updates[0]["messages"]
    assert msg["type"] == "human"
    assert run_wake.is_notice(msg)                       # hidden in the chat UI
    assert msg["additional_kwargs"]["system_event"]["event"] == "samples_confirmed"
    assert "sm-abc" in msg["content"] and "v2" in msg["content"] and "3" in msg["content"]
    assert msg["content"].startswith("[Automatic notice, not written by the user]")
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in msg["content"])    # English session safe
    assert "Reply in the language" not in msg["content"]
    assert "Continue with the confirmed manifest" not in msg["content"]


async def test_a_running_thread_is_not_interrupted_and_gets_the_notice_when_idle(_isolated: Path) -> None:
    client = _Client()
    client.runs_on_thread.append({"run_id": "busy", "status": "running", "kwargs": {}})
    assert await _notice(client) is True
    await asyncio.sleep(0.1)
    assert client.state_updates == [] and client.created == [], "delivered on a running thread"
    assert run_wake.pending_for("t1"), "the notice must stay pending while the thread runs"
    client.runs_on_thread[0]["status"] = "success"
    await _until(lambda: not run_wake.pending_for("t1"))
    assert len(client.state_updates) == 1 and client.created == []


async def test_the_same_version_is_announced_once(_isolated: Path) -> None:
    client = _Client()
    client.card = True                                   # busy: the first notice stays pending
    assert await _notice(client) is True
    assert await _notice(client) is False                # already promised
    client.card = False
    await _until(lambda: not run_wake.pending_for("t1"))
    assert len(client.state_updates) == 1
    assert await _notice(client) is False                # after delivery: the thread already holds it
    await asyncio.sleep(0.1)
    assert len(client.state_updates) == 1 and client.created == []


async def test_a_new_version_is_announced_again(_isolated: Path) -> None:
    client = _Client()
    assert await _notice(client) is True
    await _until(lambda: len(client.state_updates) == 1)
    assert await run_wake.arm_samples_confirmed(
        thread_id="t1", manifest_id="sm-abc", version=3, n_samples=4, config=None, client=client) is True
    await _until(lambda: len(client.state_updates) == 2)
    assert "v3" in client.state_updates[1]["messages"][0]["content"]
    assert client.created == []
