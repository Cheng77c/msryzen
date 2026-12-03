"""run_wake._already_reported — only the run's own end state, the one the notice carries,
counts as having been read (DEC-357 R2). Step words and saved previews do not."""
from __future__ import annotations

import json

import pytest

from topdown_agent.agent import run_wake

JOB = "0123456789ab"


def _tool(name: str, content: str) -> dict:
    return {"type": "tool", "name": name, "content": content}


_RECEIPT = _tool("run_workflow", json.dumps(
    {"kind": "submission", "status": "RUNNING", "data": {"job_group_id": JOB}}))
_CALL = {"type": "ai", "content": "", "tool_calls": [{"name": "bash", "args": {}}]}


def _preview() -> dict:
    """A saved-to-disk view of run.json: only the first steps, all of them completed."""
    body = json.dumps({"job_group_id": JOB, "steps": [
        {"step_id": f"convert[{n}]", "tool": "convert", "status": "COMPLETED"} for n in "ab"]},
        indent=2)
    return _tool("bash", f'<persisted-tool-result tool="bash" bytes="21710">\n'
                         f"preview (first 2000 characters):\n{body}")


def _run_state(status: str) -> dict:
    return _tool("bash", json.dumps({"job_group_id": JOB, "status": status,
                                     "steps": [{"step_id": "s", "status": "COMPLETED"}]}))


def _reply(text: str) -> dict:
    return {"type": "ai", "content": text, "tool_calls": []}


STANDBY = [_RECEIPT, _CALL, _preview(), _reply("The job group 01234567 is still going; waiting.")]
READ_FAILED = [_RECEIPT, _CALL, _run_state("FAILED"),
               _reply("Run 01234567 ended as FAILED: the second stage had no input.")]


def test_step_words_in_a_preview_do_not_discharge_a_failed_run() -> None:
    assert run_wake._already_reported(STANDBY, JOB, "FAILED") is False
    assert run_wake._already_reported(STANDBY, JOB, "COMPLETED") is False


def test_reading_the_run_failed_and_answering_about_it_is_a_report() -> None:
    assert run_wake._already_reported(READ_FAILED, JOB, "FAILED") is True


@pytest.mark.parametrize("seen,notice", [("COMPLETED", "FAILED"), ("FAILED", "COMPLETED")])
def test_another_end_state_than_the_notices_is_not_a_report(seen: str, notice: str) -> None:
    msgs = [_RECEIPT, _CALL, _run_state(seen), _reply("Run 01234567 ended.")]
    assert run_wake._already_reported(msgs, JOB, notice) is False


def test_no_terminal_given_means_send_the_notice() -> None:
    assert run_wake._already_reported(READ_FAILED, JOB, "") is False


def test_the_envelope_form_with_the_state_under_data_counts() -> None:
    env = _tool("bash", json.dumps({"kind": "run_result", "status": None,
                                    "data": {"job_group_id": JOB, "status": "FAILED"}}))
    msgs = [_RECEIPT, _CALL, env, _reply("01234567: FAILED.")]
    assert run_wake._already_reported(msgs, JOB, "FAILED") is True


class _Client:
    def __init__(self, messages: list) -> None:
        self.messages, self.created = list(messages), []
        c = self

        class _Runs:
            async def list(self, thread_id, limit=10):
                return []

            async def create(self, thread_id, assistant_id, **kw):
                c.created.append(kw)
                return {"run_id": "r"}

        class _Threads:
            async def get(self, thread_id):
                return {"metadata": {}}

            async def get_state(self, thread_id):
                return {"values": {"messages": c.messages}, "tasks": []}

            async def update_state(self, thread_id, values):
                c.messages.extend(values["messages"])

        self.runs, self.threads = _Runs(), _Threads()


@pytest.mark.asyncio
@pytest.mark.parametrize("msgs,notices", [(STANDBY, 1), (READ_FAILED, 0)])
async def test_the_terminal_the_worker_computed_reaches_the_check(
        monkeypatch: pytest.MonkeyPatch, tmp_path, msgs: list, notices: int) -> None:
    import asyncio

    from tests.helpers.state import state_env
    from topdown_agent.agent import wake_delivery
    from topdown_agent.runtime import state_db

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    client = _Client(msgs)
    store = state_db.get_job_store()
    await store.create_run(
        run_id=JOB, thread_id="t1", panel="bottom-up", tab_id="tab-1", job_group_id=JOB, plan={},
    )
    done = asyncio.ensure_future(asyncio.sleep(0))
    assert await run_wake.arm(done, job_id=JOB, thread_id="t1", config=None, report=None,
                              data={}, client=client, get_store=state_db.get_job_store)
    await store.finish_run(JOB, aggregate_status="FAILED")
    for _ in range(200):
        if not run_wake.pending_for("t1"):
            break
        await asyncio.sleep(0.01)
    assert len(client.created) == notices
    await run_wake.shutdown()
    await state_db.aclose_stores()
    state_db.get_job_store.cache_clear()
