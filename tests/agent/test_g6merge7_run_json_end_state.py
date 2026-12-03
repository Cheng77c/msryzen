"""g6merge7 (rvR2 P2-1): run_wake._already_reported reads the run's end state from the run.json the
workflow runner writes, as the agent reads it (bash cat, with the command footer). The file has no
top-level status: finished_at, failed_at, steps and interrupted say how the run ended. A run.json
not yet finished, a preview of its steps or a failed command is not that end state."""
from __future__ import annotations

import json

import pytest

from topdown_agent.agent import run_wake
from topdown_agent.runtime import run_records

JOB = "0123456789abcdef"
_RECEIPT = {"type": "tool", "name": "run_workflow",
            "content": json.dumps({"kind": "submission", "status": "PENDING", "data": {"job_group_id": JOB}})}
_CALL = {"type": "ai", "content": "", "tool_calls": [{"name": "bash", "args": {"commands": "cat .run/run.json"}}]}
_REPLY = {"type": "ai", "content": "Run 01234567 has ended; here is the outcome.", "tool_calls": []}


def _manifest(*statuses: str, finished: bool = True, failed_at: str | None = None,
              interrupted: str | None = None) -> dict:
    """The keys the runner writes (dag_runner submit_workflow; job_manager on cancel / restart)."""
    m = {"job_group_id": JOB, "template_id": "tpl", "started_at": "2026-11-07T01:00:00Z",
         "steps": [{"step_id": f"s{i}", "tool": "t", "status": st, "node_id": f"n{i}"}
                   for i, st in enumerate(statuses)]}
    if finished:
        m["finished_at"] = "2026-11-07T02:00:00Z"
        m["failed_at"] = failed_at
        for e in m["steps"]:
            e["finished_at"] = m["finished_at"]
    if interrupted:
        m["interrupted"] = interrupted
    return m


def _bash_cat(tmp_path, manifest: dict, code: int = 0) -> dict:
    run_records.write_run_manifest(tmp_path, manifest)
    text = (tmp_path / ".run" / "run.json").read_text(encoding="utf-8")
    footer = "[Command succeeded with exit code 0]" if code == 0 else f"[Command failed with exit code {code}]"
    return {"type": "tool", "name": "bash", "content": f"{text}\n{footer}"}


def _msgs(tmp_path, manifest: dict, code: int = 0) -> list:
    return [_RECEIPT, _CALL, _bash_cat(tmp_path, manifest, code), _REPLY]


@pytest.mark.parametrize("manifest,terminal", [
    (_manifest("COMPLETED", "COMPLETED"), "COMPLETED"),
    (_manifest("COMPLETED", "REUSED"), "COMPLETED"),
    (_manifest("COMPLETED", "FAILED", "SKIPPED", failed_at="s1"), "FAILED"),
    (_manifest("COMPLETED", "CANCELLED", "SKIPPED", interrupted="cancelled"), "CANCELLED"),
    (_manifest("COMPLETED", "FAILED", "SKIPPED", interrupted="后端重启，运行中断"), "FAILED"),
])
def test_reading_the_finished_run_json_and_answering_is_a_report(tmp_path, manifest, terminal) -> None:
    assert run_wake._already_reported(_msgs(tmp_path, manifest), JOB, terminal) is True


@pytest.mark.parametrize("manifest,terminal", [
    (_manifest("COMPLETED", "FAILED", failed_at="s1"), "COMPLETED"),      # another end state
    (_manifest("COMPLETED", "COMPLETED"), "FAILED"),
    (_manifest("COMPLETED", "RUNNING", finished=False), "COMPLETED"),     # still being written
    (_manifest("COMPLETED", "COMPLETED", finished=False), "COMPLETED"),   # all steps done, run not closed
])
def test_a_run_json_with_another_or_no_end_state_is_not_a_report(tmp_path, manifest, terminal) -> None:
    assert run_wake._already_reported(_msgs(tmp_path, manifest), JOB, terminal) is False


def test_a_failed_command_is_not_a_reading(tmp_path) -> None:
    assert run_wake._already_reported(_msgs(tmp_path, _manifest("COMPLETED"), code=1), JOB, "COMPLETED") is False


def test_another_runs_run_json_is_not_this_runs(tmp_path) -> None:
    other = {**_manifest("COMPLETED"), "job_group_id": "fedcba9876543210"}
    assert run_wake._already_reported(_msgs(tmp_path, other), JOB, "COMPLETED") is False


def test_a_preview_of_completed_steps_is_not_the_run_end_state(tmp_path) -> None:
    body = json.dumps(_manifest("COMPLETED", "COMPLETED"), indent=2)[:300]
    preview = {"type": "tool", "name": "bash",
               "content": f'<persisted-tool-result tool="bash" bytes="21710">\npreview (first 300 characters):\n{body}'}
    assert run_wake._already_reported([_RECEIPT, _CALL, preview, _REPLY], JOB, "COMPLETED") is False


def test_without_a_reply_naming_the_run_it_is_not_a_report(tmp_path) -> None:
    msgs = _msgs(tmp_path, _manifest("COMPLETED"))[:-1] + [{"type": "ai", "content": "Done.", "tool_calls": []}]
    assert run_wake._already_reported(msgs, JOB, "COMPLETED") is False
