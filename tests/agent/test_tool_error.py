"""The failure envelope's constructor and the exception mapping (L2 §4.1, §4.2; attack E4)."""
from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, ValidationError

from topdown_agent.agent.tools._shared import error_envelope, exception_to_error, tool_error
from topdown_agent.runtime.models import NodeLineageError
from topdown_agent.workspace import WorkspaceError, WorkspaceNotSelectedError

REQUIRED = {"ok", "error_code", "message", "next_step"}


def test_the_envelope_is_flat_with_the_required_fields() -> None:
    body = json.loads(tool_error("INVALID_ARGUMENT", "scope is wrong", "Use 'all'.", field="scope",
                                 example={"scope": "all"}))
    assert body == {"ok": False, "error_code": "INVALID_ARGUMENT", "message": "scope is wrong",
                    "next_step": "Use 'all'.", "field": "scope", "example": {"scope": "all"}}


def test_false_flags_and_empty_data_are_not_written() -> None:
    body = error_envelope("X", "m", "n", retryable=False, needs_human=False, data={})
    assert set(body) == REQUIRED
    assert "kind" not in body and "retryable" not in body


def test_retryable_and_needs_human_are_written_when_true() -> None:
    body = error_envelope("TIMEOUT", "m", "n", retryable=True, retry_after_s=30, needs_human=True)
    assert body["retryable"] is True and body["retry_after_s"] == 30 and body["needs_human"] is True


class _Args(BaseModel):
    scope: int


def _validation_error() -> ValidationError:
    with pytest.raises(ValidationError) as caught:
        _Args(scope="everything")
    return caught.value


@pytest.mark.parametrize(("exc", "code", "flags"), [
    (FileNotFoundError(2, "No such file", "/srv/other-user/ws/a.txt"), "FILE_NOT_FOUND", {}),
    (IsADirectoryError(21, "Is a directory", "/srv/ws/dir"), "NOT_A_FILE", {}),
    (PermissionError(13, "Permission denied", "/srv/ws/x"), "FS_PERMISSION", {}),
    (TimeoutError("read timed out after 30s"), "TIMEOUT", {"retryable": True}),
    (OSError(122, "Disk quota exceeded", "/srv/ws/t.yaml"), "FS_ERROR", {}),
    (WorkspaceNotSelectedError("no workspace"), "WORKSPACE_NOT_SELECTED", {"needs_human": True}),
    (WorkspaceError("Write denied: '/etc/passwd' is outside workspace '/srv/ws'"), "PATH_OUT_OF_SCOPE", {}),
    (NodeLineageError("parent n1 of n2 is RUNNING"), "PARENT_NOT_COMPLETED", {}),
    (RuntimeError("boom"), "INTERNAL_ERROR", {}),
])
def test_exceptions_map_to_codes(exc: BaseException, code: str, flags: dict) -> None:
    body = json.loads(exception_to_error(exc, "read_file", {}))
    assert set(body) >= REQUIRED and body["ok"] is False and body["error_code"] == code
    assert {k: body[k] for k in flags} == flags
    assert "retryable" in body or "retryable" not in flags


def test_a_validation_error_names_the_field() -> None:
    body = json.loads(exception_to_error(_validation_error(), "run_workflow", {"scope": "everything"}))
    assert body["error_code"] == "INVALID_ARGUMENT"
    assert body["field"] == "scope"
    assert "`scope`" in body["message"] and "_Args" not in body["message"]


def test_error_message_has_no_abs_path_or_traceback() -> None:
    secret = "/home/someone-else/private/run.log"
    exc = RuntimeError(f"Traceback (most recent call last):\n  File \"{secret}\", line 3\nKeyError: 'x'")
    body = json.loads(exception_to_error(exc, "bash", {"commands": "ls"}))
    text = body["message"] + body["next_step"]
    assert secret not in text and "Traceback" not in text and "KeyError" not in text

    missing = FileNotFoundError(2, "No such file", "/srv/ws/data/a.mzML")
    quoted = json.loads(exception_to_error(missing, "read_file", {"file_path": "data/a.mzML"}))["message"]
    assert "data/a.mzML" in quoted and "/srv/ws" not in quoted
    bare = json.loads(exception_to_error(missing, "read_file", {"file_path": "other.txt"}))["message"]
    assert "/srv/ws" not in bare and "a.mzML" in bare

    outside = WorkspaceError("Write denied: '/etc/x' is outside workspace '/srv/ws'")
    assert "/srv/ws" not in json.loads(exception_to_error(outside, "write_file", {}))["message"]


def test_own_message_keeps_the_text_but_not_server_paths() -> None:
    from topdown_agent.agent.tools._shared import own_message

    exc = ValueError("Cannot read FASTA input /srv/ws/db/x.fasta: see https://x.org/a/b\nTraceback ...")
    assert own_message(exc) == "Cannot read FASTA input x.fasta: see https://x.org/a/b"
    assert own_message(ValueError("run not found: as-1")) == "run not found: as-1"
    assert own_message(ValueError("")) == ""


# ── a workspace error is not an argument error (it is a ValueError subclass) ──

_NO_WORKSPACE = WorkspaceNotSelectedError("thread t-secret-123 has no workspace under /srv/other/ws")


def _assert_no_workspace(env: dict) -> None:
    assert env["ok"] is False and env["error_code"] == "WORKSPACE_NOT_SELECTED", env
    assert env.get("needs_human") is True
    assert "t-secret-123" not in json.dumps(env) and "/srv/other" not in json.dumps(env)


async def _refuse(*_a, **_kw):
    raise _NO_WORKSPACE


@pytest.mark.asyncio
async def test_run_workflow_reports_a_missing_workspace_as_such(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from topdown_agent.agent.tools import run_workflow as rw

    monkeypatch.setattr(rw, "compute_launch_refusal", _refuse)
    tool = next(t for t in rw.build_run_workflow_tools(MagicMock()) if t.name == "run_workflow")
    out = await tool.ainvoke({"action": "start", "tab_id": "t1"}, {"configurable": {"thread_id": "t-secret-123"}})
    _assert_no_workspace(json.loads(out))


@pytest.mark.asyncio
async def test_start_autosearch_reports_a_missing_workspace_as_such(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from topdown_agent.agent.tools import sweep

    monkeypatch.setattr(sweep, "compute_launch_refusal", _refuse)
    tool = next(t for t in sweep.build_sweep_tools(MagicMock()) if t.name == "start_autosearch")
    out = await tool.ainvoke({"fasta_path": "db.fasta"}, {"configurable": {"thread_id": "t-secret-123"}})
    _assert_no_workspace(json.loads(out))


@pytest.mark.asyncio
async def test_visualize_reports_a_missing_workspace_as_such(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from topdown_agent.agent.tools import visualize as viz

    def refuse(*_a, **_kw):
        raise _NO_WORKSPACE

    monkeypatch.setattr(viz.viewer_stage, "SessionScope", refuse)
    adapter = MagicMock()
    adapter.workspace_root = "/srv/other/ws"
    tool = viz.build_visualize_tools(adapter)[0]
    out = await tool.ainvoke({"action": "prepare", "path": "a.tsv"}, {"configurable": {"thread_id": "t-secret-123"}})
    _assert_no_workspace(json.loads(out))


@pytest.mark.asyncio
async def test_a_run_card_reports_a_missing_input_without_the_server_path() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from topdown_agent.agent import approval
    from topdown_agent.workspace import WorkspacePathNotFoundError

    adapter = MagicMock()
    adapter._jm._store.get_graph_doc = AsyncMock(
        side_effect=WorkspacePathNotFoundError("Path 'x.raw' does not exist under /srv/other/ws"))
    card, err = await approval.build_run_workflow_approval(
        adapter, {"action": "start", "tab_id": "t1", "datasets": ["x.raw"]}, "th", "tc")
    assert card is None and err["error_code"] == "FILE_NOT_FOUND", err
    assert "/srv/other" not in json.dumps(err) and "'x.raw'" in err["message"]


@pytest.mark.asyncio
async def test_a_failed_preflight_check_does_not_quote_the_exception() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from topdown_agent.agent.tools import edit_workflow as ew

    adapter = MagicMock()
    adapter.preview_dag_execution = AsyncMock(side_effect=RuntimeError("secret /srv/other/cfg.yaml"))
    tab = {"tab_id": "t1", "steps": [{"step_id": "s1", "tool": "x", "params": {}}], "edges": []}
    try:
        report = await ew._preflight(adapter, tab, "th", MagicMock())
    except Exception as exc:  # noqa: BLE001 - only the text of the reported error matters here
        report = {"raised": repr(exc)}
    assert "secret" not in json.dumps(report, default=str)
    assert report.get("errors"), report
