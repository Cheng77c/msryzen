"""Guided acquisition for packs the user must download personally (05-tool-packs §6.2 case ③, §12 #7).

The platform never logs in or accepts a license on the user's behalf. Starting the flow
records an acquisition task that waits for the user (``awaiting_user``) and lists, per
suite, where to download, which license applies and which file is expected. When the user
names the downloaded programs, the task resumes and ends by linking them (case ②). The
screens that render this flow read only these endpoints and the stable i18n key names.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from topdown_agent.agent.tools import toolpack_acquire
from topdown_agent.agent.tools.toolpack_catalog import I18N_KEYS, build_plan_sync
from topdown_agent.agent.tools.toolpack_link import (
    LinkError,
    ProgramFile,
    link_tools_sync,
    suite_tool_specs,
    validate_program_file,
)
from topdown_agent.agent.tools.toolpack_onboard import RegisterToolpackSchema
from topdown_agent.launcher.restricted_acquire import AcquireError
from topdown_agent.repos.tool_tasks import AWAITING_USER
from topdown_agent.runtime.tool_tasks import ToolTaskContext, get_tool_task_manager
from topdown_agent.service import registry, tool_settings, tool_supply

GUIDED_REASON = "manual_download_and_license"
_MAX_SUITES = 32


class GuidedBatchBody(BaseModel):
    suites: list[str] = Field(min_length=1, max_length=_MAX_SUITES)


class GuidedResumeBody(BaseModel):
    paths_by_suite: dict[str, str] = Field(min_length=1, max_length=_MAX_SUITES)
    accepted_license: bool = False


def _error(status: int, code: str, message: str, next_step: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"ok": False, "error_code": code, "message": message,
                                                     "next_step": next_step})


def _guided_steps_sync(suites: list[str]) -> list[dict[str, Any]] | JSONResponse:
    steps: list[dict[str, Any]] = []
    for sid in dict.fromkeys(s.strip() for s in suites):
        plan = build_plan_sync(None, RegisterToolpackSchema(action="plan", suite=sid))
        if not plan["found"]:
            return _error(404, "TOOLPACK_NOT_FOUND", f"No registered pack {sid!r}.", "Refresh the tool list.")
        steps.append({"suite_id": plan["suite_id"], "version": plan["version"], "source": plan["source"],
                      "download_url": plan["url"], "license_url": plan["terms_url"],
                      "instructions": plan["instructions"], "expected_file": plan["file"],
                      "expected_sha256": plan["sha256"]})
    return steps


def _await_downloads(steps: list[dict[str, Any]], ctx: ToolTaskContext) -> dict[str, Any]:
    ctx.request_user_action(
        reason=GUIDED_REASON, message=I18N_KEYS["task_awaiting_user"],
        payload={"suites": steps, "i18n_keys": dict(I18N_KEYS)},
        next_step="Download each program from its page after accepting its license, then name the files.",
    )
    return {}


async def start_guided_batch(body: GuidedBatchBody) -> JSONResponse:
    """Open one guided task for the selected suites; it waits for the user (poll /tasks/{id})."""
    steps = await asyncio.to_thread(_guided_steps_sync, body.suites)
    if isinstance(steps, JSONResponse):
        return steps
    targets = tuple(f"{s['suite_id']}@{s['version']}" for s in steps)
    claimed = [t for t in targets if toolpack_acquire.claim(t)]
    try:
        if len(claimed) != len(targets):
            return _busy(targets, None)
        mgr = get_tool_task_manager()
        for target in targets:
            if (busy := await toolpack_acquire.in_flight(mgr, target)) is not None:
                return _busy((target,), busy)
        snap = await mgr.submit_async("pack_acquire", targets, lambda ctx: _await_downloads(steps, ctx),
                                      message="Guided acquisition opened")
    finally:
        for target in claimed:
            toolpack_acquire.release(target)
    return JSONResponse(status_code=202, content={**snap.to_dict(), "state": AWAITING_USER})


def _busy(targets: tuple[str, ...], busy: Any | None) -> JSONResponse:
    """The same refusal acquire gives: at most one acquisition per suite@version at a time."""
    resp = _error(409, "ACQUIRE_IN_PROGRESS", f"An acquisition of {', '.join(targets)} is already open.",
                  "Continue that task, or cancel it first.")
    if busy is not None:
        resp = JSONResponse(status_code=409, content={**json.loads(resp.body), "task_id": busy.task_id,
                                                      "status": busy.status})
    return resp


def _link_downloads(steps: list[dict[str, Any]], files: dict[str, ProgramFile], ctx: ToolTaskContext) -> dict[str, Any]:
    ctx.set_stage("verifying", "Checking the named programs")
    tools = registry.view(None).tools
    pairs = []
    for step in steps:
        program = validate_program_file(str(files[step["suite_id"]].path))
        pairs += [(spec, program) for spec in suite_tool_specs(tools, step["suite_id"])]
    try:
        linked = link_tools_sync(pairs, service=_service())
    except LinkError as exc:
        raise AcquireError(
            exc.code, str(exc), next_step=exc.next_step or "Name the program that matches this pack.",
        ) from exc
    for spec, _program in pairs:
        if spec.name in tool_supply.LICENSED:
            tool_settings.set_license(spec.name, True)
    return {"linked_suites": [s["suite_id"] for s in steps],
            "links": [{"tool": t.tool, "path": t.path, "version": t.version, "trust_state": t.trust_state}
                      for t in linked]}


def _service() -> Any | None:
    from topdown_agent.api.tools_setup import _service as setup_service

    return setup_service()


def _resume_files_sync(steps: list[dict[str, Any]], body: GuidedResumeBody) -> dict[str, ProgramFile] | JSONResponse:
    wanted = {s["suite_id"] for s in steps}
    if set(body.paths_by_suite) != wanted:
        return _error(422, "INVALID_ARGS", f"Name one program for each of: {', '.join(sorted(wanted))}.",
                      "Send paths_by_suite with exactly these suites.")
    try:
        return {sid: validate_program_file(raw, "path") for sid, raw in body.paths_by_suite.items()}
    except LinkError as exc:
        return _error(422, exc.code, str(exc), "Name the real program file by its absolute path.")


async def resume_guided_task(task_id: str, body: GuidedResumeBody) -> JSONResponse:
    """Resume a waiting guided task with the programs the user downloaded; it ends by linking them."""
    mgr = get_tool_task_manager()
    snap = await mgr.get_async(task_id)
    if snap is None:
        return _error(404, "TASK_NOT_FOUND", f"Unknown task {task_id!r}.", "Refresh the task list.")
    if snap.status != AWAITING_USER or snap.awaiting_reason != GUIDED_REASON:
        return _error(409, "TASK_NOT_RESUMABLE", f"Task {task_id!r} is {snap.status}.", "Start a new guided flow.")
    if not body.accepted_license:
        return _error(422, "LICENSE_NOT_ACCEPTED", "The user has not confirmed accepting the license terms.",
                      "Accept each program's license on its official page, then resume with accepted_license=true.")
    steps = list((snap.awaiting_payload or {}).get("suites") or [])
    files = await asyncio.to_thread(_resume_files_sync, steps, body)
    if isinstance(files, JSONResponse):
        return files
    resumed = await mgr.resume_async(task_id, lambda ctx: _link_downloads(steps, files, ctx))
    if resumed is None:
        return _error(409, "TASK_NOT_RESUMABLE", f"Task {task_id!r} is no longer waiting.", "Start a new guided flow.")
    return JSONResponse(status_code=202, content=resumed.to_dict())


async def onboarding_fields() -> dict[str, Any]:
    """Catalog additions: tasks waiting for the user, and the i18n key names the screens use."""
    tasks = await get_tool_task_manager().list_tasks_async()
    return {"awaiting_user_tasks": [t.to_dict() for t in tasks if t.status == AWAITING_USER],
            "i18n_keys": dict(I18N_KEYS)}
