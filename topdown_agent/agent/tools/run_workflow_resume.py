"""Helper implementing ``run_workflow(action='resume')`` outside run_workflow.py."""
from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.runnables import RunnableConfig

from topdown_agent.agent import run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools._shared import _make_envelope, error_envelope
from topdown_agent.runtime import background as bg
from topdown_agent.runtime import deletion_gate, run_table
from topdown_agent.runtime.store import JobStore


async def _find_target_run(
    adapter: AgentAdapter, id_val: str | None, thread_id: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not id_val or not str(id_val).strip():
        return None, error_envelope(
            "INVALID_ARGUMENT", "resume requires id (job_group_id or run_id)",
            "Pass id: the interrupted run's job_group_id or run_id.", field="id",
        )
    store = adapter._jm._store
    ident = str(id_val).strip()
    run = await store.get_run(job_group_id=ident) or await store.get_run(run_id=ident)
    if run is None:
        return None, error_envelope("RUN_NOT_FOUND", f"No workflow run {ident!r}.", "Pass a valid run id.", field="id")
    if thread_id and run.get("thread_id") != thread_id:
        return None, error_envelope(
            "INVALID_ARGUMENT", f"Run {ident!r} does not belong to this conversation.",
            "Pass a run owned by this conversation.", field="id",
        )
    return run, None


async def _await_resume_bg(
    adapter: AgentAdapter, run: dict[str, Any], out: dict[str, Any],
    config: RunnableConfig | None, hooks: dict[str, Any],
) -> dict[str, Any]:
    from topdown_agent.agent.tools import run_workflow as rw

    store = adapter._jm._store
    group_id = str(out["job_group_id"])
    thread_id = str(run.get("thread_id") or "")
    job_ref = {
        "kind": "workflow", "job_id": group_id, "node_id": group_id,
        "root_id": "", "tool": None, "input_display_name": "resumed workflow",
    }
    data = {"job_group_id": group_id, "run_id": out["run_id"], "attempt": out["attempt"], "action": "resume"}
    submitted = f"Resumed interrupted workflow {group_id} (attempt {out['attempt']})"
    task = adapter._tables.tasks.get(group_id)
    if task is None:
        return _make_envelope(
            ok=True, kind="submission", status="RUNNING", job_ref=job_ref,
            message=f"{submitted}.", allowed_actions=["run_workflow", "bash"],
            data={**data, "end_notice_registered": False},
        )

    async def _arm_res(task_arg: asyncio.Future[Any] | None, progress_arg: Any) -> bool:
        return bool(thread_id and run_wake.available() and await run_wake.arm(
            task_arg, job_id=group_id, thread_id=thread_id, config=config, report=None,
            data=data, job_ref=job_ref, submitted=submitted, progress=progress_arg,
            workspace_root=await hooks["resolve_ws"](thread_id, data), get_store=lambda: adapter._jm._store,
        ))

    async def _await_res() -> dict[str, Any]:
        meta = (await store.get_run_metadata(str(out["run_id"]))) or {}
        if meta.get("output_dir"):
            data["output_dir"] = meta["output_dir"]
        ws_root, run_dir = await hooks["resolve_ws"](thread_id, data), str(data.get("output_dir") or "")
        run_store, prog = (store if isinstance(store, JobStore) else None), hooks["progress_of"]([group_id])
        job = rw._WorkflowBgJob(
            run_id=str(out["run_id"]), log_path=rw._rel_run_log(group_id, run_dir, ws_root),
            tasks=[task],
            on_done=lambda: hooks["finished"](group_id, task, job_ref, data, submitted, thread_id=thread_id),
            on_progress=prog, on_adopt=lambda t: _arm_res(t, prog),
        )
        res = await bg.run_or_background(
            lambda: asyncio.sleep(0, result=job), rw._bg_policy(False),
            ctx=rw._bg_ctx(thread_id, config, track_idem=False), store=run_store,
            emit=hooks["emit"], wake_available=run_wake.available,
        )
        if isinstance(res, bg.Finished):
            fin = dict(res.value)
            if isinstance(fin.get("data"), dict) and "receipt_data" in hooks:
                fin["data"] = hooks["receipt_data"](fin["data"], ws_root)
            return fin
        return {
            **res.to_dict(),
            "message": rw._bg_message(res.message, submitted, rw._cpu_queue_note([group_id])),
            "next": rw._workflow_bg_next(res.next, res.log),
        }

    return await rw._arm_wake_on_cancel(thread_id, _await_res, lambda: _arm_res(None, None))


async def execute_resume(
    adapter: AgentAdapter, id_val: str | None, thread_id: str, config: RunnableConfig | None,
    hooks: dict[str, Any],
) -> dict[str, Any]:
    """Validate ownership/state and resume an interrupted workflow via ``adapter.resume_run``."""
    run, err = await _find_target_run(adapter, id_val, thread_id)
    if err is not None:
        return err
    assert run is not None
    try:
        out = await adapter.resume_run(str(run["run_id"]), actor="agent", entry="agent_tool")
    except deletion_gate.SessionDeletingError as exc:
        return error_envelope(exc.error_code, str(exc), "Wait for deletion checks before retrying.")
    except run_table.DecisionError as exc:
        return error_envelope(exc.code, exc.message, "Check the run state before resuming.")
    return await _await_resume_bg(adapter, run, out, config, hooks)
