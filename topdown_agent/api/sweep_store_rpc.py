"""Store calls from the detached sweep runner (design §2: jobs.db has one holder).

The runner process no longer opens jobs.db; its RemoteExperimentalistStore posts
``{"op", "args", "kwargs"}`` here and the backend runs that ExperimentalistStore
method on its own connection. Only `RUNNER_OPS` are accepted.
"""
from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.experimentalist.remote_store import RPC_PATH, RUNNER_OPS
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore, SweepConflictError

router = APIRouter(tags=["internal"])


class StoreCall(BaseModel):
    op: str
    args: list[Any] = []
    kwargs: dict[str, Any] = {}


@router.post(RPC_PATH)
async def sweep_store_call(call: StoreCall) -> dict[str, Any]:
    if call.op not in RUNNER_OPS:
        raise HTTPException(status_code=404, detail=f"unknown autosearch-store op {call.op!r}")
    js = get_job_store()
    await js.initialize()
    method = getattr(ExperimentalistStore(js), call.op)
    try:
        return {"result": await method(*call.args, **call.kwargs)}
    except TypeError as exc:  # wrong arguments for the op
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (sqlite3.IntegrityError, SweepConflictError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
