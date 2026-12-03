"""``POST /threads/{thread_id}/prune`` — trim one thread's checkpoint history.

`TopdownSqliteSaver.aprune` (m9-a) knows how to trim a `DeltaChannel` thread
without destroying it: it keeps the newest checkpoint *plus every ancestor the
newest one still needs to be rebuilt*. What it never had is a way to be called.

* The platform's own `POST /threads/prune` does not reach it: `langgraph dev`'s
  in-memory runtime rejects `strategy="keep_latest"` with 422 before it ever
  touches a checkpointer (`langgraph_runtime_inmem/ops.py`, m9-a report §5.3).
* This endpoint calls `aprune` on the server's active SQLite saver.

It reports the row counts before and after, because "pruned successfully" with
nothing removed is the failure mode worth seeing.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from topdown_agent.api.idents import reject_bad_path_idents
from topdown_agent.api.thread_delete import require_delete_confirmation

if TYPE_CHECKING:
    from topdown_agent.agent.checkpointer import TopdownSqliteSaver

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(reject_bad_path_idents)])

_STRATEGIES = ("keep_latest", "delete_all")


class PruneBody(BaseModel):
    #: `keep_latest` trims history; `delete_all` drops the thread's
    #: conversation entirely and is not undoable.
    strategy: str = "keep_latest"


async def _counts(saver: TopdownSqliteSaver, thread_id: str) -> dict[str, int]:
    out = {}
    async with saver.lock:
        for table in ("checkpoints", "writes"):
            async with saver.conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE thread_id = ?", (thread_id,),
            ) as cursor:
                out[table] = int((await cursor.fetchone())[0])
    return out


@router.post("/threads/{thread_id}/prune")
async def prune_thread(thread_id: str, request: Request, body: PruneBody | None = None) -> JSONResponse:
    from topdown_agent.agent.checkpointer import get_running_checkpointer

    strategy = (body or PruneBody()).strategy
    if strategy not in _STRATEGIES:
        raise HTTPException(400, f"strategy must be one of {_STRATEGIES}")
    if strategy == "delete_all" and (refusal := await require_delete_confirmation(request)) is not None:
        return refusal
    saver = get_running_checkpointer()
    if saver is None:
        return JSONResponse({"error": "unsupported"}, status_code=501)

    before = await _counts(saver, thread_id)
    await saver.aprune([thread_id], strategy=strategy)
    after = await _counts(saver, thread_id)
    logger.info(
        "pruned thread %s (%s): checkpoints %s→%s, writes %s→%s",
        thread_id, strategy, before["checkpoints"], after["checkpoints"],
        before["writes"], after["writes"],
    )
    return JSONResponse({
        "ok": True, "strategy": strategy, "before": before, "after": after,
    })
