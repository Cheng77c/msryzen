"""Global permission settings (service/permission_settings.py).

    GET /permissions-settings  → {"outside_read": "allow" | "ask_per_dir", "choices": [...]}
    PUT /permissions-settings  {"outside_read": "allow" | "ask_per_dir"}

Takes effect on the next tool call, in running conversations too: the gate
reads the file (mtime-cached) on every outside read.
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from topdown_agent.service import permission_settings

router = APIRouter()


def _state(value: str) -> dict:
    return {"outside_read": value, "choices": list(permission_settings.OUTSIDE_READ_VALUES)}


@router.get("/permissions-settings")
async def get_permission_settings() -> JSONResponse:
    return JSONResponse(_state(await asyncio.to_thread(permission_settings.outside_read)))


@router.put("/permissions-settings")
async def put_permission_settings(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except ValueError:
        body = None
    value = body.get("outside_read") if isinstance(body, dict) else None
    if (not isinstance(body, dict) or set(body) != {"outside_read"}
            or value not in permission_settings.OUTSIDE_READ_VALUES):
        return JSONResponse(
            {"error": "body must be {\"outside_read\": \"allow\"|\"ask_per_dir\"}"},
            status_code=400)
    await asyncio.to_thread(permission_settings.set_outside_read, value)
    return JSONResponse(_state(value))
