"""Sample manifests over REST (P3-A1, design section 8).

Project-level and versioned; ``runtime/sample_manifest.py`` does the work. Confirming a version the
agent proposed is only here: no agent operation reaches ``decide``, and the actor of every
decision is recorded on the version (``decided_by``) and, when the call names a conversation,
in ``recent_user_ops`` (design 2.6, P3). There is no token: an agent that calls this route from
a shell is not stopped, it is on record.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Header, Query
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

from topdown_agent.api.deps import get_job_store, get_user_ops_log
from topdown_agent.path_bounds import path_key
from topdown_agent.runtime import sample_manifest as sm
from topdown_agent.runtime import sample_manifest_io as sio

logger = logging.getLogger(__name__)

router = APIRouter()


def _project_key(project: str) -> str:
    return path_key(Path(project).expanduser().resolve())


async def _project(project: str) -> str:
    if not project or "\x00" in project:
        raise sm.ManifestError("PROJECT_INVALID", "project 必须是项目（工作区）路径")
    # resolve() follows links: a blocking call, not on the event loop
    return await asyncio.to_thread(_project_key, project)


def _fail(exc: sm.ManifestError) -> JSONResponse:
    return JSONResponse({"detail": exc.message, "code": exc.code, "errors": exc.errors},
                        status_code=exc.status)


async def _trace(thread_id: str | None, op: str, actor: str, detail: dict[str, Any]) -> None:
    """Leave the decision in the conversation's operation log. Bookkeeping: never fails the call."""
    if not thread_id:
        return
    try:
        await get_user_ops_log().record(thread_id, op, None, {"actor": actor, **detail})
    except Exception:  # noqa: BLE001
        logger.warning("sample manifest op not logged", exc_info=True)


class _Common(BaseModel):
    thread_id: str | None = None
    actor: str | None = None
    note: str | None = None


class CreateBody(_Common):
    project: str
    name: str
    rows: list[dict] | None = None
    plexes: dict | None = None
    #: only ``user`` and ``agent``; an import goes through /sample-manifests/import
    origin: str = "user"


class VersionBody(_Common):
    base_version: int
    rows: list[dict]
    plexes: dict | None = None
    origin: str = "user"


class DecideBody(BaseModel):
    thread_id: str | None = None
    actor: str | None = None


class ImportBody(_Common):
    project: str
    #: the file's text, or its bytes in base64 (BOM and GBK are handled)
    text: str | None = None
    content_b64: str | None = None
    format: str | None = None
    #: False: parse and check only, write nothing (the preview)
    commit: bool = False
    #: a new manifest (``name``) or the next version of an existing one (``manifest_id`` + ``base_version``)
    name: str | None = None
    manifest_id: str | None = None
    base_version: int | None = None
    plexes: dict | None = None


def _actor(body_actor: str | None, header: str | None) -> str:
    a = (body_actor or header or "rest").strip()
    return a[:80] or "rest"


@router.get("/sample-manifests")
async def list_sample_manifests(project: str = Query(...)) -> JSONResponse:
    try:
        key = await _project(project)
        items = await sm.list_manifests(get_job_store(), key)
    except sm.ManifestError as exc:
        return _fail(exc)
    return JSONResponse({"project_path": key, "manifests": items})


@router.post("/sample-manifests")
async def create_sample_manifest(
    body: CreateBody, x_actor: str | None = Header(default=None),
) -> JSONResponse:
    actor = _actor(body.actor, x_actor)
    try:
        if body.origin == "import":
            raise sm.ManifestError("MANIFEST_ORIGIN_INVALID", "导入请用 /sample-manifests/import")
        key = await _project(body.project)
        out = await sm.create_manifest(get_job_store(), project_key=key, name=body.name,
                                       rows=body.rows if body.rows is not None else [],
                                       plexes=body.plexes, origin=body.origin, actor=actor, note=body.note)
    except sm.ManifestError as exc:
        return _fail(exc)
    await _trace(body.thread_id, "sample_manifest_create", actor,
                 {"manifest_id": out["manifest_id"], "version": out["version"], "origin": body.origin})
    return JSONResponse(out)


@router.get("/sample-manifests/{manifest_id}/versions/{version}")
async def get_sample_manifest_version(manifest_id: str, version: int) -> JSONResponse:
    try:
        v = await sm.get_version(get_job_store(), manifest_id, version)
    except sm.ManifestError as exc:
        return _fail(exc)
    return JSONResponse(v)


@router.post("/sample-manifests/{manifest_id}/versions")
async def create_sample_manifest_version(
    manifest_id: str, body: VersionBody, x_actor: str | None = Header(default=None),
) -> JSONResponse:
    actor = _actor(body.actor, x_actor)
    try:
        if body.origin == "import":
            raise sm.ManifestError("MANIFEST_ORIGIN_INVALID", "导入请用 /sample-manifests/import")
        out = await sm.create_version(get_job_store(), manifest_id, base_version=body.base_version,
                                      rows=body.rows, plexes=body.plexes, origin=body.origin,
                                      actor=actor, note=body.note)
    except sm.ManifestError as exc:
        return _fail(exc)
    if out["created"]:
        await _trace(body.thread_id, "sample_manifest_version", actor,
                     {"manifest_id": manifest_id, "version": out["version"], "origin": body.origin})
    return JSONResponse(out)


async def _check_thread_owns(thread_id: str | None, manifest_id: str, version: int) -> None:
    """A confirmation names the conversation it wakes: that conversation's workspace must be the
    manifest's project. A conversation with no recorded workspace has nothing to compare."""
    if not thread_id:
        return
    from topdown_agent.api.deps import get_thread_store

    ts = get_thread_store()
    await ts.initialize()
    rec = await ts.get_thread(thread_id)
    if rec is None or not rec.workspace_root:
        return
    project = (await sm.get_version(get_job_store(), manifest_id, version))["project_path"]
    if await _project(rec.workspace_root) != project:
        raise sm.ManifestError("MANIFEST_THREAD_MISMATCH", "该清单不属于此会话", status=403)


async def _resume_manifest_wait(thread_id: str | None, project_path: str | None = None) -> None:
    if not thread_id:
        return
    if project_path and await sm.pending_versions(get_job_store(), project_path):
        return
    from topdown_agent.agent import goal as goal_mode
    from topdown_agent.agent import goal_store

    try:
        resumed = await asyncio.to_thread(goal_store.resume_manifest_wait, thread_id)
    except goal_mode.GoalError:
        return
    if resumed is not None:
        from topdown_agent.agent import wake_delivery

        wake_delivery.kick(thread_id)


async def _decide(manifest_id: str, version: int, to: str, body: DecideBody,
                  x_actor: str | None) -> JSONResponse:
    actor = _actor(body.actor, x_actor)
    try:
        if to in (sm.CONFIRMED, sm.DISCARDED):
            await _check_thread_owns(body.thread_id, manifest_id, version)
        out = await sm.decide(get_job_store(), manifest_id, version, to=to, actor=actor)
    except sm.ManifestError as exc:
        return _fail(exc)
    await _trace(body.thread_id, f"sample_manifest_{to}", actor,
                 {"manifest_id": manifest_id, "version": version})
    if to in (sm.CONFIRMED, sm.DISCARDED) and body.thread_id:
        ver = await sm.get_version(get_job_store(), manifest_id, version)
        await _resume_manifest_wait(body.thread_id, ver["project_path"])
    if to == sm.CONFIRMED:
        await _wake_after_confirm(body.thread_id, manifest_id, version)
    return JSONResponse(out)


async def _wake_after_confirm(thread_id: str | None, manifest_id: str, version: int) -> None:
    """Start the agent again after the user confirmed the manifest's latest version (G26 M1), by the
    same route a finished run uses. An older version, no conversation, or no server to start a run
    in: nothing. Bookkeeping: never fails the confirmation."""
    from topdown_agent.agent import run_wake

    if not thread_id or not run_wake.available():
        return
    try:
        store = get_job_store()
        if version != await sm.latest_version(store, manifest_id):
            return
        rows = (await sm.get_version(store, manifest_id, version))["rows"]
        await run_wake.arm_samples_confirmed(
            thread_id=thread_id, manifest_id=manifest_id, version=version,
            n_samples=len(rows) if isinstance(rows, list) else 0)
    except Exception:  # noqa: BLE001
        logger.warning("sample manifest confirmation not announced", exc_info=True)


@router.post("/sample-manifests/{manifest_id}/versions/{version}/confirm")
async def confirm_sample_manifest_version(
    manifest_id: str, version: int, body: DecideBody | None = None,
    x_actor: str | None = Header(default=None),
) -> JSONResponse:
    return await _decide(manifest_id, version, sm.CONFIRMED, body or DecideBody(), x_actor)


@router.post("/sample-manifests/{manifest_id}/versions/{version}/discard")
async def discard_sample_manifest_version(
    manifest_id: str, version: int, body: DecideBody | None = None,
    x_actor: str | None = Header(default=None),
) -> JSONResponse:
    return await _decide(manifest_id, version, sm.DISCARDED, body or DecideBody(), x_actor)


@router.get("/sample-manifests/{manifest_id}/versions/{version}/export")
async def export_sample_manifest_version(
    manifest_id: str, version: int, format: str = Query("samples.tsv"),
) -> Response:
    try:
        if format not in sio.FORMATS:
            raise sm.ManifestError("SAMPLES_FORMAT_UNKNOWN", f"format must be one of {', '.join(sio.FORMATS)}")
        v = await sm.get_version(get_job_store(), manifest_id, version)
        if v["corrupt"]:
            raise sm.ManifestError("SAMPLES_REF_INVALID", "该版本的内容无法读取", status=409)
    except sm.ManifestError as exc:
        return _fail(exc)
    if format == "fragpipe":
        text = sio.export_fragpipe(v["rows"], v["project_path"])
        headers = {"X-Dropped-Fields": ",".join(sio.FRAGPIPE_DROPPED)}
        name = "fragpipe-files.fp-manifest"
    else:
        text = sio.export_samples_tsv(v["rows"], v["plexes"])
        headers, name = {}, "samples.tsv"
    headers["Content-Disposition"] = f'attachment; filename="{name}"'
    return PlainTextResponse(text, headers=headers)


@router.post("/sample-manifests/import")
async def import_sample_manifest(
    body: ImportBody, x_actor: str | None = Header(default=None),
) -> JSONResponse:
    """Parse a ``samples.tsv`` or FragPipe manifest. ``commit: false`` answers with the preview and
    every row's problems and writes nothing; ``commit: true`` stores it (a new manifest, or the
    next version of ``manifest_id``) only when there is no problem."""
    actor = _actor(body.actor, x_actor)
    try:
        key = await _project(body.project)
        if (body.text is None) == (body.content_b64 is None):
            raise sm.ManifestError("SAMPLES_PARSE", "给 text 或 content_b64 其中之一")
        if body.text is not None:
            text = body.text
        else:
            try:
                text = sio.decode_bytes(base64.b64decode(body.content_b64 or "", validate=True))
            except (binascii.Error, ValueError) as exc:
                raise sm.ManifestError("SAMPLES_DECODE", "content_b64 不是合法的 base64") from exc
        rows, plexes, fmt = sio.parse(text, body.format)
        if body.plexes is not None:
            plexes = body.plexes
        errors: list[dict] = []
        nrows: list[dict] = []
        chash = None
        try:
            nrows, plexes, chash = sm.prepare(rows, plexes, key)
        except sm.ManifestError as exc:
            errors = sio.to_file_lines(exc.errors, sio.data_lines(text, fmt))
        preview = {"format": fmt, "rows": nrows or rows, "plexes": plexes, "errors": errors,
                   "valid": not errors, "content_hash": chash}
        if not body.commit:
            return JSONResponse(preview)
        if errors:
            raise sm.ManifestError(errors[0]["code"], f"{len(errors)} 处问题，未写入；首条：{errors[0]['message']}",
                                   errors=errors)
        if body.manifest_id:
            if body.base_version is None:
                raise sm.ManifestError("MANIFEST_VERSION_CONFLICT", "写入新版本需要 base_version", status=400)
            out = await sm.create_version(get_job_store(), body.manifest_id, base_version=body.base_version,
                                          rows=rows, plexes=plexes, origin="import", actor=actor,
                                          note=body.note)
        else:
            out = await sm.create_manifest(get_job_store(), project_key=key, name=body.name or "",
                                           rows=rows, plexes=plexes, origin="import", actor=actor,
                                           note=body.note)
    except sm.ManifestError as exc:
        return _fail(exc)
    await _trace(body.thread_id, "sample_manifest_import", actor,
                 {"manifest_id": out["manifest_id"], "version": out["version"], "format": fmt})
    return JSONResponse({**preview, **out})
