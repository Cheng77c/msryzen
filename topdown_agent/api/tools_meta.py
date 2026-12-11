"""/api/tools: the tool list, per-tool settings and supply, user tool packs; also artifact types and tool trust."""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from topdown_agent.path_bounds import is_within
from topdown_agent.service.service import config_note, config_warnings
from topdown_agent.service import (
    artifact_types, registry, sac, sandbox, tool_catalog, tool_discovery, tool_settings, tool_status,
    tool_supply, toolpacks, trust, user_packs,
)

router = APIRouter(prefix="/api/tools", tags=["tools"])
types_router = APIRouter(prefix="/api", tags=["tools"])
# Its own prefix: under /api/tools a tool named `installed` would collide.
trust_router = APIRouter(prefix="/api/tool-trust", tags=["tools"])


class EnabledBody(BaseModel):
    enabled: bool


class InspectBody(BaseModel):
    path: str


class PathBody(BaseModel):
    path: str


class LicenseBody(BaseModel):
    confirmed: bool
    expires: str | None = None


class RegisterBody(BaseModel):
    path: str
    smoke: bool = False


async def _workspace_for(thread_id: str | None) -> str | None:
    if not thread_id:
        return None
    from topdown_agent.api.deps import get_thread_store
    store = get_thread_store()
    await store.initialize()
    record = await store.get_thread(thread_id)
    return record.workspace_root if record is not None else None


def _service() -> Any | None:
    from topdown_agent.api.deps import get_job_manager
    try:
        return get_job_manager()._service  # type: ignore[attr-defined]
    except RuntimeError:  # no JobManager wired (bare API process)
        return None


def _pack_locator() -> registry.Locator:
    return tool_status.pack_locator(_service())


def _locator() -> registry.Locator:
    try:
        return tool_status.locator(_service())
    except tool_status.ToolStatusError as exc:
        raise HTTPException(503, f"tool availability is not ready: {exc}") from exc


# Tool management (design §2.4). The /packs routes are registered before
# /{name}: a path parameter route registered first would claim them.

@router.post("/packs/inspect")
async def inspect_pack(body: InspectBody) -> dict[str, Any]:
    """Check a local folder as a tool pack. Read-only: nothing is copied or registered."""
    found = await asyncio.to_thread(user_packs.inspect, body.path, _pack_locator())
    return found.report


@router.post("/packs", status_code=201)
async def register_pack(body: RegisterBody) -> JSONResponse:
    """Inspect, optionally run the example, then copy the folder in as a user pack."""
    reg = await user_packs.register(body.path, _pack_locator(), run_example=body.smoke,
                                    service=_service() if body.smoke else None)
    if reg.outcome == "invalid":
        return JSONResponse({"errors": reg.inspection.report["errors"]}, status_code=400)
    if reg.outcome == "conflict":
        return JSONResponse({"errors": [reg.inspection.conflict]}, status_code=409)
    if reg.outcome == "smoke_failed":
        return JSONResponse({"smoke": reg.smoke}, status_code=422)
    return JSONResponse({"tool": reg.tool, "smoke": reg.smoke}, status_code=201)


@router.delete("/packs/{name}", status_code=204)
async def delete_pack(name: str, origin: str | None = None, path: str | None = None) -> Response:
    """Delete a user pack; a built-in tool can only be switched off.

    ``origin`` is the row the caller is deleting, as `/api/tools` reported it.
    Deleting by name alone cannot tell a registered pack from a workspace draft
    that shares its name, and the draft's row is the one the user was looking
    at when they pressed delete (B5). A workspace pack belongs to one thread's
    workspace and is not this endpoint's to remove.
    """
    if origin == "workspace":
        raise HTTPException(400, "项目里的工具包不在设置的删除范围")
    view = await asyncio.to_thread(registry.view, None)
    spec = view.tools.get(name) or view.disabled.get(name)
    inv_root = view.invalid_roots.get(name)
    target_dir: Path | None = None
    if path is not None:
        spec_dir = toolpacks.pack_suite_dir(spec) if spec is not None and spec.origin == "user" else None
        recorded = {p for p in (inv_root, str(spec_dir) if spec_dir else None) if p}
        if path not in recorded:
            raise HTTPException(404, f"unknown tool pack {name!r}")
        target_dir = Path(path)
    elif name in view.invalid and inv_root:
        target_dir = Path(inv_root)
    elif spec is not None:
        if spec.origin != "user":
            raise HTTPException(400, "内置工具只能停用，不能删除")
        target_dir = toolpacks.pack_suite_dir(spec)
    else:
        raise HTTPException(404, f"unknown tool pack {name!r}")
    try:
        await asyncio.to_thread(user_packs.remove, name, target_dir=target_dir)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, f"unknown tool pack {name!r}") from exc
    return Response(status_code=204)


def _invalid_packs(view: registry.RegistryView) -> list[dict[str, str]]:
    """The packs that failed to load, each with where it actually sits.

    The origin used to be guessed from "is there a user pack directory by this
    name", which is exactly backwards for the case that matters: a workspace
    draft refused BECAUSE a registered pack already owns its name always had
    one. Settings then offered a delete button that removed the registered pack
    (B5). The loader records the directory it refused; this reads it.
    """
    user_root = tool_settings.user_packs_dir()
    rows = []
    for name, reason in sorted(view.invalid.items()):
        root = view.invalid_roots.get(name) or ""
        rows.append({
            "name": name, "reason": reason, "path": root,
            "origin": "user" if root and is_within(user_root, Path(root)) else "workspace",
        })
    return rows


@router.get("")
async def list_tools(thread_id: str | None = None) -> dict[str, Any]:
    """Every tool this thread can see — switched off ones too — whether it can run here, and why not."""
    workspace = await _workspace_for(thread_id)
    view = await asyncio.to_thread(registry.view, workspace)
    # The revision first: a detection landing while the rows are computed can only leave
    # newer rows under an older revision (the page refetches), never old rows under a new
    # one (the page would think it is current for good).
    rev = await asyncio.to_thread(tool_status.revision, view, _service())
    tools = await asyncio.to_thread(tool_catalog.describe_view, view, _locator())
    invalid = await asyncio.to_thread(_invalid_packs, view)
    warnings = await asyncio.to_thread(_settings_warnings)
    cfg_warnings = await asyncio.to_thread(config_warnings)
    for row in tools:       # a tool the broken file spoke about now runs on other settings
        note = config_note(row.get("name"), cfg_warnings)
        if note:
            row["config_note"] = note
    return {"rev": rev, "tools": tools, "invalid": invalid, "warnings": warnings,
            "config_warnings": cfg_warnings}


# S13 tool supply: detection, the user's own path, the license acknowledgement.
# Registered before /{name} routes; `redetect` is POST-only so it cannot collide.

def _settings_warnings() -> list[str]:
    """Why the settings file is being ignored (damaged), as sentences; [] when it is fine."""
    why = tool_settings.problem()
    if why:
        _log_once(why)
    return [why] if why else []


_logged: set[str] = set()


def _log_once(message: str) -> None:
    if message not in _logged:
        _logged.add(message)
        logging.getLogger(__name__).warning("%s", message)


async def _write_setting(fn: Any, *args: Any) -> Any:
    """A settings change; a settings file that cannot be read is a refusal (409), not a crash."""
    try:
        return await asyncio.to_thread(fn, *args)
    except tool_settings.SettingsUnreadable as exc:
        raise HTTPException(409, str(exc)) from exc


async def _supply_target(name: str, thread_id: str | None = None):
    """The tool a supply setting is about. A pack the user or a project added counts: the
    path is stored by name, the program it names is that pack's own."""
    workspace = await _workspace_for(thread_id)
    view = await asyncio.to_thread(registry.view, workspace)
    spec = view.tools.get(name) or view.disabled.get(name)
    if spec is None:
        raise HTTPException(404, f"unknown tool {name!r}")
    return spec


async def _supply_answer(spec: Any) -> dict[str, Any]:
    svc = _service()
    sup = await asyncio.to_thread(svc.supply, spec) if svc is not None else None
    view = await asyncio.to_thread(registry.view, None)
    rev = await asyncio.to_thread(tool_status.revision, view, svc)
    return {"name": spec.name, "rev": rev, "warnings": await asyncio.to_thread(_settings_warnings),
            "source": sup.state if sup else None, "reason": sup.reason if sup else None,
            "reason_code": sup.reason_code if sup else None,
            "path": sup.binary if sup else None, "version": sup.version if sup else None,
            "version_source": sup.version_source if sup else None}


@router.post("/redetect")
async def redetect_tools() -> dict[str, Any]:
    """Scan this machine again now (same time limit as the startup scan); no restart needed.

    Runs already started keep the plan they were frozen with; the next status,
    preflight and agent turn see the new answer.
    """
    svc = _service()
    if svc is not None and callable(getattr(svc, "reload_config", None)):
        await asyncio.to_thread(svc.reload_config)
    snap = await asyncio.to_thread(tool_supply.detect)
    view = await asyncio.to_thread(registry.view, None)
    rev = await asyncio.to_thread(tool_status.revision, view, svc)
    # External API `complete` reports whether the scan finished without error (including
    # limit-stopped partial scans), whereas `snap.complete` tracks full inventory completeness.
    return {"rev": rev, "complete": snap.complete or snap.partial, "partial": snap.partial,
            "seconds": snap.seconds, "found": len(snap.candidates),
            "warnings": await asyncio.to_thread(_settings_warnings)}


def _runtime_environment() -> dict[str, str]:
    """Backend-owned platform and execution profile facts consumed by settings UI copy."""
    plat = "windows" if sys.platform == "win32" else "darwin" if sys.platform == "darwin" else "linux"
    return {"platform": plat, "sandbox_profile": sandbox.profile()}


@router.get("/supply/state")
async def supply_state() -> dict[str, Any]:
    return {**await asyncio.to_thread(tool_supply.summary),
            **_runtime_environment(),
            "warnings": await asyncio.to_thread(_settings_warnings)}


def _preflight_tool_path(spec: Any, raw: str) -> tuple[str | None, str | None]:
    """Run pure path basics and SAC preflight before validate_path_result executes probe.version."""
    kid = tool_supply.known_id(spec.name)
    real, err = tool_discovery.check_path_basics(spec, raw, tool_supply._filenames(spec, kid))
    if err is not None or real is None:
        return "INVALID_PATH", err
    sac.preflight_import([real], label=spec.name)
    return None, None


@router.put("/{name}/path")
async def set_tool_path(name: str, body: PathBody,
                        thread_id: str | None = None) -> Any:
    """Point a tool at a program the user installed. Checked first; refused paths are not saved."""
    spec = await _supply_target(name, thread_id)
    try:
        pre_code, pre_msg = await asyncio.to_thread(_preflight_tool_path, spec, body.path)
    except sac.SacPreflightError as exc:
        return JSONResponse(
            {"detail": str(exc), "error_code": exc.error_code, "next_step": exc.next_step},
            status_code=422,
        )
    if pre_code is not None:
        return JSONResponse({"detail": pre_msg, "error_code": pre_code}, status_code=422)
    svc = _service()
    cfg = svc.config.binaries.get(name) if svc is not None else None
    runtimes = svc._runtimes() if svc is not None else None
    res = await asyncio.to_thread(tool_supply.validate_path_result, spec, body.path, cfg,
                                  runtimes=runtimes)
    if not res.ok or res.path is None:
        return JSONResponse({"detail": res.message, "error_code": res.error_code}, status_code=422)
    await _write_setting(tool_settings.set_path, name, res.path)
    return await _supply_answer(spec)


@router.delete("/{name}/path")
async def clear_tool_path(name: str, thread_id: str | None = None) -> dict[str, Any]:
    spec = await _supply_target(name, thread_id)
    await _write_setting(tool_settings.set_path, name, None)
    return await _supply_answer(spec)


@router.put("/{name}/license")
async def set_tool_license(name: str, body: LicenseBody,
                           thread_id: str | None = None) -> dict[str, Any]:
    """Record that the customer holds a valid license for a license-bound tool (FR-BYO-1)."""
    spec = await _supply_target(name, thread_id)
    if name not in tool_supply.LICENSED:
        raise HTTPException(400, "该工具不需要许可证确认")
    await _write_setting(tool_settings.set_license, name, body.confirmed, body.expires)
    return await _supply_answer(spec)


def _serialize_escape_hatches(spec: Any) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for hatch in getattr(spec, "escape_hatches", ()):
        entry = {"param": hatch.param, "style": hatch.style}
        if hatch.program:
            entry["program"] = hatch.program
        out.append(entry)
    return out


async def check_tool_passthrough(
    name: str,
    param: str,
    value: str = "",
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Read-only validation of an escape-hatch value against protected options."""
    from topdown_agent.runtime import extra_keys

    spec = await _supply_target(name, thread_id)
    errs, warns = await asyncio.to_thread(
        extra_keys.preflight_hatches, spec, {param: value},
    )
    return {
        "valid": not errs,
        "errors": [
            {"field": e["field"], "message": e["message"], "code": str(e.get("code") or "")}
            for e in errs
        ],
        "warnings": [
            {"field": w["field"], "message": w["message"], "code": str(w.get("code") or "")}
            for w in warns
        ],
    }


router.add_api_route("/{name}/check-passthrough", check_tool_passthrough, methods=["GET"])


@router.get("/{name}")
async def get_tool(name: str, thread_id: str | None = None) -> dict[str, Any]:
    """One tool with its full parameter schema (a switched-off tool too: its canvas nodes remain)."""
    workspace = await _workspace_for(thread_id)
    view = await asyncio.to_thread(registry.view, workspace)
    spec = view.tools.get(name) or view.disabled.get(name)
    if spec is None:
        raise HTTPException(404, f"unknown tool {name!r}")
    enabled = name in view.tools
    detail = await asyncio.to_thread(tool_catalog.detail, spec, _locator(), enabled=enabled)
    return {**detail, "enabled": enabled, "escape_hatches": _serialize_escape_hatches(spec)}


@router.put("/{name}/enabled")
async def set_tool_enabled(name: str, body: EnabledBody,
                           thread_id: str | None = None) -> dict[str, Any]:
    """Switch a global tool on or off for every thread, the palette, the agent and execution."""
    workspace = await _workspace_for(thread_id)
    view = await asyncio.to_thread(registry.view, workspace)
    spec = view.tools.get(name) or view.disabled.get(name)
    if spec is None:
        raise HTTPException(404, f"unknown tool {name!r}")
    if spec.origin == "workspace":
        raise HTTPException(400, "项目里的工具不在全局管理范围")
    await _write_setting(tool_settings.set_enabled, name, body.enabled)
    view = await asyncio.to_thread(registry.view, workspace)
    rev = await asyncio.to_thread(tool_status.revision, view, _service())
    return {"name": name, "enabled": body.enabled, "rev": rev}


@types_router.get("/artifact-types")
async def list_artifact_types() -> dict[str, Any]:
    table = await asyncio.to_thread(artifact_types.load)
    return {"types": [
        {"id": t.id, "parent": t.parent, "extensions": list(t.extensions),
         "description": t.description}
        for t in table.values()
    ]}


# ── installed programs and their confirmations (design §5, §5.1) ─────────
#
# The ONLY writers of confirmation records. The settings page calls these on a
# person's click; no agent tool does, and the records' default home sits under
# the tool registry, which the agent's file tools are refused. That guards the
# controlled tool APIs and declarative packs — not code the user already let
# run, which has the user's full rights (design §1). The page says so.

class ProgramBody(BaseModel):
    path: str
    label: str | None = None


def _programs() -> dict[str, Any]:
    return {
        "candidates": tool_discovery.candidates(),
        "records": trust.list_records(),
        **_runtime_environment(),
    }


@trust_router.get("/programs")
async def list_programs() -> dict[str, Any]:
    """Known MS programs found on this machine (read-only, nothing is run) and every confirmation."""
    return await asyncio.to_thread(_programs)


@trust_router.post("/programs/confirm")
async def confirm_program(body: ProgramBody) -> dict[str, Any]:
    """Confirm the program at `path` as it is now: its identity is bound to the record."""
    try:
        record = await asyncio.to_thread(trust.confirm, body.path, label=body.label)
    except trust.TrustError as exc:
        raise HTTPException(400, str(exc)) from exc
    state, _ = await asyncio.to_thread(trust.program_state, record.path)
    return {"record": {**record.__dict__, "state": state}}


@trust_router.post("/programs/revoke")
async def revoke_program(body: ProgramBody) -> dict[str, Any]:
    try:
        record = await asyncio.to_thread(trust.revoke, body.path)
    except trust.TrustError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"record": {**record.__dict__, "state": trust.REVOKED}}
