"""/api/tools setup endpoints: catalog, async module/restricted acquisition, dir scan, tasks, profile, wizard state."""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from topdown_agent.api.tools_setup_adopt import (
    adopt_detected_restricted_tools,
    adopt_restricted_tool,
)
from topdown_agent.api.tools_setup_guided import onboarding_fields, resume_guided_task, start_guided_batch
from topdown_agent.common.atomic import StateFileWriteError, write_json_atomic
from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.launcher import installer, scan_dirs
from topdown_agent.launcher.generations import GenerationPointer, read_installed_modules
from topdown_agent.launcher.manifest import (
    ModuleSpec,
    ReleaseManifest,
    RestrictedToolSpec,
    resolve_module_closure,
)
from topdown_agent.launcher.paths import LauncherError, LauncherPaths
from topdown_agent.launcher.restricted_acquire import AcquireDeps
from topdown_agent.launcher.tool_scan import scan_directory_for_restricted_tools
from topdown_agent.runtime.tool_catalog_rows import load_setup_scenarios
from topdown_agent.runtime.tool_discovery_view import (
    ScenarioSpec,
    build_discovery_bundle,
    build_scenario_rows,
    evict_scan_dir,
    fallback_restricted_specs,
    manifest_for_scan,
    scan_all_configured_dirs,
    serialize_module,
    serialize_restricted,
    serialize_scan_report,
)
from topdown_agent.runtime.tool_tasks import (
    ModuleInstallWork,
    RestrictedAcquireWork,
    get_tool_task_manager,
    load_managed_release,
    resolve_backend_launcher_paths,
    run_module_install_worker,
    run_restricted_acquire_worker,
)
from topdown_agent.service import tool_discovery, tool_supply

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/tools", tags=["tools"])

SETUP_STATE_FILENAME = "setup-state.json"
SETUP_STATE_SCHEMA = 1
_SCAN_MIN_DEPTH = 1
_SCAN_MAX_DEPTH = 6
_SCAN_MIN_ENTRIES = 1
_SCAN_MAX_ENTRIES = 5000
_SCAN_TIMEOUT_S = 10.0
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")

_SCENARIO_DEFS: tuple[ScenarioSpec, ...] = load_setup_scenarios()


def _detect_suite_labels() -> dict[str, str]:
    """External suite display labels declared under ``packs/_detect/*.yml``."""
    return {p.id: p.label for p in tool_discovery.detect_probes() if p.label}


class _ApiError(Exception):
    """Structured HTTP error returned directly by setup endpoints."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        *,
        next_step: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.payload: dict[str, Any] = {"ok": False, "error_code": error_code, "message": message}
        if next_step is not None:
            self.payload["next_step"] = next_step
        if extra:
            self.payload.update(extra)


def _spec_api_error(
    status_code: int,
    error_code: str,
    message: str,
    spec: RestrictedToolSpec,
    *,
    next_step: str | None = None,
    extra: dict[str, Any] | None = None,
) -> _ApiError:
    merged: dict[str, Any] = {"official_url": spec.official_url, "license_url": spec.license_url}
    if extra:
        merged.update(extra)
    return _ApiError(status_code, error_code, message, next_step=next_step, extra=merged)


class ModuleInstallBody(BaseModel):
    modules: list[str]
    accepted_vendor_licenses: list[str] = Field(default_factory=list)
    mirror: str | None = None
    offline: str | None = None


class RestrictedAcquireBody(BaseModel):
    mode: Literal["direct_license", "url", "local_path"]
    accepted_licenses: bool = False
    accepted_vendor_licenses: list[str] = Field(default_factory=list)
    url: str | None = None
    path: str | None = None
    link: bool = False
    mirror: str | None = None
    offline: str | None = None


class ScanDirBody(BaseModel):
    path: str | None = None
    max_depth: int = 4
    max_entries: int = _SCAN_MAX_ENTRIES


class CustomScanDirBody(BaseModel):
    path: str


class SetupStateBody(BaseModel):
    wizard_completed: bool


@dataclass(frozen=True)
class _ValidatedAcquirePlan:
    paths: LauncherPaths
    spec: RestrictedToolSpec
    body: RestrictedAcquireBody


# Overridable hooks for deterministic offline tests.
def _default_resolver() -> Any:
    return AcquireDeps().resolver


def _default_http_opener() -> Any:
    return AcquireDeps().http_opener


def _default_urlopen() -> Callable[[str, float], Any]:
    return installer.InstallerDeps().urlopen_fn


def _service() -> Any | None:
    from topdown_agent.api.deps import get_job_manager

    try:
        return get_job_manager()._service  # type: ignore[attr-defined]  # reason: matches tools_meta._service
    except RuntimeError:
        return None


def _require_managed_release(paths: LauncherPaths) -> tuple[GenerationPointer, ReleaseManifest]:
    loaded = load_managed_release(paths)
    if loaded is None:
        raise _ApiError(
            503,
            "MANAGED_INSTALL_UNAVAILABLE",
            "Managed Linux tool installation is not available in this runtime environment.",
            next_step="Install MSRyzen via the Linux launcher or configure tool paths manually in Settings.",
        )
    return loaded


def _read_wizard_completed(state_dir: Path) -> bool:
    path = state_dir / SETUP_STATE_FILENAME
    try:
        raw = read_json(path, missing_ok=True, expected_type=dict)
    except StateFileCorrupt as exc:
        logger.warning("ignoring corrupt setup state %s: %s", path, exc.detail)
        return False
    return bool(raw.get("wizard_completed", False)) if raw is not None else False


def _write_wizard_completed(state_dir: Path, completed: bool) -> bool:
    target = state_dir / SETUP_STATE_FILENAME
    write_json_atomic(target, {"schema": SETUP_STATE_SCHEMA, "wizard_completed": bool(completed)})
    return bool(completed)


def _build_catalog_sync() -> dict[str, Any]:
    paths = resolve_backend_launcher_paths()
    wizard_completed = _read_wizard_completed(paths.state_dir)
    loaded = load_managed_release(paths)
    svc = _service()
    if loaded is None:
        restricted_specs = fallback_restricted_specs()
        bundle = build_discovery_bundle(paths, restricted_specs, {}, svc)
        return {
            "managed_install_available": False,
            "product_version": None,
            "wizard_completed": wizard_completed,
            "discovery": bundle.discovery,
            "suite_labels": _detect_suite_labels(),
            "scenarios": build_scenario_rows(_SCENARIO_DEFS, {}, restricted_specs, {}, bundle.all_ready_ids),
            "modules": [],
            "restricted": [
                serialize_restricted(paths, s, bundle.discovery["restricted_candidates"])
                for _, s in sorted(restricted_specs.items())
            ],
        }
    _, manifest = loaded
    installed = read_installed_modules(paths.data_dir)
    bundle = build_discovery_bundle(paths, manifest.restricted, installed, svc)
    module_rows: list[dict[str, Any]] = []
    module_states: dict[str, tuple[bool, bool]] = {}
    for mod_name, spec in sorted(manifest.modules.items()):
        row, is_inst, satisfied = serialize_module(paths, spec, installed, bundle.host_ready_ids)
        module_rows.append(row)
        module_states[mod_name] = (is_inst, satisfied)
    return {
        "managed_install_available": True,
        "product_version": manifest.product_version,
        "wizard_completed": wizard_completed,
        "discovery": bundle.discovery,
        "suite_labels": _detect_suite_labels(),
        "scenarios": build_scenario_rows(
            _SCENARIO_DEFS, manifest.modules, manifest.restricted, module_states, bundle.all_ready_ids,
        ),
        "modules": module_rows,
        "restricted": [
            serialize_restricted(paths, s, bundle.discovery["restricted_candidates"])
            for _, s in sorted(manifest.restricted.items())
        ],
    }


def _check_vendor_licenses(closure: Sequence[ModuleSpec], accepted_vendor_licenses: Sequence[str]) -> None:
    accepted = {item.strip().lower() for item in accepted_vendor_licenses if item.strip()}
    required = list(dict.fromkeys(v for mod in closure for v in mod.vendor_licenses))
    missing = [v for v in required if v.lower() not in accepted]
    if missing:
        raise _ApiError(
            422,
            "VENDOR_LICENSES_NOT_ACCEPTED",
            f"Vendor licenses must be explicitly accepted before installing: {', '.join(missing)}",
            next_step="Review and accept all required vendor licenses, then retry.",
            extra={"missing_vendor_licenses": missing},
        )


def _prepare_module_install(body: ModuleInstallBody) -> tuple[LauncherPaths, tuple[str, ...]]:
    paths = resolve_backend_launcher_paths()
    _, manifest = _require_managed_release(paths)
    if not body.modules:
        raise _ApiError(422, "EMPTY_MODULES", "At least one module name is required.")
    if body.mirror and body.offline:
        raise _ApiError(422, "INVALID_INSTALL_SOURCE", "Cannot specify both mirror and offline.")
    try:
        closure = resolve_module_closure(manifest, body.modules)
    except LauncherError as exc:
        raise _ApiError(422, "UNKNOWN_MODULE", str(exc)) from exc
    _check_vendor_licenses(closure, body.accepted_vendor_licenses)
    return paths, tuple(mod.name for mod in closure)


def _validate_mode_matches_spec(spec: RestrictedToolSpec, mode: str) -> None:
    expected = {"direct_license": "direct_license", "url": "url_or_import"}
    required_acquire = expected.get(mode)
    if required_acquire is not None and spec.acquire != required_acquire:
        raise _spec_api_error(
            422,
            "UNSUPPORTED_ACQUIRE_MODE",
            f"Tool {spec.name!r} uses acquire={spec.acquire!r}, not mode={mode!r}.",
            spec,
        )


def _validate_local_path_input(value: str | None, *, spec: RestrictedToolSpec | None = None) -> str:
    if not isinstance(value, str) or _CTRL_CHAR_RE.search(value) or not value.strip():
        msg = "Path must be a non-empty string without control characters or NUL bytes."
        if spec is not None:
            raise _spec_api_error(422, "INVALID_PATH", msg, spec)
        raise _ApiError(422, "INVALID_PATH", msg)
    return value.strip()


def _validate_license_body(spec: RestrictedToolSpec, body: RestrictedAcquireBody) -> None:
    if not body.accepted_licenses:
        raise _spec_api_error(
            422,
            "LICENSE_NOT_ACCEPTED",
            f"Explicit license acceptance is required for {spec.name}.",
            spec,
            next_step=f"Review {spec.license_url} and accept the license to proceed.",
        )
    if body.mode == "url" and not (body.url or "").strip():
        raise _ApiError(422, "INVALID_URL", "Download URL is required for mode='url'.")
    if body.mode == "local_path":
        _validate_local_path_input(body.path, spec=spec)


def _validate_acquire_request(name: str, body: RestrictedAcquireBody) -> _ValidatedAcquirePlan:
    paths = resolve_backend_launcher_paths()
    _, manifest = _require_managed_release(paths)
    spec = manifest.restricted.get(name)
    if spec is None:
        raise _ApiError(404, "UNKNOWN_TOOL", f"Unknown restricted tool {name!r}.")
    _validate_mode_matches_spec(spec, body.mode)
    if body.mirror and body.offline:
        raise _ApiError(422, "INVALID_INSTALL_SOURCE", "Cannot specify both mirror and offline.")
    _validate_license_body(spec, body)
    if spec.requires:
        closure = resolve_module_closure(manifest, spec.requires)
        _check_vendor_licenses(closure, body.accepted_vendor_licenses)
    return _ValidatedAcquirePlan(paths=paths, spec=spec, body=body)


def _scan_dir_sync(body: ScanDirBody) -> dict[str, Any]:
    paths = resolve_backend_launcher_paths()
    manifest = manifest_for_scan(paths)
    max_depth = max(_SCAN_MIN_DEPTH, min(_SCAN_MAX_DEPTH, body.max_depth))
    max_entries = max(_SCAN_MIN_ENTRIES, min(_SCAN_MAX_ENTRIES, body.max_entries))
    if body.path is None:
        return scan_all_configured_dirs(
            paths, manifest, max_depth=max_depth, max_entries=max_entries, timeout_s=_SCAN_TIMEOUT_S,
        )
    clean_path = _validate_local_path_input(body.path)
    try:
        report = scan_directory_for_restricted_tools(
            Path(clean_path), manifest, max_depth=max_depth, max_entries=max_entries, timeout_s=_SCAN_TIMEOUT_S,
        )
    except LauncherError as exc:
        raise _ApiError(400, "INVALID_SCAN_PATH", str(exc)) from exc
    return serialize_scan_report(paths, report)


def _get_scan_dirs_sync() -> dict[str, list[str]]:
    paths = resolve_backend_launcher_paths()
    return {
        "default_dirs": scan_dirs.default_linux_scan_dirs(),
        "custom_dirs": scan_dirs.read_custom_scan_dirs(paths.state_dir),
    }


def _add_scan_dir_sync(raw_path: str) -> dict[str, Any]:
    paths = resolve_backend_launcher_paths()
    try:
        normalized = scan_dirs.validate_custom_scan_dir(raw_path, require_existing=True)
        custom = scan_dirs.add_custom_scan_dir(paths.state_dir, normalized)
    except LauncherError as exc:
        raise _ApiError(422, "INVALID_SCAN_DIR", str(exc)) from exc
    tool_supply.trigger_detect()
    manifest = manifest_for_scan(paths)
    try:
        report = scan_directory_for_restricted_tools(
            Path(normalized), manifest, max_depth=4, max_entries=_SCAN_MAX_ENTRIES, timeout_s=_SCAN_TIMEOUT_S,
        )
    except LauncherError as exc:
        raise _ApiError(422, "INVALID_SCAN_DIR", str(exc)) from exc
    return {
        "default_dirs": scan_dirs.default_linux_scan_dirs(),
        "custom_dirs": custom,
        "scan": serialize_scan_report(paths, report),
    }


def _remove_scan_dir_sync(raw_path: str) -> dict[str, list[str]]:
    paths = resolve_backend_launcher_paths()
    try:
        custom = scan_dirs.remove_custom_scan_dir(paths.state_dir, raw_path)
    except LauncherError as exc:
        raise _ApiError(422, "INVALID_SCAN_DIR", str(exc)) from exc
    evict_scan_dir(raw_path)
    tool_supply.trigger_detect()
    return {"default_dirs": scan_dirs.default_linux_scan_dirs(), "custom_dirs": custom}


def _read_setup_state_sync() -> dict[str, bool]:
    return {"wizard_completed": _read_wizard_completed(resolve_backend_launcher_paths().state_dir)}


def _write_setup_state_sync(completed: bool) -> dict[str, bool]:
    try:
        saved = _write_wizard_completed(resolve_backend_launcher_paths().state_dir, completed)
    except StateFileWriteError as exc:
        raise _ApiError(500, "SETUP_STATE_WRITE_ERROR", str(exc)) from exc
    return {"wizard_completed": saved}


# ── HTTP Routes ──────────────────────────────────────────────────────────────


async def get_tools_catalog() -> dict[str, Any]:
    """Return managed runtime status, scenarios, modules, restricted tools and tasks waiting for the user."""
    return {**await asyncio.to_thread(_build_catalog_sync), **await onboarding_fields()}


async def install_modules(body: ModuleInstallBody) -> JSONResponse:
    """Validate licenses and submit an asynchronous module installation task."""
    try:
        paths, targets = await asyncio.to_thread(_prepare_module_install, body)
    except _ApiError as exc:
        return JSONResponse(status_code=exc.status_code, content=exc.payload)
    svc = _service()
    work = ModuleInstallWork(
        paths=paths, targets=targets, mirror=body.mirror, offline=body.offline, urlopen_fn=_default_urlopen(),
    )
    snap = get_tool_task_manager().submit(
        "module_install",
        targets,
        lambda ctx: run_module_install_worker(work, svc, ctx),
        message=f"Queued installation of {', '.join(targets)}",
    )
    return JSONResponse(status_code=202, content=snap.to_dict())


async def acquire_restricted_tool(name: str, body: RestrictedAcquireBody) -> JSONResponse:
    """Start an async restricted tool acquisition task."""
    try:
        plan = await asyncio.to_thread(_validate_acquire_request, name, body)
    except _ApiError as exc:
        return JSONResponse(status_code=exc.status_code, content=exc.payload)
    svc = _service()
    work = RestrictedAcquireWork(
        paths=plan.paths,
        spec=plan.spec,
        mode=body.mode,
        url=body.url,
        path=body.path,
        link=body.link,
        mirror=body.mirror,
        offline=body.offline,
        resolver=_default_resolver(),
        http_opener=_default_http_opener(),
    )
    snap = get_tool_task_manager().submit(
        "restricted_acquire",
        (name,),
        lambda ctx: run_restricted_acquire_worker(work, svc, ctx),
        message=f"Queued acquisition of {name}",
    )
    return JSONResponse(status_code=202, content=snap.to_dict())


async def scan_directory(body: ScanDirBody) -> JSONResponse:
    """Scan a local directory (or all default + custom dirs when omitted) read-only."""
    try:
        payload = await asyncio.to_thread(_scan_dir_sync, body)
    except _ApiError as exc:
        return JSONResponse(status_code=exc.status_code, content=exc.payload)
    return JSONResponse(status_code=200, content=payload)


async def get_scan_dirs() -> dict[str, list[str]]:
    """Return default Linux scan roots and persisted user custom scan directories."""
    return await asyncio.to_thread(_get_scan_dirs_sync)


async def add_scan_dir(body: CustomScanDirBody) -> JSONResponse:
    """Validate and persist a custom scan directory, trigger async refresh, and scan it."""
    try:
        payload = await asyncio.to_thread(_add_scan_dir_sync, body.path)
    except _ApiError as exc:
        return JSONResponse(status_code=exc.status_code, content=exc.payload)
    return JSONResponse(status_code=200, content=payload)


async def delete_scan_dir(path: str) -> JSONResponse:
    """Remove a persisted custom scan directory and trigger an asynchronous refresh."""
    try:
        payload = await asyncio.to_thread(_remove_scan_dir_sync, path)
    except _ApiError as exc:
        return JSONResponse(status_code=exc.status_code, content=exc.payload)
    return JSONResponse(status_code=200, content=payload)


async def refresh_discovery() -> JSONResponse:
    """Trigger an asynchronous background tool discovery refresh immediately."""
    status = await asyncio.to_thread(tool_supply.trigger_detect)
    return JSONResponse(status_code=202, content={"status": status})


async def list_tool_tasks() -> dict[str, Any]:
    """List active and recently finished tool setup tasks."""
    return {"tasks": [snap.to_dict() for snap in await get_tool_task_manager().list_tasks_async()]}


async def get_tool_task(task_id: str) -> dict[str, Any]:
    """Fetch status and live progress for a single tool setup task."""
    snap = await get_tool_task_manager().get_async(task_id)
    if snap is None:
        raise HTTPException(404, f"unknown tool task {task_id!r}")
    return snap.to_dict()


async def cancel_tool_task(task_id: str) -> dict[str, Any]:
    """Request cooperative cancellation of a running or queued tool setup task."""
    snap = await get_tool_task_manager().cancel_async(task_id)
    if snap is None:
        raise HTTPException(404, f"unknown tool task {task_id!r}")
    return snap.to_dict()


async def get_setup_state() -> dict[str, bool]:
    """Read whether the initial tool setup wizard has been completed or dismissed."""
    return await asyncio.to_thread(_read_setup_state_sync)


async def put_setup_state(body: SetupStateBody) -> JSONResponse:
    """Atomically persist the initial tool setup wizard completion state."""
    try:
        payload = await asyncio.to_thread(_write_setup_state_sync, body.wizard_completed)
    except _ApiError as exc:
        return JSONResponse(status_code=exc.status_code, content=exc.payload)
    return JSONResponse(status_code=200, content=payload)


router.add_api_route("/catalog", get_tools_catalog, methods=["GET"])
router.add_api_route("/modules/install", install_modules, methods=["POST"], status_code=202)
router.add_api_route("/restricted/adopt-detected", adopt_detected_restricted_tools, methods=["POST"])
router.add_api_route("/restricted/{name}/adopt", adopt_restricted_tool, methods=["POST"])
router.add_api_route("/restricted/{name}/acquire", acquire_restricted_tool, methods=["POST"])
router.add_api_route("/scan-dir", scan_directory, methods=["POST"])
router.add_api_route("/scan-dirs", get_scan_dirs, methods=["GET"])
router.add_api_route("/scan-dirs", add_scan_dir, methods=["POST"])
router.add_api_route("/scan-dirs", delete_scan_dir, methods=["DELETE"])
router.add_api_route("/discovery/refresh", refresh_discovery, methods=["POST"], status_code=202)
router.add_api_route("/tasks", list_tool_tasks, methods=["GET"])
router.add_api_route("/tasks/{task_id}", get_tool_task, methods=["GET"])
router.add_api_route("/tasks/{task_id}/cancel", cancel_tool_task, methods=["POST"])
router.add_api_route("/tasks/{task_id}/resume", resume_guided_task, methods=["POST"], status_code=202)
router.add_api_route("/guided/batch", start_guided_batch, methods=["POST"], status_code=202)
router.add_api_route("/setup-state", get_setup_state, methods=["GET"])
router.add_api_route("/setup-state", put_setup_state, methods=["PUT"])
