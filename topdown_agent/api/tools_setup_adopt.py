"""/api/tools restricted host-adopt and batch Nesvilab verification-code endpoints."""
from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from topdown_agent.launcher import academic_profile
from topdown_agent.launcher.academic_profile import AcademicProfile
from topdown_agent.launcher.manifest import RestrictedToolSpec
from topdown_agent.launcher.paths import LauncherError, LauncherPaths
from topdown_agent.launcher.restricted_acquire import (
    AcquireDeps,
    AcquireError,
    request_nesvilab_verification,
)
from topdown_agent.launcher.tool_import_link import is_archive_file
from topdown_agent.path_bounds import is_within
from topdown_agent.runtime.tool_discovery_view import (
    cached_sha256,
    collect_restricted_candidates,
    manifest_for_scan,
)
from topdown_agent.runtime.tool_tasks import (
    load_managed_release,
    reload_managed_config_nonblocking,
    resolve_backend_launcher_paths,
)
from topdown_agent.service import tool_discovery, tool_settings, tool_supply
from topdown_agent.service.specs import TOOL_SPECS

_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_FORBIDDEN_ROOTS: tuple[Path, ...] = (Path("/proc"), Path("/sys"), Path("/dev"))
_FORBIDDEN_FIRST_PARTS = frozenset({"proc", "sys", "dev"})


class AdoptRestrictedBody(BaseModel):
    path: str
    allow_unverified_version: bool = False


class AdoptDetectedBody(BaseModel):
    tools: list[str] | None = None


class BatchProfileBody(BaseModel):
    first_name: str
    last_name: str
    email: str
    institution: str


class BatchNesvilabCodesBody(BaseModel):
    tools: list[str]
    profile: BatchProfileBody
    accepted_agreements: dict[str, list[str]] = Field(default_factory=dict)
    save_profile: bool = False


class _AdoptApiError(Exception):
    """Structured HTTP error returned by adopt and batch Nesvilab endpoints."""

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


@dataclass(frozen=True)
class _BatchNesvilabPlan:
    paths: LauncherPaths
    profile: AcademicProfile
    items: tuple[tuple[str, tuple[str, ...]], ...]


def _spec_error(
    status_code: int,
    error_code: str,
    message: str,
    spec: RestrictedToolSpec,
    *,
    next_step: str | None = None,
    extra: dict[str, Any] | None = None,
) -> _AdoptApiError:
    merged: dict[str, Any] = {"official_url": spec.official_url, "license_url": spec.license_url}
    if extra:
        merged.update(extra)
    return _AdoptApiError(status_code, error_code, message, next_step=next_step, extra=merged)


def _is_forbidden_lexical_path(path: Path) -> bool:
    parts = path.parts
    return len(parts) >= 2 and parts[1].lower() in _FORBIDDEN_FIRST_PARTS


def _is_forbidden_system_path(path: Path) -> bool:
    return any(is_within(root, path) for root in _FORBIDDEN_ROOTS)


def _matches_expected_filename(tool_name: str, filename: str) -> bool:
    prog = tool_discovery.program(tool_name)
    globs = prog.files if prog is not None else ()
    if not globs:
        return False
    low = filename.lower()
    return any(fnmatch.fnmatchcase(low, pat.lower()) for pat in globs)


def _has_symlink_component(path: Path) -> bool:
    for current in (path, *path.parents):
        if current == current.parent:
            break
        try:
            if stat.S_ISLNK(os.lstat(current).st_mode):
                return True
        except OSError:
            return True
    return False


def _has_world_writable_nonsticky_ancestor(path: Path) -> bool:
    for ancestor in path.parents:
        try:
            ast = os.lstat(ancestor)
        except OSError:
            return True
        if bool(ast.st_mode & stat.S_IWOTH) and not bool(ast.st_mode & stat.S_ISVTX):
            return True
    return False


def _parse_adopt_candidate(raw_path: str, spec: RestrictedToolSpec) -> Path:
    if not isinstance(raw_path, str) or _CTRL_CHAR_RE.search(raw_path) or not raw_path.strip():
        raise _spec_error(422, "INVALID_PATH", "Path must be a non-empty string without control characters.", spec)
    candidate = Path(raw_path.strip())
    if not candidate.is_absolute() or ".." in candidate.parts or _is_forbidden_lexical_path(candidate):
        raise _spec_error(422, "INVALID_PATH", f"Path must be a safe absolute file path: {raw_path!r}.", spec)
    if _has_symlink_component(candidate):
        raise _spec_error(422, "INVALID_PATH", f"Symlink component rejected in adopt path: {raw_path!r}.", spec)
    return candidate


def _validate_adopt_path(raw_path: str, spec: RestrictedToolSpec) -> Path:
    """Fail-closed validation for a local restricted binary path before hashing or registration."""
    candidate = _parse_adopt_candidate(raw_path, spec)
    try:
        st = os.lstat(candidate)
    except OSError as exc:
        raise _spec_error(422, "INVALID_PATH", f"Cannot inspect file {raw_path!r}: {exc}", spec) from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise _spec_error(422, "INVALID_PATH", f"Adopt target must be a regular non-symlink file: {raw_path!r}.", spec)
    if is_archive_file(candidate):
        raise _spec_error(
            422,
            "INVALID_PATH",
            f"Archive files cannot be adopted directly (extract first): {candidate.name!r}.",
            spec,
        )
    resolved = candidate.resolve()
    if _is_forbidden_system_path(resolved) or _has_world_writable_nonsticky_ancestor(resolved):
        raise _spec_error(422, "INVALID_PATH", f"Path is inside an unsafe directory: {raw_path!r}.", spec)
    if not _matches_expected_filename(spec.name, resolved.name):
        raise _spec_error(
            422,
            "INVALID_PATH",
            f"File {resolved.name!r} does not match expected binary filename for {spec.name}.",
            spec,
        )
    if not tool_supply.is_startable(str(resolved)):
        raise _spec_error(
            422,
            "INVALID_PATH",
            f"File {resolved.name!r} is not executable on this platform.",
            spec,
        )
    return resolved


def _clear_workspace_shadow_paths(registered: Sequence[str], target_root: Path) -> None:
    ws_root = tool_settings.registry_root()
    if ws_root.resolve() == target_root.resolve():
        return
    ws_paths = tool_settings.read_paths(ws_root)
    for tool_name in registered:
        if tool_name in ws_paths:
            tool_settings.set_path(tool_name, None, root=ws_root)


def _register_at_root(reg_root: Path, registered: Sequence[str], resolved: Path) -> None:
    for tool_name in registered:
        tool_settings.set_path(tool_name, str(resolved), root=reg_root)
        tool_spec = TOOL_SPECS.get(tool_name)
        if tool_spec is not None and tool_spec.license_required:
            tool_settings.set_license(tool_name, True, root=reg_root)


def _register_adopted_tool(paths: LauncherPaths, spec: RestrictedToolSpec, resolved: Path) -> list[str]:
    registered = list(tool_supply.bound_tools(spec.name) or [spec.name])
    state_reg = tool_settings.state_registry_root()
    target_root = (paths.state_dir / "registry") if state_reg is not None else tool_settings.registry_root()
    try:
        _register_at_root(target_root, registered, resolved)
        _clear_workspace_shadow_paths(registered, target_root)
    except tool_settings.SettingsUnreadable as exc:
        raise _AdoptApiError(409, "SETTINGS_UNREADABLE", str(exc)) from exc
    return registered


def _adopt_one_sync(name: str, body: AdoptRestrictedBody, svc: Any | None) -> dict[str, Any]:
    paths = resolve_backend_launcher_paths()
    spec = manifest_for_scan(paths).restricted.get(name)
    if spec is None:
        raise _AdoptApiError(404, "UNKNOWN_TOOL", f"Unknown restricted tool {name!r}.")
    resolved = _validate_adopt_path(body.path, spec)
    file_sha = cached_sha256(resolved)
    if file_sha is None:
        raise _spec_error(422, "INVALID_PATH", f"Unable to hash regular file {body.path!r}.", spec)
    sha256_matched = file_sha in spec.accepted_sha256
    if not sha256_matched and not body.allow_unverified_version:
        raise _spec_error(
            422,
            "VERSION_MISMATCH",
            f"File {resolved.name!r} does not match the verified {spec.name} {spec.version} SHA-256.",
            spec,
            next_step=(
                "Pass allow_unverified_version=true to adopt this local custom version, "
                f"or acquire the verified {spec.name} {spec.version} package from {spec.official_url}."
            ),
            extra={"sha256": file_sha},
        )
    registered = _register_adopted_tool(paths, spec, resolved)
    reload_managed_config_nonblocking(paths, svc)
    return {
        "ok": True,
        "tool": spec.name,
        "path": str(resolved),
        "sha256": file_sha,
        "sha256_matched": sha256_matched,
        "custom_version": not sha256_matched,
        "registered_tools": registered,
    }


def _select_detected_targets(
    body: AdoptDetectedBody | None,
    restricted_specs: dict[str, RestrictedToolSpec],
    matched_by_tool: dict[str, dict[str, Any]],
    mismatch_by_tool: dict[str, dict[str, Any]],
) -> list[str]:
    if body is None or body.tools is None:
        return sorted(set(matched_by_tool) | set(mismatch_by_tool))
    requested = list(dict.fromkeys(t.strip() for t in body.tools if isinstance(t, str) and t.strip()))
    for tool_name in requested:
        if tool_name not in restricted_specs:
            raise _AdoptApiError(404, "UNKNOWN_TOOL", f"Unknown restricted tool {tool_name!r}.")
    return requested


def _try_adopt_verified_candidate(
    paths: LauncherPaths,
    spec: RestrictedToolSpec,
    cand_path: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    try:
        resolved = _validate_adopt_path(cand_path, spec)
    except _AdoptApiError:
        return None, {"tool": spec.name, "reason": "invalid_path", "path": cand_path}
    file_sha = cached_sha256(resolved)
    if file_sha is None or file_sha not in spec.accepted_sha256:
        return None, {"tool": spec.name, "reason": "version_mismatch", "path": cand_path}
    registered = _register_adopted_tool(paths, spec, resolved)
    return {"tool": spec.name, "path": str(resolved), "registered_tools": registered}, None


def _index_candidates_by_tool(
    candidates: Sequence[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    matched_by_tool: dict[str, dict[str, Any]] = {}
    mismatch_by_tool: dict[str, dict[str, Any]] = {}
    for cand in candidates:
        tname = str(cand["tool"])
        if cand["sha256_matched"]:
            matched_by_tool.setdefault(tname, cand)
        elif tname not in matched_by_tool:
            mismatch_by_tool.setdefault(tname, cand)
    return matched_by_tool, mismatch_by_tool


def _adopt_one_detected_target(
    paths: LauncherPaths,
    tool_name: str,
    spec: RestrictedToolSpec,
    installed_set: set[str],
    matched_by_tool: dict[str, dict[str, Any]],
    mismatch_by_tool: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if tool_name in installed_set:
        return None, {"tool": tool_name, "reason": "already_installed"}
    matched = matched_by_tool.get(tool_name)
    if matched is not None:
        return _try_adopt_verified_candidate(paths, spec, str(matched["path"]))
    mismatched = mismatch_by_tool.get(tool_name)
    if mismatched is not None:
        return None, {"tool": tool_name, "reason": "version_mismatch", "path": mismatched["path"]}
    return None, {"tool": tool_name, "reason": "not_detected"}


def _adopt_detected_sync(body: AdoptDetectedBody | None, svc: Any | None) -> dict[str, Any]:
    paths = resolve_backend_launcher_paths()
    restricted_specs = dict(manifest_for_scan(paths).restricted)
    candidates, installed_set = collect_restricted_candidates(paths, restricted_specs)
    matched_by_tool, mismatch_by_tool = _index_candidates_by_tool(candidates)
    targets = _select_detected_targets(body, restricted_specs, matched_by_tool, mismatch_by_tool)
    adopted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for tool_name in targets:
        ok_row, skip_row = _adopt_one_detected_target(
            paths, tool_name, restricted_specs[tool_name], installed_set, matched_by_tool, mismatch_by_tool,
        )
        if ok_row is not None:
            adopted.append(ok_row)
        elif skip_row is not None:
            skipped.append(skip_row)
    if adopted:
        reload_managed_config_nonblocking(paths, svc)
    return {"ok": True, "adopted": adopted, "skipped": skipped}


def _validate_batch_agreements(
    specs: Sequence[RestrictedToolSpec],
    accepted_map: dict[str, list[str]],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    items: list[tuple[str, tuple[str, ...]]] = []
    for spec in specs:
        accepted = tuple(accepted_map.get(spec.name, ()))
        accepted_set = set(accepted)
        missing = [ag.id for ag in spec.agreements if ag.id not in accepted_set]
        if missing:
            raise _spec_error(
                422,
                "AGREEMENTS_NOT_ACCEPTED",
                f"All required agreements for {spec.name} must be accepted; missing: {', '.join(missing)}",
                spec,
                next_step="Review and accept every required license agreement before continuing.",
                extra={"missing_agreements": missing},
            )
        items.append((spec.name, accepted))
    return tuple(items)


def _prepare_batch_nesvilab_sync(body: BatchNesvilabCodesBody) -> _BatchNesvilabPlan:
    paths = resolve_backend_launcher_paths()
    loaded = load_managed_release(paths)
    if loaded is None:
        raise _AdoptApiError(
            503,
            "MANAGED_INSTALL_UNAVAILABLE",
            "Managed Linux tool installation is not available in this runtime environment.",
            next_step="Install MSRyzen via the Linux launcher or configure tool paths manually in Settings.",
        )
    _, manifest = loaded
    dedup_tools = list(dict.fromkeys(t.strip() for t in body.tools if isinstance(t, str) and t.strip()))
    if not dedup_tools:
        raise _AdoptApiError(422, "EMPTY_TOOLS", "At least one tool name is required.")

    specs: list[RestrictedToolSpec] = []
    for tool_name in dedup_tools:
        spec = manifest.restricted.get(tool_name)
        if spec is None:
            raise _AdoptApiError(404, "UNKNOWN_TOOL", f"Unknown restricted tool {tool_name!r}.")
        if spec.acquire != "nesvilab_upgrader":
            raise _spec_error(
                422,
                "UNSUPPORTED_ACQUIRE_MODE",
                f"Tool {spec.name!r} uses acquire={spec.acquire!r}, not 'nesvilab_upgrader'.",
                spec,
            )
        specs.append(spec)

    raw_profile = AcademicProfile(
        first_name=body.profile.first_name,
        last_name=body.profile.last_name,
        email=body.profile.email,
        institution=body.profile.institution,
    )
    try:
        normalized = academic_profile.validate_academic_profile(raw_profile)
    except LauncherError as exc:
        raise _AdoptApiError(422, "INVALID_ACADEMIC_PROFILE", str(exc)) from exc

    items = _validate_batch_agreements(specs, body.accepted_agreements)
    if body.save_profile:
        try:
            academic_profile.save_academic_profile(paths.state_dir, normalized)
        except LauncherError as exc:
            raise _AdoptApiError(500, "PROFILE_WRITE_ERROR", str(exc)) from exc
    return _BatchNesvilabPlan(paths=paths, profile=normalized, items=items)


async def _request_one_nesvilab_code(
    paths: LauncherPaths,
    tool_name: str,
    profile: AcademicProfile,
    agreements: Sequence[str],
    deps: AcquireDeps,
) -> dict[str, Any]:
    try:
        res = await asyncio.to_thread(request_nesvilab_verification, paths, tool_name, profile, agreements, deps=deps)
    except AcquireError as exc:
        return {
            "tool": tool_name,
            "ok": False,
            "error_code": exc.error_code,
            "message": exc.message,
            "next_step": exc.next_step,
        }
    return {"tool": res.tool, "ok": True, "message": res.message}


# ── HTTP Route Handlers ──────────────────────────────────────────────────────


async def adopt_restricted_tool(name: str, body: AdoptRestrictedBody) -> JSONResponse:
    """Register an existing local restricted tool binary without downloading or copying."""
    from topdown_agent.api import tools_setup

    try:
        payload = await asyncio.to_thread(_adopt_one_sync, name, body, tools_setup._service())
    except _AdoptApiError as exc:
        return JSONResponse(status_code=exc.status_code, content=exc.payload)
    return JSONResponse(status_code=200, content=payload)


async def adopt_detected_restricted_tools(body: AdoptDetectedBody | None = None) -> JSONResponse:
    """Adopt all (or selected) SHA-256 verified host-detected restricted tools without copying."""
    from topdown_agent.api import tools_setup

    try:
        payload = await asyncio.to_thread(_adopt_detected_sync, body, tools_setup._service())
    except _AdoptApiError as exc:
        return JSONResponse(status_code=exc.status_code, content=exc.payload)
    return JSONResponse(status_code=200, content=payload)


async def batch_request_nesvilab_codes(body: BatchNesvilabCodesBody) -> JSONResponse:
    """Validate once and concurrently request Nesvilab verification codes for multiple tools."""
    from topdown_agent.api import tools_setup

    try:
        plan = await asyncio.to_thread(_prepare_batch_nesvilab_sync, body)
    except _AdoptApiError as exc:
        return JSONResponse(status_code=exc.status_code, content=exc.payload)
    deps = AcquireDeps(resolver=tools_setup._default_resolver(), http_opener=tools_setup._default_http_opener())
    results = list(
        await asyncio.gather(
            *(
                _request_one_nesvilab_code(plan.paths, tool_name, plan.profile, agreements, deps)
                for tool_name, agreements in plan.items
            )
        )
    )
    return JSONResponse(
        status_code=200,
        content={"ok": all(r["ok"] for r in results), "email": plan.profile.email, "results": results},
    )
