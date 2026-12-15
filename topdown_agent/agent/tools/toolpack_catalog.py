"""Read-only onboarding actions: catalog, help, plan, detect (05-tool-packs §6.3).

None of these runs a candidate program or opens a network connection: the plan
only reads what the pack declares, and detection matches file names.
"""
from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from langchain_core.runnables import RunnableConfig

from topdown_agent import path_bounds
from topdown_agent.agent.tools import toolpack_link
from topdown_agent.agent.tools._shared import _make_envelope, error_envelope
from topdown_agent.agent.tools.file_ops import _resolve_workspace
from topdown_agent.launcher import offline_pack_checks, offline_packs
from topdown_agent.launcher import tools_root as launcher_tools_root
from topdown_agent.repos import tool_tasks as tool_tasks_repo
from topdown_agent.repos.tool_tasks import AWAITING_USER
from topdown_agent.service import bounded_walk, registry, tool_discovery, tool_status, trust
from topdown_agent.service.packs import loader as pack_loader

_TERMINAL = frozenset({"completed", "failed", "cancelled"})

#: Stable i18n key names the /api contract and the settings UI share; every one is in
#: agent-chat-ui/src/i18n/tool-setup.ts (a contract test holds both sides together).
I18N_KEYS: Mapping[str, str] = MappingProxyType({
    "status_awaiting_user": f"setup.task.stage.{AWAITING_USER}",
    "task_awaiting_user": tool_tasks_repo.PLACEHOLDER_AWAITING_USER_MESSAGE,
    "task_interrupted_recoverable": tool_tasks_repo.PLACEHOLDER_CRASH_RECOVERABLE_MESSAGE,
    "task_interrupted_dirty": tool_tasks_repo.PLACEHOLDER_CRASH_DIRTY_MESSAGE,
    "guided_batch_title": "setup.guided.title",
    "guided_step_download": "setup.guided.stepDownload",
    "guided_step_link": "setup.guided.stepLink",
})

_NEXT_CATALOG = "Call register_toolpack(action='catalog') to list registered packs."
_FORBIDDEN_FIRST_PARTS = frozenset({"proc", "sys", "dev"})


def _is_offline_pack_archive(raw_path: str) -> bool:
    """True when ``raw_path`` is a checked regular zstd tar holding ``<id>/<version>/pack-manifest.json``."""
    try:
        _cand, fd = toolpack_link._open_checked(raw_path, "archive_path")
    except toolpack_link.LinkError:
        return False
    try:
        with os.fdopen(fd, "rb") as raw_fh:
            return offline_pack_checks.is_offline_pack_stream(
                raw_fh,
                offline_packs._check_tar_member,
                offline_packs._SAFE_ID_RE,
                offline_packs._SAFE_VER_RE,
                offline_packs.OfflineImportError,
            )
    except OSError:
        return False


def _suite_file_sha256(suite_dir: Path | None) -> str | None:
    if suite_dir is None:
        return None
    suite_path = suite_dir / "suite.yml"
    if not suite_path.is_file() or suite_path.is_symlink() or not path_bounds.is_within_nofollow(suite_dir, suite_path):
        return None
    return hashlib.sha256(suite_path.read_bytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class ResolvedPack:
    """One registered suite version and what it declares for this platform."""

    suite_id: str
    version: str
    pack_key: str
    origin: str
    suite_dir: Path | None
    suite_data: Mapping[str, Any]
    tool_specs: tuple[Any, ...]
    platform_entry: Mapping[str, Any]
    host_platform: str


def _suite_id(spec: Any) -> str:
    pack = getattr(spec, "pack", None)
    return str(pack.suite_id) if pack is not None else str(spec.name)


def _suite_version(spec: Any) -> str:
    pack = getattr(spec, "pack", None)
    return str(pack.suite_version) if pack is not None else str(getattr(spec, "version", "") or "")


def _group_by_suite(view: registry.RegistryView) -> dict[str, list[Any]]:
    grouped: dict[str, list[Any]] = {}
    for source in (view.tools, view.disabled):
        for name in sorted(source):
            grouped.setdefault(_suite_id(source[name]), []).append(source[name])
    return grouped


def _resolved(specs: Sequence[Any], host: str) -> ResolvedPack:
    first = specs[0]
    pack = getattr(first, "pack", None)
    suite = dict(pack.suite) if pack is not None else {}
    platforms = suite.get("platforms")
    entry = dict(platforms.get(host) or {}) if isinstance(platforms, Mapping) else {}
    return ResolvedPack(
        suite_id=_suite_id(first), version=_suite_version(first),
        pack_key=str(pack.pack_key) if pack is not None else f"{first.name}@{_suite_version(first)}",
        origin=str(getattr(first, "origin", "builtin") or "builtin"),
        suite_dir=Path(pack.suite_dir) if pack is not None else None,
        suite_data=suite, tool_specs=tuple(specs), platform_entry=entry, host_platform=host,
    )


def resolve_pack_target(
    ws_root: Path | str | None, *, suite: str | None = None, tool: str | None = None, version: str | None = None,
) -> ResolvedPack | None:
    """The registered suite named by suite id or by one of its tool ids (optionally one version)."""
    key = (suite or tool or "").strip()
    if not key:
        return None
    view = registry.view(ws_root)
    grouped = _group_by_suite(view)
    spec = view.tools.get(key) or view.disabled.get(key)
    matched = grouped.get(key) or (grouped.get(_suite_id(spec), [spec]) if spec is not None else [])
    if tool and not suite and spec is not None:
        matched = [spec]
    if version:
        matched = [s for s in matched if _suite_version(s) == version.strip()]
    return _resolved(matched, pack_loader.host_platform()) if matched else None


def active_tasks_by_target(tasks: Iterable[Any]) -> dict[str, dict[str, Any]]:
    """Non-terminal acquisition tasks indexed by ``suite@version`` target."""
    index: dict[str, dict[str, Any]] = {}
    for snap in tasks:
        if snap.status in _TERMINAL or snap.kind != "pack_acquire":
            continue
        info = {"task_id": snap.task_id, "status": snap.status, "stage": snap.stage,
                "awaiting_reason": snap.awaiting_reason}
        for target in snap.targets:
            index.setdefault(str(target), info)
    return index


_STATE_PRIORITY = (tool_status.DISABLED, tool_status.BROKEN, tool_status.UNCONFIRMED,
                   tool_status.MISSING, tool_status.UNVERIFIED)


def _suite_state(states: Sequence[str], active: Mapping[str, Any] | None) -> str:
    if active is not None and active.get("status") == AWAITING_USER:
        return AWAITING_USER
    if not states:
        return tool_status.UNVERIFIED
    if all(s == tool_status.OK for s in states):
        return tool_status.OK
    return next((p for p in _STATE_PRIORITY if p in states), states[0])


def _catalog_items_sync(ws_root: Path, service: Any | None, task_index: Mapping[str, dict[str, Any]],
                        flt: Mapping[str, str | None]) -> list[dict[str, Any]]:
    view = registry.view(ws_root)
    statuses = tool_status.status_for_view(view, service) if callable(getattr(service, "locate", None)) else {}
    host = pack_loader.host_platform()
    items: list[dict[str, Any]] = []
    for sid, specs in sorted(_group_by_suite(view).items()):
        names = [s.name for s in specs]
        if (flt["suite"] and sid != flt["suite"]) or (flt["tool"] and flt["tool"] not in names):
            continue
        res = _resolved(specs, host)
        active = task_index.get(f"{sid}@{res.version}")
        state = _suite_state([statuses[n].state for n in names if n in statuses], active)
        reason = next((statuses[n].reason_with_code() for n in names
                       if n in statuses and statuses[n].state == state and statuses[n].reason), None)
        if reason and len(reason) > tool_status.UNAVAILABLE_ITEM_CHARS:
            reason = reason[:tool_status.UNAVAILABLE_ITEM_CHARS - 1] + "…"
        if flt["status"] and state != flt["status"]:
            continue
        items.append({
            "suite_id": sid, "version": res.version, "pack_key": res.pack_key, "origin": res.origin,
            "tools": names, "state": state, "reason": reason, "source": res.platform_entry.get("source"),
            "license": dict(res.suite_data.get("license") or {}), "active_task": active,
        })
    return items


async def action_catalog(adapter: Any, config: RunnableConfig | None, args: Any) -> dict[str, Any]:
    """Registered suites with their state; ``awaiting_user`` when an acquisition waits for the user."""
    from topdown_agent.agent.tools.toolpack_acquire import task_manager

    ws = await _resolve_workspace(adapter, config)
    tasks = await task_manager().list_tasks_async()
    flt = {"suite": args.suite, "tool": args.tool, "status": None}
    items = await bounded_walk.to_thread(
        _catalog_items_sync, Path(ws.root), getattr(adapter, "_svc", None), active_tasks_by_target(tasks), flt,
    )
    return _make_envelope(ok=True, kind="toolpack_catalog", message=f"{len(items)} registered suite(s).",
                          data={"items": items, "count": len(items)})


def find_help_snapshot(res: ResolvedPack, tool_id: str) -> tuple[str | None, str | None, str | None]:
    """(text, sha256, path) of the pack's stored ``--help`` snapshot for *tool_id*, if any."""
    if res.suite_dir is None:
        return None, None, None
    for rel in (f"tests/{tool_id}.help.txt", f"tests/{tool_id}_{res.host_platform}.help.txt",
                f"tools/{tool_id}/tests/help.txt"):
        path = res.suite_dir / rel
        if path.is_file() and path_bounds.is_within_nofollow(res.suite_dir, path):
            raw = path.read_bytes()
            return raw.decode("utf-8", errors="replace"), hashlib.sha256(raw).hexdigest(), str(path)
    return None, None, None


def _param_rows(spec: Any) -> list[dict[str, Any]]:
    return [
        {"name": name, "type": p.type, "default": p.default, "required": p.required, "core": p.primary,
         "min": p.min_value, "max": p.max_value, "enum": list(p.enum_values or ()), "description": p.description}
        for name, p in spec.param_defs.items()
    ]


def _help_sync(ws_root: Path, args: Any) -> dict[str, Any] | None:
    res = resolve_pack_target(ws_root, suite=args.suite, tool=args.tool, version=args.version)
    if res is None:
        return None
    spec = next((s for s in res.tool_specs if s.name == (args.tool or "").strip()), res.tool_specs[0])
    text, digest, snap_path = find_help_snapshot(res, spec.name)
    return {
        "suite_id": res.suite_id, "tool": spec.name, "version": res.version, "pack_key": res.pack_key,
        "help_text": text, "help_sha256": digest, "snapshot_path": snap_path, "params": _param_rows(spec),
        "inputs": [{"role": r.role, "extensions": list(r.extensions), "required": r.required}
                   for r in spec.input_roles],
        "outputs": list(spec.expected_output_patterns),
    }


async def action_help(adapter: Any, config: RunnableConfig | None, args: Any) -> dict[str, Any]:
    """A tool's stored ``--help`` snapshot and parameters, or a sandboxed probe of ``program_path``."""
    if args.program_path:
        from topdown_agent.agent.tools import toolpack_actions, toolpack_probe

        ws = await _resolve_workspace(adapter, config)
        cfg = (config or {}).get("configurable") or {}
        subagent_suite = cfg.get(toolpack_actions.SUBAGENT_DRAFT_KEY)
        record_name = str(subagent_suite or args.suite or args.tool or "").strip() or None
        return await bounded_walk.to_thread(
            toolpack_probe.probe_program_in_sandbox, Path(ws.root), args.program_path, record_name=record_name,
        )
    if not (args.tool or args.suite):
        return error_envelope("INVALID_ARGS", "help needs tool, suite, or program_path.",
                              "Pass tool='<tool id>' or program_path='<absolute path>'.", field="tool")
    ws = await _resolve_workspace(adapter, config)
    data = await bounded_walk.to_thread(_help_sync, Path(ws.root), args)
    if data is None:
        return error_envelope("TOOLPACK_NOT_FOUND", f"No registered pack matches {(args.tool or args.suite)!r}.",
                              _NEXT_CATALOG, field="tool")
    return _make_envelope(ok=True, kind="toolpack_help",
                          message=f"{data['tool']}: {len(data['params'])} declared parameter(s).", data=data)


def tools_root() -> Path | None:
    """Where acquired programs are unpacked (``<root>/<suite>/<version>/``), None when unset."""
    roots = launcher_tools_root.candidate_tools_roots()
    return roots[0] if roots else None


_CASES: Mapping[str, tuple[str, bool, str, str]] = MappingProxyType({
    # source: (case, needs_network, next action, user step)
    "fetch": ("official_acquire", True, "acquire", "Approve the download; the platform verifies its sha256."),
    "manual": ("manual_guided", False, "acquire",
               "Download the file yourself after accepting the license, then provide it or link the program."),
    "offline_archive": ("official_acquire", False, "acquire", "Approve importing the provided file."),
    "offline_pack": ("offline_pack", False, "acquire", "Approve importing the provided offline pack."),
    "pixi": ("offline_pack", False, "acquire", "Provide the offline pack archive for this platform."),
    "build": ("offline_pack", False, "acquire", "Provide the offline pack archive for this platform."),
    "link": ("existing_install", False, "link", "Point the pack at the installed program (detect, then link)."),
})


def build_plan_sync(ws_root: Path | str | None, args: Any) -> dict[str, Any]:
    """Dry acquisition plan from the pack's declarations; never opens a connection."""
    res = resolve_pack_target(ws_root, suite=args.suite, tool=args.tool, version=args.version)
    if res is None:
        return {"found": False, "case": "new_tool", "suite_id": args.suite or args.tool, "needs_network": False,
                "next_action": "scaffold",
                "user_steps": ["Provide sample data and the program path so a new pack can be drafted."]}
    plat, acq = res.platform_entry, dict(res.suite_data.get("acquire") or {})
    lic = dict(res.suite_data.get("license") or {})
    declared = str(plat.get("source") or "link")
    source = declared
    if args.archive_path:
        is_pack = declared in ("pixi", "build") or (
            declared == "fetch" and _is_offline_pack_archive(args.archive_path)
        )
        source = "offline_pack" if is_pack else "offline_archive"
    case, network, nxt, step = _CASES.get(source, _CASES["link"])
    if nxt == "link" and not args.program_path:
        nxt = "detect"  # an installed program is found first, then linked by its path
    if source in ("pixi", "build"):
        nxt = "ask_user"  # acquire needs the offline pack file the user provides as archive_path
    root = tools_root()
    return {
        "found": True, "case": case, "suite_id": res.suite_id, "version": res.version,
        "pack_key": res.pack_key, "origin": res.origin, "host_platform": res.host_platform,
        "source": source, "declared_source": declared,
        "url": plat.get("url") or acq.get("url"), "file": plat.get("file") or acq.get("file"),
        "sha256": (str(plat.get("sha256") or acq.get("sha256") or "").lower() or None),
        "suite_sha256": _suite_file_sha256(res.suite_dir),
        "archive_path": args.archive_path,
        "target_dir": str(root / res.suite_id / res.version) if root is not None else None,
        "license": lic, "terms_url": acq.get("terms_url") or lic.get("terms_url"),
        "license_acceptance_required": lic.get("redistributable") is False,
        "instructions": acq.get("instructions"), "needs_network": network,
        "user_steps": [acq.get("instructions") or step] if source == "manual" else [step],
        "next_action": nxt,
    }


async def action_plan(adapter: Any, config: RunnableConfig | None, args: Any) -> dict[str, Any]:
    """Acquisition plan: source, size of the user's part, license, target (dry; no network)."""
    if not (args.suite or args.tool):
        return error_envelope("INVALID_ARGS", "plan needs suite or tool.", "Pass suite='<suite id>'.", field="suite")
    ws = await _resolve_workspace(adapter, config)
    plan = await bounded_walk.to_thread(build_plan_sync, Path(ws.root), args)
    return _make_envelope(ok=True, kind="toolpack_plan", data=plan,
                          message=f"Plan for {plan['suite_id']}: {plan['case']}, next {plan['next_action']}.")


class _OneDirSource:
    """Discovery source limited to one validated directory."""

    def __init__(self, root: Path) -> None:
        self._root = str(root)

    def uninstall_entries(self) -> Iterable[dict[str, str]]:
        return ()

    def app_paths(self) -> Iterable[tuple[str, ...]]:
        return ()

    def path_dirs(self) -> list[str]:
        return []

    def common_dirs(self) -> list[str]:
        return [self._root]


def _scan_dir(raw: str) -> Path:
    path_bounds.check_path_text(raw, "scan_dir")
    cand = Path(raw.strip())
    if not cand.is_absolute() or ".." in cand.parts:
        raise path_bounds.PathBoundsError("scan_dir must be a normalized absolute directory without '..'")
    if len(cand.parts) >= 2 and cand.parts[1].lower() in _FORBIDDEN_FIRST_PARTS:
        raise path_bounds.PathBoundsError("scan_dir points into a system directory")
    if any(path_bounds.is_link_or_junction(p) for p in (cand, *cand.parents) if p != p.parent):
        raise path_bounds.PathBoundsError("scan_dir goes through a symbolic link")
    if not stat.S_ISDIR(os.lstat(cand).st_mode):
        raise path_bounds.PathBoundsError("scan_dir must name an existing directory")
    return cand


def _detect_sync(args: Any) -> dict[str, Any]:
    source = _OneDirSource(_scan_dir(args.scan_dir)) if args.scan_dir else None
    target = (args.suite or args.tool or "").strip()
    probes = tuple(p for p in tool_discovery.known_probes() if not target or p.id == target)
    found = tool_discovery.discover(source=source, tools=probes)
    rows = [{"suite_id": c.tool, "label": c.label, "path": c.path, "found_by": c.found_by,
             "version": c.version, "version_source": c.version_source, "version_verified": False,
             "trust_state": trust.program_state(c.path)[0]} for c in found]
    return {"candidates": rows, "complete": found.complete}


async def action_detect(_adapter: Any, _config: RunnableConfig | None, args: Any) -> dict[str, Any]:
    """Read-only search for installed programs by the packs' probe rules; candidates are never run."""
    try:
        data = await bounded_walk.to_thread(_detect_sync, args)
    except (path_bounds.PathBoundsError, OSError) as exc:
        return error_envelope("INVALID_PATH", str(exc), "Name a real absolute directory for scan_dir.",
                              field="scan_dir")
    return _make_envelope(ok=True, kind="toolpack_detect", data=data,
                          message=f"{len(data['candidates'])} candidate installation(s); versions not verified.")
