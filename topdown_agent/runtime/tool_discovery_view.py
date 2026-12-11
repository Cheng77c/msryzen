"""Read-only unified discovery view, SHA-256 candidate cache, and scenario diff helpers."""
from __future__ import annotations

import fnmatch
import hashlib
import logging
import os
import re
import shutil
import stat
import subprocess
import threading
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.launcher import config_gen, scan_dirs
from topdown_agent.launcher import manifest as manifest_mod
from topdown_agent.launcher.generations import InstalledModule
from topdown_agent.launcher.manifest import (
    ReleaseManifest,
    RestrictedToolSpec,
    RuntimeManifest,
)
from topdown_agent.launcher.paths import LauncherError, LauncherPaths
from topdown_agent.launcher.tool_import import imported_restricted_version
from topdown_agent.launcher.tool_scan import ScannedToolCandidate, scan_directory_for_restricted_tools
from topdown_agent.path_bounds import is_within
from topdown_agent.runtime.tool_catalog_rows import (
    _RUNTIME_ID_SET,
    RUNTIME_IDS,
    ScenarioSpec,
    build_scenario_rows,
    module_host_satisfaction,
    serialize_module,
    suppress_matched_tool_mismatches,
    vendor_notices,
)
from topdown_agent.runtime.tool_tasks import load_managed_release
from topdown_agent.service import tool_discovery, tool_settings, tool_supply
from topdown_agent.service.specs import TOOL_SPECS

logger = logging.getLogger(__name__)

_RUNTIME_BINARIES: dict[str, tuple[str, ...]] = {
    "java21": ("java",),
    "dotnet8": ("dotnet",),
    "stats-r": ("Rscript", "R"),
    "wine": ("wine", "wine64"),
}
_MANAGED_RUNTIME_MAP: dict[str, str] = {
    "java": "java21",
    "dotnet": "dotnet8",
    "wine": "wine",
    "r": "stats-r",
    "rscript": "stats-r",
}
_SOURCE_PRIORITY: dict[str, int] = {"configured": 3, "bundled": 2, "installed": 1}

_MAX_CACHE_ENTRIES = 512
_VERSION_PROBE_TIMEOUT_S = 2.0
_JAVA_VERSION_RE = re.compile(r'version\s+"?(\d+(?:\.\d+)*)')
_SEMVER_RE = re.compile(r"(\d+\.\d+(?:\.\d+)?)")
_DOTNET_CORE_RE = re.compile(r"^Microsoft\.NETCore\.App\s+(\d+(?:\.\d+)+)", re.M)

_CACHE_LOCK = threading.Lock()
_SHA256_CACHE: dict[tuple[str, int, int, int, int], str] = {}
_RUNTIME_PROBE_CACHE: dict[tuple[str, str, int, int], tuple[bool, str | None]] = {}
_SCANNED_CANDIDATES: dict[str, tuple[tuple[str, str, str | None], ...]] = {}


@dataclass(frozen=True)
class DiscoveryBundle:
    """Unified read-only discovery snapshot plus host/overall readiness sets."""

    discovery: dict[str, Any]
    host_ready_ids: frozenset[str]
    all_ready_ids: frozenset[str]


def reset_discovery_caches() -> None:
    """Clear in-memory SHA-256, runtime probe, and scanned-candidate caches (tests)."""
    with _CACHE_LOCK:
        _SHA256_CACHE.clear()
        _RUNTIME_PROBE_CACHE.clear()
        _SCANNED_CANDIDATES.clear()


def _stat_sig(st: os.stat_result) -> tuple[int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)


def _hash_regular_nofollow(path: Path, expected: tuple[int, int, int, int]) -> str | None:
    """Hash a regular file without following symlinks and verify identity before/after read."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or _stat_sig(fst) != expected:
            return None
        hasher = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=False) as fh:
            while chunk := fh.read(1 << 16):
                hasher.update(chunk)
        if _stat_sig(os.fstat(fd)) != expected:
            return None
        return hasher.hexdigest()
    except OSError:
        return None
    finally:
        os.close(fd)


def cached_sha256(path: Path) -> str | None:
    """Return SHA-256 for a regular non-symlink ``path``, caching by inode, mtime, and size."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    sig = _stat_sig(st)
    key = (str(path), *sig)
    with _CACHE_LOCK:
        hit = _SHA256_CACHE.get(key)
    if hit is not None:
        return hit
    digest = _hash_regular_nofollow(path, sig)
    if digest is None:
        return None
    with _CACHE_LOCK:
        if len(_SHA256_CACHE) >= _MAX_CACHE_ENTRIES:
            _SHA256_CACHE.clear()
        _SHA256_CACHE[key] = digest
    return digest


def record_scan_candidates(root_dir: Path, candidates: Sequence[ScannedToolCandidate]) -> None:
    """Remember restricted candidates discovered during an explicit directory scan."""
    try:
        key = str(root_dir.resolve())
    except OSError:
        key = str(root_dir)
    rows = tuple(
        (c.tool, str(c.path), tool_discovery._version_from_name(str(c.path)) or c.expected_version)
        for c in candidates
    )
    with _CACHE_LOCK:
        if len(_SCANNED_CANDIDATES) >= _MAX_CACHE_ENTRIES:
            _SCANNED_CANDIDATES.clear()
        _SCANNED_CANDIDATES[key] = rows


def evict_scan_dir(path: str) -> None:
    """Drop cached scan candidates for a removed custom scan directory."""
    keys = {path.strip()}
    try:
        keys.add(str(Path(path.strip()).expanduser().resolve()))
    except OSError:
        pass
    with _CACHE_LOCK:
        for key in keys:
            _SCANNED_CANDIDATES.pop(key, None)


def _run_probe_cmd(argv: list[str]) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_VERSION_PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False, ""
    if proc.returncode != 0:
        return False, ""
    return True, f"{proc.stdout or ''}\n{proc.stderr or ''}"


def _parse_java_probe(out: str) -> tuple[bool, str | None]:
    match = _JAVA_VERSION_RE.search(out) or _SEMVER_RE.search(out)
    if match is None:
        return False, None
    ver = match.group(1)
    parts = [int(p) for p in ver.split(".") if p.isdigit()]
    if not parts:
        return False, None
    major = parts[1] if parts[0] == 1 and len(parts) > 1 else parts[0]
    return major >= 11, ver


def _parse_dotnet_probe(exe_path: str, out: str) -> tuple[bool, str | None]:
    versions = _DOTNET_CORE_RE.findall(out)
    for ver in versions:
        if ver.startswith("8."):
            return True, ver
    if not versions:
        majors = tool_supply._dotnet_majors(exe_path)
        if majors and 8 in majors:
            return True, "8"
    return False, (versions[0] if versions else None)


def _probe_system_runtime(rt_id: str, exe_path: str) -> tuple[bool, str | None]:
    try:
        st = os.stat(exe_path)
    except OSError:
        return False, None
    key = (rt_id, exe_path, st.st_mtime_ns, st.st_size)
    with _CACHE_LOCK:
        hit = _RUNTIME_PROBE_CACHE.get(key)
    if hit is not None:
        return hit

    if rt_id == "java21":
        ok, out = _run_probe_cmd([exe_path, "-version"])
        result = _parse_java_probe(out) if ok else (False, None)
    elif rt_id == "dotnet8":
        ok, out = _run_probe_cmd([exe_path, "--list-runtimes"])
        result = _parse_dotnet_probe(exe_path, out) if ok else (False, None)
    else:
        ok, out = _run_probe_cmd([exe_path, "--version"])
        match = _SEMVER_RE.search(out) if ok else None
        result = (True, match.group(1)) if (ok and match is not None) else (False, None)

    with _CACHE_LOCK:
        if len(_RUNTIME_PROBE_CACHE) >= _MAX_CACHE_ENTRIES:
            _RUNTIME_PROBE_CACHE.clear()
        _RUNTIME_PROBE_CACHE[key] = result
    return result


def _find_system_runtime(rt_id: str) -> tuple[bool, str | None, str | None]:
    for binary in _RUNTIME_BINARIES.get(rt_id, ()):
        found = shutil.which(binary)
        if found:
            ready, ver = _probe_system_runtime(rt_id, found)
            return ready, found, ver
    return False, None, None


def _collect_inventory_runtimes(data_dir: Path) -> dict[str, tuple[str, str | None]]:
    managed: dict[str, tuple[str, str | None]] = {}
    if not data_dir.is_dir():
        return managed
    inventory = config_gen.discover_installed_modules(data_dir)
    for mod in inventory.modules.values():
        for rt_name, rt in mod.runtimes:
            rt_id = _MANAGED_RUNTIME_MAP.get(rt_name.lower())
            if rt_id and rt.binary.is_file():
                managed[rt_id] = (str(rt.binary), mod.version or None)
        if mod.name in _RUNTIME_ID_SET and mod.name not in managed:
            managed[mod.name] = (str(mod.root), mod.version or None)
    return managed


def _find_managed_runtimes(
    paths: LauncherPaths,
    installed: Mapping[str, InstalledModule],
) -> dict[str, tuple[str, str | None]]:
    managed = _collect_inventory_runtimes(paths.data_dir)
    for rt_name, rt_path in tool_supply._live_config_runtimes().items():
        rt_id = _MANAGED_RUNTIME_MAP.get(rt_name.lower())
        if rt_id and rt_id not in managed and os.path.isfile(rt_path):
            managed[rt_id] = (rt_path, None)
    for rt_id in RUNTIME_IDS:
        mod_rec = installed.get(rt_id)
        if mod_rec is None or rt_id in managed:
            continue
        mod_dir = paths.data_dir / "modules" / f"{rt_id}-{mod_rec.digest}"
        if mod_dir.is_dir():
            managed[rt_id] = (str(mod_dir), mod_rec.version or None)
    return managed


def _collect_runtimes(
    paths: LauncherPaths,
    installed: Mapping[str, InstalledModule],
) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    managed = _find_managed_runtimes(paths, installed)
    rows: list[dict[str, Any]] = []
    host_ready: set[str] = set()
    all_ready: set[str] = set()
    for rt_id in RUNTIME_IDS:
        sys_ready, sys_path, sys_ver = _find_system_runtime(rt_id)
        if sys_ready:
            host_ready.add(rt_id)
            all_ready.add(rt_id)
        if rt_id in managed:
            m_path, m_ver = managed[rt_id]
            all_ready.add(rt_id)
            rows.append({"id": rt_id, "ready": True, "path": m_path, "version": m_ver, "source": "managed"})
        elif sys_path is not None:
            rows.append({"id": rt_id, "ready": sys_ready, "path": sys_path, "version": sys_ver, "source": "system"})
        else:
            rows.append({"id": rt_id, "ready": False, "path": None, "version": None, "source": None})
    return rows, host_ready, all_ready


def _is_under_dir(parent: Path, raw_path: str | None) -> bool:
    if not raw_path:
        return False
    try:
        return is_within(parent, Path(raw_path).resolve())
    except OSError:
        return False


def _record_open_tool(
    open_map: dict[str, dict[str, Any]],
    tool_id: str,
    path: str,
    version: str | None,
    source: str,
) -> None:
    existing = open_map.get(tool_id)
    if existing is None or _SOURCE_PRIORITY.get(source, 0) > _SOURCE_PRIORITY.get(existing["source"], 0):
        prog = tool_discovery.program(tool_id)
        row: dict[str, Any] = {"tool": tool_id, "path": path, "version": version, "source": source}
        if prog is not None and prog.label:
            row["label"] = prog.label
        open_map[tool_id] = row


@dataclass
class _OpenToolsAcc:
    open_map: dict[str, dict[str, Any]] = field(default_factory=dict)
    host_ready: set[str] = field(default_factory=set)
    all_ready: set[str] = field(default_factory=set)
    evaluated: set[str] = field(default_factory=set)


def _is_usable_snapshot_binary(cpath: str) -> bool:
    if not cpath or os.path.islink(cpath) or not os.path.isfile(cpath):
        return False
    return cpath.lower().endswith(".jar") or os.access(cpath, os.X_OK)


def _collect_snapshot_open_tools(
    modules_root: Path,
    restricted_all: AbstractSet[str],
    disabled_tools: AbstractSet[str],
    acc: _OpenToolsAcc,
) -> None:
    snap = tool_supply.snapshot()
    if snap is None:
        return
    umbrella_ids = tool_discovery.umbrella_ids()
    blocked = restricted_all | disabled_tools | acc.evaluated | umbrella_ids
    for cand in snap.candidates:
        cid = str(cand.get("tool") or "")
        cpath = str(cand.get("path") or "")
        if not cid or cid in blocked or not _is_usable_snapshot_binary(cpath):
            continue
        if not tool_supply.bound_tools(cid):
            continue
        _record_open_tool(acc.open_map, cid, cpath, cand.get("version"), "installed")
        acc.all_ready.add(cid)
        if not _is_under_dir(modules_root, cpath):
            acc.host_ready.add(cid)


def _resolve_open_supply(spec: Any, supply_fn: Any, reg_root: Path) -> tool_supply.Supply:
    if callable(supply_fn):
        return supply_fn(spec)
    sup = tool_supply.resolve(spec, None, root=reg_root, bundled_tools=frozenset())
    if sup.state in _SOURCE_PRIORITY or tool_settings.registry_root() == reg_root:
        return sup
    return tool_supply.resolve(spec, None, root=None, bundled_tools=frozenset())


def _bundled_binary_ready(sup: tool_supply.Supply) -> bool:
    if sup.state != tool_supply.BUNDLED:
        return True
    return bool(sup.binary) and (os.path.isfile(sup.binary) or bool(shutil.which(sup.binary)))


def _collect_open_tools(
    paths: LauncherPaths,
    restricted_names: AbstractSet[str],
    svc: Any | None,
) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    modules_root = (paths.data_dir / "modules").resolve()
    reg_root = paths.state_dir / "registry"
    disabled_tools = tool_settings.read_disabled() | tool_settings.read_disabled(reg_root)
    restricted_all = set(restricted_names) | {
        bound for r_name in restricted_names for bound in tool_supply.bound_tools(r_name)
    }
    supply_fn = getattr(svc, "supply", None)
    acc = _OpenToolsAcc()

    for spec in TOOL_SPECS.values():
        kid = tool_supply.known_id(spec.name)
        acc.evaluated.add(spec.name)
        if kid:
            acc.evaluated.add(kid)
        if spec.license_required or spec.name in restricted_all or (kid and kid in restricted_all):
            continue
        if spec.name in disabled_tools or (kid and kid in disabled_tools):
            continue
        sup = _resolve_open_supply(spec, supply_fn, reg_root)
        if sup.state not in _SOURCE_PRIORITY or not _bundled_binary_ready(sup):
            continue
        canonical = kid or spec.name
        _record_open_tool(acc.open_map, canonical, sup.binary, sup.version, sup.state)
        acc.all_ready.update((spec.name, canonical))
        if not _is_under_dir(modules_root, sup.binary):
            acc.host_ready.update((spec.name, canonical))

    _collect_snapshot_open_tools(modules_root, restricted_all, disabled_tools, acc)
    return [acc.open_map[k] for k in sorted(acc.open_map)], acc.host_ready, acc.all_ready


def _saved_restricted_paths(paths: LauncherPaths) -> dict[str, str]:
    merged = dict(tool_settings.read_paths(paths.state_dir / "registry"))
    merged.update(tool_settings.read_paths())
    return merged


def _is_restricted_tool_installed(saved: Mapping[str, str], restricted_name: str) -> bool:
    bound = tool_supply.bound_tools(restricted_name) or (restricted_name,)
    return any(bool(saved.get(reg_name)) and Path(saved[reg_name]).is_file() for reg_name in bound)


def _raw_restricted_candidates(
    restricted_specs: Mapping[str, RestrictedToolSpec],
) -> list[tuple[str, str, str | None]]:
    raw: list[tuple[str, str, str | None]] = []
    snap = tool_supply.snapshot()
    if snap is not None:
        for cand in snap.candidates:
            tool = str(cand.get("tool") or "")
            path = str(cand.get("path") or "")
            if tool in restricted_specs and path:
                raw.append((tool, path, cand.get("version")))
    with _CACHE_LOCK:
        cached_groups = tuple(_SCANNED_CANDIDATES.values())
    for group in cached_groups:
        for tool, path, ver in group:
            if tool in restricted_specs and path:
                raw.append((tool, path, ver))
    return raw


def _candidate_file_rank(tool: str, path_str: str) -> int:
    prog = tool_discovery.program(tool)
    if prog is None:
        return 999
    low = os.path.basename(path_str).lower()
    for idx, pat in enumerate(prog.files):
        if fnmatch.fnmatchcase(low, pat.lower()):
            return idx
    return 999


def collect_restricted_candidates(
    paths: LauncherPaths,
    restricted_specs: Mapping[str, RestrictedToolSpec],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Collect deduplicated restricted tool candidates and the set of already-installed tools."""
    saved = _saved_restricted_paths(paths)
    installed_set = {
        name for name in restricted_specs if _is_restricted_tool_installed(saved, name)
    }
    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    for tool, path_str, raw_ver in _raw_restricted_candidates(restricted_specs):
        if os.path.islink(path_str) or not os.path.isfile(path_str) or not tool_supply.is_startable(path_str):
            continue
        dedup_key = (tool, os.path.realpath(path_str))
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        spec = restricted_specs[tool]
        digest = cached_sha256(Path(path_str))
        if digest is None:
            continue
        matched = digest in spec.accepted_sha256
        rows.append({
            "tool": tool,
            "path": path_str,
            "version": raw_ver or spec.version,
            "sha256": digest,
            "sha256_matched": matched,
            "already_installed": tool in installed_set,
        })
    rows = suppress_matched_tool_mismatches(rows)
    rows.sort(
        key=lambda item: (
            not item["sha256_matched"],
            item["tool"],
            _candidate_file_rank(item["tool"], item["path"]),
            item["path"],
        ),
    )
    return rows, installed_set


def build_discovery_bundle(
    paths: LauncherPaths,
    restricted_specs: Mapping[str, RestrictedToolSpec],
    installed_modules: Mapping[str, InstalledModule],
    svc: Any | None,
) -> DiscoveryBundle:
    """Build the unified read-only ``discovery`` payload without scanning full directory trees."""
    default_dirs = scan_dirs.default_linux_scan_dirs()
    custom_dirs = scan_dirs.read_custom_scan_dirs(paths.state_dir)
    runtimes, host_rts, all_rts = _collect_runtimes(paths, installed_modules)
    open_tools, host_open, all_open = _collect_open_tools(paths, set(restricted_specs), svc)
    restricted_rows, installed_restricted = collect_restricted_candidates(paths, restricted_specs)
    host_matched_restricted = {row["tool"] for row in restricted_rows if row["sha256_matched"]}
    discovery = {
        "status": tool_supply.discovery_status(),
        "default_dirs": default_dirs,
        "custom_dirs": custom_dirs,
        "runtimes": runtimes,
        "open_tools": open_tools,
        "restricted_candidates": restricted_rows,
    }
    host_ready = frozenset(host_rts | host_open)
    all_ready = frozenset(all_rts | all_open | installed_restricted | host_matched_restricted)
    return DiscoveryBundle(discovery=discovery, host_ready_ids=host_ready, all_ready_ids=all_ready)


def serialize_scan_report(paths: LauncherPaths, report: Any) -> dict[str, Any]:
    """Serialize a ``ScanReport`` into the HTTP JSON shape and record candidates in memory."""
    record_scan_candidates(report.root_dir, report.candidates)
    saved = _saved_restricted_paths(paths)
    installed_cache: dict[str, bool] = {}
    candidates: list[dict[str, Any]] = []
    for cand in report.candidates:
        if cand.tool not in installed_cache:
            installed_cache[cand.tool] = (
                imported_restricted_version(paths, cand.tool) is not None
                or _is_restricted_tool_installed(saved, cand.tool)
            )
        candidates.append({
            "tool": cand.tool,
            "version": cand.expected_version,
            "path": str(cand.path),
            "sha256": cand.sha256,
            "sha256_matched": cand.sha256_matched,
            "already_installed": installed_cache[cand.tool],
        })
    candidates = suppress_matched_tool_mismatches(candidates)
    return {
        "root": str(report.root_dir),
        "candidates": candidates,
        "scanned_entries": report.scanned_entries,
        "truncated": report.truncated,
        "timed_out": report.truncated_reason == "timeout",
    }


def scan_all_configured_dirs(
    paths: LauncherPaths,
    manifest: ReleaseManifest,
    *,
    max_depth: int,
    max_entries: int,
    timeout_s: float,
) -> dict[str, Any]:
    """Scan all existing default and custom scan directories and merge unique restricted candidates."""
    roots = list(dict.fromkeys([
        *scan_dirs.default_linux_scan_dirs(),
        *scan_dirs.read_custom_scan_dirs(paths.state_dir),
    ]))
    merged: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    scanned_roots: list[str] = []
    total_entries = 0
    any_truncated = False
    any_timed_out = False
    for raw_root in roots:
        try:
            report = scan_directory_for_restricted_tools(
                Path(raw_root), manifest, max_depth=max_depth, max_entries=max_entries, timeout_s=timeout_s,
            )
        except LauncherError as exc:
            logger.debug("skipping scan root %s: %s", raw_root, exc)
            continue
        payload = serialize_scan_report(paths, report)
        scanned_roots.append(payload["root"])
        total_entries += payload["scanned_entries"]
        any_truncated = any_truncated or payload["truncated"]
        any_timed_out = any_timed_out or payload["timed_out"]
        for cand in payload["candidates"]:
            key = os.path.realpath(cand["path"])
            if key not in seen_paths:
                seen_paths.add(key)
                merged.append(cand)
    merged = suppress_matched_tool_mismatches(merged)
    merged.sort(
        key=lambda c: (not c["sha256_matched"], c["tool"], _candidate_file_rank(c["tool"], c["path"]), c["path"]),
    )
    return {
        "root": None,
        "roots": scanned_roots,
        "candidates": merged,
        "scanned_entries": total_entries,
        "truncated": any_truncated,
        "timed_out": any_timed_out,
    }


def fallback_restricted_specs() -> dict[str, RestrictedToolSpec]:
    """Load the repo's fallback restricted-tool catalog when no managed release is active."""
    candidate = Path(__file__).resolve().parents[2] / "deploy" / "linux" / "restricted-tools.json"
    if not candidate.is_file():
        return {}
    try:
        raw = read_json(candidate, expected_type=dict)
        return manifest_mod._parse_restricted_section(raw.get("tools"))
    except (FileNotFoundError, StateFileCorrupt, LauncherError, OSError):
        return {}


def manifest_for_scan(paths: LauncherPaths) -> ReleaseManifest:
    """Return the active managed release manifest or a minimal fallback manifest for local scans."""
    loaded = load_managed_release(paths)
    if loaded is not None:
        return loaded[1]
    return ReleaseManifest(
        schema=1,
        product_version="0.0.0",
        source_commit="",
        runtime=RuntimeManifest(digest="000000000000", archives=()),
        modules={},
        restricted=fallback_restricted_specs(),
    )


def restricted_install_state(
    paths: LauncherPaths,
    spec: RestrictedToolSpec,
) -> tuple[bool, str | None, str | None, bool]:
    """Return ``(installed, version, binary_path, linked)`` for a restricted tool."""
    saved = _saved_restricted_paths(paths)
    bound = tool_supply.bound_tools(spec.name) or (spec.name,)
    tools_root = paths.tools_dir.resolve()
    for reg_name in bound:
        raw = saved.get(reg_name)
        if not raw:
            continue
        candidate = Path(raw)
        if not candidate.is_file():
            continue
        resolved = candidate.resolve()
        linked = not is_within(tools_root, resolved)
        version = imported_restricted_version(paths, spec.name) or "custom"
        return True, version, str(resolved), linked
    return False, None, None, False


def serialize_restricted(
    paths: LauncherPaths,
    spec: RestrictedToolSpec,
    restricted_candidates: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Serialize one restricted tool entry for ``GET /api/tools/catalog``."""
    installed, version, binary_path, linked = restricted_install_state(paths, spec)
    bound = tool_supply.bound_tools(spec.name) or (spec.name,)
    matched_paths = [
        str(c["path"]) for c in restricted_candidates if c.get("tool") == spec.name and c.get("sha256_matched")
    ]
    mismatch_paths = [
        str(c["path"]) for c in restricted_candidates if c.get("tool") == spec.name and not c.get("sha256_matched")
    ]
    host_matched_path = matched_paths[0] if matched_paths else None
    host_mismatch_path = mismatch_paths[0] if (host_matched_path is None and mismatch_paths) else None
    host_usable = bool(installed or host_matched_path is not None)
    return {
        "name": spec.name,
        "version": spec.version,
        "acquire": spec.acquire,
        "requires": list(spec.requires),
        "bound_tools": list(bound),
        "license_url": spec.license_url,
        "official_url": spec.official_url,
        "download_url": spec.download_url,
        "register_url": spec.register_url,
        "endpoint": spec.endpoint,
        "agreements": [
            {"id": ag.id, "field": ag.field, "value": ag.value, "label": ag.label, "url": ag.url}
            for ag in spec.agreements
        ],
        "allowed_download_hosts": list(spec.allowed_download_hosts),
        "installed": installed,
        "installed_version": version,
        "binary_path": binary_path,
        "linked": linked,
        "host_matched_path": host_matched_path,
        "host_mismatch_path": host_mismatch_path,
        "host_usable": host_usable,
    }


__all__ = [
    "DiscoveryBundle",
    "RUNTIME_IDS",
    "ScenarioSpec",
    "build_discovery_bundle",
    "build_scenario_rows",
    "cached_sha256",
    "collect_restricted_candidates",
    "evict_scan_dir",
    "fallback_restricted_specs",
    "manifest_for_scan",
    "module_host_satisfaction",
    "record_scan_candidates",
    "reset_discovery_caches",
    "restricted_install_state",
    "scan_all_configured_dirs",
    "serialize_module",
    "serialize_restricted",
    "serialize_scan_report",
    "suppress_matched_tool_mismatches",
    "vendor_notices",
]
