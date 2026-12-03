"""Environment fingerprint: which machine, build, tools and path shape a run had (P5 design §4).

Every field is named below; nothing is dumped. Environment variables are read for
*names* only (OneDrive roots are compared, never stored). No host name, user name,
account, token, key or environment value reaches the output, and paths go through
``redaction.Redactor`` or are reduced to booleans and numbers. A field that cannot
be read is ``null`` with ``{"error": <class name>}`` in ``errors`` — never a failed run.

* ``base()``: machine / build / runtime facts, computed once on a thread and cached;
  recomputed when the tool-supply generation changes.
* ``write_node_env()``: ``<node_dir>/.run/env.json`` = embedded base + path features +
  free memory/disk at start + the node's tool identity. Mirror only; the database
  stays the truth. A write failure is logged, never raised.
* Tool programs are not hashed (DEC-120 Q10): bundled tools use bundle.json's
  record; others get size and mtime_ns.
"""
from __future__ import annotations

import hashlib
import json
import locale
import logging
import os
import platform
import shutil
import sys
import threading
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

from . import run_records
from .redaction import Redactor

logger = logging.getLogger(__name__)

ENV_FILE = "env.json"
SCHEMA = 1
_KEY_PACKAGES = (
    "langgraph", "langgraph-api", "langchain-core", "langchain-anthropic", "anthropic",
    "langchain-openai", "openai", "langchain-deepseek", "langchain-google-genai", "google-genai",
    "fastapi", "uvicorn", "starlette", "aiosqlite", "pydantic", "httpx", "psutil", "pandas", "numpy",
)
_BUNDLE_COMPONENT_KEYS = ("version", "sha256")
_NETWORK_FS = ("nfs", "nfs4", "cifs", "smb", "smb3", "smbfs", "9p", "sshfs", "fuse.sshfs", "afs", "ceph")
_ONEDRIVE_VARS = ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
_MAX_WALK = 20000

_lock = threading.Lock()
_base: dict[str, Any] | None = None
_base_gen: object = None
_ready_at: float | None = None


# -- helpers ------------------------------------------------------------------

def _safe(errors: dict[str, str], name: str, fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - a field must never stop a run
        errors[name] = type(exc).__name__
        return None


def _supply_generation() -> object:
    try:
        from topdown_agent.service import tool_supply
        return tool_supply.generation()
    except Exception:  # noqa: BLE001
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _spec_hash() -> str | None:
    from topdown_agent.service.specs import TOOL_SPECS
    norm = {n: [getattr(s, "version", None), sorted(getattr(s, "param_defs", {}) or {})]
            for n, s in sorted(TOOL_SPECS.items())}
    return hashlib.sha256(json.dumps(norm, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def _app(errors: dict[str, str]) -> dict[str, Any]:
    from topdown_agent.service import tool_supply
    out: dict[str, Any] = {"spec_hash": _safe(errors, "app.spec_hash", _spec_hash),
                           "bundle_version": None, "source_revision": None,
                           "bundle_sha256": None, "components": None}
    p = tool_supply._bundle_json_path()
    if p is None:
        return out
    try:
        out["bundle_sha256"] = _sha256_file(p)
        doc = json.loads(p.read_text(encoding="utf-8"))
        out["bundle_version"] = doc.get("bundle_version")
        out["source_revision"] = doc.get("source_revision")
        comps = doc.get("components")
        if isinstance(comps, dict):
            out["components"] = {
                str(k): ({f: v[f] for f in _BUNDLE_COMPONENT_KEYS if f in v} if isinstance(v, dict) else None)
                for k, v in comps.items() if k != "tools"}
    except (OSError, ValueError, AttributeError) as exc:
        errors["app.bundle"] = type(exc).__name__
    return out


def _system() -> dict[str, Any]:
    return {"system": platform.system(), "release": platform.release(),
            "version": platform.version(), "machine": platform.machine()}


def _locale() -> dict[str, Any]:
    from topdown_agent.service import tool_text
    lang = locale.getlocale()[0]
    return {"codepages": list(tool_text.windows_codepages()),
            "preferred_encoding": locale.getpreferredencoding(False), "ui_language": lang}


def _hardware() -> dict[str, Any]:
    out: dict[str, Any] = {"cpu_count": os.cpu_count(), "memory_total": None, "memory_available": None}
    try:
        import psutil
        vm = psutil.virtual_memory()
        out["memory_total"], out["memory_available"] = int(vm.total), int(vm.available)
    except Exception:  # noqa: BLE001
        pass
    return out


def _runtimes() -> dict[str, Any]:
    from topdown_agent.service import tool_supply
    facts = tool_supply.runtime_facts()
    return {"python": platform.python_version(), "java_present": bool(facts.get("java")),
            "dotnet_present": bool(facts.get("dotnet")), "dotnet_majors": list(facts.get("dotnet_majors") or []),
            "wine_present": (bool(shutil.which("wine")) if sys.platform != "win32" else None)}


def _packages() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in _KEY_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _volume(path: str) -> dict[str, Any]:
    """Type and numbers of the volume holding ``path``; never the path or label."""
    out: dict[str, Any] = {"fs_type": None, "drive_type": None, "total": None, "free": None,
                           "network": None, "quota": None}
    while not os.path.exists(path) and os.path.dirname(path) not in ("", path):
        path = os.path.dirname(path)         # a node directory that does not exist yet: its volume
    usage = shutil.disk_usage(path)
    out["total"], out["free"] = int(usage.total), int(usage.free)
    if sys.platform == "win32":
        import ctypes
        root = os.path.splitdrive(os.path.abspath(path))[0] + "\\"
        kinds = {2: "removable", 3: "fixed", 4: "network", 5: "cdrom", 6: "ramdisk"}
        dtype = ctypes.windll.kernel32.GetDriveTypeW(root)  # type: ignore[attr-defined]
        out["drive_type"] = kinds.get(dtype, "unknown")
        out["network"] = dtype == 4 or os.path.abspath(path).startswith("\\\\")
        buf = ctypes.create_unicode_buffer(64)
        if ctypes.windll.kernel32.GetVolumeInformationW(  # type: ignore[attr-defined]
                root, None, 0, None, None, None, buf, 64):
            out["fs_type"] = buf.value
    else:
        from topdown_agent.path_bounds import str_within
        real = os.path.realpath(path)
        best, fstype = "", None
        with open("/proc/mounts", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 3:
                    mnt = parts[1].replace("\\040", " ")
                    if str_within(mnt, real) and len(mnt) > len(best):
                        best, fstype = mnt, parts[2]
        out["fs_type"] = fstype
        out["network"] = bool(fstype and (fstype in _NETWORK_FS or fstype.startswith("fuse.")))
        out["drive_type"] = "network" if out["network"] else "fixed"
    return out


def _storage(workspace: str | None) -> dict[str, Any]:
    errors: dict[str, str] = {}
    import tempfile
    out = {"temp": _safe(errors, "temp", lambda: _volume(tempfile.gettempdir()))}
    if workspace:
        out["workspace"] = _safe(errors, "workspace", lambda: _volume(workspace))
    if errors:
        out["errors"] = errors
    return out


def compute_base(workspace: str | None = None) -> dict[str, Any]:
    """The machine/build facts (no per-node data). Slow-ish: call from a thread."""
    errors: dict[str, str] = {}
    base = {
        "schema": SCHEMA,
        "app": _safe(errors, "app", lambda: _app(errors)),
        "system": _safe(errors, "system", _system),
        "locale": _safe(errors, "locale", _locale),
        "hardware": _safe(errors, "hardware", _hardware),
        "storage": _safe(errors, "storage", lambda: _storage(workspace)),
        "runtimes": _safe(errors, "runtimes", _runtimes),
        "packages": _safe(errors, "packages", _packages),
        "errors": errors,
    }
    return base


def fingerprint_id(base: dict[str, Any]) -> str:
    """Stable id of the base fingerprint, without the volatile numbers (free space/memory)."""
    stable = json.loads(json.dumps(base, default=str))
    stable.pop("errors", None)
    (stable.get("hardware") or {}).pop("memory_available", None)
    for vol in (stable.get("storage") or {}).values():
        if isinstance(vol, dict):
            vol.pop("free", None)
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()[:16]


def refresh_base(workspace: str | None = None) -> dict[str, Any]:
    """Compute and cache the base fingerprint (the startup thread; also when supply changed)."""
    global _base, _base_gen, _ready_at
    gen = _supply_generation()
    base = compute_base(workspace)
    with _lock:
        _base, _base_gen, _ready_at = base, gen, time.time()
    logger.info("env_fingerprint_ready ts=%.3f", _ready_at)
    return base


def base(workspace: str | None = None) -> dict[str, Any]:
    with _lock:
        cached, gen = _base, _base_gen
    if cached is not None and gen == _supply_generation():
        return cached
    return refresh_base(workspace)


def ready_at() -> float | None:
    with _lock:
        return _ready_at


def _reset_for_tests() -> None:
    global _base, _base_gen, _ready_at
    with _lock:
        _base, _base_gen, _ready_at = None, None, None


# -- whitelist -------------------------------------------------------------------
# The only keys that may appear in the output. A dict value means "these sub-keys";
# True means a scalar (or list of scalars); {"*": ...} means any key of that shape
# (component names), and anything not listed is dropped, so a new source that
# starts returning more (an environment dump, a host name) cannot reach disk.
_VOLUME = {"fs_type": True, "drive_type": True, "total": True, "free": True, "network": True, "quota": True}
_BASE_TREE: dict[str, Any] = {
    "schema": True,
    "app": {"spec_hash": True, "bundle_version": True, "source_revision": True, "bundle_sha256": True,
            "components": {"*": {"version": True, "sha256": True}}},
    "system": {"system": True, "release": True, "version": True, "machine": True},
    "locale": {"codepages": True, "preferred_encoding": True, "ui_language": True},
    "hardware": {"cpu_count": True, "memory_total": True, "memory_available": True},
    "storage": {"temp": _VOLUME, "workspace": _VOLUME, "errors": {"*": True}},
    "runtimes": {"python": True, "java_present": True, "dotnet_present": True, "dotnet_majors": True,
                 "wine_present": True},
    "packages": {k: True for k in _KEY_PACKAGES},
    "errors": {"*": True},
}
_TREE: dict[str, Any] = {
    "schema": True, "env_fp_id": True, "base": _BASE_TREE,
    "path_features": {k: True for k in (
        "non_ascii", "has_space", "has_cjk", "length", "longest_under_node", "on_onedrive", "is_unc",
        "is_link_or_junction", "drive_type", "long_paths_enabled", "short_names_in_use")} | {"errors": {"*": True}},
    "at_start": {"memory_available": True, "disk_free": True},
    "tool": {"name": True, "version": True, "source": True, "program": True, "size": True,
             "mtime_ns": True, "errors": {"*": True}},
    "errors": {"*": True},
}


def _scalar(v: Any) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def whitelist(value: Any, tree: Any) -> Any:
    """``value`` reduced to what ``tree`` names; unknown keys and non-scalar leaves are dropped."""
    if tree is True:
        if _scalar(value):
            return value
        if isinstance(value, (list, tuple)) and all(_scalar(v) for v in value):
            return list(value)
        return None
    if not isinstance(value, dict):
        return None if value is None else None
    out: dict[str, Any] = {}
    wild = tree.get("*")
    for k, v in value.items():
        sub = tree.get(k, wild)
        if sub is None:
            continue
        out[str(k)] = whitelist(v, sub)
    return out


# -- per node ------------------------------------------------------------------

def _has_cjk(s: str) -> bool:
    return any("぀" <= c <= "ヿ" or "㐀" <= c <= "鿿" or "가" <= c <= "힯"
               or "豈" <= c <= "﫿" for c in s)


def _longest_path(root: str) -> int:
    longest, seen = len(root), 0
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != run_records.RUN_SUBDIR]
        for name in files:
            longest = max(longest, len(os.path.join(dirpath, name)))
        seen += len(files)
        if seen > _MAX_WALK:
            break
    return longest


def _on_onedrive(path: str) -> bool:
    from topdown_agent.path_bounds import str_within
    low = os.path.normcase(os.path.abspath(path))
    if any(c.startswith("onedrive") for c in Path(low).parts):
        return True
    for var in _ONEDRIVE_VARS:
        val = os.environ.get(var)          # compared, never stored
        if val and str_within(val, low):
            return True
    return False


def _long_paths_enabled() -> bool | None:
    if sys.platform != "win32":
        return None
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as k:
        return bool(winreg.QueryValueEx(k, "LongPathsEnabled")[0])


def _short_names_in_use(path: str) -> bool | None:
    """Windows: whether the path has a distinct 8.3 form (so short names exist on its volume)."""
    if sys.platform != "win32":
        return None
    import ctypes
    buf = ctypes.create_unicode_buffer(32768)
    n = ctypes.windll.kernel32.GetShortPathNameW(os.path.abspath(path), buf, 32768)  # type: ignore[attr-defined]
    return bool(n) and buf.value.casefold() != os.path.abspath(path).casefold()


def path_features(node_dir: str | Path) -> dict[str, Any]:
    """Booleans and numbers about the path shape; the path itself is never recorded."""
    errors: dict[str, str] = {}
    p = os.path.abspath(os.fspath(node_dir))
    from topdown_agent.path_bounds import is_link_or_junction
    out = {
        "non_ascii": not p.isascii(),
        "has_space": " " in p,
        "has_cjk": _has_cjk(p),
        "length": len(p),
        "longest_under_node": _safe(errors, "longest_under_node", lambda: _longest_path(p)),
        "on_onedrive": _safe(errors, "on_onedrive", lambda: _on_onedrive(p)),
        "is_unc": p.startswith("\\\\") or p.startswith("//"),
        "is_link_or_junction": _safe(errors, "is_link", lambda: any(
            is_link_or_junction(a) for a in [p, *map(str, Path(p).parents)][:6])),
        "drive_type": _safe(errors, "drive_type", lambda: _volume(p)["drive_type"]),
        "long_paths_enabled": _safe(errors, "long_paths_enabled", _long_paths_enabled),
        "short_names_in_use": _safe(errors, "short_names_in_use", lambda: _short_names_in_use(p)),
    }
    if errors:
        out["errors"] = errors
    return out


def tool_identity(name: str, version: str | None, program: str | None, source: str | None,
                  redactor: Redactor) -> dict[str, Any]:
    errors: dict[str, str] = {}
    out: dict[str, Any] = {"name": name, "version": version, "source": source,
                           "program": redactor.path(program) if program else None,
                           "size": None, "mtime_ns": None}
    if program:
        try:
            st = os.stat(program)
            out["size"], out["mtime_ns"] = st.st_size, st.st_mtime_ns
        except OSError as exc:
            errors["stat"] = type(exc).__name__
    if errors:
        out["errors"] = errors
    return out


def _scrub(value: Any, redactor: Redactor) -> Any:
    """Last line of defence: a path-shaped string anywhere in the output is redacted."""
    if isinstance(value, str):
        return redactor.path(value) if value[:1] in "/\\" or value[1:3] in (":/", ":\\") else redactor.text(value)
    if isinstance(value, dict):
        return {k: _scrub(v, redactor) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v, redactor) for v in value]
    return value


def node_document(node_dir: str | Path, tool: dict[str, Any] | None, redactor: Redactor,
                  workspace: str | None = None) -> dict[str, Any]:
    errors: dict[str, str] = {}
    b = base(workspace)
    start: dict[str, Any] = {}
    hw = _safe(errors, "start.memory", _hardware)
    start["memory_available"] = (hw or {}).get("memory_available")
    start["disk_free"] = _safe(errors, "start.disk", lambda: _volume(os.fspath(node_dir))["free"])
    doc = {"schema": SCHEMA, "env_fp_id": fingerprint_id(b), "base": b,
           "path_features": path_features(node_dir), "at_start": start, "tool": tool,
           "errors": errors}
    return _scrub(whitelist(doc, _TREE), redactor)


def write_node_env(node_dir: str | Path, tool: dict[str, Any] | None = None,
                   workspace: str | None = None, redactor: Redactor | None = None) -> None:
    """Write ``<node_dir>/.run/env.json``. Blocking: call from a thread. Never raises."""
    try:
        doc = node_document(node_dir, tool, redactor or Redactor.from_env(workspace=workspace), workspace)
        run_records.write_json_atomic(run_records.run_dir(node_dir) / ENV_FILE, doc)
    except Exception:  # noqa: BLE001 - the mirror must not fail a run
        logger.warning("env fingerprint not written for %s", node_dir, exc_info=True)


def start_node_env(node_dir: str | Path, *, tool: str, version: str | None, program: str | None,
                   configured: bool, bundled_tools: Any = None) -> threading.Thread | None:
    """Fire-and-forget: write ``.run/env.json`` on a daemon thread, off the start path.

    Returns the thread (tests join it); the caller does not wait. Never raises.
    """
    def work() -> None:
        try:
            workspace = os.environ.get("STUDIO_WORKSPACE") or None
            red = Redactor.from_env(workspace=workspace, app_root=str(Path(__file__).resolve().parents[2]))
            from topdown_agent.service import tool_supply
            bundled = tool_supply.is_bundled(tool, configured, bundled_tools)   # reads bundle.json: here, not on the loop
            source = "bundled" if bundled else ("configured" if configured else "installed")
            write_node_env(node_dir, tool_identity(tool, version, program, source, red),
                           workspace=workspace, redactor=red)
        except Exception:  # noqa: BLE001 - initialization must not fail a run
            logger.warning("env fingerprint worker failed", exc_info=True)

    try:
        t = threading.Thread(target=work, name="env-fingerprint", daemon=True)
        t.start()
        return t
    except Exception:  # noqa: BLE001
        logger.warning("env fingerprint thread not started", exc_info=True)
        return None
