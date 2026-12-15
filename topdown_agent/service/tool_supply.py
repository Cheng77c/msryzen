"""Where each tool's program comes from, and whether that source is any good.

Six source states, one per tool at any moment, each with a reason a customer can read:

  bundled     shipped in the package (or, with no bundle manifest, the deployment's own)
  installed   found on this machine by the detection (service/tool_discovery.py)
  configured  the user pointed the tool at a program in settings
  missing     none of the above has it, and a finished scan looked
  unverified  none of the above has it, but the scan has not finished (or never ran):
              unknown, not "missing" — nothing is refused and no template is greyed
  broken      there is a program, but it cannot be used: no Java / the .NET its tool needs, a version
              outside `supported_versions`, or a license that is not valid
  disabled    switched off in settings (decided in tool_status, which owns "can it run")

`resolve` is the only place that picks a program for a tool; `ToolService.locate`
and `ToolService.supply` both call it. Precedence:

  1. configured     (tool-settings.json `paths`) — the user's own choice
  2. bundled        the explicit deployment `[tools.X].binary`, `binary.under` via
                    `[roots]`, or package bundle when the bundle carries the tool
  3. installed      the newest detected usable program on this machine
  4. PATH           `binary.program` resolved on `PATH`
  5. missing

A bundled tool whose own file is absent falls back to a detected one rather than
failing (a developer tree without configured roots, a slim bundle with an
unlisted tool).

Detection (`detect`) runs in the background at startup and on demand. The time limit
is a hard one on the whole run (the scan and the Java/.NET probe); what it did not get
to is recorded as incomplete, merged into the last result rather than replacing it, and
a tool the unfinished scan did not find is `unverified`, never "missing". Scans are
numbered when they start and only a later one may overwrite an earlier one's result.
`resolve` only reads the in-memory result, so asking is cheap, never scans and never reads
the cache file: the background detection loads it, and until then the result is unknown
(`unverified`). The version of a program is always the file's own (a registry or configured
value is a labelled fallback), read between two looks at the file's identity.

Sync file IO: call through asyncio.to_thread from async code.
"""
from __future__ import annotations

import fnmatch
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal, Mapping

from topdown_agent.common.atomic import write_json_atomic
from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.launcher import offline_packs

from . import tool_discovery, tool_settings, toolpacks, trust
from .pack_check import DETECTION_PENDING, PROGRAM_NOT_LOCATED, _find, effective_launcher

logger = logging.getLogger(__name__)

BUNDLED, INSTALLED, CONFIGURED, MISSING, BROKEN, DISABLED = (
    "bundled", "installed", "configured", "missing", "broken", "disabled")
UNVERIFIED = "unverified"

#: Startup detection budget (seconds). Detection runs off the startup path; this
#: only bounds how long it may keep a worker thread busy.
DETECT_BUDGET_SECONDS = 10.0

CACHE_FILE = "supply-cache.json"
CACHE_SCHEMA = 1

def __getattr__(name: str) -> Any:
    """``LICENSED``: the registered tools whose meta.yml says ``requires.license`` (FR-BYO-1),
    checked only when the program came from the customer, never for a bundled one. Computed
    on use: this module is imported while the tool declarations load."""
    if name == "LICENSED":
        from .specs import TOOL_SPECS
        return frozenset(n for n, s in TOOL_SPECS.items() if s.license_required)
    if name in ("ImportedPackResult", "OfflineImportError", "import_offline_pack", "import_offline_packs"):
        return getattr(offline_packs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

DETECT_ONLY_REASON = "产品暂时没有对应的工具定义，只检测、不能直接运行"


@dataclass(frozen=True, slots=True)
class Supply:
    tool: str
    state: str                       # bundled / installed / configured / missing / unverified / broken
    binary: str
    launcher: str | None
    reason: str | None = None
    version: str | None = None
    version_source: str | None = None   # file_resource / file_name / registry / config (see _read_version)
    reason_code: str | None = None      # BLOCKED_BY_SMART_APP_CONTROL when Windows refuses the program's files
    located: bool = True                # False: `binary` is only the unresolved default name


# ── what the bundle carries ──────────────────────────────────────────────

ENV_BUNDLE_JSON = "TOPDOWN_BUNDLE_JSON"


def _bundle_json_path() -> Path | None:
    if raw := os.environ.get(ENV_BUNDLE_JSON, "").strip():
        return Path(raw)
    from topdown_agent.config import settings
    if here := settings.tool_service_config_env_dir():
        for d in (here, *list(here.parents)[:3]):
            if (d / "bundle.json").is_file():
                return d / "bundle.json"
    return None


def bundle_tools() -> dict[str, bool] | None:
    """{tool: bundled?} from bundle.json's `tools`; None when the package has no such list.

    No bundle.json at all (the Linux image, a development tree) and an old
    bundle.json without `tools` both read as None; `is_bundled` tells them apart
    by whether a deployment config names the tool.
    """
    p = _bundle_json_path()
    if p is None:
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8")).get("tools")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(raw, dict):
        return None
    return {str(k): bool(v.get("bundled")) if isinstance(v, dict) else bool(v)
            for k, v in raw.items()}


def is_bundled(name: str, has_config: bool, config_list: frozenset[str] | None = None) -> bool:
    """Whether the package carries `name`: bundle.json's list, else the config's `[supply]` list.

    The config list exists because the generated tool_service.windows.toml is the
    one file the runtime is certain to find; bundle.json is the build's record.
    """
    listed = bundle_tools()
    if listed is not None:
        return listed.get(name, False)
    if config_list is not None:
        return name in config_list
    if _bundle_json_path() is not None:     # a bundle from before the list existed
        return has_config
    return True                              # no bundle manifest: nothing is cut


# ── runtime facts ────────────────────────────────────────────────────────

_facts_lock = threading.Lock()
_facts: dict[str, Any] | None = None


def _probe_runtimes() -> dict[str, Any]:
    """Java on PATH; the .NET runtimes `dotnet --list-runtimes` reports (majors).

    Runs `java`/`dotnet` themselves (the runtimes), never a candidate program.
    """
    java = shutil.which("java")
    dotnet = shutil.which("dotnet")
    majors: list[int] = []
    if dotnet:
        try:
            out = subprocess.run([dotnet, "--list-runtimes"], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", timeout=5, check=False).stdout
            majors = sorted({int(m.group(1)) for m in
                             re.finditer(r"^Microsoft\.NETCore\.App (\d+)\.", out, re.M)})
        except (OSError, subprocess.SubprocessError, ValueError):
            majors = []
    return {"java": bool(java), "dotnet": bool(dotnet), "dotnet_path": dotnet,
            "dotnet_majors": majors}


def runtime_facts(*, refresh: bool = False) -> dict[str, Any]:
    global _facts
    with _facts_lock:
        if _facts is not None and not refresh:
            return _facts
    probed = _probe_runtimes()
    with _facts_lock:
        _facts = probed
    return probed


def _cheap_runtime_facts() -> dict[str, Any]:
    """Without running anything: what was probed, or just whether the launchers are on PATH."""
    with _facts_lock:
        if _facts is not None:
            return _facts
    dotnet = shutil.which("dotnet")
    return {"java": bool(shutil.which("java")), "dotnet": bool(dotnet), "dotnet_path": dotnet,
            "dotnet_majors": None}


_live_supply_cache: tuple[str, int, int, dict[str, str], dict[str, str]] | None = None


def _effective_tool_config_path() -> Path | None:
    from topdown_agent.config import settings
    from topdown_agent.service import limits as _limits
    raw = (settings.tool_service_config_env() or "").strip()
    if raw:
        return Path(raw).expanduser()
    resolved, _ = _limits.resolve_config()
    return resolved


def _parse_supply_section(supply: object) -> tuple[dict[str, str], dict[str, str]]:
    if not isinstance(supply, dict):
        return {}, {}
    runtimes = {k: str(supply[k]) for k in ("java", "dotnet") if isinstance(supply.get(k), str) and supply[k]}
    raw_mods = supply.get("runtime_modules")
    modules = (
        {k: str(raw_mods[k]) for k in ("java", "dotnet") if isinstance(raw_mods.get(k), str) and raw_mods[k]}
        if isinstance(raw_mods, dict)
        else {}
    )
    return runtimes, modules


def _live_config_supply() -> tuple[dict[str, str], dict[str, str]]:
    """Read ``[supply]`` runtime paths and ``[supply.runtime_modules]`` from the effective config."""
    global _live_supply_cache
    path = _effective_tool_config_path()
    if path is None:
        return {}, {}
    try:
        st = path.stat()
    except OSError:
        return {}, {}
    key_path = str(path)
    cached = _live_supply_cache
    if cached is not None and cached[0] == key_path and cached[1] == st.st_mtime_ns and cached[2] == st.st_size:
        return cached[3], cached[4]
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, {}
    runtimes, modules = _parse_supply_section(data.get("supply"))
    _live_supply_cache = (key_path, st.st_mtime_ns, st.st_size, runtimes, modules)
    return runtimes, modules


def _live_config_runtimes() -> dict[str, str]:
    return _live_config_supply()[0]


def _live_config_runtime_modules() -> dict[str, str]:
    return _live_config_supply()[1]


def _bundled_runtime(kind: str, runtimes: Mapping[str, str] | None) -> str | None:
    """The package's own `java` / `dotnet` as the config spells it, when that file is there."""
    path = (runtimes or {}).get(kind) or _live_config_runtimes().get(kind)
    return path if path and _find(path) is not None else None


def _dotnet_majors(dotnet: str) -> list[int] | None:
    """The .NET runtimes installed beside a `dotnet`, read from its folders (nothing is run); None if unreadable."""
    found = _find(dotnet)
    if found is None:
        return None
    shared = Path(os.path.realpath(found)).parent / "shared" / "Microsoft.NETCore.App"
    try:
        names = [d.name for d in shared.iterdir() if d.is_dir()]
    except OSError:
        return None
    return sorted({int(m.group(1)) for n in names if (m := re.match(r"(\d+)\.", n))})


_ROLL_MAJOR = frozenset({"major", "latestmajor"})


def _declared_dotnet(tool: str | None) -> tuple[int, int | None] | None:
    """The .NET major a tool's meta.yml says its program needs (`binary.runtime_version`): used
    when the dll has no `.runtimeconfig.json` of its own. None makes no claim."""
    from .specs import TOOL_SPECS
    return getattr(TOOL_SPECS.get(tool or ""), "dotnet_requires", None)


def _runtimeconfig_need(dll: str) -> tuple[int, int | None] | None:
    """The .NET major a dll asks for in its own `<dll>.runtimeconfig.json`, as (lowest, highest or None).

    The framework's version is the floor; the roll-forward policy says whether a newer major will
    do (Major / LatestMajor) or the same major is needed (the default and the rest). None when the
    file is absent or unreadable, or names no Microsoft.NETCore.App (self-contained): the caller
    falls back on the tool's declaration.
    """
    try:
        opts = json.loads(Path(dll[:-4] + ".runtimeconfig.json").read_text(encoding="utf-8-sig"))["runtimeOptions"]
        frameworks = [opts["framework"]] if isinstance(opts.get("framework"), dict) else []
        frameworks += [f for f in (opts.get("frameworks") or []) if isinstance(f, dict)]
        fw = next(f for f in frameworks if f.get("name") == "Microsoft.NETCore.App")
        major = int(str(fw["version"]).split(".")[0])
    except (OSError, ValueError, KeyError, TypeError, StopIteration, AttributeError):
        return None
    props = opts.get("configProperties")
    roll = str(opts.get("rollForward") or (props.get("System.Runtime.RollForward")
                                           if isinstance(props, dict) else None) or "").lower()
    return (major, None) if roll in _ROLL_MAJOR else (major, major)


def _dotnet_label(need: tuple[int, int | None] | None) -> str:
    if need is None:
        return ".NET"
    lo, hi = need
    return f".NET {lo}" if hi == lo else f".NET {lo} 或更高" if hi is None else f".NET {lo}～{hi}"


def _dotnet_fits(major: int, need: tuple[int, int | None] | None) -> bool:
    return need is None or (major >= need[0] and (need[1] is None or major <= need[1]))


def _missing_java_message(runtime_modules: Mapping[str, str]) -> str:
    java_mod = runtime_modules.get("java")
    if java_mod:
        return f"缺少 Java 运行环境：该工具是 Java 程序，请运行 msryzen tools install {java_mod} 后重新检测"
    return "缺少 Java 运行环境：该工具是 Java 程序，请先安装 Java 后重新检测"


def _missing_dotnet_message(
    label: str,
    need: tuple[int, int | None] | None,
    seen: str | None,
    runtime_modules: Mapping[str, str],
) -> str:
    dotnet_mod = runtime_modules.get("dotnet")
    managed = bool(dotnet_mod and _dotnet_fits(8, need))
    if seen is None:
        if managed:
            return f"缺少 {label} 运行库：该工具需要 {label}，请运行 msryzen tools install {dotnet_mod} 后重新检测"
        return f"缺少 {label} 运行库：该工具需要 {label}，请先安装后重新检测"
    if managed:
        return f"缺少 {label} 运行库：本机只有 {seen}，该工具需要 {label}；可运行 msryzen tools install {dotnet_mod} 后重新检测"
    return f"缺少 {label} 运行库：本机只有 {seen}，该工具需要 {label}"


def _launcher_for(path: str, facts: dict[str, Any], runtimes: Mapping[str, str] | None,
                  tool: str | None = None) -> tuple[str | None, str | None]:
    """(launcher, problem) for a customer's program: a jar needs Java, a dll needs the .NET its tool declares.

    The package's own runtime is looked for first, then PATH. A launcher of None means
    the tool's builder starts bare `java` itself (jar) or the program needs none.
    """
    runtime_modules = _live_config_runtime_modules()
    low = path.lower()
    if low.endswith(".jar"):
        bundled = _bundled_runtime("java", runtimes)
        if bundled:
            return bundled, None
        if facts.get("java"):
            return None, None
        return None, _missing_java_message(runtime_modules)
    if low.endswith(".dll"):
        need = _runtimeconfig_need(path) or _declared_dotnet(tool)
        label = _dotnet_label(need)
        options: list[tuple[str, list[int] | None]] = []
        bundled = _bundled_runtime("dotnet", runtimes)
        if bundled:
            options.append((bundled, _dotnet_majors(bundled)))
        if facts.get("dotnet"):
            options.append((facts.get("dotnet_path") or "dotnet", facts.get("dotnet_majors")))
        for launcher, majors in options:
            if majors is None or any(_dotnet_fits(m, need) for m in majors) or (
                    need is None and not majors):
                return launcher, None
        if not options:
            return None, _missing_dotnet_message(label, need, None, runtime_modules)
        have = sorted({m for _l, ms in options for m in (ms or ())})
        seen = "、".join(f".NET {m}" for m in have) or "无"
        return None, _missing_dotnet_message(label, need, seen, runtime_modules)
    return None, None


# ── versions ─────────────────────────────────────────────────────────────

def _vtuple(v: str) -> tuple[int, ...] | None:
    nums = re.findall(r"\d+", v)
    return tuple(int(n) for n in nums[:4]) if nums else None


_CMP = re.compile(r"^\s*(>=|<=|==|>|<)\s*(\S+)\s*$")


def version_problem(version: str | None, supported: tuple[str, ...]) -> str | None:
    """Why `version` is outside `supported` ("<5", ">=4.0"), or None. No version, no claim."""
    if not supported or not version:
        return None
    have = _vtuple(version)
    if have is None:
        return None
    for rule in supported:
        m = _CMP.match(rule)
        want = _vtuple(m.group(2)) if m else None
        if m is None or want is None:
            continue                         # an unreadable rule makes no claim
        n = max(len(have), len(want))
        a, b = have + (0,) * (n - len(have)), want + (0,) * (n - len(want))
        op = m.group(1)
        ok = {">=": a >= b, "<=": a <= b, ">": a > b, "<": a < b, "==": a == b}[op]
        if not ok:
            return f"版本 {version} 不在支持范围（{'、'.join(supported)}）"
    return None


def _identity(path: str) -> list[int] | None:
    """[size, mtime_ns] of the file as it is now: what tells a replaced program from the one scanned."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns]


#: Re-reads of a file whose identity moved under the read, before the version is called unfinished.
_VERSION_READS = 3

_version_cache: dict[tuple[str, int, int], tuple[str | None, str | None]] = {}


def _file_version(path: str) -> tuple[str | None, str | None]:
    """(version, source) from the file itself: its PE version resource, else its name."""
    if path.lower().endswith((".exe", ".dll")):
        v = tool_discovery.pe_file_version(path)
        if v:
            return v, "file_resource"
    v = tool_discovery._version_from_name(path)
    return (v, "file_name") if v else (None, None)


_pending_reads: set[str] = set()
_readers: list[threading.Thread] = []


def _warm(path: str) -> None:
    """Read `path`'s version in the background; when it lands, drop the cached status."""
    with _state_lock:
        if path in _pending_reads:
            return
        _pending_reads.add(path)

    def run() -> None:
        try:
            _v, _s, settled = _read_version(path, read=True)
        finally:
            with _state_lock:
                _pending_reads.discard(path)
        if settled:
            changed()

    t = threading.Thread(target=run, name="tool-version-read", daemon=True)
    with _state_lock:
        _readers[:] = [r for r in _readers if r.is_alive()]
        _readers.append(t)
    t.start()


def flush_versions(timeout: float = 10.0) -> None:
    """Wait for the background version reads already started (tests)."""
    with _state_lock:
        pending = list(_readers)
    for r in pending:
        r.join(timeout)


def _read_version(path: str, scanned: Mapping[str, Any] | None = None,
                  fallback: str | None = None, read: bool = False) -> tuple[str | None, str | None, bool]:
    """(version, source, settled) of the file that will run.

    The version is the file's own. A registry value from the scan (only while the file is the
    one that was scanned) or the configured `fallback` stand in only when the file gives none,
    and `source` says which. The file's identity (size, mtime) is taken before the read and
    checked after it; if it moved the file is read again, and a file that never holds still
    is not settled: the answer is "unfinished", not a version that may belong to another file.

    A status query passes `read=False`: it never reads the program file, only what the background
    detection (or a background read this schedules) has already cached for the file's identity;
    a version not read yet is "unfinished" too.
    """
    for _ in range(_VERSION_READS):
        before = _identity(path)
        if before is None:
            return None, None, True
        key = (path, before[1], before[0])
        hit = _version_cache.get(key)
        if hit is None:
            if not read:
                _warm(path)
                return None, None, False
            hit = _file_version(path)
            if _identity(path) != before:
                continue
            if len(_version_cache) > 512:
                _version_cache.clear()
            _version_cache[key] = hit
        if hit[0]:
            return hit[0], hit[1], True
        if scanned and scanned.get("version") and scanned.get("identity") == before:
            return scanned["version"], scanned.get("version_source") or "registry", True
        if fallback:
            return fallback, "config", True
        return None, None, True
    return None, None, False


def program_version(path: str) -> str | None:
    """The version of a program file (read once per identity: a PE read is up to 256 MiB)."""
    return _read_version(path, read=True)[0]


# ── licenses (FR-BYO-1: only for what the customer installed) ────────────

def license_problem(tool: str, root: Path | None = None) -> str | None:
    from .specs import TOOL_SPECS
    if not getattr(TOOL_SPECS.get(tool), "license_required", False):
        return None
    entry = tool_settings.read_licenses(root).get(tool)
    if not entry or not entry.get("confirmed"):
        return "许可证无效：尚未确认持有该工具的合法许可证（商用须自行获得授权）"
    exp = entry.get("expires")
    if exp:
        try:
            if date.fromisoformat(str(exp)) < date.today():
                return f"许可证无效：已于 {exp} 过期"
        except ValueError:
            return "许可证无效：到期日期格式不正确"
    return None


# ── binding a registered tool to a known program ────────────────────────

def known_id(tool: str) -> str | None:
    """Return the suite/detect probe id for ``tool``, or None if no probe matches."""
    from .specs import TOOL_SPECS
    spec = TOOL_SPECS.get(tool)
    if spec is not None:
        pack = getattr(spec, "pack", None)
        if pack is not None and tool_discovery.program(pack.suite_id) is not None:
            return pack.suite_id
        shared = getattr(spec, "shares_program_with", "")
        if shared and tool_discovery.program(shared) is not None:
            return shared
    return tool if tool_discovery.program(tool) is not None else None


def bound_tools(known: str) -> list[str]:
    """Return registered tools bound to probe ``known`` or its declared companions."""
    from .specs import TOOL_SPECS
    prog = tool_discovery.program(known)
    ids = {known, *(prog.companions if prog is not None else ())}
    return sorted(n for n in TOOL_SPECS if known_id(n) in ids)


def detect_only() -> list[str]:
    """Return probed external programs with no bound registered tool."""
    return [p.id for p in tool_discovery.known_probes() if not bound_tools(p.id)]


def _is_single_binary_suite(spec: Any, kid: str) -> bool:
    return getattr(spec, "shares_program_with", "") == kid or len(bound_tools(kid)) <= 1


def _filenames(spec: Any, kid: str | None) -> tuple[str, ...]:
    """Return case-insensitive filename globs accepted for ``spec``."""
    prog = tool_discovery.program(kid) if kid is not None else None
    return tool_discovery.filenames_for_spec(
        spec, prog, single_binary=(kid is not None and _is_single_binary_suite(spec, kid)),
    )


# ── detection and its cache ──────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class Snapshot:
    candidates: tuple[dict[str, Any], ...]   # tool_discovery.Candidate fields
    complete: bool                           # internal full inventory (absence inference: MISSING vs UNVERIFIED)
    taken_at: float
    seconds: float
    partial: bool = False                    # scan ended at depth/entry limit with no errors (external complete=True)


_state_lock = threading.Lock()
_snapshot: Snapshot | None = None
_cache_loaded = False
_generation = 0
_seq = 0                    # numbers detections in the order they start
_committed = 0              # the number of the detection whose result is the current one
_settled = _partial = _failed = 0  # slow-step landed / limit-stopped partial / real failure
_floor = 0                  # detections numbered up to here are dead (a test reset): they commit nothing
_commit_n = 0               # counts every commit (a detection commits twice): the newest one is persisted
_in_flight: set[int] = set()
_pending_triggers = 0
_reset_epoch = 0
_triggers: list[threading.Thread] = []


def discovery_status() -> Literal["idle", "scanning", "ready"]:
    """Return the background discovery lifecycle state without performing I/O."""
    with _state_lock:
        if _pending_triggers > 0 or (_seq > _floor and _seq in _in_flight):
            return "scanning"
        if _snapshot is not None:
            return "ready"
        return "idle"


def trigger_detect(
    *,
    source: Any = None,
    root: Path | None = None,
    tools: Any = None,
    if_idle: bool = False,
) -> Literal["idle", "scanning", "ready"]:
    """Start a non-blocking background detection thread and return the current discovery status."""
    global _pending_triggers
    with _state_lock:
        scanning = _pending_triggers > 0 or (_seq > _floor and _seq in _in_flight)
        if if_idle and (scanning or _snapshot is not None):
            return "scanning" if scanning else "ready"
        _pending_triggers += 1
        epoch = _reset_epoch

    def _run() -> None:
        global _pending_triggers
        try:
            detect(source=source, root=root, tools=tools, _expected_epoch=epoch)
        finally:
            with _state_lock:
                if epoch == _reset_epoch:
                    _pending_triggers = max(0, _pending_triggers - 1)

    t = threading.Thread(target=_run, name="tool-detect-trigger", daemon=True)
    with _state_lock:
        _triggers[:] = [tr for tr in _triggers if tr.is_alive()]
        _triggers.append(t)
    t.start()
    return "scanning"


def flush_detect(timeout: float = 10.0) -> None:
    """Wait for background detection trigger threads already started (tests)."""
    with _state_lock:
        pending = list(_triggers)
    for tr in pending:
        tr.join(timeout)


def generation() -> int:
    """Bumped whenever detection or settings change what a tool resolves to."""
    return _generation


def _cache_path(root: Path | None) -> Path:
    return (root or tool_settings.registry_root()) / CACHE_FILE


def _load_cache(root: Path | None) -> Snapshot | None:
    try:
        raw = read_json(_cache_path(root), expected_type=dict)
        if raw.get("schema_version") != CACHE_SCHEMA or not isinstance(raw.get("candidates"), list):
            return None
        cands = tuple(c for c in raw["candidates"]
                      if isinstance(c, dict) and isinstance(c.get("tool"), str)
                      and isinstance(c.get("path"), str))
        return Snapshot(cands, False, float(raw.get("taken_at", 0.0)), float(raw.get("seconds", 0.0)))
    except (OSError, ValueError, TypeError, StateFileCorrupt, RecursionError):
        return None                           # a damaged cache is a cache miss, never an error


def _write_cache(snap: Snapshot, root: Path | None) -> None:
    try:
        write_json_atomic(_cache_path(root), {
            "schema_version": CACHE_SCHEMA, "taken_at": snap.taken_at,
            "seconds": snap.seconds, "candidates": list(snap.candidates),
        }, indent=None)
    except OSError as exc:  # isolation point: a new tool scan can rebuild the cache.
        logger.warning("could not write the tool supply cache (errno=%s)", exc.errno)


_load_lock = threading.Lock()           # one reader of the cache file at a time; never held with `_state_lock`
_write_lock = threading.Lock()          # serialises cache-file writes; never held with `_state_lock`


def load_cache(root: Path | None = None, *, _expected_epoch: int | None = None) -> None:
    """Read the cache file into memory, once; ignore results superseded by a reset."""
    global _snapshot, _cache_loaded
    with _load_lock:
        with _state_lock:
            epoch = _reset_epoch if _expected_epoch is None else _expected_epoch
            if _cache_loaded or _reset_epoch != epoch:
                return
        loaded = _load_cache(root)
        with _state_lock:
            if not _cache_loaded and _reset_epoch == epoch:
                _snapshot = loaded if _snapshot is None else _snapshot
                _cache_loaded = True


_writers: list[threading.Thread] = []


def _persist(snap: Snapshot, ticket: int, root: Path | None) -> None:
    """Write the cache file for a committed snapshot, unless a newer one has been committed since."""
    with _write_lock:
        if ticket == _commit_n:
            _write_cache(snap, root)


def _persist_in_background(snap: Snapshot, ticket: int, root: Path | None) -> None:
    t = threading.Thread(target=_persist, args=(snap, ticket, root), name="tool-cache-write",
                         daemon=True)
    with _state_lock:
        _writers[:] = [w for w in _writers if w.is_alive()]
        _writers.append(t)
    t.start()


def flush_cache(timeout: float = 10.0) -> None:
    """Wait for the background cache writes already started (tests; shutdown)."""
    with _state_lock:
        pending = list(_writers)
    for w in pending:
        w.join(timeout)


def snapshot(root: Path | None = None) -> Snapshot | None:
    """The last detection, from memory only. No disk, however slow: `None` until the
    background detection has loaded the cache file or finished a scan."""
    with _state_lock:
        return _snapshot


#: How long the scan may keep going in the background once the startup budget is spent.
BACKGROUND_LIMIT_SECONDS = 300.0


def _rows(sink: list[tool_discovery.Candidate],
          versions: Mapping[str, tuple[str | None, str | None]] | None = None) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for c in list(sink):
        version, vsrc = c.version, c.version_source
        if versions and c.path in versions and versions[c.path][0]:
            version, vsrc = versions[c.path]       # the file's own, over what the registry says
        rows[c.path] = {"tool": c.tool, "path": c.path, "version": version, "found_by": c.found_by,
                        "version_source": vsrc,
                        "identity": list(c.identity) if c.identity else None}
    return rows


def _limit_only_reports(reports: Any) -> bool:
    return bool(reports) and all(
        isinstance(r, Mapping) and r.get("stop_reason") == "limit" and not r.get("unreadable") for r in reports
    )


def _begin_detect(root: Path | None, expected_epoch: int | None) -> int | None:
    """Load cache and allocate a detection ticket, returning None if a reset superseded this epoch."""
    global _seq, _settled, _partial, _failed
    with _state_lock:
        epoch = _reset_epoch if expected_epoch is None else expected_epoch
        if _reset_epoch != epoch:
            return None
    load_cache(root, _expected_epoch=epoch)    # this runs in the background, never under a query
    with _state_lock:
        if _reset_epoch != epoch:
            return None
        _seq += 1
        ticket = _seq
        _in_flight.add(ticket)
        _settled = _partial = _failed = 0      # the new detection has not finished its slow step
        return ticket


def detect(*, source: Any = None, budget: float = DETECT_BUDGET_SECONDS,
           root: Path | None = None, tools: Any = None,
           _expected_epoch: int | None = None) -> Snapshot:
    """Scan this machine for known programs within `budget` seconds (blocking).

    Step 1 checks existence (registry, App Paths, PATH, install roots) with no file opens; a full
    pass commits `Snapshot.complete=True` so unfound tools become `missing`, while an unfinished or
    limit-truncated scan keeps `Snapshot.complete=False` (merged with prior results; unfound tools
    stay `unverified`). Step 2 probes versions and Java/.NET facts in the background up to
    BACKGROUND_LIMIT_SECONDS. Commits are ticket-numbered so older scans never overwrite newer ones.
    """
    ticket = _begin_detect(root, _expected_epoch)
    if ticket is None:
        return Snapshot((), False, time.time(), 0.0)
    t0 = time.monotonic()
    deadline = t0 + budget
    hard = t0 + max(budget, BACKGROUND_LIMIT_SECONDS)
    box: dict[str, Any] = {"hit": False, "failed": False, "partial": False, "scan_committed": False}
    box_lock = threading.Lock()
    sink: list[tool_discovery.Candidate] = []
    all_done = threading.Event()

    def superseded() -> bool:
        return ticket != _seq                  # a later detection started (or a test reset): this one is moot

    def stop() -> bool:
        if superseded():
            box["superseded"] = True
            return True
        if time.monotonic() > hard:
            box["hit"] = True
            return True
        return False

    def scan_snapshot(complete: bool, versions: Any = None, *, partial: bool = False) -> Snapshot:
        rows = _rows(sink, versions)
        if not complete:                       # merge the last result: from memory, no disk
            prior = snapshot(root)             # (a program gone since is dropped when it is looked up)
            for c in (prior.candidates if prior else ()):
                rows.setdefault(c["path"], c)
        return Snapshot(tuple(rows.values()), complete, time.time(), round(time.monotonic() - t0, 3), partial)

    def work() -> None:
        global _settled, _partial, _failed
        try:
            try:                               # step 1: is it there
                discovered = tool_discovery.discover(source, *(() if tools is None else (tools,)),
                                                     stop=stop, sink=sink, read_versions=False)
                if getattr(discovered, "complete", True) is False:
                    box["partial" if _limit_only_reports(getattr(discovered, "reports", None)) else "failed"] = True
            except Exception:                  # noqa: BLE001 — a scan that fails is an incomplete scan
                box["failed"] = True
            if superseded():
                return                         # a later detection owns the result now
            scan_finished = not box["failed"] and not box["hit"]
            scan_partial = scan_finished and box["partial"]
            # Internal inventory completeness excludes limit-truncated scans so absence stays UNVERIFIED.
            snap_complete = scan_finished and not scan_partial
            with box_lock:
                _commit(scan_snapshot(snap_complete, partial=scan_partial), ticket, root)
                box["scan_committed"] = True
            versions, facts = None, None
            slow_ok = not box["failed"]
            tool_discovery.set_read_stop(stop)  # a PE read stops between chunks when told to
            try:
                if slow_ok:
                    versions = {}
                    for c in list(sink):
                        v, vs, fin = _read_version(c.path, read=True)
                        versions[c.path] = (v, vs)
                        slow_ok = slow_ok and fin      # a file that kept changing is not read yet
                    try:
                        facts = _probe_runtimes()
                    except Exception:          # noqa: BLE001
                        facts = None
                        slow_ok = False
            except trust.ReadStopped:
                return                         # out of time or replaced: the slow step did not land
            finally:
                tool_discovery.set_read_stop(None)
            snap = scan_snapshot(snap_complete, versions, partial=scan_partial and slow_ok)
            _commit(snap, ticket, root, facts=facts)
            with _state_lock:
                # "settled" means this detection's slow step really landed: still the latest one
                if ticket == _committed and ticket == _seq and scan_finished and slow_ok:
                    _settled = ticket
                    _partial = ticket if scan_partial else 0
        except Exception:                      # noqa: BLE001 — never an unhandled thread death
            pass
        finally:
            with _state_lock:                  # it ended without settling and nothing newer took over: a failure,
                _in_flight.discard(ticket)
                if ticket == _seq and _settled != ticket:
                    _failed = ticket
            all_done.set()

    worker = threading.Thread(target=work, name=f"tool-detect-{ticket}", daemon=True)
    worker.start()
    all_done.wait(max(0.0, deadline - time.monotonic()))
    with box_lock:
        if not box["scan_committed"]:          # the scan itself is still going: say so, keep going
            _commit(scan_snapshot(False), ticket, root)
    return snapshot(root) or scan_snapshot(False)


def _commit(snap: Snapshot, ticket: int, root: Path | None, *, facts: Any = None) -> bool:
    """Make `snap` the current result, unless a later-started detection has committed already.

    The snapshot, the Java/.NET facts and the generation move together, in one step under one
    lock: an older scan can overwrite none of them once a newer one landed. A persisted write
    is dropped when a later commit exists.
    """
    global _snapshot, _cache_loaded, _generation, _committed, _commit_n, _facts
    with _state_lock:
        if ticket <= _floor or ticket < _committed:
            return False
        _snapshot, _cache_loaded, _committed = snap, True, ticket
        _commit_n += 1
        n = _commit_n
        _generation += 1
        if facts is not None:
            with _facts_lock:
                _facts = facts
    _persist_in_background(snap, n, root)
    changed()
    return True


def changed() -> None:
    """Settings or detection changed: drop what was cached about availability."""
    global _generation
    with _state_lock:
        _generation += 1
    from . import tool_status
    tool_status.invalidate()


def _reset_for_tests() -> None:
    global _snapshot, _cache_loaded, _facts, _seq, _committed, _commit_n, _settled, _partial, _floor, _failed
    global _live_supply_cache, _pending_triggers, _reset_epoch
    with _state_lock:
        # the numbers never go back: a detection a previous test left running keeps a ticket the next
        # test's detections cannot share, and it is told it is replaced (`_seq` moved) and may commit nothing
        _seq += 1
        _floor = _seq
        _reset_epoch += 1
        _snapshot, _cache_loaded, _committed, _commit_n, _settled, _partial, _failed = None, False, 0, 0, 0, 0, 0
        _in_flight.clear()
        _pending_triggers = 0
        _triggers.clear()
    with _facts_lock:
        _facts = None
    _live_supply_cache = None
    _version_cache.clear()


# ── choosing a program ───────────────────────────────────────────────────

def _detected(tool: str, root: Path | None) -> dict[str, Any] | None:
    from .specs import TOOL_SPECS
    kid = known_id(tool)
    snap = snapshot(root)
    prog = tool_discovery.program(kid) if kid is not None else None
    if kid is None or snap is None or prog is None:
        return None
    spec = TOOL_SPECS.get(tool)
    globs = _filenames(spec, kid) if spec is not None else prog.files
    primary = globs[0].lower()
    rows = [
        c for c in snap.candidates
        if c["tool"] == kid and os.path.isfile(c["path"])
        and any(fnmatch.fnmatchcase(os.path.basename(c["path"]).lower(), g.lower()) for g in globs)
    ]
    if not rows:
        return None
    return max(rows, key=lambda c: (
        os.path.basename(c["path"]).lower() == primary, _vtuple(c.get("version") or "") or (), c["path"],
    ))


@dataclass(frozen=True, slots=True)
class Checked:
    problem: str | None
    kind: str | None            # missing / broken when there is a problem
    version: str | None
    launcher: str | None        # what starts the program (a jar's Java, a dll's dotnet), else None
    version_source: str | None = None


def check_candidate(tool: str, path: str, supported: tuple[str, ...], *,
                    from_customer: bool, facts: dict[str, Any] | None = None,
                    root: Path | None = None, runtimes: Mapping[str, str] | None = None,
                    scanned: Mapping[str, Any] | None = None) -> Checked:
    """Whether a program a customer pointed at or installed can be used, and what starts it.

    `kind` is `missing` (no such file) or `broken` (it is there but cannot be used).
    """
    if not os.path.isfile(path):
        return Checked(f"程序不存在：{path}", MISSING, None, None)
    if not _startable(path):
        return Checked(f"程序没有执行权限：{path}", BROKEN, None, None)
    version, vsrc, settled = _read_version(path, scanned)
    if not settled and supported:
        return Checked(f"程序文件正在变化，暂时无法确认版本：{path}；稍后会自动更新", UNVERIFIED,
                       None, None)
    launcher, prob = _launcher_for(path, facts or _cheap_runtime_facts(), runtimes, tool)
    if prob:
        return Checked(prob, BROKEN, version, None, vsrc)
    prob = version_problem(version, supported)
    if prob:
        return Checked(prob, BROKEN, version, launcher, vsrc)
    if from_customer:
        prob = license_problem(tool, root)
        if prob:
            return Checked(prob, BROKEN, version, launcher, vsrc)
    return Checked(None, None, version, launcher, vsrc)


def _startable(path: str) -> bool:
    low = path.lower()
    if low.endswith((".jar", ".dll")):
        return True                           # run by java / dotnet, not by its mode bits
    if os.name == "nt":
        return low.endswith((".exe", ".bat", ".cmd", ".com"))
    return os.access(path, os.X_OK)


def is_startable(path: str) -> bool:
    """Return True when ``path`` can be launched on the current platform."""
    return _startable(path)


def resolve(spec: Any, cfg: Any = None, *, root: Path | None = None, bundled_tools: frozenset[str] | None = None,
            runtimes: Mapping[str, str] | None = None, roots: Mapping[str, str] | None = None) -> Supply:
    """The program `spec` runs and where it came from."""
    return _resolve(spec, cfg, root=root, bundled_tools=bundled_tools, runtimes=runtimes, roots=roots)


def _resolve(
    spec: Any,
    cfg: Any = None,
    *,
    root: Path | None = None,
    bundled_tools: frozenset[str] | None = None,
    runtimes: Mapping[str, str] | None = None,
    roots: Mapping[str, str] | None = None,
) -> Supply:
    from . import roots as _roots

    name = spec.name
    label = getattr(spec, "label", None) or name
    supported = tuple(getattr(cfg, "supported_versions", ()) or ())
    declared = cfg is not None and getattr(cfg, "declared", True)
    cfg_binary = cfg.binary if cfg is not None else spec.default_binary
    cfg_launcher = effective_launcher(cfg.launcher if cfg is not None else None, spec.launcher)

    def customer(state: str, path: str, scanned: Mapping[str, Any] | None = None) -> Supply:
        """A program the customer has (installed, or pointed at): the one candidate check."""
        chk = check_candidate(name, path, supported, from_customer=True, root=root, runtimes=runtimes, scanned=scanned)
        if chk.problem:
            return Supply(name, chk.kind or BROKEN, path, chk.launcher, chk.problem, chk.version, chk.version_source)
        return Supply(name, state, path, chk.launcher, None, chk.version, chk.version_source)

    user_path = tool_settings.read_paths(root).get(name)
    if user_path:
        return customer(CONFIGURED, user_path)
    if (pack_hit := offline_packs.find_spec_binary(spec, _startable)) is not None:
        return Supply(name, INSTALLED, pack_hit[0], cfg_launcher, None, pack_hit[1], "pack_manifest")

    def _shipped_supply(state: str, path: str, shipped: Path) -> Supply:
        if not supported:
            return Supply(name, state, path, cfg_launcher)
        version, vsrc, settled = _read_version(
            str(shipped), fallback=cfg.version if cfg is not None and cfg.version else None)
        if not settled:
            return Supply(name, UNVERIFIED, path, cfg_launcher,
                          f"程序文件正在变化，暂时无法确认版本：{shipped}；稍后会自动更新")
        if prob := version_problem(version, supported):
            return Supply(name, BROKEN, path, cfg_launcher, prob, version, vsrc)
        return Supply(name, state, path, cfg_launcher, None, version, vsrc)

    governed = getattr(spec, "origin", "builtin") == "builtin"
    has_explicit_bin = cfg is not None and bool(cfg_binary) and declared and cfg.explicit_binary
    under = getattr(spec, "binary_under", None)
    cut_bundle = bundled_tools is not None or bundle_tools() is not None
    found = _detected(name, root)
    if not has_explicit_bin and roots is not None:
        handled, sup = _roots.resolve_root_supply(
            spec, roots, cfg_launcher=cfg_launcher, detected=found,
            handlers=(_find, _shipped_supply, customer), cut_bundle=cut_bundle)
        if handled:
            return sup

    if not governed or ((has_explicit_bin or under is None or cut_bundle)
                        and is_bundled(name, declared, bundled_tools)):
        if (shipped := _find(cfg_binary)) is not None:
            return _shipped_supply(BUNDLED, toolpacks.bind_bare_program(cfg_binary), shipped)
        if not governed:
            return Supply(name, BUNDLED, cfg_binary, cfg_launcher)
        return customer(INSTALLED, found["path"], found) if found is not None else Supply(
            name, BUNDLED, cfg_binary, cfg_launcher)

    if found is not None:
        return customer(INSTALLED, found["path"], found)
    if ((prog_name := getattr(spec, "binary_program", None))
            and not _roots.check_tool_roots(spec, roots or {}) and (p := _find(prog_name)) is not None):
        return Supply(name, INSTALLED, str(p), cfg_launcher)
    snap = snapshot(root)
    if snap is None or not snap.complete:
        pending = snap is None or discovery_status() == "scanning"
        why = ("对本机已装工具的检测还没有完成，暂时无法确认是否可用；请稍候，检测完成后会自动更新" if pending else
               "本机检测未找到（检测未覆盖全部位置时可能漏找）；请在设置里指定程序路径，"
               "或把它所在的文件夹加入扫描位置后重新检测；如未安装，请先安装")
        return Supply(name, UNVERIFIED, spec.default_binary, spec.launcher, f"「{label}」未随安装包提供，{why}",
                      reason_code=DETECTION_PENDING if pending else PROGRAM_NOT_LOCATED, located=False)
    return Supply(name, MISSING, spec.default_binary, spec.launcher,
                  f"「{label}」未随安装包提供，本机也没有检测到；请安装后重新检测，或在设置里指定程序路径")


PathValidationResult = tool_discovery.PathValidationResult


def verify_probe_version(probe: tool_discovery.ProbeSpec, path: str, *, supported: tuple[str, ...] = (),
                         timeout_seconds: float | None = None, single_binary_suite: bool = True,
                         ) -> tool_discovery.ProbeVersionResult:
    """Verify a candidate binary's version against ``probe.version`` inside the tool sandbox."""
    return tool_discovery.verify_probe_version(
        probe, path, supported=supported, timeout_seconds=timeout_seconds,
        single_binary_suite=single_binary_suite, version_problem_fn=version_problem)


def validate_path_result(
    spec: Any, raw: str, cfg: Any = None, *, root: Path | None = None,
    runtimes: Mapping[str, str] | None = None, timeout_seconds: float | None = None,
) -> PathValidationResult:
    """Validate and link-verify a user-supplied program path, returning structured errors."""
    kid = known_id(spec.name)
    real, err = tool_discovery.check_path_basics(spec, raw, _filenames(spec, kid))
    if err is not None or real is None:
        return PathValidationResult(False, None, "INVALID_PATH", err)
    supported = tuple(getattr(cfg, "supported_versions", ()) or ())
    chk = check_candidate(spec.name, real, supported, from_customer=False,
                          facts=runtime_facts(refresh=True), root=root, runtimes=runtimes)
    if chk.problem:
        return PathValidationResult(False, None, "INVALID_PATH", chk.problem)
    prog = tool_discovery.program(kid, root=root) if kid is not None else None
    if prog is not None and prog.version is not None:
        vres = verify_probe_version(prog, real, supported=supported, timeout_seconds=timeout_seconds,
                                    single_binary_suite=_is_single_binary_suite(spec, kid))
        if not vres.ok:
            return PathValidationResult(False, None, vres.error_code, vres.message, vres.version,
                                        vres.reported_version, vres.version_source)
        return PathValidationResult(True, real, None, None, vres.version or chk.version,
                                    vres.reported_version, vres.version_source or chk.version_source)
    return PathValidationResult(True, real, None, None, chk.version, None, chk.version_source)


def validate_path(spec: Any, raw: str, cfg: Any = None, *, root: Path | None = None,
                  runtimes: Mapping[str, str] | None = None) -> tuple[str | None, str | None]:
    """Return ``(normalised_path, refusal_reason)`` for a user-supplied program path."""
    res = validate_path_result(spec, raw, cfg, root=root, runtimes=runtimes)
    return (res.path, None) if res.ok else (None, res.message)


def summary(root: Path | None = None) -> dict[str, Any]:
    with _state_lock:                           # one look: the snapshot, its number and the flag agree
        snap, gen, settled = _snapshot, _generation, bool(_snapshot and _committed and _settled == _committed)
        partial, failed = bool(_partial and _partial == _seq), bool(_failed and _failed == _seq)
    only = set(detect_only())
    rows = [{"tool": c["tool"], "label": getattr(tool_discovery.program(c["tool"]), "label", c["tool"]),
             "path": c["path"], "version": c.get("version"), "reason": DETECT_ONLY_REASON}
            for c in (snap.candidates if snap else ()) if c["tool"] in only]
    # External API `complete` means "scan finished without error" (True for limit-stopped partial
    # scans so the UI stops polling without an error banner), unlike Snapshot.complete (full inventory).
    api_complete = bool(snap and (snap.complete or partial))
    return {"generation": gen, "detected": snap is not None, "complete": api_complete,
            "settled": settled, "partial": partial, "failed": failed,
            "seconds": snap.seconds if snap else None, "taken_at": snap.taken_at if snap else None,
            "detect_only": rows}


if __name__ == "__main__":
    raise SystemExit(offline_packs.main_tool_supply_cli())
