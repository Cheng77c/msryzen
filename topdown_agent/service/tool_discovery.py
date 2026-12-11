"""Find mass-spectrometry programs the user already installed.

Discovery is strictly read-only and never starts a candidate program: versions
reported during discovery come only from the Windows Uninstall registry's
`DisplayVersion`, from the file's PE version resource, or from its filename.
Declared `probe.version` commands are executed only on explicit user link/path
registration, inside the tool sandbox with a hard timeout; when bubblewrap is
unavailable (Windows or Linux desktop profile), builtin packs run the validated
binary directly without a shell while non-builtin packs fail closed.

Probes are loaded dynamically from:
* official versioned packs (`packs/<suite>/<version>/suite.yml`),
* registered user packs (`<registry>/toolpacks/`), and
* detect-only external program entries (`packs/_detect/<name>.yml`).

Sync file IO: call through asyncio.to_thread from async code.
"""
from __future__ import annotations

import fnmatch
import logging
import os
import re
import signal
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from topdown_agent import platform_layer, yaml_fast
from topdown_agent.config import settings

from . import bounded_walk, tool_settings, trust
from .packs import loader as pack_loader
from .packs import schema as pack_schema

logger = logging.getLogger(__name__)

_MAX_DEPTH = 3
_COMPANION_DEPTH = 5
_MAX_ENTRIES_PER_ROOT = 20_000
_DEFAULT_PROBE_TIMEOUT_S = 5.0
_MAX_PROBE_OUTPUT_BYTES = 64 << 10
_MAX_UNINSTALL_NAME_CHARS = 512
_MAX_PROBE_REGEX_CHARS = 16_384
_ORIGIN_PRIORITY: Mapping[str, int] = MappingProxyType({"builtin": 0, "user": 1, "detect": 2})
_EMPTY_MAP: Mapping[str, str] = MappingProxyType({})


@dataclass(frozen=True)
class ProbeVersion:
    """Version verification declaration from a pack's ``probe.version`` section."""
    cmd: tuple[str, ...] = ()
    regex: str | None = None
    file_version: bool = False
    timeout_seconds: float | None = None


@dataclass(frozen=True)
class ProbeSpec:
    """Declarative detection rule loaded from ``suite.yml`` or ``packs/_detect/*.yml``."""
    id: str
    label: str
    files: tuple[str, ...]
    uninstall_names: tuple[str, ...] = ()
    version: ProbeVersion | None = None
    reported_as: Mapping[str, str] = field(default_factory=lambda: _EMPTY_MAP)
    companions: tuple[str, ...] = ()
    origin: str = "builtin"
    expected_version: str | None = None


@dataclass(frozen=True, slots=True)
class ProbeVersionResult:
    """Structured outcome of explicit link-time version verification."""
    ok: bool
    version: str | None = None
    reported_version: str | None = None
    version_source: str | None = None
    error_code: str | None = None
    message: str | None = None


@dataclass(frozen=True, slots=True)
class PathValidationResult:
    """Structured outcome of validating and linking a user-supplied program path."""
    ok: bool
    path: str | None = None
    error_code: str | None = None
    message: str | None = None
    version: str | None = None
    reported_version: str | None = None
    version_source: str | None = None


def check_path_basics(spec: Any, raw: str, globs: tuple[str, ...]) -> tuple[str | None, str | None]:
    """Validate path string syntax, file existence, and expected filename globs."""
    if not raw or not raw.strip():
        return None, "路径不能为空"
    p = raw.strip()
    if not (os.path.isabs(p) or re.match(r"^[A-Za-z]:[\\/]", p)):
        return None, "请填写完整的绝对路径"
    real = os.path.realpath(p)
    if not os.path.isfile(real):
        return None, f"没有这个文件：{p}"
    if not any(fnmatch.fnmatchcase(os.path.basename(real).lower(), g.lower()) for g in globs):
        return None, f"这个文件不像是「{spec.label or spec.name}」的程序（应为 {'、'.join(globs)}）"
    return real, None


def filenames_for_spec(spec: Any, prog: ProbeSpec | None, *, single_binary: bool) -> tuple[str, ...]:
    """Return case-insensitive filename globs accepted for ``spec``."""
    if prog is not None:
        if single_binary:
            return prog.files
        under = getattr(spec, "binary_under", None)
        raw_bin = under[1] if under else (getattr(spec, "binary_program", None) or spec.default_binary)
        base = os.path.basename(raw_bin).lower()
        stem = _stem_lower(base)
        hits = tuple(
            g for g in prog.files
            if any(fnmatch.fnmatchcase(c, g.lower()) for c in (base, stem, f"{stem}.exe"))
        )
        if hits:
            return hits
    base = os.path.basename(spec.default_binary).lower()
    return (base, base + ".exe") if not base.endswith(".exe") else (base, base[:-4])


# ── loading probes from packs and _detect ────────────────────────────────

def _parse_probe_version(raw: Any) -> ProbeVersion | None:
    if not isinstance(raw, Mapping):
        return None
    cmd = tuple(str(tok) for tok in (raw.get("cmd") or ()))
    regex = str(raw["regex"]) if isinstance(raw.get("regex"), str) and raw["regex"] else None
    file_version = bool(raw.get("file_version", False))
    timeout_raw = raw.get("timeout_seconds")
    is_num = isinstance(timeout_raw, (int, float)) and not isinstance(timeout_raw, bool)
    timeout = float(timeout_raw) if is_num else None
    if not cmd and not file_version and regex is None:
        return None
    return ProbeVersion(cmd=cmd, regex=regex, file_version=file_version, timeout_seconds=timeout)


def _build_probe_spec(
    probe_id: str, label: str, probe_data: Mapping[str, Any], *,
    origin: str, expected_version: str | None = None,
) -> ProbeSpec | None:
    files = tuple(str(f) for f in (probe_data.get("files") or ()) if isinstance(f, str))
    if not files:
        return None
    uninstall = tuple(str(p) for p in (probe_data.get("uninstall_names") or ()) if isinstance(p, str))
    companions = tuple(str(c) for c in (probe_data.get("companions") or ()) if isinstance(c, str))
    reported_raw = probe_data.get("reported_as")
    reported = (
        MappingProxyType({str(k): str(v) for k, v in reported_raw.items()})
        if isinstance(reported_raw, Mapping) else _EMPTY_MAP
    )
    return ProbeSpec(
        id=probe_id, label=label, files=files, uninstall_names=uninstall,
        version=_parse_probe_version(probe_data.get("version")),
        reported_as=reported, companions=companions, origin=origin, expected_version=expected_version,
    )


def _derive_suite_label(suite_id: str, tool_labels: list[str]) -> str:
    clean = [lbl.strip() for lbl in tool_labels if lbl and lbl.strip()]
    if not clean:
        return suite_id
    if len(clean) == 1:
        return re.sub(r"\s*\([^)]*\)\s*$", "", clean[0]) or clean[0]
    first_words = {lbl.split()[0] for lbl in clean}
    if len(first_words) == 1:
        return next(iter(first_words))
    return " / ".join(clean[:3])


def _load_builtin_probes() -> list[ProbeSpec]:
    from .specs import TOOL_SPECS

    grouped: dict[str, tuple[Mapping[str, Any], str, list[str]]] = {}
    for name in sorted(TOOL_SPECS):
        spec = TOOL_SPECS[name]
        if (pack := getattr(spec, "pack", None)) is None:
            continue
        grouped.setdefault(pack.suite_id, (pack.suite, pack.suite_version, []))[2].append(spec.label)

    out: list[ProbeSpec] = []
    for suite_id, (suite_data, suite_ver, labels) in sorted(grouped.items()):
        if not isinstance(raw_probe := suite_data.get("probe"), Mapping):
            continue
        if problems := pack_schema.probe_problems(raw_probe):
            logger.warning("ignoring invalid builtin probe for %s: %s", suite_id, "; ".join(problems))
            continue
        if (spec := _build_probe_spec(
            suite_id, _derive_suite_label(suite_id, labels), raw_probe, origin="builtin", expected_version=suite_ver,
        )) is not None:
            out.append(spec)
    return out


def _iter_user_suite_files(packs_dir: Path) -> list[Path]:
    if not packs_dir.is_dir():
        return []
    out: list[Path] = []
    for entry in sorted(packs_dir.iterdir()):
        if not entry.is_dir() or entry.is_symlink() or entry.name.startswith((".", "_")) or ".tmp-" in entry.name:
            continue
        direct = entry / pack_schema.SUITE_FILENAME
        if direct.is_file() and not direct.is_symlink():
            out.append(direct)
            continue
        out.extend(
            cand for ver_dir in sorted(entry.iterdir())
            if ver_dir.is_dir() and not ver_dir.is_symlink() and not ver_dir.name.startswith((".", "_"))
            and (cand := ver_dir / pack_schema.SUITE_FILENAME).is_file() and not cand.is_symlink()
        )
    return out


def _safe_load_yaml(path: Path, kind: str) -> Any | None:
    try:
        return yaml_fast.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("skipping unreadable %s %s: %s", kind, path, exc)
        return None


def _load_user_probes(root: Path | None = None) -> list[ProbeSpec]:
    packs_dir, target_plat, out = tool_settings.user_packs_dir(root), pack_loader.host_platform(), []
    for suite_path in _iter_user_suite_files(packs_dir):
        if (data := _safe_load_yaml(suite_path, "user pack suite")) is None:
            continue
        if problems := pack_schema.suite_problems(data):
            logger.warning("skipping invalid user pack suite %s: %s", suite_path, "; ".join(problems))
            continue
        if target_plat not in data.get("platforms", {}) or not isinstance(raw_probe := data.get("probe"), Mapping):
            continue
        sid = str(data["id"])
        if (spec := _build_probe_spec(sid, sid, raw_probe, origin="user", expected_version=str(data["version"]))):
            out.append(spec)
    return out


def _load_detect_probes(packs_dir: Path | None = None) -> list[ProbeSpec]:
    detect_dir = (Path(packs_dir) if packs_dir is not None else pack_loader.PACKS_DIR) / "_detect"
    if not detect_dir.is_dir():
        return []
    out: list[ProbeSpec] = []
    for path in sorted(detect_dir.glob("*.yml")):
        if path.is_symlink() or path.name.startswith((".", "_")):
            continue
        if (data := _safe_load_yaml(path, "detect probe")) is None:
            continue
        if (problems := pack_schema.detect_problems(data)) or data.get("id") != path.stem:
            logger.warning("skipping invalid detect probe %s: %s", path, "; ".join(problems) or "id mismatch")
            continue
        if (spec := _build_probe_spec(str(data["id"]), str(data["label"]), data["probe"], origin="detect")):
            out.append(spec)
    return out


_STATIC_PROBES_CACHE: tuple[ProbeSpec, ...] | None = None


def _sort_probes(probes: Iterable[ProbeSpec]) -> tuple[ProbeSpec, ...]:
    return tuple(sorted(probes, key=lambda p: (_ORIGIN_PRIORITY.get(p.origin, 9), p.id)))


def _static_probes() -> tuple[ProbeSpec, ...]:
    global _STATIC_PROBES_CACHE
    if _STATIC_PROBES_CACHE is None:
        by_id: dict[str, ProbeSpec] = {}
        for p in (*_load_builtin_probes(), *_load_detect_probes()):
            by_id.setdefault(p.id, p)
        _STATIC_PROBES_CACHE = _sort_probes(by_id.values())
    return _STATIC_PROBES_CACHE


def detect_probes() -> tuple[ProbeSpec, ...]:
    """Return builtin ``packs/_detect/*.yml`` probes without reading user packs."""
    return tuple(p for p in _static_probes() if p.origin == "detect")


def known_probes(*, root: Path | None = None) -> tuple[ProbeSpec, ...]:
    """All probes in deterministic priority order: official packs, registered user packs, _detect."""
    static = _static_probes()
    by_id: dict[str, ProbeSpec] = {p.id: p for p in static if p.origin == "builtin"}
    for p in (*_load_user_probes(root), *(s for s in static if s.origin == "detect")):
        by_id.setdefault(p.id, p)
    return _sort_probes(by_id.values())


def program(tool_id: str, *, root: Path | None = None) -> ProbeSpec | None:
    """Return the probe declaration for suite or detect-only ``tool_id``, or None."""
    return next((p for p in known_probes(root=root) if p.id == tool_id), None)


def umbrella_ids(*, root: Path | None = None) -> frozenset[str]:
    """Return probe ids that act as umbrella launchers declaring companion suites."""
    return frozenset(p.id for p in known_probes(root=root) if p.companions)


# ── discovery sources ────────────────────────────────────────────────────

class Source(Protocol):
    def uninstall_entries(self) -> Iterable[dict[str, str]]: ...
    def app_paths(self) -> Iterable[tuple[str, ...]]: ...
    def path_dirs(self) -> list[str]: ...
    def common_dirs(self) -> list[str]: ...


class PosixSource:
    """The stand-in off Windows: no registry, the real PATH and common roots."""
    def uninstall_entries(self) -> Iterable[dict[str, str]]: return ()
    def app_paths(self) -> Iterable[tuple[str, str]]: return ()
    def path_dirs(self) -> list[str]: return [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]

    def common_dirs(self) -> list[str]:
        from topdown_agent.config import settings
        from topdown_agent.launcher.paths import LauncherError, resolve_paths
        from topdown_agent.launcher.scan_dirs import default_linux_scan_dirs, read_custom_scan_dirs

        dirs = list(default_linux_scan_dirs())
        try:
            state_dir = settings.studio_state_dir_env() or resolve_paths().state_dir
            if state_dir.is_dir():
                dirs.extend(read_custom_scan_dirs(state_dir))
        except (OSError, ValueError, LauncherError) as exc:
            logger.warning("could not read custom scan directories: %s", exc)
        return list(dict.fromkeys(dirs))


def default_source() -> Source:
    return PosixSource()


# ── read-only version extraction (never executes a candidate) ────────────

_VS_KEY = "VS_VERSION_INFO".encode("utf-16-le")
_VS_SIGNATURE = struct.pack("<I", 0xFEEF04BD)
_PE_READ_LIMIT = 256 << 20
_CHUNK = 4 << 20

_read_stop = threading.local()


def set_read_stop(stop: Callable[[], bool] | None) -> None:
    """Poll `stop` between PE read chunks on this thread and raise `trust.ReadStopped`."""
    _read_stop.fn = stop


def pe_file_version(path: str | os.PathLike[str]) -> str | None:
    """Read FileVersion from a PE image's VS_FIXEDFILEINFO bytes without executing it."""
    try:
        with open(path, "rb") as fh:
            if fh.read(2) != b"MZ":
                return None
            fh.seek(0)
            tail = b""
            read = 0
            stop = getattr(_read_stop, "fn", None)
            while read < _PE_READ_LIMIT:
                if stop is not None and stop():
                    raise trust.ReadStopped(os.fspath(path))
                chunk = fh.read(_CHUNK)
                if not chunk:
                    break
                buf = tail + chunk
                read += len(chunk)
                at = buf.find(_VS_KEY)
                while at != -1:
                    window = buf[at + len(_VS_KEY): at + len(_VS_KEY) + 16 + 52]
                    sig = window.find(_VS_SIGNATURE)
                    if sig != -1 and len(window) >= sig + 16:
                        ms, ls = struct.unpack_from("<II", window, sig + 8)
                        return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}"
                    at = buf.find(_VS_KEY, at + 1)
                tail = buf[-(len(_VS_KEY) + 80):]
    except OSError:
        return None
    return None


_NAME_VERSION = re.compile(r"(\d+(?:\.\d+)+)")


def _version_from_name(path: str) -> str | None:
    m = _NAME_VERSION.search(os.path.basename(path))
    return m.group(1) if m else None


# ── explicit link-time sandboxed probe.version verification ──────────────

def _stem_lower(filename: str) -> str:
    low = os.path.basename(filename).lower()
    for ext in (".exe", ".dll", ".jar", ".bat", ".cmd"):
        if low.endswith(ext):
            return low[: -len(ext)]
    return low


def _resolve_probe_target(
    probe: ProbeSpec, path: str, *, single_binary_suite: bool,
) -> str | None:
    """Pick the validated local binary to execute for ``probe.version.cmd`` (never from PATH)."""
    if probe.version is None or not probe.version.cmd:
        return None
    cmd_stem = _stem_lower(probe.version.cmd[0])
    cand_stem = _stem_lower(path)
    if single_binary_suite or cand_stem == cmd_stem or cand_stem.startswith((f"{cmd_stem}-", f"{cmd_stem}_")):
        return path
    parent = Path(path).parent
    for name in (probe.version.cmd[0], f"{probe.version.cmd[0]}.exe"):
        sibling = parent / name
        if sibling.is_file() and not sibling.is_symlink():
            return str(sibling.resolve())
    return None


def _kill_proc_tree(proc: subprocess.Popen[bytes]) -> None:
    if platform_layer.IS_WINDOWS:
        proc.kill()
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except OSError:
        proc.kill()


def _read_stream_bounded(stream: Any, cap: int, out: list[bytes]) -> None:
    if stream is None:
        return
    total = 0
    while True:
        chunk = stream.read(4096)
        if not chunk:
            break
        if total < cap:
            out.append(chunk[: cap - total])
            total += len(chunk)
    stream.close()


def _probe_err(code: str, msg: str) -> ProbeVersionResult:
    return ProbeVersionResult(ok=False, error_code=code, message=msg)


def _exec_version_argv(argv: list[str], *, cwd: Path, timeout_s: float) -> tuple[bool, bytes, str | None]:
    extra = ({"env": platform_layer.with_windows_runtime_path(settings.env_copy())}
             if platform_layer.IS_WINDOWS else {"start_new_session": True})
    kw: dict[str, Any] = {
        "stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "cwd": str(cwd), **extra,
    }
    try:
        proc = subprocess.Popen(argv, **kw)
    except OSError as exc:
        return False, b"", str(exc)
    out_buf, err_buf = [], []
    threads = [
        threading.Thread(target=_read_stream_bounded, args=(s, _MAX_PROBE_OUTPUT_BYTES, buf), daemon=True)
        for s, buf in ((proc.stdout, out_buf), (proc.stderr, err_buf))
    ]
    for t in threads:
        t.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_proc_tree(proc)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        timed_out = True
    join_budget = 2.0 if timed_out else max(10.0, timeout_s)
    join_deadline = time.monotonic() + join_budget
    for t in threads:
        t.join(timeout=max(0.0, join_deadline - time.monotonic()))
    return timed_out, b"".join(out_buf) + b"\n" + b"".join(err_buf), None


def _build_version_argv(
    probe: ProbeSpec, target: str, args: tuple[str, ...], scratch: Path,
) -> tuple[list[str] | None, ProbeVersionResult | None]:
    from . import toolsandbox

    raw_argv = [target, *args]
    if not (toolsandbox.available() and not toolsandbox.disabled()):
        if probe.origin != "builtin":
            return None, _probe_err("PROBE_SANDBOX_UNAVAILABLE", "工具沙箱不可用，拒绝执行用户包的版本探测命令")
        return raw_argv, None
    try:
        return toolsandbox.build_argv(raw_argv, output_root=scratch, binary=target, allow_network=False), None
    except toolsandbox.ProgramLocationRefused as exc:
        return None, _probe_err("TOOL_LOCATION_REFUSED", f"程序路径不符合工具沙箱安全边界：{exc}")
    except toolsandbox.SandboxUnavailable as exc:
        if probe.origin != "builtin":
            return None, _probe_err("PROBE_SANDBOX_UNAVAILABLE", f"工具沙箱不可用，拒绝执行用户包的版本探测命令：{exc}")
        return raw_argv, None


def _safe_regex_search(
    pattern: str, text: str, *, ignore_case: bool = False, max_chars: int = _MAX_PROBE_REGEX_CHARS,
    timeout_s: float | None = None,
) -> tuple[Any | None, bool]:
    from .result_checks import l4

    t = l4.DEFAULT_L4_LIMITS.regex_timeout_seconds if timeout_s is None else timeout_s
    try:
        compiled = l4._compile_safe_regex(pattern, ignore_case=ignore_case)
        return l4._search_bounded(compiled, text[:max_chars], timeout_s=t, deadline=time.monotonic() + t), False
    except l4._RegexTimeoutError:
        return None, True
    except l4._UnsafePatternError:
        return None, False


def _match_and_check_version(
    probe: ProbeSpec, reported: str, source: str, *,
    supported: tuple[str, ...], version_problem_fn: Callable[[str | None, tuple[str, ...]], str | None] | None,
) -> ProbeVersionResult:
    mapped = probe.reported_as.get(reported, reported)
    if supported and version_problem_fn is not None:
        if (prob := version_problem_fn(mapped, supported)) is not None:
            return ProbeVersionResult(False, mapped, reported, source, "VERSION_MISMATCH", prob)
    elif probe.expected_version and mapped != probe.expected_version:
        msg = f"程序版本 {mapped} 与工具包要求版本 {probe.expected_version} 不匹配"
        return ProbeVersionResult(False, mapped, reported, source, "VERSION_MISMATCH", msg)
    return ProbeVersionResult(True, mapped, reported, source)


def _run_probe_cmd_check(
    probe: ProbeSpec, target: str, pv: ProbeVersion, timeout: float, *,
    supported: tuple[str, ...], version_problem_fn: Callable[[str | None, tuple[str, ...]], str | None] | None,
) -> ProbeVersionResult:
    with tempfile.TemporaryDirectory(prefix="msryzen-probe-") as tmpdir:
        scratch = Path(tmpdir)
        argv, err_res = _build_version_argv(probe, target, pv.cmd[1:], scratch)
        if err_res is not None or argv is None:
            return err_res or _probe_err("PROBE_VERSION_UNREADABLE", "无法构造版本探测命令")
        timed_out, raw_out, os_err = _exec_version_argv(argv, cwd=scratch, timeout_s=timeout)
    if timed_out:
        return _probe_err("PROBE_VERSION_TIMEOUT", f"版本探测命令超时（>{timeout:g}s）：{target}")
    if os_err is not None:
        return _probe_err("PROBE_VERSION_UNREADABLE", f"无法执行版本探测命令（{os_err}）：{target}")
    m, regex_timed_out = _safe_regex_search(pv.regex or "", raw_out.decode("utf-8", errors="replace"))
    if regex_timed_out:
        return _probe_err("PROBE_VERSION_TIMEOUT", f"版本正则匹配超时：{target}")
    if m is None:
        return _probe_err("PROBE_VERSION_UNREADABLE", f"无法从程序输出解析版本：{target}")
    reported = m.group(1) if m.lastindex else m.group(0)
    return _match_and_check_version(
        probe, reported, "probe_cmd", supported=supported, version_problem_fn=version_problem_fn,
    )


def verify_probe_version(
    probe: ProbeSpec, path: str, *, supported: tuple[str, ...] = (), timeout_seconds: float | None = None,
    single_binary_suite: bool = True,
    version_problem_fn: Callable[[str | None, tuple[str, ...]], str | None] | None = None,
) -> ProbeVersionResult:
    """Run declared ``probe.version`` inside the tool sandbox on explicit link/register."""
    pv = probe.version
    if pv is None:
        return ProbeVersionResult(ok=True)
    if pv.file_version and not pv.cmd:
        ver = pe_file_version(path)
        if not ver:
            return _probe_err("PROBE_VERSION_UNREADABLE", f"无法从程序文件读取版本资源：{path}")
        return _match_and_check_version(
            probe, ver, "file_resource", supported=supported, version_problem_fn=version_problem_fn,
        )
    if not pv.cmd:
        return ProbeVersionResult(ok=True)
    if not pv.regex:
        return _probe_err("PROBE_VERSION_UNREADABLE", f"工具包未声明版本解析正则：{probe.id}")
    target = _resolve_probe_target(probe, path, single_binary_suite=single_binary_suite)
    if target is None:
        return _probe_err("PROBE_VERSION_UNREADABLE", f"无法执行版本探测：在所选程序旁未找到套件主程序 {pv.cmd[0]}（{path}）")
    timeout = timeout_seconds if timeout_seconds is not None else (pv.timeout_seconds or _DEFAULT_PROBE_TIMEOUT_S)
    return _run_probe_cmd_check(probe, target, pv, timeout, supported=supported, version_problem_fn=version_problem_fn)


# ── read-only filesystem search ──────────────────────────────────────────

def _matches_file(probe: ProbeSpec, filename: str) -> bool:
    low = filename.lower()
    return any(fnmatch.fnmatchcase(low, g.lower()) for g in probe.files)


def _matches_uninstall(probe: ProbeSpec, display_name: str) -> bool:
    for pat in probe.uninstall_names:
        m, timed_out = _safe_regex_search(pat, display_name, ignore_case=True, max_chars=_MAX_UNINSTALL_NAME_CHARS)
        if timed_out:
            logger.warning("uninstall_names regex timed out for probe %s", probe.id)
        elif m is not None:
            return True
    return False


def _walk(
    root: str, depth: int = _MAX_DEPTH, stop: Callable[[], bool] | None = None,
    reports: list[dict[str, Any]] | None = None,
) -> Iterable[str]:
    """Read-only discovery checks cancellation and budgets inside iteration."""
    class _Cancel:
        def is_set(self) -> bool: return bool(stop and stop())

    scan = bounded_walk.TreeScan(
        root, limits=bounded_walk.WalkLimits(_MAX_ENTRIES_PER_ROOT, depth, 10, _MAX_ENTRIES_PER_ROOT),
        cancel=_Cancel(), strict=False,
    )
    try:
        for path in scan.paths(files_only=True):
            yield str(path)
    finally:
        if scan.stop_reason != "complete":
            report = {"root": str(root), **scan.report()}
            if reports is not None:
                reports.append(report)
            logger.info("Install discovery returned a partial inventory: %s", report)


class DiscoveryResults(list):
    """List-compatible candidates with incomplete-scan reports and probe conflicts."""
    def __init__(
        self, candidates: list[Candidate], reports: list[dict[str, Any]],
        conflicts: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(candidates)
        self.reports, self.conflicts, self.complete = reports, list(conflicts or ()), not reports


@dataclass(frozen=True)
class Candidate:
    tool: str
    label: str
    path: str
    found_by: str               # registry / app_paths / path / common_dir / install_dir
    version: str | None
    version_source: str | None  # registry / file_resource / file_name
    identity: tuple[int, int] | None = None

    def as_dict(self, state: str) -> dict[str, Any]:
        return {
            "tool": self.tool, "label": self.label, "path": self.path, "found_by": self.found_by,
            "version": self.version, "version_source": self.version_source, "state": state,
        }


def _stat_identity(path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
        return st.st_size, st.st_mtime_ns
    except OSError:
        return None


def _candidate(
    probe: ProbeSpec, path: str, found_by: str, registry_version: str | None = None, *, read_versions: bool = True,
) -> Candidate:
    """Capture file identity around read-only version lookup; never runs the candidate."""
    before = _stat_identity(path)
    version, source = (registry_version, "registry") if registry_version else (None, None)
    if not version and read_versions:
        if path.lower().endswith((".exe", ".dll")) and (ver := pe_file_version(path)):
            version, source = ver, "file_resource"
        elif ver := _version_from_name(path):
            version, source = ver, "file_name"
    identity = before if before is not None and _stat_identity(path) == before else None
    return Candidate(probe.id, probe.label, path, found_by, version, source, identity)


def _install_root(path: str) -> str:
    """Return the directory an install lives in: the parent of `bin`, else the program's own."""
    d = os.path.dirname(path)
    return os.path.dirname(d) if os.path.basename(d).lower() == "bin" else d


@dataclass
class _DiscoverState:
    probes: tuple[ProbeSpec, ...]
    by_id: dict[str, ProbeSpec]
    stop: Callable[[], bool]
    sink: list[Candidate] | None
    read_versions: bool
    found: dict[str, Candidate] = field(default_factory=dict)
    reports: list[dict[str, Any]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    conflict_keys: set[str] = field(default_factory=set)

    def record_match(
        self, path: str, matched: list[ProbeSpec], found_by: str, registry_version: str | None = None,
    ) -> None:
        if not matched:
            return
        real = os.path.realpath(path)
        key, winner = os.path.normcase(real), matched[0]
        if len(matched) > 1 and key not in self.conflict_keys:
            self.conflict_keys.add(key)
            ids = [p.id for p in matched]
            self.conflicts.append({"path": real, "winner": winner.id, "candidates": ids})
            logger.warning("probe conflict on %s: selected %s over %s", real, winner.id, ids[1:])
        if key in self.found:
            return
        cand = _candidate(winner, path, found_by, registry_version, read_versions=self.read_versions)
        self.found[key] = cand
        if self.sink is not None:
            self.sink.append(cand)


def _walk_and_record(
    root: str, probes: Iterable[ProbeSpec], found_by: str, st: _DiscoverState, *,
    depth: int = _MAX_DEPTH, reg_ver: str | None = None,
) -> None:
    plist = tuple(probes)
    if not plist or not os.path.isdir(root):
        return
    for f in _walk(root, depth=depth, stop=st.stop, reports=st.reports):
        st.record_match(f, [p for p in plist if _matches_file(p, os.path.basename(f))], found_by, reg_ver)


def _scan_uninstall(src: Source, st: _DiscoverState) -> None:
    for entry in src.uninstall_entries():
        if st.stop():
            return
        name = entry.get("DisplayName", "")
        hits_p = [p for p in st.probes if p.uninstall_names and _matches_uninstall(p, name)]
        if not hits_p:
            continue
        reg_ver = entry.get("DisplayVersion")
        icon = (entry.get("DisplayIcon") or "").split(",")[0].strip().strip('"')
        if icon and os.path.isfile(icon):
            st.record_match(icon, [p for p in hits_p if _matches_file(p, os.path.basename(icon))], "registry", reg_ver)
        if loc := entry.get("InstallLocation"):
            _walk_and_record(loc, hits_p, "registry", st, reg_ver=reg_ver)


def _scan_app_paths_and_path(src: Source, st: _DiscoverState) -> None:
    for exe_name, target, *_hive in src.app_paths():
        if st.stop():
            return
        if os.path.isfile(target):
            st.record_match(target, [p for p in st.probes if _matches_file(p, exe_name)], "app_paths")
    for d in src.path_dirs():
        if st.stop():
            return
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            if st.stop():
                return
            full = os.path.join(d, n)
            if (hits := [p for p in st.probes if _matches_file(p, n)]) and os.path.isfile(full):
                st.record_match(full, hits, "path")


def _scan_common_and_companions(common: list[str], st: _DiscoverState) -> None:
    for root in common:
        if st.stop():
            return
        _walk_and_record(root, st.probes, "common_dir", st)
    for c in list(st.found.values()):
        if st.stop():
            return
        parent = st.by_id.get(c.tool)
        if parent is not None and parent.companions:
            wanted = [st.by_id[cid] for cid in parent.companions if cid in st.by_id]
            _walk_and_record(_install_root(c.path), wanted, "install_dir", st, depth=_COMPANION_DEPTH)


def discover(
    source: Source | None = None, tools: Iterable[ProbeSpec] | None = None,
    stop: Callable[[], bool] | None = None, sink: list[Candidate] | None = None,
    read_versions: bool = True,
) -> DiscoveryResults:
    """Find every probed program on this machine (read-only; first finder wins per path)."""
    src = source or default_source()
    probes = _sort_probes(tools) if tools is not None else known_probes()
    st = _DiscoverState(probes, {p.id: p for p in probes}, stop or (lambda: False), sink, read_versions)
    _scan_uninstall(src, st)
    _scan_app_paths_and_path(src, st)
    _scan_common_and_companions(list(src.common_dirs()), st)
    return DiscoveryResults(sorted(st.found.values(), key=lambda c: (c.tool, c.path)), st.reports, st.conflicts)


def candidates(source: Source | None = None, *, root: Path | None = None) -> list[dict[str, Any]]:
    """Return the candidate list the settings page shows, each with its trust state."""
    return [c.as_dict(trust.program_state(c.path, root=root)[0]) for c in discover(source)]
