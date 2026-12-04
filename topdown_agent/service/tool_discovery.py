"""Find mass-spectrometry programs the user already installed.

Read-only, and it never starts a candidate: the version comes from the
registry's `DisplayVersion`, or from the file's own version resource, or from
its file name — never from running `--version`. Detected candidates' trust
states are reported by `service/trust.py`.

Where it looks, through a `Source` adapter so the search is testable off Windows:

* the Uninstall keys (HKLM, HKLM\\WOW6432Node, HKCU) — `DisplayName` picks the
  tool, `InstallLocation` / `DisplayIcon` say where it is;
* `App Paths` — the executable name the installer registered;
* every directory on PATH, without descending;
* the common install roots (`%ProgramFiles%`, `%ProgramFiles(x86)%`,
  `%LOCALAPPDATA%\\Programs`, `C:\\`), a few levels deep.

`PosixSource` scans PATH plus `/opt` and `/usr/local` (no registry lookup).
The Windows version resource is read by `pe_file_version`, a
plain byte parser of VS_FIXEDFILEINFO, the same on every platform.

Sync file IO: call through asyncio.to_thread from async code.
"""
from __future__ import annotations

import fnmatch
import logging
import os
import re
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from . import bounded_walk, trust

logger = logging.getLogger(__name__)


def _exe_pair(name: str) -> tuple[str, str]:
    """Return the standard POSIX and Windows executable filename pair for a tool."""
    return (name, f"{name}.exe")


@dataclass(frozen=True)
class KnownTool:
    id: str
    label: str
    #: file-name globs, case-insensitive
    files: tuple[str, ...]
    #: `DisplayName` pattern in the Uninstall keys
    display: str


#: Extend by adding a line. Globs match file names only, case-insensitively.
KNOWN_TOOLS: tuple[KnownTool, ...] = (
    KnownTool("maxquant", "MaxQuant", ("MaxQuantCmd.exe", "MaxQuant.exe", "MaxQuantCmd.dll"), r"maxquant"),
    KnownTool("fragpipe", "FragPipe", ("fragpipe.exe", "fragpipe.bat", "fragpipe"), r"fragpipe"),
    KnownTool("msfragger", "MSFragger", ("MSFragger*.jar",), r"msfragger"),
    KnownTool("diann", "DIA-NN", ("DiaNN.exe", "diann.exe", "diann-linux", "diann", "diann-[0-9]*"), r"dia-?nn"),
    KnownTool("msconvert", "ProteoWizard msconvert", ("msconvert.exe", "msconvert"), r"proteowizard"),
    KnownTool("toppic", "TopPIC", ("toppic.exe", "toppic"), r"toppic"),
    KnownTool("topfd", "TopFD", ("topfd.exe", "topfd"), r"toppic|topfd"),
    KnownTool("comet", "Comet", ("comet.exe", "comet.*.exe", "comet"), r"^comet\b"),
    KnownTool("msgfplus", "MS-GF+", ("MSGFPlus.jar",), r"ms-?gf\+?"),
    KnownTool("skyline", "Skyline", ("SkylineCmd.exe",), r"skyline"),
    KnownTool("philosopher", "Philosopher", ("philosopher.exe", "philosopher", "philosopher-v*.exe", "philosopher_v*.exe"), r"philosopher"),
    KnownTool("mzmine", "MZmine", ("MZmine.exe", "mzmine"), r"mzmine"),
    KnownTool("openms", "OpenMS (FileInfo)", ("FileInfo.exe", "FileInfo"), r"openms"),
    KnownTool("sage", "Sage", _exe_pair("sage"), r"sage"),
    KnownTool("percolator", "Percolator", _exe_pair("percolator"), r"percolator"),
)

#: Programs that are not a tool of their own to find but sit in another one's install
#: directory and are what a registered tool actually runs: FragPipe's tools
#: folder carries MSFragger, IonQuant, Philosopher ...; an OpenMS install carries
#: FLASHDeconv and DecoyDatabase next to FileInfo. `display` is unused (they are never
#: looked up in the Uninstall keys).
COMPANION_PROGRAMS: tuple[KnownTool, ...] = (
    KnownTool("ionquant", "IonQuant", ("IonQuant*.jar",), ""),
    KnownTool("crystalc", "Crystal-C", ("original-crystalc*.jar", "crystalc*.jar"), ""),
    KnownTool("ptmshepherd", "PTM-Shepherd", ("ptmshepherd*.jar",), ""),
    KnownTool("msbooster", "MSBooster", ("MSBooster*.jar",), ""),
    KnownTool("diatracer", "diaTracer", ("diaTracer*.jar",), ""),
    KnownTool("flashdeconv", "FLASHDeconv", ("FLASHDeconv.exe", "FLASHDeconv"), ""),
    KnownTool("decoy-database", "DecoyDatabase", ("DecoyDatabase.exe", "DecoyDatabase"), ""),
)

#: known id -> the program ids found next to it in its install directory.
COMPANIONS: dict[str, tuple[str, ...]] = {
    "fragpipe": ("msfragger", "ionquant", "philosopher", "crystalc", "ptmshepherd",
                 "msbooster", "diatracer"),
    "openms": ("flashdeconv", "decoy-database"),
}

_MAX_DEPTH = 3
_COMPANION_DEPTH = 5
_MAX_ENTRIES_PER_ROOT = 20_000


def program(tool_id: str) -> KnownTool | None:
    """A known or companion program by id."""
    return next((k for k in (*KNOWN_TOOLS, *COMPANION_PROGRAMS) if k.id == tool_id), None)


class Source(Protocol):
    def uninstall_entries(self) -> Iterable[dict[str, str]]: ...
    def app_paths(self) -> Iterable[tuple[str, ...]]: ...
    def path_dirs(self) -> list[str]: ...
    def common_dirs(self) -> list[str]: ...


class PosixSource:
    """The stand-in off Windows: no registry, the real PATH and common roots."""

    def uninstall_entries(self) -> Iterable[dict[str, str]]:
        return ()

    def app_paths(self) -> Iterable[tuple[str, str]]:
        return ()

    def path_dirs(self) -> list[str]:
        return [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]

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


# ── version, without running anything ───────────────────────────────────

_VS_KEY = "VS_VERSION_INFO".encode("utf-16-le")
_VS_SIGNATURE = struct.pack("<I", 0xFEEF04BD)
_PE_READ_LIMIT = 256 << 20
_CHUNK = 4 << 20


_read_stop = threading.local()


def set_read_stop(stop: Callable[[], bool] | None) -> None:
    """For the calling thread: a long file read polls `stop` between chunks and raises
    `trust.ReadStopped` (a detection out of time, or replaced by a newer one). Not set = never."""
    _read_stop.fn = stop


def pe_file_version(path: str | os.PathLike[str]) -> str | None:
    """The FileVersion in a PE file's VS_FIXEDFILEINFO, read as bytes.

    Finds the `VS_VERSION_INFO` key and the fixed-info signature right after it
    (within its padding), then reads dwFileVersionMS/LS. Reads at most 256 MiB;
    None when there is no resource or the file is not a PE image.
    """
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


# ── the search ───────────────────────────────────────────────────────────

def _matches(tool: KnownTool, filename: str) -> bool:
    low = filename.lower()
    return any(fnmatch.fnmatchcase(low, g.lower()) for g in tool.files)


def _walk(root: str, depth: int = _MAX_DEPTH,
          stop: Callable[[], bool] | None = None, reports: list | None = None) -> Iterable[str]:
    """Read-only discovery checks cancellation and budgets inside iteration."""
    class Cancel:
        def is_set(self):
            return bool(stop and stop())
    scan = bounded_walk.TreeScan(root, limits=bounded_walk.WalkLimits(
        _MAX_ENTRIES_PER_ROOT, depth, 10, _MAX_ENTRIES_PER_ROOT), cancel=Cancel(), strict=False)
    try:
        for path in scan.paths(files_only=True):
            yield str(path)
    finally:
        if scan.stop_reason != "complete":
            report = {"root": str(root), **scan.report()}
            if reports is not None:
                reports.append(report)
            import logging
            logging.getLogger(__name__).info("Install discovery returned a partial inventory: %s", report)


class DiscoveryResults(list):
    """List-compatible candidates with the reasons an inventory is incomplete."""
    def __init__(self, candidates, reports):
        super().__init__(candidates)
        self.reports = reports
        self.complete = not reports


@dataclass(frozen=True)
class Candidate:
    tool: str
    label: str
    path: str
    found_by: str               # registry / app_paths / path / common_dir / install_dir
    version: str | None
    version_source: str | None  # registry / file_resource / file_name
    identity: tuple[int, int] | None = None   # (size, mtime_ns) taken before the version was read

    def as_dict(self, state: str) -> dict[str, Any]:
        return {"tool": self.tool, "label": self.label, "path": self.path,
                "found_by": self.found_by, "version": self.version,
                "version_source": self.version_source, "state": state}


def _stat_identity(path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


def _candidate(tool: KnownTool, path: str, found_by: str,
               registry_version: str | None = None, *, read_versions: bool = True) -> Candidate:
    """The identity is taken before the version is read and checked after: a file that
    moved in between carries no identity, so nothing later trusts the version read.

    `read_versions=False` is the existence pass: the file is not opened, only its
    registry version is kept; the versions are read afterwards, off the time limit."""
    before = _stat_identity(path)
    version, source = None, None
    if registry_version:
        version, source = registry_version, "registry"
    elif read_versions:
        if path.lower().endswith((".exe", ".dll")):
            version = pe_file_version(path)
            source = "file_resource" if version else None
        if not version:
            version = _version_from_name(path)
            source = "file_name" if version else None
    identity = before if before is not None and _stat_identity(path) == before else None
    return Candidate(tool.id, tool.label, path, found_by, version, source, identity)


def _install_root(path: str) -> str:
    """The directory an install lives in: the parent of its `bin`, else the program's own."""
    d = os.path.dirname(path)
    return os.path.dirname(d) if os.path.basename(d).lower() == "bin" else d


def discover(source: Source | None = None,
             tools: tuple[KnownTool, ...] = KNOWN_TOOLS,
             stop: Callable[[], bool] | None = None,
             sink: list[Candidate] | None = None,
             read_versions: bool = True) -> list[Candidate]:
    """Every known tool's program found on this machine, first finder wins per path.

    `stop` is polled between directories, entries and sources: once it returns
    True the search ends and what was found so far is returned (startup
    detection has a time limit; the caller records that it was cut short). `sink`,
    when given, receives each candidate the moment it is found, so a caller that
    gave up waiting on this call still has what it had found. `read_versions=False` finds
    the programs without opening any of them (a version resource read is the slow part on a
    cold disk); the registry's own version is still kept.
    """
    src = source or default_source()
    _stop = stop or (lambda: False)
    found: dict[str, Candidate] = {}
    reports: list[dict] = []
    common = list(src.common_dirs())
    rv = {"read_versions": read_versions}

    def add(c: Candidate) -> None:
        key = os.path.normcase(os.path.realpath(c.path))
        if key not in found:
            found[key] = c
            if sink is not None:
                sink.append(c)

    for entry in src.uninstall_entries():
        if _stop():
            break
        name = entry.get("DisplayName", "")
        for tool in tools:
            if not re.search(tool.display, name, re.I):
                continue
            icon = (entry.get("DisplayIcon") or "").split(",")[0].strip().strip('"')
            if icon and os.path.isfile(icon) and _matches(tool, os.path.basename(icon)):
                add(_candidate(tool, icon, "registry", entry.get("DisplayVersion"), **rv))
            loc = entry.get("InstallLocation")
            if loc and os.path.isdir(loc):
                for f in _walk(loc, stop=_stop, reports=reports):
                    if _matches(tool, os.path.basename(f)):
                        add(_candidate(tool, f, "registry", entry.get("DisplayVersion"), **rv))
    for exe_name, target, *_hive in src.app_paths():
        if _stop():
            break
        for tool in tools:
            if _matches(tool, exe_name) and os.path.isfile(target):
                add(_candidate(tool, target, "app_paths", **rv))
    for d in src.path_dirs():
        if _stop():
            break
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            if _stop():
                break
            full = os.path.join(d, n)
            for tool in tools:
                if _matches(tool, n) and os.path.isfile(full):
                    add(_candidate(tool, full, "path", **rv))
    for root in common:
        if _stop():
            break
        if not os.path.isdir(root):
            continue
        for f in _walk(root, stop=_stop, reports=reports):
            for tool in tools:
                if _matches(tool, os.path.basename(f)):
                    add(_candidate(tool, f, "common_dir", **rv))
    for c in list(found.values()):                 # what the install directories carry
        if _stop():
            break
        wanted = [p for p in (program(i) for i in COMPANIONS.get(c.tool, ())) if p is not None]
        if not wanted:
            continue
        root = _install_root(c.path)
        if not os.path.isdir(root):
            continue
        for f in _walk(root, depth=_COMPANION_DEPTH, stop=_stop, reports=reports):
            for p in wanted:
                if _matches(p, os.path.basename(f)):
                    add(_candidate(p, f, "install_dir", **rv))
    return DiscoveryResults(sorted(found.values(), key=lambda c: (c.tool, c.path)), reports)


def candidates(source: Source | None = None, *, root: Path | None = None) -> list[dict[str, Any]]:
    """The candidate list the settings page shows: each with its trust state."""
    return [c.as_dict(trust.program_state(c.path, root=root)[0]) for c in discover(source)]
