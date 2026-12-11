"""sacprobe: what the desktop shell asks Windows about Smart App Control (SAC).

On a machine with Smart App Control (SAC) enforced, unsigned third-party files
of the bundle (wheel ``.pyd``, PG extension ``.dll``, PortableGit's msys
programs, vendor ``.dll``) may be refused by Code Integrity, and the same hash
has been refused on one load and allowed on a later one, most often the first
time the file is seen after install. The shell therefore loads every such file
once at install time, retries the refused ones after a pause, and names what is
still refused.

Run by the bundled, PSF-signed ``python.exe`` with ``-I`` through the launcher
(``--kind task``), like ``winlaunch.py``: standard library only, one JSON
object on stdout (ASCII, ``\\u`` escapes), exit status 0 unless the arguments
are wrong. Reading the SAC state and the CodeIntegrity log is desk-S3's
``topdown_agent/service/sac.py`` (the backend's tool-side diagnosis), loaded
by file path: ``service/__init__`` imports the backend's dependencies, which
this interpreter does not have, while ``sac.py`` itself is standard library
only. What is new here is the preload (``map``).

    python.exe -I sacprobe.py state
        {"state": 0|1|2|null, "error": str|null}
        HKLM\\SYSTEM\\CurrentControlSet\\Control\\CI\\Policy
        VerifiedAndReputablePolicyState: 0 off, 1 enforced, 2 evaluation;
        null when it cannot be read (older Windows, no access): "unknown".

    python.exe -I sacprobe.py map (--root DIR | --files-from FILE)... [--skip-root DIR]... [--skip-files FILE]... [--low-priority]
        {"state": ..., "files": N, "blocked": [{"path", "error"}],
         "other": [{"path", "error"}], "seconds": S}
        Maps each ``.pyd``/``.dll``/``.exe`` under the roots (or each path
        listed, one per line, UTF-8; a venv's console-script launchers
        excepted, see ``_console_launchers``) as an image: ``LoadLibraryExW`` with
        ``DONT_RESOLVE_DLL_REFERENCES``. Code Integrity judges the image when
        its section is created, but no dependency is resolved and no entry
        point runs (the image-mapping probe method, which got WinError 4551
        for exactly the files SAC blocks).
        ``LOAD_LIBRARY_AS_IMAGE_RESOURCE`` is not used: a resource mapping is
        not an executable image and is not what a later import does.
        ``blocked`` are refusals by policy (4551, 577); ``other`` are files
        that cannot be mapped for another reason (a 32-bit DLL: 193).
        ``--skip-root`` prunes a directory from the walk (the shell scans the
        directories the services load first and the rest afterwards);
        ``--skip-files`` leaves out every path listed in FILE (one per line: what the
        install-time overlap has already mapped);
        ``--low-priority`` runs this process at BELOW_NORMAL so the background
        pass does not compete with the services starting.

    python.exe -I sacprobe.py spool --spool DIR --root DIR [--workers N] [--progress FILE] [--low-priority]
        Same JSON as ``map`` (plus ``"aborted": bool``), for the shell's install-time overlap
        (desktop/src/main/runtime/sac-overlap.ts): the shell starts this process while the payload is
        still being extracted and hands it files as each one is written AND verified against
        files.sha256, so Code Integrity has already judged most of the startup set when the
        extraction ends. The directory is the channel: the shell writes ``q-<n>.lst`` files (one path
        per line, relative to ``--root``, UTF-8, created complete: written under another name, then renamed) and, when it has
        nothing more to hand over, ``END``; ``ABORT`` stops at once (the install failed and the
        directory is about to be removed). Only relative paths that stay inside ``--root`` are loaded (the
        channel is not protected like the unpack directory); any other entry is not loaded and comes back
        under ``other`` with error -1 and a ``reason``, and counts in ``files``. Paths are mapped exactly as ``map`` does it. The state is
        read straight from the registry (this runs while the app directory is still being unpacked, so
        service/sac.py may not be there yet); 0 (SAC off) prints the result at once, without
        waiting for the channel. ``--progress`` gets {"state", "done", "total"}: written at start
        (the shell reads "state" from it) and then as paths arrive and finish.

    python.exe -I sacprobe.py events [--hours H] [--limit N]
        {"readable": bool, "error": str|null, "events": [{"time", "id",
         "file", "process"}]}
        The newest CodeIntegrity 3033/3077/3118 events (sac.py's wevtapi reader).
        A normal user's token often cannot open that channel: then
        ``readable`` is false and ``error`` says why. Never an error exit.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from typing import Callable, Iterable

#: ERROR_SYSTEM_INTEGRITY_POLICY_VIOLATION ("An Application Control policy has
#: blocked this file"), ERROR_INVALID_IMAGE_HASH (STATUS_INVALID_IMAGE_HASH).
BLOCK_ERRORS = (4551, 577)
EXTENSIONS = (".pyd", ".dll", ".exe")
EVENT_IDS = (3033, 3077, 3118)
DONT_RESOLVE_DLL_REFERENCES = 0x1
#: Same two names as service/sac.py (tests/runtime/test_sacprobe.py keeps them equal): ``spool`` reads
#: the state before sac.py can be loaded.
POLICY_KEY = r"SYSTEM\CurrentControlSet\Control\CI\Policy"
POLICY_VALUE = "VerifiedAndReputablePolicyState"
SPOOL_POLL_S = 0.05


def _sac():
    """desk-S3's topdown_agent/service/sac.py, without importing topdown_agent.service."""
    import importlib.util
    app = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if app not in sys.path:
        sys.path.insert(0, app)   # sac.py imports topdown_agent.platform_layer (standard library only)
    spec = importlib.util.spec_from_file_location(
        "topdown_agent_service_sac", os.path.join(app, "topdown_agent", "service", "sac.py"))
    if spec.name in sys.modules:
        return sys.modules[spec.name]
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod   # its dataclasses look their module up there
    spec.loader.exec_module(mod)
    return mod


def read_state(sac=None) -> tuple[int | None, str | None]:
    state = (sac or _sac()).policy_state()
    return state, None if state is not None else "the registry value cannot be read"


def registry_state_strict(winreg=None) -> int:
    """Read SAC registry state without swallowing errors (0 off, 1 enforced, 2 evaluation)."""
    if winreg is None:
        import winreg as _winreg  # type: ignore[import-not-found] - Windows stdlib only
        winreg = _winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, POLICY_KEY, 0, winreg.KEY_READ) as key:
        value, _type = winreg.QueryValueEx(key, POLICY_VALUE)
    return int(value)


def registry_state(winreg=None) -> int | None:
    """service/sac.py's policy_state, without loading that module: 0 off, 1 enforced, 2 evaluation, None unreadable."""
    try:
        return registry_state_strict(winreg)
    except Exception:  # noqa: BLE001 - "cannot tell" is an answer
        return None


def long_paths_enabled(winreg=None) -> bool | None:
    """Return Windows LongPathsEnabled registry flag, or None on non-Windows hosts."""
    if winreg is None and sys.platform != "win32":
        return None
    if winreg is None:
        import winreg as _winreg  # type: ignore[import-not-found] - Windows stdlib only

        winreg = _winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
        return bool(winreg.QueryValueEx(key, "LongPathsEnabled")[0])


def _console_launchers(d: str, files: list[str]) -> set[str]:
    """The console-script launchers pip writes into a venv's Scripts\\ (litellm.exe, dotenv.exe…):
    distlib's unsigned template with the entry point appended, so a hash of their own on every
    install, which SAC refuses (winpc, desk-S4D: 11-15 of them per install). The product never
    starts one (services run ``python -m``), so they are not probed; python(w).exe are."""
    if os.path.basename(d).lower() != "scripts" or not os.path.isfile(os.path.join(os.path.dirname(d), "pyvenv.cfg")):
        return set()
    return {f for f in files if f.lower().endswith(".exe") and f.lower() not in ("python.exe", "pythonw.exe")}


def candidates(roots: Iterable[str], skip: Iterable[str] = ()) -> list[str]:
    out: list[str] = []
    skipped = {os.path.normcase(os.path.abspath(s)) for s in skip}
    for root in roots:
        for d, dirs, files in os.walk(root):
            if skipped:
                dirs[:] = [x for x in dirs if os.path.normcase(os.path.abspath(os.path.join(d, x))) not in skipped]
            skip = _console_launchers(d, files)
            out.extend(os.path.join(d, f) for f in sorted(files)
                       if f.lower().endswith(EXTENSIONS) and f not in skip)
    return out


def _lower_priority() -> None:
    """BELOW_NORMAL_PRIORITY_CLASS for this process; advisory, never raises."""
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
    except Exception:  # noqa: BLE001 - no windll off Windows; a refusal only costs speed
        pass


def _win_loader() -> Callable[[str], int]:
    import ctypes
    from ctypes import wintypes as W
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.LoadLibraryExW.argtypes = [W.LPCWSTR, W.HANDLE, W.DWORD]
    k32.LoadLibraryExW.restype = W.HMODULE
    k32.FreeLibrary.argtypes = [W.HMODULE]

    def load(path: str) -> int:
        h = k32.LoadLibraryExW(path, None, DONT_RESOLVE_DLL_REFERENCES)
        if not h:
            return ctypes.get_last_error() or -1
        k32.FreeLibrary(h)
        return 0
    return load


def win_loader() -> Callable[[str], int]:
    """Return the Windows LoadLibraryExW image-mapping loader used by SAC preflight."""
    return _win_loader()


PROGRESS_INTERVAL_S = 1.0


class _Progress:
    """Writes {"done", "total"} to `path` (temp + os.replace) at most once per interval, plus a final write."""

    def __init__(self, path: str | None, total: int, extra: dict | None = None):
        self.path, self.total, self.done, self.extra = path, total, 0, extra or {}
        self._last = float("-inf")
        self._lock = threading.Lock()

    def step(self) -> None:
        with self._lock:
            self.done += 1
            if self.done < self.total and time.monotonic() - self._last < PROGRESS_INTERVAL_S:
                return
            self._write()

    def _write(self) -> None:
        self._last = time.monotonic()
        if not self.path:
            return
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({**self.extra, "done": self.done, "total": self.total}, fh)
            os.replace(tmp, self.path)
        except OSError:
            pass  # progress is advisory; the reader may hold the file open on Windows

    def start(self) -> None:
        with self._lock:
            self._write()

    def add_total(self, n: int) -> None:
        with self._lock:
            self.total += n

    def flush(self) -> None:
        with self._lock:
            self._write()


def map_files(paths: list[str], load: Callable[[str], int], workers: int = 1,
              progress: str | None = None) -> dict:
    t0 = time.monotonic()
    blocked, other = [], []
    prog = _Progress(progress, len(paths))
    prog.start()

    def counted(p: str) -> int:
        try:
            return load(p)
        finally:
            prog.step()

    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as pool:
            errors = list(pool.map(counted, paths))
    else:
        errors = [counted(p) for p in paths]
    for p, err in zip(paths, errors):
        if err in BLOCK_ERRORS:
            blocked.append({"path": p, "error": err})
        elif err:
            other.append({"path": p, "error": err})
    return {"files": len(paths), "blocked": blocked, "other": other,
            "seconds": round(time.monotonic() - t0, 3)}


def _read_list(path: str) -> list[str]:
    with open(path, encoding="utf-8-sig") as fh:
        return [line.strip() for line in fh if line.strip()]


def _inside_root(entry: str, root: str) -> str | None:
    """Why ``entry`` may not be loaded under ``root``; None when it is a relative path inside it.

    The spool directory is not protected like the directory being unpacked (another process of the same
    user could drop a batch file into it), so what a batch names is checked here, not trusted: no absolute
    or rooted path, no drive or stream colon, no ``..`` component, and what the path resolves to (links
    included) must still lie under the resolved root.
    """
    if entry.startswith(("/", "\\")):
        return "absolute path"
    if ":" in entry:
        return "drive or stream colon"
    if any(part == ".." for part in re.split(r"[\\/]", entry)):
        return "parent-directory component"
    try:
        base = os.path.normcase(os.path.realpath(root))
        target = os.path.normcase(os.path.realpath(os.path.join(root, entry)))
        if os.path.commonpath([base, target]) != base:
            return "resolves outside the root"
    except ValueError:
        return "resolves outside the root"
    return None


def spool_map(spool: str, load: Callable[[str], int], root: str, workers: int = 1, progress: str | None = None,
              state: int | None = None, poll: float = SPOOL_POLL_S) -> dict:
    """``map`` over paths that arrive while it runs: see the ``spool`` command in the module docstring."""
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.monotonic()
    prog = _Progress(progress, 0, {"state": state})
    prog.start()
    pool = ThreadPoolExecutor(max(1, workers))
    seen: set[str] = set()
    paths: list[str] = []
    futures = []
    aborted = False

    def counted(entry: str) -> tuple[int, str | None]:
        try:
            why = _inside_root(entry, root)
            if why:   # never loaded: counted as "other" so the shell's file count no longer matches and it rescans
                return -1, why
            return load(os.path.join(root, entry)), None
        finally:
            prog.step()

    try:
        while True:
            try:
                if os.path.exists(os.path.join(spool, "ABORT")):
                    aborted = True
                    break
                ended = os.path.exists(os.path.join(spool, "END"))   # read BEFORE listing: END is written after the last batch
                names = sorted(n for n in os.listdir(spool) if n.startswith("q-") and n.endswith(".lst") and n not in seen)
            except OSError:   # the shell removed the directory: nobody is waiting for an answer
                aborted = True
                break
            for name in names:
                seen.add(name)
                batch = _read_list(os.path.join(spool, name))
                prog.add_total(len(batch))
                paths.extend(batch)
                futures.extend(pool.submit(counted, p) for p in batch)
            if ended:
                break
            time.sleep(poll)
    finally:
        pool.shutdown(wait=True, cancel_futures=aborted)
    blocked, other, done = [], [], 0
    for p, f in zip(paths, futures):
        if f.cancelled():
            continue
        done += 1
        err, why = f.result()
        if why:
            other.append({"path": p, "error": err, "reason": why})
            continue
        joined = os.path.join(root, p)
        if err in BLOCK_ERRORS:
            blocked.append({"path": joined, "error": err})
        elif err:
            other.append({"path": joined, "error": err})
    prog.flush()
    return {"files": done, "blocked": blocked, "other": other, "aborted": aborted,
            "seconds": round(time.monotonic() - t0, 3)}


_DATA = re.compile(r"<Data Name=['\"]([^'\"]+)['\"]>([^<]*)</Data>")
_ID = re.compile(r"<EventID[^>]*>(\d+)</EventID>")
_TIME = re.compile(r"<TimeCreated SystemTime=['\"]([^'\"]+)['\"]")


def parse_events(xmls: Iterable[str]) -> list[dict]:
    out = []
    for xml in xmls:
        data = dict(_DATA.findall(xml))
        m_id, m_t = _ID.search(xml), _TIME.search(xml)
        out.append({"time": m_t.group(1) if m_t else None,
                    "id": int(m_id.group(1)) if m_id else None,
                    "file": data.get("File Name") or data.get("FileName") or "",
                    "process": data.get("Process Name") or data.get("ProcessName") or ""})
    return out


def read_events(hours: float, limit: int, reader=None) -> dict:
    try:
        if reader is None:
            sac = _sac()
            reader = lambda h, n: sac._event_xml(int(h * 3600), n, EVENT_IDS)
        xmls = reader(hours, limit)
    except Exception as exc:  # noqa: BLE001 - "not readable here" is an answer
        return {"readable": False, "error": f"{type(exc).__name__}: {exc}", "events": []}
    return {"readable": True, "error": None, "events": parse_events(xmls)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sacprobe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("state")
    m = sub.add_parser("map")
    m.add_argument("--root", action="append", default=[])
    m.add_argument("--files-from", action="append", default=[])
    m.add_argument("--workers", type=int, default=1)
    m.add_argument("--progress", default=None)
    m.add_argument("--skip-root", action="append", default=[])
    m.add_argument("--skip-files", action="append", default=[])
    m.add_argument("--low-priority", action="store_true")
    sp = sub.add_parser("spool")
    sp.add_argument("--spool", required=True)
    sp.add_argument("--root", required=True)
    sp.add_argument("--workers", type=int, default=1)
    sp.add_argument("--progress", default=None)
    sp.add_argument("--low-priority", action="store_true")
    e = sub.add_parser("events")
    e.add_argument("--hours", type=float, default=168.0)
    e.add_argument("--limit", type=int, default=200)
    a = ap.parse_args(argv)
    if a.cmd == "state":
        state, err = read_state()
        out: dict = {"state": state, "error": err}
    elif a.cmd == "map":
        if a.low_priority:
            _lower_priority()
        paths = candidates(a.root, a.skip_root)
        for f in a.files_from:
            paths.extend(_read_list(f))
        if a.skip_files:
            done = {os.path.normcase(os.path.abspath(p)) for f in a.skip_files for p in _read_list(f)}
            paths = [p for p in paths if os.path.normcase(os.path.abspath(p)) not in done]
        out = {"state": read_state()[0], **map_files(paths, win_loader(), a.workers, a.progress)}
    elif a.cmd == "spool":
        if a.low_priority:
            _lower_priority()
        state = registry_state()
        if state == 0:   # SAC off: nothing to map, and nobody should wait for it
            out = {"state": 0, "files": 0, "blocked": [], "other": [], "aborted": False, "seconds": 0.0}
        else:
            out = {"state": state, **spool_map(a.spool, win_loader(), a.root, a.workers, a.progress, state)}
    else:
        out = read_events(a.hours, a.limit)
    sys.stdout.write(json.dumps(out, ensure_ascii=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
