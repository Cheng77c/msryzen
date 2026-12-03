"""Step identity v2 (P2-M2, core plan S6 / I5) and the run's file manifest.

A step's identity is what its products depend on: tool, the version of the
program that actually runs, that program and its launcher (path and content
digest), the parameters as the tool is really called (spec defaults, the step's
own, then the service's configured ones), and every input as (role, concrete
path, content sha256, size). ``key`` is the sha256 of that document. When any
input or the program cannot be digested the key is ``None`` (unknown): the step
is neither reused nor waited for. ``run_key`` ignores the program: it only
lets two steps of one run, which share a service, run once.

Digests of files are cached by (realpath, size, mtime_ns, inode, ctime_ns) in
memory and, when a cache file is set (``DigestCache``), across processes and
restarts: an untouched raw file is read once. Sync throughout (hashing is
blocking IO): call through ``asyncio.to_thread``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import stat
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from topdown_agent.common.atomic import atomic_write
from topdown_agent.service import beneath_io

if TYPE_CHECKING:
    from topdown_agent.workspace.paths import PathContext

logger = logging.getLogger(__name__)

SCHEMA = 4  # 4: parameters come from param_record.effective (P2-Q4 sync); older identities never match
_CHUNK = 1 << 20
_WINDOWS = sys.platform == "win32"


def _stat_key(real: str, st: os.stat_result) -> str:
    """What identifies a file's content without reading it. POSIX adds ctime_ns,
    which a rewrite that kept mtime cannot hide; on Windows st_ctime is the
    creation time, so there a same-size rewrite that keeps mtime and file
    index is not told apart (reported, not fixed)."""
    return json.dumps([real, st.st_size, st.st_mtime_ns, st.st_ino,
                       0 if _WINDOWS else st.st_ctime_ns])


def _valid_key(k: Any) -> bool:
    """A stat key as ``_stat_key`` writes it: [real path, size, mtime_ns, inode,
    ctime_ns], the path a string and the rest integers."""
    if not isinstance(k, str):
        return False
    parts = json.loads(k)
    return (isinstance(parts, list) and len(parts) == 5 and isinstance(parts[0], str)
            and all(isinstance(x, int) and not isinstance(x, bool) for x in parts[1:]))


class DigestCache:
    """sha256 by stat key, in memory and in an append-only JSON-lines file. A bad
    or unwritable file only costs speed: every failure falls back to hashing.
    One line per digest, written with a single append, so processes sharing the
    file never interleave inside a line; a torn, undecodable or foreign line is
    skipped with a warning. On load the file is rewritten without bad lines,
    superseded entries (one per real path, the last) and files that are gone, so
    it does not grow without bound."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = str(path) if path else None
        self._mem: dict[str, str] = {}
        self._by_real: dict[str, str] = {}
        self._lock = threading.Lock()
        self._loaded = False

    def _remember(self, key: str, sha: str) -> None:
        real = json.loads(key)[0]
        old = self._by_real.get(real)
        if old is not None and old != key:
            self._mem.pop(old, None)
        self._by_real[real] = key
        self._mem[key] = sha

    def _load(self) -> None:
        if self._loaded or not self._path:
            return
        self._loaded = True
        lines = bad = 0
        try:
            with open(self._path, "rb") as fh:
                for raw in fh:
                    lines += 1
                    try:
                        k, sha = json.loads(raw.decode("utf-8"))
                        if not (isinstance(sha, str) and _valid_key(k)):
                            raise ValueError("not a digest line")
                        self._remember(k, sha)
                    except (ValueError, TypeError, IndexError, RecursionError):
                        bad += 1
        except OSError:
            return
        except Exception:  # noqa: BLE001 - a cache must never fail a request
            logger.warning("digest cache %s unreadable; hashing instead", self._path)
            return
        gone = [k for k in self._mem if not os.path.exists(json.loads(k)[0])]
        for k in gone:
            self._mem.pop(k)
            self._by_real.pop(json.loads(k)[0], None)
        if bad:
            logger.warning("digest cache %s: skipped %d bad line(s)", self._path, bad)
        if bad or gone or lines > len(self._mem):
            self._rewrite()

    def _rewrite(self) -> None:
        try:
            with atomic_write(self._path, mode=0o666) as fh:
                for k, sha in self._mem.items():
                    fh.write((json.dumps([k, sha]) + "\n").encode("utf-8"))
        except OSError as exc:  # isolation point: cache misses can be resolved by hashing the file.
            logger.warning("could not rewrite the digest cache (errno=%s)", exc.errno)

    def get(self, key: str) -> str | None:
        with self._lock:
            self._load()
            return self._mem.get(key)

    def put(self, key: str, sha: str) -> None:
        with self._lock:
            self._load()
            self._remember(key, sha)
            if not self._path:
                return
            try:
                fd = os.open(self._path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                try:
                    os.write(fd, (json.dumps([key, sha]) + "\n").encode("utf-8"))
                finally:
                    os.close(fd)
            except OSError:
                pass


_DEFAULT_CACHE = DigestCache()


def set_cache_file(path: str | Path | None) -> None:
    """Persist digests in ``path`` from now on (first call wins per process)."""
    global _DEFAULT_CACHE
    if path and _DEFAULT_CACHE._path != str(path):
        _DEFAULT_CACHE = DigestCache(path)


def _file_digest(path: str, cache: DigestCache) -> tuple[str, int] | None:
    real = os.path.realpath(path)
    try:
        st = os.stat(real)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    key = _stat_key(real, st)
    sha = cache.get(key)
    if sha is None:
        h = hashlib.sha256()
        try:
            with open(real, "rb") as fh:
                while chunk := fh.read(_CHUNK):
                    h.update(chunk)
            # Changed while being read: do not cache what may be half old, half new.
            if _stat_key(real, os.stat(real)) != key:
                return h.hexdigest(), st.st_size
        except OSError:
            return None
        sha = h.hexdigest()
        cache.put(key, sha)
    return sha, st.st_size


def digest_path(path: str | Path, cache: DigestCache | None = None) -> tuple[str, int] | None:
    """(sha256, size) of a file, or of a directory (a digest of its sorted
    relative file names and file digests, size = total bytes). None when it is
    missing or unreadable."""
    cache = cache or _DEFAULT_CACHE
    try:
        p = Path(path)
        if p.is_dir():
            h = hashlib.sha256()
            total = 0
            for child in sorted(c for c in p.rglob("*") if c.is_file()):
                got = _file_digest(str(child), cache)
                if got is None:
                    return None
                h.update(f"{child.relative_to(p).as_posix()}\0{got[0]}\0".encode())
                total += got[1]
            return h.hexdigest(), total
        return _file_digest(str(p), cache)
    except OSError:
        return None


#: Parameters that say how many cores or how much memory a run may use, not what
#: it computes: they are no part of a step's identity (and the host's resource
#: gate reads the thread names from here, so the list lives in one place).
THREAD_PARAMS = ("threads", "max_threads", "maxthreads", "thread_number", "num_threads",
                 "threads_num", "thread_num", "cores", "ncpu")
RESOURCE_PARAMS = frozenset((*THREAD_PARAMS, "ram_gb", "max_ram_gb", "memory_gb", "max_memory",
                             "xmx", "java_xmx"))


@dataclass(frozen=True)
class Runtime:
    """What actually runs: the service's own answer (``locate``, the configured
    version and parameters), not the spec's defaults."""
    binary: str
    launcher: str | None = None
    version: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    #: False when the service could not say what runs (``locate`` failed): the
    #: step's identity is then unknown, never the spec's default program's.
    known: bool = True


def resolve_runtime(service: Any, spec: Any) -> Runtime:
    """The runtime of ``spec`` under ``service``, through its public ``locate`` and
    ``config``. A service without them (a test double) gives the spec's own; one
    whose ``locate`` fails gives an unknown runtime. Configured parameters come
    from ``cfg_params`` when the service has it (the very mapping execution
    applies, e.g. Windows app-relative paths made absolute). Sync (it may read
    the disk): call through ``asyncio.to_thread``."""
    binary, launcher = getattr(spec, "default_binary", ""), getattr(spec, "launcher", None)
    version, params, known = getattr(spec, "version", None), {}, True
    locate = getattr(service, "locate", None)
    if callable(locate):
        try:
            binary, launcher = locate(spec)
        except Exception:  # noqa: BLE001
            logger.warning("locate(%s) failed; step identity unknown", getattr(spec, "name", "?"))
            known = False
    cfg = getattr(getattr(service, "config", None), "binaries", None)
    cfg = cfg.get(spec.name) if hasattr(cfg, "get") else None
    if cfg is not None:
        if isinstance(getattr(cfg, "version", None), str):
            version = cfg.version
        params = dict(getattr(cfg, "params", None) or {})
        cfg_params = getattr(service, "cfg_params", None)
        if callable(cfg_params):
            try:
                params = dict(cfg_params(spec.name))
            except Exception:  # noqa: BLE001
                logger.warning("cfg_params(%s) failed; step identity unknown", spec.name)
                known = False
    return Runtime(str(binary or ""), launcher, version, params, known)


def effective_params(spec: Any, params: dict[str, Any],
                     runtime: Runtime | None = None) -> dict[str, Any]:
    """The parameters as the tool is called, from the one place that decides them
    (``param_record.effective``, P2-Q4, DEC-077 item 2): the spec's defaults, the step's
    own, then the service's configured ones (the order ``ToolService.submit`` merges
    them), through the service's coercion and with ``extra_params`` applied; then
    ``identity_params`` leaves out the resources and what is not a request. Nothing is
    written back: stored parameters stay as given."""
    from topdown_agent.runtime import param_record, resource_gate  # lazy: both import this module
    merged = {**params, **(runtime.params if runtime is not None else {})}
    eff = param_record.effective(spec, graph=params, params=merged, total=resource_gate.GATE.total)
    return param_record.identity_params(eff)


#: list parameters whose entries are ``<key>=<file>``: the file's content is part of the identity
_MAPPED_FILE_PARAMS = frozenset({"annotation_by_group"})


def _referenced_files(params: dict[str, Any]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for name in sorted(params):
        value = params[name]
        for item in (value if isinstance(value, (list, tuple)) else [value]):
            if name in _MAPPED_FILE_PARAMS and isinstance(item, str):
                item = item.partition("=")[2]       # '<group>=<file>': the file is the input
            if isinstance(item, str) and os.path.isabs(item) and os.path.isfile(item):
                found.append((name, item))
    return found


def _program(name: str | None) -> dict[str, Any] | None:
    if not name:
        return None
    path = name if os.path.isfile(name) else shutil.which(name)
    got = digest_path(path) if path else None
    return {"path": os.path.realpath(path) if path else name, "sha256": got[0] if got else None}


def build_identity(spec: Any, params: dict[str, Any], input_specs: list[Any],
                   runtime: Runtime | None = None, *, ctx: PathContext | None = None) -> dict[str, Any]:
    """The identity document of a step about to run (or be reused)."""
    runtime = runtime or Runtime(str(getattr(spec, "default_binary", "") or ""),
                                 getattr(spec, "launcher", None), getattr(spec, "version", None))
    eff = effective_params(spec, params, runtime)
    inaccessible = set()
    if ctx is not None:
        from topdown_agent.workspace.paths import classify_file_params, file_param_paths

        paths = file_param_paths(spec, eff)
        resolved = classify_file_params(paths, ctx)
        eff.update(resolved)
        inaccessible = paths.keys() - resolved.keys()
    inputs: list[dict[str, Any]] = []
    for i, s in enumerate(input_specs):
        got = digest_path(s.path)
        inputs.append({
            # Slot (position), name, type and the name it is staged under: the
            # same file bound another way is another input.
            "role": [i, getattr(s.input_type, "value", s.input_type), s.name,
                     getattr(s, "staged_as", None), getattr(s, "source_output_name", None),
                     getattr(s, "format", None)],
            "ref": os.path.realpath(s.path),
            "sha256": got[0] if got else None, "size": got[1] if got else None})
    for name, path in _referenced_files({k: v for k, v in eff.items() if k not in inaccessible}):
        got = digest_path(path)
        inputs.append({"role": ["param", name], "ref": os.path.realpath(path),
                       "sha256": got[0] if got else None, "size": got[1] if got else None})
    binary, launcher = _program(runtime.binary), _program(runtime.launcher)
    doc: dict[str, Any] = {
        "schema": SCHEMA, "tool": getattr(spec, "name", None), "version": runtime.version,
        "binary": binary, "launcher": launcher, "params": eff, "inputs": inputs}
    if policy := getattr(spec, "identity_policy", ""):
        doc["policy"] = policy
    unknown = [i["ref"] for i in inputs if not i["sha256"]]
    program_unknown = bool((binary and not binary["sha256"]) or (launcher and not launcher["sha256"]))
    program_unknown = program_unknown or not runtime.known
    doc["unknown"] = unknown + (["<program>"] if program_unknown else [])

    def digest(*skip: str) -> str:
        body = {k: v for k, v in doc.items() if k not in ("unknown", "key", "run_key", *skip)}
        return hashlib.sha256(
            json.dumps(body, sort_keys=True, ensure_ascii=True, default=str).encode()).hexdigest()

    doc["key"] = None if doc["unknown"] else digest()
    doc["run_key"] = None if unknown or not runtime.known else digest("binary", "launcher", "version")
    return doc


def same_identity(candidate: dict[str, Any] | None, current: dict[str, Any] | None) -> bool:
    """Reuse rule (I5): both known and equal. Unknown on either side never matches."""
    if not candidate or not current or candidate.get("schema") != SCHEMA:
        return False
    key = current.get("key")
    return bool(key) and candidate.get("key") == key


def drift(stored: dict[str, Any] | None, current: dict[str, Any] | None,
          explicit: frozenset[str] | set[str] = frozenset()) -> list[dict[str, Any]]:
    """What differs between a node's stored identity and the current one, as
    ``{"code", "message"}`` — for the warning on a scoped run that reuses an
    upstream result by choice. Codes: ``params_changed`` (a parameter the graph
    sets differs), ``defaults_changed`` (one it leaves to the default differs),
    ``binary_changed`` (the program or its launcher is another build),
    ``version_changed``. Empty when nothing is known to differ."""
    if not stored or not current:
        return []
    out: list[dict[str, Any]] = []
    # A stored identity went through JSON (a tuple came back a list): compare alike.
    plain = lambda v: json.loads(json.dumps(v, sort_keys=True, default=str))  # noqa: E731
    sp, cp = plain(stored.get("params", {})), plain(current.get("params", {}))
    for name in sorted({*sp, *cp}):
        a, b = sp.get(name), cp.get(name)
        if a != b:
            out.append({"code": "params_changed" if name in explicit else "defaults_changed",
                        "param": name,
                        "message": f"parameter {name} was {a!r}, now {b!r}"})
    for what in ("binary", "launcher"):
        a, b = (stored.get(what) or {}).get("sha256"), (current.get(what) or {}).get("sha256")
        if a and b and a != b:
            out.append({"code": "binary_changed", "message": f"the {what} program is another build"})
    if stored.get("version") != current.get("version"):
        out.append({"code": "version_changed",
                    "message": f"tool version was {stored.get('version')!r}, "
                               f"now {current.get('version')!r}"})
    return out


def build_manifest(run_id: str, binary: str, inputs: list[str],
                   outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """What a run read and produced, with digests taken at its close. An entry
    whose content could not be digested says so (``sha256: null``)."""
    def entry(path: str, **extra: Any) -> dict[str, Any]:
        got = digest_path(path)
        return {"path": str(path), "sha256": got[0] if got else None,
                "size": got[1] if got else None, **extra}
    binary_path = binary if os.path.isfile(binary) else (shutil.which(binary) if binary else None)
    return {
        "schema": 1, "run_id": run_id,
        "binary": entry(binary_path) if binary_path else None,
        "inputs": [entry(p) for p in inputs],
        "outputs": [entry(o["path"], kind=o.get("kind")) for o in outputs
                    if o.get("path") and o.get("exists") is not False],
    }


def _hash_stream(fh: Any, expected_size: int) -> str:
    """Hash a readable binary stream with sha256 chunked IO."""
    h = hashlib.sha256()
    while chunk := fh.read(_CHUNK):
        h.update(chunk)
    return h.hexdigest() if expected_size >= 0 else h.hexdigest()


def _file_digest_beneath(
    root: Path | int, rel: str, real_hint: str, cache: DigestCache,
) -> tuple[str, int] | None:
    """Digest one regular file strictly beneath *root* using RESOLVE_BENEATH."""
    try:
        fd = beneath_io.open_read_beneath(root, rel)
    except (OSError, beneath_io.BeneathPathError):
        return None
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        key = _stat_key(real_hint, st)
        sha = cache.get(key)
        if sha is None:
            sha = _hash_stream(fh, st.st_size)
            try:
                now_st = beneath_io.stat_beneath(root, rel)
            except (OSError, beneath_io.BeneathPathError):
                return sha, st.st_size
            if _stat_key(real_hint, now_st) != key:
                return sha, st.st_size
            cache.put(key, sha)
        return sha, st.st_size


def _collect_dir_files(dir_fd: int) -> list[tuple[str, str]]:
    """Collect sorted (relative_posix, real_hint) regular files beneath *dir_fd*."""
    found: list[tuple[str, str]] = []
    for _dfd, sub_rel, entries in beneath_io.walk_fd(dir_fd):
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                continue
            posix_rel = entry.name if sub_rel == "." else f"{sub_rel}/{entry.name}"
            st = beneath_io.stat_beneath(dir_fd, posix_rel)
            if stat.S_ISREG(st.st_mode):
                found.append((posix_rel, entry.path))
    found.sort(key=lambda item: item[0])
    return found


def _dir_digest_beneath(root: Path, rel: str, cache: DigestCache) -> tuple[str, int] | None:
    """Digest every file inside directory *rel* strictly beneath *root*."""
    dir_fd = beneath_io.open_dir(root, rel)
    try:
        items = _collect_dir_files(dir_fd)
        h = hashlib.sha256()
        total = 0
        for posix_rel, real_hint in items:
            got = _file_digest_beneath(dir_fd, posix_rel, real_hint, cache)
            if got is None:
                return None
            h.update(f"{posix_rel}\0{got[0]}\0".encode())
            total += got[1]
        return h.hexdigest(), total
    finally:
        os.close(dir_fd)


def _digest_output_beneath(
    path: str | Path,
    *,
    roots: Sequence[str | os.PathLike[str] | None] = (),
    cache: DigestCache | None = None,
) -> tuple[str, int] | None:
    """Compute *(sha256, size)* of a manifest output strictly beneath *roots* or parent."""
    from topdown_agent.runtime import run_io

    cache = cache or _DEFAULT_CACHE
    try:
        root, rel = run_io.beneath_loc(path, roots, allow_root=True)
        st = beneath_io.stat_beneath(root, rel)
        if stat.S_ISDIR(st.st_mode):
            return _dir_digest_beneath(root, rel, cache)
        return _file_digest_beneath(root, rel, os.path.realpath(os.fspath(path)), cache)
    except (OSError, beneath_io.BeneathPathError):
        return None


def outputs_match_manifest(
    manifest: dict[str, Any] | None,
    *,
    roots: Sequence[str | os.PathLike[str] | None] = (),
    workspace_root: str | os.PathLike[str] | None = None,
) -> bool:
    """Whether every output a manifest recorded still has the digest recorded
    at the run's close. Entries recorded without a digest are not checked."""
    with beneath_io.anchor_scope(workspace_root):
        for e in (manifest or {}).get("outputs") or []:
            if not e.get("sha256"):
                continue
            got = _digest_output_beneath(e["path"], roots=roots)
            if got is None or got[0] != e["sha256"]:
                return False
        return True
