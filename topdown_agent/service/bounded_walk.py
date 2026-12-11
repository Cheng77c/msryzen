"""Bounded directory inventories; no directory is materialised without a budget.

Metadata consumers use the strict iterators: an incomplete inventory raises an
OSError instead of being used as a complete digest, size or removal check.
Interactive searches use a separate, disposable process and report partial data.
This module is stdlib-only and also serves as that process's entry point.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import errno
import fnmatch
import json
import os
from pathlib import Path, PurePath
import stat
import sys
import time
import contextlib
import contextvars
import re
from collections import deque
from functools import lru_cache, wraps

if __package__:
    # The scanning child only needs the traversal code, not async/process
    # orchestration. Keep its stdlib startup small for standalone inventories.
    import asyncio
    import queue
    import subprocess
    import threading

    from topdown_agent.platform_layer import process_ops

if not __package__:
    # The isolated inventory worker imports only the installed source tree.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from topdown_agent import path_bounds
from topdown_agent.workspace import layout

_RUNS_ROOT_TOP = Path(layout.PRODUCT_RUNS_DIR).parts[0]


@dataclass(frozen=True)
class WalkLimits:
    max_entries: int = 20_000
    max_depth: int = 32
    max_seconds: float = 10.0
    max_results: int = 20_000

    def __post_init__(self):
        if min(self.max_entries, self.max_results) < 1 or self.max_depth < 0 or self.max_seconds <= 0:
            raise ValueError("Traversal limits must be finite and positive")
        if not self.max_seconds < float("inf"):
            raise ValueError("Traversal time must be finite")


class TraversalIncomplete(OSError):
    pass


_PRIVATE_NAMES = (".env*", "providers*.yaml", ".pgpass", ".ssh", ".aws", ".gnupg", ".kube",
                  ".docker", ".netrc", "_netrc", ".git-credentials", "id_rsa*",
                  "id_dsa*", "id_ecdsa*", "id_ed25519*")
_PRIVATE_MATCH = re.compile("|".join(fnmatch.translate(p) for p in _PRIVATE_NAMES)).match
_PSEUDO_ROOTS = ("/proc", "/sys", "/dev")
_CANCEL = contextvars.ContextVar("directory_inventory_cancel", default=None)
_ISOLATE = contextvars.ContextVar("directory_inventory_isolation", default=True)
_SESSION = contextvars.ContextVar("directory_inventory_session", default=None)


def _start_inventory():
    return subprocess.Popen([sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve())],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env={"PATH": os.defpath, "LANG": "C.UTF-8", "PYTHONUTF8": "1"})


def _reap_inventory(process):
    if process.poll() is None:
        process_ops.kill_child_sync(process)
    process.wait()
    for stream in (process.stdin, process.stdout):
        with contextlib.suppress(OSError):
            stream.close()


class _InventorySession:
    """One run owns an idle scanner; concurrent scans borrow separate workers."""
    def __init__(self):
        self.lock = threading.Lock()
        self.idle = []
        self.active = set()
        self.closed = False

    def acquire(self):
        with self.lock:
            if self.closed:
                raise OSError("The directory inventory session has ended")
            while self.idle:
                process = self.idle.pop()
                if process.poll() is None:
                    break
                _reap_inventory(process)
            else:
                process = _start_inventory()
            self.active.add(process)
            return process

    def release(self, process, *, finished):
        with self.lock:
            self.active.discard(process)
            if finished and not self.closed and process.poll() is None and not self.idle:
                self.idle.append(process)
                return
        _reap_inventory(process)

    def close(self):
        with self.lock:
            self.closed = True
            processes = [*self.idle, *self.active]
            self.idle.clear()
        for process in processes:
            _reap_inventory(process)


def inventory_session(function):
    """Reuse a scanner within a run, then reap it on every exit path."""
    @wraps(function)
    async def run(*args, **kwargs):
        session = _InventorySession()
        token = _SESSION.set(session)
        try:
            return await function(*args, **kwargs)
        finally:
            _SESSION.reset(token)
            cleanup = asyncio.create_task(asyncio.to_thread(session.close))
            while not cleanup.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.shield(cleanup)
            cleanup.result()
    return run


async def to_thread(function, /, *args, inventory_isolation=True, **kwargs):
    """Join an inventory worker after propagating cancellation into its iterator."""
    cancelled = threading.Event()

    def run():
        token = _CANCEL.set(cancelled)
        isolation = _ISOLATE.set(inventory_isolation)
        try:
            return function(*args, **kwargs)
        finally:
            _ISOLATE.reset(isolation)
            _CANCEL.reset(token)

    task = asyncio.create_task(asyncio.to_thread(run))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        cancelled.set()
        while not task.done():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.shield(task)
        if not task.cancelled():
            task.exception()
        raise


def _match(parts, pattern, *, prefix=False):
    @lru_cache(maxsize=None)
    def visit(i, j):
        if i == len(parts):
            return (j < len(pattern)) if prefix else all(p == "**" for p in pattern[j:])
        if j == len(pattern):
            return False
        if pattern[j] == "**":
            return visit(i, j + 1) or visit(i + 1, j)
        return fnmatch.fnmatchcase(parts[i], pattern[j]) and visit(i + 1, j + 1)
    return visit(0, 0)


def _within(path, root):
    return path_bounds.str_within(str(root), str(path))


@lru_cache(maxsize=1)
def _memory_filesystems():
    """Identify ordinary memory storage mounts without opening their contents."""
    if not sys.platform.startswith("linux"):
        return ()
    mounts = []
    try:
        # Bound the mount-table read as well as directory traversal. Device,
        # process and kernel filesystems are deliberately absent from this list.
        with open("/proc/self/mountinfo", "rb") as stream:
            consumed = 0
            for _ in range(4096):
                line = stream.readline(16_385)
                consumed += len(line)
                if not line or consumed > 1_048_576 or len(line) > 16_384:
                    break
                left, separator, right = line.partition(b" - ")
                fields = left.split()
                if (separator and len(fields) > 4
                        and right.split(maxsplit=1)[0] in (b"tmpfs", b"ramfs")):
                    mount = re.sub(rb"\\([0-7]{3})",
                                   lambda match: bytes([int(match[1], 8)]), fields[4])
                    mounts.append(os.path.normcase(os.path.realpath(os.fsdecode(mount))))
    except OSError:
        return ()
    return tuple(mounts)


class TreeScan:
    def __init__(self, root, *, limits=None, cancel=None, deny_roots=(), strict=True,
                 on_progress=None, prune_private=True, workspace_root=None,
                 outside_patterns=(), outside_extensions=()):
        self.started = time.monotonic()
        self.root = Path(os.path.abspath(root))
        self.limits = limits or WalkLimits()
        self.cancel = cancel if cancel is not None else _CANCEL.get()
        self.deny_roots = tuple(dict.fromkeys(os.path.normcase(value)
            for p in deny_roots
            for value in (os.path.abspath(p), os.path.realpath(p))))
        self.pseudo_roots = tuple(os.path.normcase(os.path.realpath(p)) for p in _PSEUDO_ROOTS)
        real_root = os.path.normcase(os.path.realpath(self.root))
        self.storage_mounts = (_memory_filesystems()
            if any(_within(real_root, p) for p in self.pseudo_roots) else ())
        self.strict = strict
        self.on_progress = on_progress
        self.prune_private = prune_private
        self.workspace_root = (os.path.normcase(os.path.realpath(workspace_root))
                               if workspace_root is not None else None)
        self.outside_patterns = tuple(re.compile(p) for p in outside_patterns)
        self.outside_extensions = outside_extensions
        self.visited = self.results = self.unreadable = self.pruned = 0
        self.vanished = 0
        self.stop_reason = "complete"
        self.limit = None
        self._seen = set()
        self._real_directories = {}
        self._restricted_descendants = any(_within(p, real_root) for p in self.pseudo_roots)

    def report(self):
        return {"stop_reason": self.stop_reason, "limit": self.limit,
                "visited": self.visited, "results": self.results,
                "unreadable": self.unreadable, "vanished": self.vanished, "pruned": self.pruned,
                "elapsed_seconds": round(time.monotonic() - self.started, 3)}

    def _check(self):
        if self.cancel is not None and self.cancel.is_set():
            self.stop_reason = "cancelled"
            return False
        if time.monotonic() - self.started >= self.limits.max_seconds:
            self.stop_reason = "timeout"
            return False
        if self.visited >= self.limits.max_entries:
            self.stop_reason, self.limit = "limit", "entries"
            return False
        return True

    def _entry_denied(self, entry, parent):
        # scandir already identifies links. Ordinary children inherit their
        # checked parent's actual path; only links need another realpath call.
        if self.prune_private and _PRIVATE_MATCH(entry.name.lower()):
            return True
        if entry.is_symlink():
            return self._denied(entry.path)
        if not self.deny_roots and self.workspace_root is None and not self._restricted_descendants:
            return False
        real = os.path.join(self._real_directories[str(parent)], entry.name)
        return self._denied(entry.path, real=real, check_names=False)

    def _denied(self, path, *, real=None, check_names=True):
        if check_names and self.prune_private and any(
                _PRIVATE_MATCH(part.lower()) for part in Path(path).parts):
            return True
        if real is None:
            try:
                real = self._resolve_for_scan(path)
            except OSError as exc:
                if isinstance(exc, FileNotFoundError) or exc.errno == errno.ENOENT:
                    raise
                self._failed(exc, None)
                return True
            if real is None:
                return True
        if check_names:
            self._real_directories[str(path)] = real
        if self.workspace_root is not None:
            if (".td_memory" in Path(real).parts
                    and not _within(real, os.path.join(self.workspace_root, ".td_memory"))):
                return True
            if not _within(real, self.workspace_root):
                if (any(p.search(str(path).replace("\\", "/").lower())
                        or p.search(real.replace("\\", "/").lower()) for p in self.outside_patterns)
                        or any(fnmatch.fnmatchcase(Path(real).name.lower(), p)
                               for p in self.outside_extensions)):
                    return True
        if any(_within(real, root) for root in self.deny_roots):
            return True
        return (any(_within(real, root) for root in self.pseudo_roots)
                and not any(_within(real, mount) for mount in self.storage_mounts))

    def _resolve_for_scan(self, path):
        """Retain every link target's names before resolving its next component."""
        pending = deque(Path(path).parts)
        current = Path(pending.popleft())
        links = set()
        while pending:
            if not self._check():
                return None
            name = pending.popleft()
            if isinstance(name, tuple):
                links.remove(name[0])
                continue
            if self.prune_private and _PRIVATE_MATCH(name.lower()):
                return None
            if name == "..":
                current = current.parent
                continue
            candidate = current / name
            try:
                info = candidate.lstat()
            except (FileNotFoundError, NotADirectoryError):
                # As with realpath(strict=False), preserve a missing target.
                # Walk/paths callers still decide how to handle a dangling
                # entry; all remaining names keep passing through this loop.
                current = candidate
                continue
            if stat.S_ISLNK(info.st_mode) or getattr(candidate, "is_junction", lambda: False)():
                if candidate in links:
                    # A non-following inventory must still expose an ordinary
                    # link entry to consumers that diagnose links themselves.
                    return os.path.normcase(os.path.realpath(path))
                links.add(candidate)
                target = Path(os.readlink(candidate))
                # Inspect the whole target before '..' or another link can
                # remove one of its components from the resulting path.
                if self.prune_private and any(_PRIVATE_MATCH(p.lower()) for p in target.parts):
                    return None
                pending.appendleft((candidate,))
                if target.is_absolute():
                    current = Path(target.anchor)
                    pending.extendleft(reversed(target.parts[1:]))
                else:
                    pending.extendleft(reversed(target.parts))
            else:
                current = candidate
        return os.path.normcase(str(current))

    def _failed(self, exc, onerror, *, missing_ok=False):
        # A listed entry can be removed or renamed before its next metadata
        # read. It is absent from this inventory, rather than unreadable.
        if missing_ok and (isinstance(exc, FileNotFoundError) or exc.errno == errno.ENOENT):
            self.vanished += 1
            return
        self.unreadable += 1
        if self.stop_reason == "complete":
            self.stop_reason = "unreadable"
        if onerror:
            onerror(exc)

    def walk(self, *, topdown=True, followlinks=False, onerror=None):
        pending = [(self.root, 0, False, None)]
        while pending and self._check():
            path, depth, post, saved = pending.pop()
            if post:
                yield str(path), *saved
                continue
            try:
                denied = self._denied(path)
            except OSError as exc:
                self._failed(exc, onerror, missing_ok=depth > 0)
                continue
            if denied:
                self.pruned += 1
                self._failed(PermissionError("Traversal excluded a restricted location"), onerror)
                continue
            dirs, files = [], []
            known_directory = depth > 0
            try:
                st = path.stat()
                known_directory = True
                identity = (st.st_dev, st.st_ino)
                if identity in self._seen:
                    self.pruned += 1
                    self._failed(OSError("Traversal encountered a directory cycle or alias"), onerror)
                    continue
                self._seen.add(identity)
                with os.scandir(path) as entries:
                    while self._check():
                        try:
                            entry = next(entries)
                        except StopIteration:
                            break
                        self.visited += 1
                        if self.on_progress:
                            self.on_progress(self)
                        try:
                            denied = self._entry_denied(entry, path)
                        except OSError as exc:
                            self._failed(exc, onerror, missing_ok=True)
                            continue
                        if denied:
                            self.pruned += 1
                            self._failed(PermissionError("Traversal excluded a restricted entry"), onerror)
                            continue
                        try:
                            link = entry.is_symlink()
                            is_dir = entry.is_dir(follow_symlinks=followlinks)
                        except OSError as exc:
                            self._failed(exc, onerror, missing_ok=True)
                            continue
                        if is_dir and not link or (is_dir and followlinks):
                            if depth >= self.limits.max_depth:
                                self.pruned += 1
                                self.stop_reason, self.limit = "limit", "depth"
                            else:
                                dirs.append(entry.name)
                        else:
                            files.append(entry.name)
            except OSError as exc:
                self._failed(exc, onerror, missing_ok=known_directory)
            if topdown:
                yield str(path), dirs, files
            else:
                pending.append((path, depth, True, (dirs, files)))
            # Callers may prune dirs in place, just as with os.walk.
            pending.extend((path / name, depth + 1, False, None) for name in reversed(dirs))
        if self.strict and self.stop_reason != "complete":
            raise TraversalIncomplete(f"Directory inventory incomplete: {self.report()}")

    def paths(self, pattern="*", *, followlinks=False, recursive=True, files_only=False):
        if Path(pattern).is_absolute() or ".." in PurePath(pattern).parts:
            raise ValueError("Use a relative glob without '..'")
        patterns = (("**",) if recursive else ()) + PurePath(pattern).parts
        simple = not recursive and len(patterns) == 1 and patterns[0] != "**"
        all_paths = recursive and pattern == "*"
        if len(patterns) > 64:
            raise ValueError("Glob has too many path components")
        # Stream entries, rather than collecting a wide directory before its
        # first match. At most max_depth scandir handles are open at once.
        stack = []

        def descend(path, depth):
            try:
                denied = self._denied(path)
            except OSError as exc:
                self._failed(exc, None, missing_ok=depth > 0)
                return
            if denied:
                self.pruned += 1
                self._failed(PermissionError("Traversal excluded a restricted location"), None)
                return
            known_directory = depth > 0
            try:
                st = path.stat()
                known_directory = True
                identity = (st.st_dev, st.st_ino)
                if identity in self._seen:
                    self.pruned += 1
                    self._failed(OSError("Traversal encountered a directory cycle or alias"), None)
                    return
                self._seen.add(identity)
                stack.append((path, depth, os.scandir(path)))
            except OSError as exc:
                self._failed(exc, None, missing_ok=known_directory)

        try:
            descend(self.root, 0)
            while stack and self._check():
                directory, depth, entries = stack[-1]
                try:
                    entry = next(entries)
                except StopIteration:
                    entries.close()
                    stack.pop()
                    continue
                except OSError as exc:
                    entries.close()
                    stack.pop()
                    self._failed(exc, None, missing_ok=True)
                    continue
                self.visited += 1
                if self.on_progress:
                    self.on_progress(self)
                if all_paths:
                    matched = may_descend = True
                    path = Path(entry.path)
                elif simple:
                    # A flat glob needs only the entry name. Keep charging the
                    # same visit/time budget before any match is considered.
                    if not fnmatch.fnmatchcase(entry.name, patterns[0]):
                        continue
                    matched, may_descend = True, False
                    path = Path(entry.path)
                else:
                    path = Path(entry.path)
                    rel = path.relative_to(self.root)
                    matched = _match(rel.parts, patterns)
                    may_descend = _match(rel.parts, patterns, prefix=True)
                if not matched and not may_descend:
                    continue
                try:
                    denied = self._entry_denied(entry, directory)
                except OSError as exc:
                    self._failed(exc, None, missing_ok=True)
                    continue
                if denied:
                    self.pruned += 1
                    self._failed(PermissionError("Traversal excluded a restricted entry"), None)
                    continue
                try:
                    link = entry.is_symlink()
                    is_dir = entry.is_dir(follow_symlinks=followlinks)
                    is_file = entry.is_file(follow_symlinks=False) if files_only else False
                except OSError as exc:
                    self._failed(exc, None, missing_ok=True)
                    continue
                if ((not files_only or (not link and is_file))
                        and matched):
                    self.results += 1
                    yield path
                    if self.results >= self.limits.max_results:
                        self.stop_reason, self.limit = "limit", "results"
                        break
                if is_dir and (not link or followlinks) and may_descend:
                    if depth >= self.limits.max_depth:
                        self.pruned += 1
                        self.stop_reason, self.limit = "limit", "depth"
                    else:
                        descend(path, depth + 1)
        finally:
            for _, _, entries in stack:
                entries.close()
        if self.strict and self.stop_reason != "complete":
            raise TraversalIncomplete(f"Directory inventory incomplete: {self.report()}")


def walk(root, *, topdown=True, followlinks=False, onerror=None, limits=None, cancel=None,
         prune_private=True, isolated=None):
    yield from _inventory(root, mode="walk", topdown=topdown, followlinks=followlinks,
                          onerror=onerror, limits=limits, cancel=cancel, prune_private=prune_private,
                          isolated=isolated)


def rglob(root, pattern="*", *, limits=None, cancel=None, isolated=None):
    yield from _inventory(root, mode="paths", pattern=pattern, limits=limits, cancel=cancel,
                          isolated=isolated)


def glob(root, pattern):
    yield from _inventory(root, mode="paths", pattern=pattern, recursive=False, optional=True,
                          isolated=False if "**" not in PurePath(pattern).parts else None)


class InventoryPaths(list):
    """List-compatible partial metadata result with an explicit traversal report."""
    def __init__(self):
        super().__init__()
        self.report = {"stop_reason": "complete", "visited": 0}


def file_inventory(root, since, *, size=None, prune_dot=False, max_entries=20_000):
    result = InventoryPaths()
    result.extend(str(p) for p in _inventory(root, mode="metadata", since=since, size=size,
        prune_dot=prune_dot, limits=WalkLimits(max_entries=max_entries), strict=False,
        on_report=result.report.update, isolated=True))
    result.sort()
    return result


def _inventory(root, *, mode, limits=None, cancel=None, onerror=None, strict=True,
               on_report=None, isolated=None, **options):
    """Own the scanning process even when a metadata consumer runs in a thread.

    The reader queue is bounded. Directory acknowledgements preserve in-place
    pruning, so a consumer can exclude its run records before descent. A single
    blocked filesystem call is ended by the parent's independent clock.
    """
    limits = limits or WalkLimits()
    ambient_cancel = _CANCEL.get()
    cancel = cancel if cancel is not None else ambient_cancel
    # Planning must not start processes. Its cooperative scan still checks the
    # same budgets at every entry. Async execution inventories use an owned
    # process so cancellation can also stop a blocked filesystem operation.
    hookkit = sys.modules.get("topdown_agent.service.hookkit")
    preview = hookkit is not None and hookkit.previewing()
    if isolated is None:
        isolated = cancel is not None
    if preview or not _ISOLATE.get() or not isolated:
        scan = TreeScan(root, limits=limits, cancel=cancel, strict=strict,
                        prune_private=options.get("prune_private", True))
        if options.get("optional"):
            try:
                if not stat.S_ISDIR(scan.root.stat().st_mode):
                    return
            except FileNotFoundError:
                return
        if mode == "metadata":
            yield from _metadata_paths(scan, options)
        elif mode == "walk":
            scan.limits = WalkLimits(min(limits.max_entries, limits.max_results),
                                    limits.max_depth, limits.max_seconds, limits.max_results)
            yield from scan.walk(topdown=options.get("topdown", True),
                                 followlinks=options.get("followlinks", False), onerror=onerror)
        else:
            yield from scan.paths(options.get("pattern", "*"), recursive=options.get("recursive", True))
        if on_report:
            on_report(scan.report())
        return
    messages = queue.Queue(maxsize=1)
    stopped = threading.Event()
    session = _SESSION.get()
    process = session.acquire() if session is not None else _start_inventory()

    def read():
        try:
            while not stopped.is_set():
                line = process.stdout.readline()
                item = json.loads(line) if line else {"end": True}
                while not stopped.is_set():
                    try:
                        messages.put(item, timeout=.02)
                        break
                    except queue.Full:
                        continue
                if not line or item.get("end"):
                    break
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=read, name="directory-inventory-reader", daemon=True)
    reader.start()
    report = {"stop_reason": "unreadable", "visited": 0}
    finished = False
    deadline = time.monotonic() + limits.max_seconds
    try:
        request = {"inventory": mode, "root": str(root), "limits": asdict(limits),
                   "reuse": session is not None, **options}
        process.stdin.write(json.dumps(request).encode() + b"\n")
        process.stdin.flush()
        while True:
            if ((cancel is not None and cancel.is_set())
                    or (ambient_cancel is not None and ambient_cancel.is_set())):
                report["stop_reason"] = "cancelled"
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                report["stop_reason"] = "timeout"
                break
            try:
                item = messages.get(timeout=min(.02, remaining))
            except queue.Empty:
                continue
            if "report" in item:
                report = item["report"]
            if "error" in item and onerror:
                onerror(OSError(item["error"]))
            for path in item.get("paths", [item["path"]] if "path" in item else []):
                if ((cancel is not None and cancel.is_set())
                        or (ambient_cancel is not None and ambient_cancel.is_set())):
                    report["stop_reason"] = "cancelled"
                    break
                if time.monotonic() >= deadline:
                    report["stop_reason"] = "timeout"
                    break
                yield path if mode == "metadata" else Path(path)
            if report["stop_reason"] in ("cancelled", "timeout"):
                break
            if "directory" in item:
                dirs = item["dirs"]
                original = frozenset(dirs)
                yield item["directory"], dirs, item["files"]
                process.stdin.write(json.dumps([d for d in dirs if d in original]).encode() + b"\n")
                process.stdin.flush()
            if item.get("end"):
                finished = "report" in item
                break
    finally:
        stopped.set()
        if session is None:
            _reap_inventory(process)
        else:
            session.release(process, finished=finished)
        reader.join(1)
    if reader.is_alive():
        raise TraversalIncomplete("Directory inventory reader did not exit")
    if not finished and report["stop_reason"] == "complete":
        report["stop_reason"] = "unreadable"
    if on_report:
        on_report(report)
    if strict and report["stop_reason"] != "complete":
        raise TraversalIncomplete(f"Directory inventory incomplete: {report}")


def _metadata_paths(scan, options):
    # Keep DirEntry's cached type/stat through filtering. Materialising paths
    # and statting them again doubles filesystem work for ordinary products.
    pending = [(scan.root, 0)]
    while pending and scan._check():
        directory, depth = pending.pop()
        try:
            denied = scan._denied(directory)
        except OSError as exc:
            scan._failed(exc, None, missing_ok=depth > 0)
            continue
        if denied:
            scan.pruned += 1
            scan._failed(PermissionError("Traversal excluded a restricted location"), None)
            continue
        known_directory = depth > 0
        try:
            info = os.stat(directory)
            known_directory = True
            identity = (info.st_dev, info.st_ino)
            if identity in scan._seen:
                scan.pruned += 1
                scan._failed(OSError("Traversal encountered a directory cycle or alias"), None)
                continue
            scan._seen.add(identity)
            with os.scandir(directory) as entries:
                while scan._check():
                    try:
                        entry = next(entries)
                    except StopIteration:
                        break
                    scan.visited += 1
                    if scan.on_progress:
                        scan.on_progress(scan)
                    try:
                        denied = scan._entry_denied(entry, directory)
                    except OSError as exc:
                        scan._failed(exc, None, missing_ok=True)
                        continue
                    if denied:
                        scan.pruned += 1
                        scan._failed(PermissionError("Traversal excluded a restricted entry"), None)
                        continue
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if depth >= scan.limits.max_depth:
                                scan.pruned += 1
                                scan.stop_reason, scan.limit = "limit", "depth"
                            elif not (options.get("prune_dot") and (entry.name.startswith(".")
                                    or (directory == scan.root and entry.name == _RUNS_ROOT_TOP))):
                                pending.append((Path(entry.path), depth + 1))
                            continue
                        info = os.lstat(entry.path) if os.name == "nt" else entry.stat(follow_symlinks=False)
                        if (stat.S_ISREG(info.st_mode) and info.st_mtime >= options["since"]
                                and (options.get("size") is None or info.st_size == options["size"])):
                            scan.results += 1
                            yield entry.path
                            if scan.results >= scan.limits.max_results:
                                scan.stop_reason, scan.limit = "limit", "results"
                                return
                    except OSError as exc:
                        scan._failed(exc, None, missing_ok=True)
        except OSError as exc:
            scan._failed(exc, None, missing_ok=known_directory)


def _inventory_main(request):
    scan = TreeScan(request["root"], limits=WalkLimits(**request["limits"]), strict=False,
                    prune_private=request.get("prune_private", True))
    last = 0.0

    def publish(scan):
        nonlocal last
        now = time.monotonic()
        if now - last >= .05:
            print(json.dumps({"report": scan.report()}), flush=True)
            last = now

    scan.on_progress = publish
    if request.get("optional"):
        try:
            if not stat.S_ISDIR(scan.root.stat().st_mode):
                print(json.dumps({"end": True, "report": scan.report()}), flush=True)
                return
        except FileNotFoundError:
            print(json.dumps({"end": True, "report": scan.report()}), flush=True)
            return
    def paths_in_batches(paths):
        pending = []
        emitted = time.monotonic()
        for path in paths:
            pending.append(str(path))
            if len(pending) >= 256 or time.monotonic() - emitted >= .05:
                print(json.dumps({"paths": pending, "report": scan.report()}), flush=True)
                pending = []
                emitted = time.monotonic()
        if pending:
            print(json.dumps({"paths": pending, "report": scan.report()}), flush=True)

    if request["inventory"] == "metadata":
        paths_in_batches(_metadata_paths(scan, request))
    elif request["inventory"] == "walk":
        scan.limits = WalkLimits(min(scan.limits.max_entries, scan.limits.max_results),
                                scan.limits.max_depth, scan.limits.max_seconds, scan.limits.max_results)
        def error(exc):
            print(json.dumps({"error": str(exc), "report": scan.report()}), flush=True)
        for directory, dirs, files in scan.walk(topdown=request.get("topdown", True),
                followlinks=request.get("followlinks", False), onerror=error):
            print(json.dumps({"directory": directory, "dirs": dirs, "files": files,
                              "report": scan.report()}), flush=True)
            line = sys.stdin.readline()
            if not line:
                return
            dirs[:] = json.loads(line)
    else:
        paths_in_batches(scan.paths(request.get("pattern", "*"), recursive=request.get("recursive", True)))
    print(json.dumps({"end": True, "report": scan.report()}), flush=True)


async def search(root, pattern, *, limits, deny_roots=(), worker_command=None,
                 workspace_root=None, outside_patterns=(), outside_extensions=()):
    """A cancelled/slow filesystem cannot leave an unowned scanning thread."""
    result = {"matches": [], "stop_reason": "complete", "visited": 0}
    command = worker_command or [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve())]
    proc = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, limit=4 * 1024 * 1024)
    try:
        proc.stdin.write(json.dumps({"root": str(root), "pattern": pattern,
                                    "limits": asdict(limits), "deny_roots": list(deny_roots),
                                    "workspace_root": str(workspace_root) if workspace_root is not None else None,
                                    "outside_patterns": list(outside_patterns),
                                    "outside_extensions": list(outside_extensions)}).encode() + b"\n")
        await proc.stdin.drain()
        proc.stdin.close()
        deadline = asyncio.get_running_loop().time() + limits.max_seconds
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                result["stop_reason"] = "timeout"
                break
            try:
                line = await asyncio.wait_for(proc.stdout.readline(), remaining)
            except asyncio.TimeoutError:
                result["stop_reason"] = "timeout"
                break
            if not line:
                await proc.wait()
                if proc.returncode and result["stop_reason"] == "complete":
                    result["stop_reason"] = "unreadable"
                break
            result = json.loads(line)
    except asyncio.CancelledError:
        result["stop_reason"] = "cancelled"
    finally:
        if proc.returncode is None:
            await process_ops.kill_child_async(proc)
        await proc.wait()
    result["worker_exited"] = proc.returncode is not None
    return result


def main():
    request = json.loads(sys.stdin.readline())
    if "inventory" in request:
        while True:
            _inventory_main(request)
            if not request.get("reuse"):
                return
            line = sys.stdin.readline()
            if not line:
                return
            request = json.loads(line)
    matches = []
    last = 0.0

    def publish(scan, force=False):
        nonlocal last
        now = time.monotonic()
        if force or now - last >= 0.05:
            print(json.dumps({"matches": matches, **scan.report()}), flush=True)
            last = now

    scan = TreeScan(request["root"], limits=WalkLimits(**request["limits"]),
                    deny_roots=request["deny_roots"], strict=False, on_progress=publish,
                    workspace_root=request.get("workspace_root"),
                    outside_patterns=request.get("outside_patterns", ()),
                    outside_extensions=request.get("outside_extensions", ()))
    for path in scan.paths(request["pattern"], files_only=True):
        # No link is followed, including a link to a regular file.
        try:
            if stat.S_ISREG(path.lstat().st_mode):
                matches.append(str(path))
                publish(scan, True)
        except OSError as exc:
            if isinstance(exc, FileNotFoundError) or exc.errno == errno.ENOENT:
                scan.vanished += 1
            else:
                scan.unreadable += 1
                scan.stop_reason = "unreadable"
    publish(scan, True)


if __name__ == "__main__":
    main()
