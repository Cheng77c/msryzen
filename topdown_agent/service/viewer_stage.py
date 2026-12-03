"""Give the viewer the mzML a TopPIC run actually used.

A TopPIC step's own directory holds identifications only; the spectra it was
searched against live upstream (msconvert -> topfd -> toppic), and the viewer
refuses a TopPIC tree without them ("no mzML files found in extracted archive").
Offering the run's group directory works only while the upstream mzML happens to
sit in it.

This module decides from the **run records** (each node's ``inputs``, followed
upstream through ``source_node_id`` and, in a job group, through the sibling
that produced the file) — never by scanning the disk for something that looks
like an mzML:

* the records name no mzML (the chain ran on mzXML, say)  -> a written reason,
  not a request the viewer is bound to refuse;
* every recorded mzML is already under the group directory -> unchanged: the
  viewer finds them there;
* otherwise a staging tree ``<run dir>/.viewer-stage/<node_id>/{topfd,toppic,
  msconvert}`` is built and offered instead. The run directory is the unit a
  conversation delete removes, so the tree goes with it. The name is hidden (a
  single-step TopPIC's output_dir is the run directory itself) so that browsing
  the step's products never lists the copies.

Every file in it is an independent copy (clone where the volume can, else a
disk-checked copy under the unified staging principle), made and replaced only
through ``service.staging`` (``remove_staged`` is the one deletion). A copy whose
source changed is made again; two callers building the same tree both succeed.
"""
from __future__ import annotations

import asyncio
import contextlib
from contextvars import ContextVar
import errno
import hashlib
import os
import re
import stat
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

from topdown_agent import path_bounds
from topdown_agent.platform_layer import fs
from topdown_agent.runtime.node_origin import resolve_origin
from topdown_agent.runtime.run_records import RUN_SUBDIR
from topdown_agent.service import beneath_io, bounded_walk, staging, viewer_client
from topdown_agent.workspace import layout

_TOPPIC_TYPES = ("TD_TOPPIC_NATIVE", "TD_TOPPIC_HTML")
_FASTA = (".fasta", ".fa", ".fas")

#: Total time budget for viewer preparation/staging, matching sync tool precedents
#: (`bash_ops.DEFAULT_TIMEOUT_S`, `kernel_host.DEFAULT_EXEC_TIMEOUT_S`, `vision.VISION_TIMEOUT_S`).
STAGE_TIMEOUT_S: float = 120.0
#: Copy chunk size so slow disk I/O checks timeout and cancellation promptly without spawning processes.
STAGE_COPY_CHUNK_BYTES: int = 1024 * 1024

NO_MZML_REASON = (
    "这条链的记录里没有 mzML 谱图（上游使用的是其他格式），可视化服务需要 mzML 才能显示"
    "鉴定结果；请先用 mzML 格式重新转换，或用表格查看。"
)
STAGE_FAILED_REASON = "准备可视化所需的文件副本时失败（{why}）；请用表格查看。"
STAGE_NO_SPACE_REASON = "准备可视化所需的文件副本时失败（{why}）；请用表格查看，或释放磁盘空间后重试。"


def _stage_failed_reason(exc: BaseException) -> str:
    """Ask to free disk space only when the disk is actually full (ENOSPC / EDQUOT)."""
    full = isinstance(exc, staging.StagingNoSpace) or staging.is_out_of_space(exc)
    return (STAGE_NO_SPACE_REASON if full else STAGE_FAILED_REASON).format(why=exc)
STAGE_TIMEOUT_REASON = (
    "准备可视化数据时超时（结果目录过大或磁盘过慢，已停止复制）；"
    "请缩小范围（例如选择单个步骤或更小目录）或稍后重试，也可先用表格查看。 / "
    "Timed out while preparing viewer data (result directory is large or disk is slow; copy stopped). "
    "Narrow the scope (such as a single step or smaller directory), retry later, or view tables instead."
)
NO_RUN_DIR_REASON = "找不到这一步所在的运行目录，无法准备可视化；请用表格查看。"
MZML_GONE_REASON = "这次运行使用的 mzML 文件已不在原位置，无法打开可视化；请重新转换后再试，或用表格查看。"

_STAGE_DEADLINE: ContextVar[float | None] = ContextVar("viewer_stage_deadline", default=None)


class StageTimeoutError(Exception):
    """Staging exceeded its total wall-clock budget and stopped cleanly."""


class _StageCancelledError(Exception):
    """Internal cooperative cancellation signal while unwinding a worker thread."""


def is_timeout_reason(reason: str | None) -> bool:
    """Whether *reason* represents a staging timeout rather than a data/space failure."""
    return bool(reason and reason == STAGE_TIMEOUT_REASON)


@contextlib.contextmanager
def _without_cancel():
    """Run ledger registration or cleanup with bounded_walk cancellation masked."""
    cancel_tok = bounded_walk._CANCEL.set(None)
    iso_tok = bounded_walk._ISOLATE.set(False)
    try:
        yield
    finally:
        bounded_walk._ISOLATE.reset(iso_tok)
        bounded_walk._CANCEL.reset(cancel_tok)


def _check_budget(
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    eff_cancel = cancel_event if cancel_event is not None else bounded_walk._CANCEL.get()
    if eff_cancel is not None and eff_cancel.is_set():
        raise _StageCancelledError("staging cancelled")
    eff_deadline = deadline if deadline is not None else _STAGE_DEADLINE.get()
    if eff_deadline is not None and time.monotonic() >= eff_deadline:
        raise StageTimeoutError(STAGE_TIMEOUT_REASON)


async def _run_bounded(func: Any, *args: Any, timeout_s: float | None = None, **kwargs: Any) -> Any:
    """Execute synchronous staging work in a cancellable worker thread with a total timeout."""
    budget = STAGE_TIMEOUT_S if timeout_s is None else timeout_s
    deadline = time.monotonic() + budget

    def runner() -> Any:
        tok = _STAGE_DEADLINE.set(deadline)
        try:
            return func(*args, **kwargs)
        finally:
            _STAGE_DEADLINE.reset(tok)

    try:
        return await asyncio.wait_for(
            bounded_walk.to_thread(runner, inventory_isolation=False),
            timeout=budget,
        )
    except TimeoutError as exc:
        raise StageTimeoutError(STAGE_TIMEOUT_REASON) from exc


async def run_cancellable(func: Any, *args: Any, timeout_s: float | None = None, **kwargs: Any) -> Any:
    """Run a blocking viewer-stage helper under the total staging timeout and cancellation contract."""
    return await _run_bounded(func, *args, timeout_s=timeout_s, **kwargs)


def _entry_is_sensitive(entry: Path, *, workspace_root: str | None) -> bool:
    """The one sensitivity verdict for a staged entry: ``sensitive_paths.sensitive_reference``.

    There is deliberately no cheaper pre-screen in front of it: a second, hand-written
    rule set drifted from the real one (backslash spellings, 8.3 short names, globbed
    credential names slipped through). Every caller asks the real rule, so a path is
    refused here exactly when ``SessionScope.check`` refuses it.
    """
    from topdown_agent.agent import sensitive_paths

    return bool(sensitive_paths.sensitive_reference(str(entry), workspace_root=workspace_root))


class SessionScope:
    """The workspace and the verified run directories of one conversation."""

    def __init__(self, thread_id: str, workspace_root: str | None):
        if not thread_id:
            raise PermissionError("会话身份不可用 / Session identity is required")
        self.thread_id = thread_id
        self.workspace_root = workspace_root
        self.roots: list[Path] = []
        self._prefetched_scans: dict[str, tuple[list[Path], bool]] = {}
        if workspace_root:
            root = Path(workspace_root)
            if not root.is_absolute():
                raise PermissionError("工作区路径必须是绝对路径 / Workspace must be absolute")
            self.roots.append(root.resolve())

    def check_many(self, paths: list[str | Path] | tuple[str | Path, ...]) -> list[Path]:
        resolved: list[Path] = []
        for path in paths:
            p = Path(path)
            if not p.is_absolute() or not self.roots or not any(path_bounds.is_within(root, p) for root in self.roots):
                raise PermissionError("路径不属于当前会话 / Path is outside the current session")
            if _entry_is_sensitive(p, workspace_root=self.workspace_root):
                raise PermissionError("路径不可用于可视化 / Path is restricted")
            real = p.resolve()
            if os.path.normcase(str(real)) != os.path.normcase(str(p)) and _entry_is_sensitive(
                real, workspace_root=self.workspace_root
            ):
                raise PermissionError("路径不可用于可视化 / Path is restricted")
            resolved.append(real)
        return resolved

    def _scan_dir_tree(self, real: Path, *, collect_regular: bool = False) -> tuple[list[Path], bool]:
        if _entry_is_sensitive(real, workspace_root=self.workspace_root):
            raise PermissionError("路径不可用于可视化 / Path is restricted")
        own_files: list[Path] = []
        has_mzml = False

        def fail_walk(exc: OSError) -> None:
            # Another caller can remove a temporary entry during traversal.
            if not isinstance(exc, FileNotFoundError) and exc.errno != errno.ENOENT:
                raise exc

        for directory, names, files in os.walk(real, followlinks=False, onerror=fail_walk):
            _check_budget()
            base = Path(directory)
            for name in names:
                _check_budget()
                child = base / name
                if not any(path_bounds.is_within(root, child) for root in self.roots):
                    raise PermissionError("目录包含会话范围外的路径 / Directory contains an out-of-session path")
                if _entry_is_sensitive(child, workspace_root=self.workspace_root):
                    raise PermissionError("路径不可用于可视化 / Path is restricted")
            for fname in files:
                _check_budget()
                child = base / fname
                if not any(path_bounds.is_within(root, child) for root in self.roots):
                    raise PermissionError("目录包含会话范围外的路径 / Directory contains an out-of-session path")
                is_link = path_bounds.is_link_or_junction(child)
                if _entry_is_sensitive(child, workspace_root=self.workspace_root):
                    raise PermissionError("路径不可用于可视化 / Path is restricted")
                if collect_regular:
                    if is_link:
                        if _is_mzml(fname) and child.is_file():
                            has_mzml = True
                    elif child.is_file():
                        if _is_mzml(fname):
                            has_mzml = True
                        own_files.append(child)
        return own_files, has_mzml

    def check(self, path: str | Path, *, tree: bool = False) -> Path:
        from topdown_agent.agent import sensitive_paths

        p = Path(path)
        if not p.is_absolute() or not self.roots or not any(path_bounds.is_within(root, p) for root in self.roots):
            raise PermissionError("路径不属于当前会话 / Path is outside the current session")
        if sensitive_paths.sensitive_reference(str(p), workspace_root=self.workspace_root):
            raise PermissionError("路径不可用于可视化 / Path is restricted")
        real = p.resolve()
        if str(real) != str(p) and sensitive_paths.sensitive_reference(str(real), workspace_root=self.workspace_root):
            raise PermissionError("路径不可用于可视化 / Path is restricted")
        if tree and real.is_dir():
            self._scan_dir_tree(real, collect_regular=False)
        return real

    async def include_node(self, store: Any, node: Any) -> None:
        root_id = getattr(node, "root_id", None)
        lookup = getattr(store, "get_root_thread", None)
        owner = await lookup(root_id) if root_id and lookup else None
        if not owner or str(owner) != self.thread_id:
            raise PermissionError("节点不属于当前会话 / Node does not belong to this session")
        await asyncio.to_thread(self._include_node_paths, node)

    def _include_node_paths(self, node: Any) -> None:
        output = getattr(node, "output_dir", None)
        if not output:
            return
        own = Path(output)
        if not own.is_absolute():
            raise PermissionError("节点目录必须是绝对路径 / Node directory must be absolute")
        run = _run_root(str(own))
        if run is not None:
            if not any(path_bounds.is_within(root, run) for root in self.roots):
                # An external run must not acquire its identity through a link or junction.
                for part in (run, *run.parents):
                    if path_bounds.is_link_or_junction(part):
                        raise PermissionError("运行目录不能经过链接 / Run directory cannot traverse a link")
                self.roots.append(run.resolve())
        elif not any(path_bounds.is_within(root, own) for root in self.roots):
            # A node without the standard run layout may use its own recorded directory,
            # but not a directory reached through a link or junction.
            if any(path_bounds.is_link_or_junction(p) for p in (own, *own.parents)):
                raise PermissionError("节点目录不能经过链接 / Node directory cannot traverse a link")
            self.roots.append(own.resolve())
        self.check(own)


def _is_internal_adapt_part(path: Path) -> bool:
    return RUN_SUBDIR in path.parts or ".viewer-stage" in path.parts or layout.has_dir(path.parts, layout.STATE_DIR)


def _ensure_adaptable_path(raw: Path, real: Path) -> None:
    if RUN_SUBDIR in raw.parts or RUN_SUBDIR in real.parts:
        raise PermissionError("运行记录目录不可用于格式适配 / Run record directory cannot be adapted")
    if any(layout.has_dir(p.parts, layout.STATE_DIR) or ".viewer-stage" in p.parts for p in (raw, real)):
        raise PermissionError("状态与暂存目录不可用于可视化 / State and stage directories cannot be adapted")


def validate_source_directory(path: str, scope: SessionScope) -> str:
    """Validate a resolved directory and the links in its tree before sending it to the viewer."""
    tok = _STAGE_DEADLINE.set(time.monotonic() + STAGE_TIMEOUT_S) if _STAGE_DEADLINE.get() is None else None
    try:
        real = scope.check(path)
        _ensure_adaptable_path(Path(path), real)
        if not real.is_dir():
            raise ValueError("路径必须是现有绝对目录 / Path must be an existing absolute directory")
        scan_res = scope._scan_dir_tree(real, collect_regular=True)
        if hasattr(scope, "_prefetched_scans"):
            scope._prefetched_scans[os.path.normcase(str(real))] = scan_res
        return str(real)
    finally:
        if tok is not None:
            _STAGE_DEADLINE.reset(tok)


_LAYOUT_SEARCH_LEVELS = 3


def nearby_layout_dirs(path: str, scope: SessionScope) -> tuple[list[str], list[str]]:
    """Directories next to *path* worth offering when the viewer refused it.

    Returns ``(ancestors, children)``: up to ``_LAYOUT_SEARCH_LEVELS`` parent
    directories, nearest first, and the immediate subdirectories. Every entry
    passes ``scope.check`` (inside this session's workspace, not restricted), and
    the workspace root itself is never offered. Whether one of them is a layout
    the viewer supports is the viewer's call, not decided here."""
    real = scope.check(path)
    roots = {os.path.normcase(str(r)) for r in scope.roots}
    ancestors: list[str] = []
    for parent in list(real.parents)[:_LAYOUT_SEARCH_LEVELS]:
        if os.path.normcase(str(parent)) in roots:
            break
        try:
            scope.check(parent)
        except PermissionError:
            break
        ancestors.append(str(parent))
    children: list[str] = []
    try:
        entries = sorted(real.iterdir())
    except OSError:
        entries = []
    for entry in entries:
        if entry.name.startswith(".") or path_bounds.is_link_or_junction(entry):
            continue
        try:
            if entry.is_dir():
                children.append(str(scope.check(entry)))
        except (PermissionError, OSError):
            continue
    return ancestors, children


def _stage_dir(run: Path, directory: Path, *, stage: Path | None = None) -> None:
    """Create real directories below the run, checking every level before and after mkdir."""
    if path_bounds.is_link_or_junction(run):
        raise PermissionError("运行目录不能是链接 / Run directory cannot be a link")
    if not path_bounds.is_within_nofollow(run, directory):
        raise PermissionError("暂存目录不属于运行 / Stage is outside the run")
    if stage is not None and not path_bounds.is_within_nofollow(stage, directory, allow_root=True):
        raise PermissionError("暂存目录越出节点暂存根 / Stage directory escapes stage root")
    relative = Path(os.path.relpath(directory, run))
    if (not relative.parts or relative.parts[0] != ".viewer-stage"
            or any(part in (".", "..") for part in relative.parts)):
        raise PermissionError("暂存目录无效 / Invalid stage directory")
    created: list[Path] = []
    current = run
    try:
        for part in relative.parts:
            current = current / part
            if path_bounds.is_link_or_junction(current):
                raise PermissionError("暂存目录不能是链接 / Stage directory cannot be a link")
            try:
                current.mkdir()
                created.append(current)
            except FileExistsError:
                pass
            if (path_bounds.is_link_or_junction(current) or not current.is_dir()
                    or not path_bounds.is_within(run, current)):
                raise PermissionError("暂存目录不属于运行 / Stage is outside the run")
    except OSError:
        for item in reversed(created):
            try:
                if not path_bounds.is_link_or_junction(item) and path_bounds.is_within(run, item):
                    item.rmdir()
            except OSError:
                pass
        raise


def _verify_stage_tree(run: Path, stage: Path) -> None:
    """Check pre-existing entries too before offering a staging tree to the viewer."""
    _stage_dir(run, stage)
    def fail_walk(exc: OSError) -> None:
        # Another caller may remove its temporary directory during the walk.
        if not isinstance(exc, FileNotFoundError):
            raise exc
    for directory, names, files in os.walk(stage, followlinks=False, onerror=fail_walk):
        _check_budget()
        for name in (*names, *files):
            _check_budget()
            entry = Path(directory) / name
            if path_bounds.is_link_or_junction(entry) or not path_bounds.is_within(run, entry):
                raise PermissionError("暂存目录包含链接 / Stage contains a link")


def _is_mzml(path: str) -> bool:
    low = path.lower()
    return low.endswith(".mzml") or low.endswith(".mzml.gz")


_OTHER_SPECTRUM_SUFFIXES = (".mzxml", ".mzxml.gz", ".raw", ".wiff", ".d", ".mgf")


def _is_other_spectrum(path: str) -> bool:
    return path.lower().endswith(_OTHER_SPECTRUM_SUFFIXES)


def _is_msalign(path: str) -> bool:
    return path.lower().endswith(".msalign")


def _is_feature(path: str) -> bool:
    return path.lower().endswith(".feature")


_TOPFD_PRODUCTS = (".msalign", ".feature", "_feature.xml")
_VIEWER_TOPPIC_LAYOUT_DIRS = ("toppic_prsm_cutoff", "toppic_proteoform_cutoff", "topfd", "data")


def _is_topfd_product(path: str) -> bool:
    return path.lower().endswith(_TOPFD_PRODUCTS)


async def _chain_inputs(store: Any, node: Any, scope: SessionScope) -> list[str]:
    """Every input path of *node* and of the steps upstream of it, nearest first."""
    group: list[Any] | None = None
    lister = getattr(store, "list_nodes_by_job_group", None)
    seen = {node.node_id}
    queue = [node]
    out: list[str] = []
    while queue:
        current = queue.pop(0)
        await scope.include_node(store, current)
        for spec in current.inputs or ():
            path = str(spec.path)
            if path not in out:
                out.append(path)
            upstream = None
            if spec.source_node_id and spec.source_node_id not in seen:
                upstream = await store.get_node(spec.source_node_id)
            elif lister is not None and current.job_group_id:
                if group is None:
                    group = await lister(current.job_group_id)
                upstream = next((g for g in group if g.node_id not in seen
                                 and path in (g.output_files or ())), None)
            if upstream is None:
                continue
            upstream = (await resolve_origin(store, upstream)).node
            if upstream is not None and upstream.node_id not in seen:
                seen.add(upstream.node_id)
                queue.append(upstream)
    return out


def _run_root(output_dir: str) -> Path | None:
    """The ``.msryzen/runs/<run>`` directory holding *output_dir*, or None."""
    hit = layout.product_run_under(output_dir)
    return Path(hit[1]) if hit is not None else None


def _fresh(src: Path, dst: Path) -> bool:
    """The staged copy still stands for the source: a copy keeps the source's size and mtime."""
    try:
        a, b = src.stat(), dst.lstat()
    except OSError:
        return False
    return not path_bounds.is_link_or_junction(dst) and (a.st_size, a.st_mtime_ns) == (b.st_size, b.st_mtime_ns)


def _relative_to_own(
    src: Path,
    own: Path,
    *,
    fallback_name: bool = False,
    own_real: Path | None = None,
) -> str:
    """Compute *src* relative to *own* using resolved paths so intra-run symlinks cannot introduce '..'."""
    src_real = src.resolve()
    base_real = own_real if own_real is not None else own.resolve()
    if not path_bounds.str_within(str(base_real), str(src_real)):
        if fallback_name:
            return src_real.name
        raise PermissionError("暂存相对路径非法 / Invalid stage relative path")
    rel = os.path.relpath(src_real, base_real)
    if Path(rel).is_absolute() or any(part in (".", "..") for part in Path(rel).parts):
        if fallback_name:
            return src_real.name
        raise PermissionError("暂存相对路径非法 / Invalid stage relative path")
    return rel


def _check_unique_trees(scope: SessionScope, paths: list[str | Path]) -> None:
    seen: set[str] = set()
    for raw in paths:
        _check_budget()
        key = os.path.normcase(os.path.abspath(os.fspath(raw)))
        if key in seen:
            continue
        seen.add(key)
        scope.check(raw, tree=True)


def _open_stage_dir_fd(run: Path, directory: Path, *, stage: Path | None = None) -> int | None:
    """Create/verify *directory* and return a POSIX O_NOFOLLOW directory fd pinned to its inode."""
    _stage_dir(run, directory, stage=stage)
    if os.name == "nt" or not (hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW")):
        return None
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        cur_fd = os.open(run, flags)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise PermissionError("运行目录不能是链接 / Run directory cannot be a link") from exc
        raise
    try:
        relative = Path(os.path.relpath(directory, run))
        for part in relative.parts:
            try:
                os.mkdir(part, dir_fd=cur_fd)
            except FileExistsError:
                pass
            next_fd = os.open(part, flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
    except OSError as exc:
        os.close(cur_fd)
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise PermissionError("暂存目录不能是链接 / Stage directory cannot be a link") from exc
        raise
    return cur_fd


def _assert_pinned_dir(directory: Path, dir_fd: int | None) -> None:
    """Verify *directory* on disk still resolves to the exact pinned directory inode."""
    if dir_fd is None:
        return
    try:
        st_path = os.lstat(directory)
        st_fd = os.fstat(dir_fd)
    except OSError as exc:
        raise PermissionError("暂存目录在写入前被替换 / Stage directory changed during staging") from exc
    if stat.S_ISLNK(st_path.st_mode) or (st_path.st_dev, st_path.st_ino) != (st_fd.st_dev, st_fd.st_ino):
        raise PermissionError("暂存目录在写入前被替换 / Stage directory changed during staging")


def _fresh_in_dir(src: Path, dst: Path, parent_fd: int | None) -> bool:
    """Freshness check pinned to *parent_fd* on POSIX so swapped parent symlinks cannot spoof it."""
    if parent_fd is None:
        return _fresh(src, dst)
    try:
        a = src.stat()
        b = os.lstat(dst.name, dir_fd=parent_fd)
    except OSError:
        return False
    return not stat.S_ISLNK(b.st_mode) and (a.st_size, a.st_mtime_ns) == (b.st_size, b.st_mtime_ns)


def _write_all_chunks(incoming: Any, out_fd: int) -> None:
    """Stream chunks while checking the staging deadline and cancel event."""
    while True:
        _check_budget()
        buf = incoming.read(STAGE_COPY_CHUNK_BYTES)
        if not buf:
            break
        view = memoryview(buf)
        offset = 0
        while offset < len(view):
            _check_budget()
            written = os.write(out_fd, view[offset:])
            if written <= 0:
                raise OSError(errno.EIO, "short write while staging file")
            offset += written
            _check_budget()


def _open_source_nofollow(src: Path) -> int:
    """Open regular file *src* (an already resolved path) without following any link.

    Every component is opened relative to the previous directory handle with O_NOFOLLOW, so a
    component swapped for a link after the session check makes the open fail instead of
    reading something outside the session. The type check runs on the open handle.
    """
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    parts = src.parts
    if not src.is_absolute() or len(parts) < 2:
        raise PermissionError("来源路径无效 / Invalid source path")
    cur_fd = os.open(parts[0], dir_flags)
    file_fd: int | None = None
    try:
        for part in parts[1:-1]:
            next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
        # O_NONBLOCK: opening a FIFO must not wait for a writer; the type check rejects it.
        file_fd = os.open(
            parts[-1],
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0),
            dir_fd=cur_fd,
        )
        if not stat.S_ISREG(os.fstat(file_fd).st_mode):
            raise PermissionError("来源不是常规文件 / Source is not a regular file")
    except OSError as exc:
        if file_fd is not None:
            os.close(file_fd)
        if isinstance(exc, PermissionError):
            raise
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR, errno.ENXIO):
            raise PermissionError("来源在检查后被替换 / Source changed after the session check") from exc
        raise
    finally:
        os.close(cur_fd)
    return file_fd


def _copy_file_to_dir_fd(src: Path, hold_fd: int) -> bool:
    """Put regular file *src* into exclusive ``data`` under pinned directory *hold_fd*.

    Everything happens on file descriptors of the pinned directory: the clone (FICLONE,
    Linux) and the chunked fallback use the same ``out_fd``, so no path is ever resolved
    again after the pin. Returns True when the volume cloned the file, False when bytes
    were copied.
    """
    src_fd = _open_source_nofollow(src)
    try:
        incoming = os.fdopen(src_fd, "rb")
    except BaseException:
        os.close(src_fd)
        raise
    with incoming:
        return _copy_open_source_to_dir_fd(incoming, hold_fd)


def _copy_open_source_to_dir_fd(incoming: Any, hold_fd: int) -> bool:
    out_fd = os.open("data", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=hold_fd)
    cloned = False
    try:
        if sys.platform.startswith("linux"):
            try:
                import fcntl

                fcntl.ioctl(out_fd, fs._FICLONE, incoming.fileno())
                cloned = True
            except Exception:  # noqa: BLE001 - "cannot clone" is any failure; copy the bytes
                cloned = False
        if not cloned:
            _write_all_chunks(incoming, out_fd)
        st = os.fstat(incoming.fileno())
        with contextlib.suppress(OSError):
            os.fchmod(out_fd, stat.S_IMODE(st.st_mode) | stat.S_IWUSR)
        with contextlib.suppress(OSError):
            os.utime(out_fd, ns=(st.st_atime_ns, st.st_mtime_ns))
    finally:
        os.close(out_fd)
    if cloned:
        staging.note_method("cow")
    return cloned


def _copy_file_chunked_path(src: Path, dst: Path) -> None:
    """Windows / non-dir-fd exclusive chunked copy preserving owner write bit and mtime."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    out_fd = os.open(dst, flags, 0o600)
    try:
        with open(src, "rb") as incoming:
            _write_all_chunks(incoming, out_fd)
        st = src.stat()
        try:
            os.fchmod(out_fd, stat.S_IMODE(st.st_mode) | stat.S_IWUSR)
        except (AttributeError, OSError):
            pass
    finally:
        os.close(out_fd)
    # By path, after the descriptor is closed: Windows CPython does not accept an fd here
    # (NotImplementedError / TypeError), and closing last keeps the stamp from being reset.
    with contextlib.suppress(OSError):
        os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
    staging.writable_copy(dst)


def _cleanup_hold_fd(parent_fd: int, hold_name: str, hold_fd: int | None) -> None:
    if hold_fd is not None:
        with contextlib.suppress(OSError):
            os.unlink("data", dir_fd=hold_fd)
        with contextlib.suppress(OSError):
            os.close(hold_fd)
    with contextlib.suppress(OSError):
        os.rmdir(hold_name, dir_fd=parent_fd)


def _cleanup_hold_path(hold: Path) -> None:
    with contextlib.suppress(OSError):
        (hold / "data").unlink()
    with contextlib.suppress(OSError):
        hold.rmdir()


def _place_pinned_one(
    src: Path,
    dst: Path,
    stage: Path,
    sources: list[Path],
    parent_fd: int,
    *,
    space_checked: bool,
    get_manifest: Any,
    register: Any,
) -> None:
    """Publish *src* to *dst* using pinned POSIX dir fds so parent symlink swaps cannot escape."""
    _check_budget()
    if _fresh_in_dir(src, dst, parent_fd):
        return
    try:
        try:
            os.lstat(dst.name, dir_fd=parent_fd)
            exists = True
        except FileNotFoundError:
            exists = False
        _assert_pinned_dir(dst.parent, parent_fd)
        if not space_checked:
            with _without_cancel():
                staging.check_space([src], dst.parent)
        hold_name = f".copy-{uuid.uuid4().hex[:8]}"
        os.mkdir(hold_name, 0o700, dir_fd=parent_fd)
        hold_fd: int | None = None
        method = "copy"
        try:
            hold_fd = os.open(
                hold_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd
            )
            _assert_pinned_dir(dst.parent, parent_fd)
            _check_budget()
            if _copy_file_to_dir_fd(src, hold_fd):
                method = "cow"
            _assert_pinned_dir(dst.parent, parent_fd)
            _check_budget()
            if exists:
                with _without_cancel():
                    staging.remove_staged(
                        dst, output_root=stage, sources=sources, manifest=get_manifest()
                    )
                _assert_pinned_dir(dst.parent, parent_fd)
            fs.rename_noreplace(
                "data",
                dst.name,
                managed_root=stage,
                src_dir_fd=hold_fd,
                dst_dir_fd=parent_fd,
            )
        except BaseException as exc:
            _cleanup_hold_fd(parent_fd, hold_name, hold_fd)
            hold_fd = None
            _assert_pinned_dir(dst.parent, parent_fd)
            if staging.is_out_of_space(exc):
                raise staging.StagingNoSpace(f"复制 {src.name} 时磁盘空间用尽：{exc}") from exc
            raise
        _cleanup_hold_fd(parent_fd, hold_name, hold_fd)
        _assert_pinned_dir(dst.parent, parent_fd)
        register((src, dst, method))
    except (FileExistsError, staging.RemovalRefused):
        for _ in range(40):
            _check_budget()
            if _fresh_in_dir(src, dst, parent_fd):
                return
            time.sleep(0.05)
        raise


def _place_single(
    src: Path,
    dst: Path,
    stage: Path,
    sources: list[Path],
    *,
    parent_fd: int | None,
    space_checked: bool,
    get_manifest: Any,
    register: Any,
) -> None:
    _check_budget()
    run = stage.parent.parent
    if parent_fd is not None:
        _place_pinned_one(
            src,
            dst,
            stage,
            sources,
            parent_fd,
            space_checked=space_checked,
            get_manifest=get_manifest,
            register=register,
        )
        return
    if _fresh(src, dst):
        return
    try:
        if not space_checked:
            with _without_cancel():
                staging.check_space([src], dst.parent)
        hold = Path(fs.mkdtemp(prefix=".copy-", dir=dst.parent))
        tmp_file = hold / "data"
        method = "copy"
        try:
            _check_budget()
            if staging.try_clone(src, tmp_file):
                method = "cow"
            else:
                _copy_file_chunked_path(src, tmp_file)
            _check_budget()
            if os.path.lexists(dst):
                with _without_cancel():
                    staging.remove_staged(dst, output_root=stage, sources=sources, manifest=get_manifest())
            fs.rename_noreplace(tmp_file, dst, managed_root=stage)
        except BaseException as exc:
            _cleanup_hold_path(hold)
            if staging.is_out_of_space(exc):
                raise staging.StagingNoSpace(f"复制 {src.name} 时磁盘空间用尽：{exc}") from exc
            raise
        _cleanup_hold_path(hold)
        register((src, dst, method))
        _stage_dir(run, dst.parent, stage=stage)
    except (FileExistsError, staging.RemovalRefused):
        # Another caller is publishing the same file: wait for its copy to be complete.
        for _ in range(40):
            _check_budget()
            if _fresh(src, dst):
                return
            time.sleep(0.05)
        raise


def _place(src: Path, dst: Path, stage: Path, sources: list[Path], scope: SessionScope) -> None:
    """Make *dst* an independent copy of *src* under the unified staging principle:
    clone where the volume can, else a disk-checked copy. A stale copy goes through
    ``remove_staged`` only; a copy another caller published first is kept."""
    run = stage.parent.parent
    src = scope.check(src)
    if not path_bounds.is_within_nofollow(stage, dst, allow_root=False):
        raise PermissionError("暂存目标越出节点暂存根 / Stage target escapes stage root")
    parent_fd = _open_stage_dir_fd(run, dst.parent, stage=stage)
    created: list[tuple[Path, Path, str]] = []
    try:
        _place_single(
            src,
            dst,
            stage,
            sources,
            parent_fd=parent_fd,
            space_checked=False,
            get_manifest=lambda: _read_manifest_unmasked(stage),
            register=created.append,
        )
        _stage_dir(run, dst.parent, stage=stage)
    finally:
        if created:
            with _without_cancel():
                staging.register_created_batch(created)
        if parent_fd is not None:
            os.close(parent_fd)


def _read_manifest_unmasked(stage: Path) -> dict[str, dict[str, Any]]:
    with _without_cancel():
        return staging.created_manifest(stage)


def _cached_parent_fd(
    run: Path,
    directory: Path,
    stage: Path,
    cache: dict[Path, int | None],
) -> int | None:
    if directory not in cache:
        cache[directory] = _open_stage_dir_fd(run, directory, stage=stage)
    return cache[directory]


def _place_batch(
    items: list[tuple[Path, Path]],
    stage: Path,
    sources: list[Path],
    scope: SessionScope,
) -> None:
    """Stage all ``(src, dst)`` pairs with single batch space check and single ledger write.

    Two sources can map to one target: a raw mzML and the conversion of it keep one file
    name, and the run records name both. Callers list the chain nearest first, so the first
    pair for a target is the product the downstream step actually read; later pairs for the
    same target are dropped instead of overwriting a copy this batch has just placed."""
    if not items:
        return
    unique: dict[str, tuple[Path, Path]] = {}
    for src, dst in items:
        unique.setdefault(os.path.normcase(os.path.abspath(dst)), (src, dst))
    items = list(unique.values())
    run = stage.parent.parent
    checked_srcs = scope.check_many([src for src, _ in items])
    dir_fds: dict[Path, int | None] = {}
    created: list[tuple[Path, Path, str]] = []
    manifest_cache: list[dict[str, dict[str, Any]] | None] = [None]

    def get_manifest() -> dict[str, dict[str, Any]]:
        if manifest_cache[0] is None:
            manifest_cache[0] = _read_manifest_unmasked(stage)
        return manifest_cache[0]

    try:
        pending: list[tuple[Path, Path, int | None]] = []
        for checked_src, (_orig_src, dst) in zip(checked_srcs, items):
            _check_budget()
            if not path_bounds.is_within_nofollow(stage, dst, allow_root=False):
                raise PermissionError("暂存目标越出节点暂存根 / Stage target escapes stage root")
            parent_fd = _cached_parent_fd(run, dst.parent, stage, dir_fds)
            if not _fresh_in_dir(checked_src, dst, parent_fd):
                pending.append((checked_src, dst, parent_fd))
        if not pending:
            return
        with _without_cancel():
            staging.check_space([src for src, _, _ in pending], stage)
        with staging.protect_index():
            for src, dst, parent_fd in pending:
                _check_budget()
                _place_single(
                    src,
                    dst,
                    stage,
                    sources,
                    parent_fd=parent_fd,
                    space_checked=True,
                    get_manifest=get_manifest,
                    register=created.append,
                )
        for directory in dir_fds:
            _stage_dir(run, directory, stage=stage)
    finally:
        if created:
            with _without_cancel():
                staging.register_created_batch(created)
        for fd in dir_fds.values():
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)


def _build(node: Any, mzml: list[Path], upstream: list[Path], stage: Path, scope: SessionScope) -> None:
    own = Path(node.output_dir)
    own_real = own.resolve()
    sources = [*mzml, *upstream]
    _stage_dir(stage.parent.parent, stage, stage=stage)
    _verify_stage_tree(stage.parent.parent, stage)
    items: list[tuple[Path, Path]] = []
    for name in node.output_files or ():
        src = Path(name)
        if src.is_file():
            rel = _relative_to_own(src, own, fallback_name=True, own_real=own_real)
            items.append((src, stage / "toppic" / rel))
    for src in upstream:
        items.append((src, stage / "topfd" / src.name))
    for src in mzml:
        items.append((src, stage / "msconvert" / src.name))
    with staging.run_scope(stage, sources, None, {}):
        _place_batch(items, stage, sources, scope)
        _stage_dir(stage.parent.parent, stage / "toppic", stage=stage)
        _stage_dir(stage.parent.parent, stage / "topfd", stage=stage)


def _parent_ready_for_viewer(own: Path, present: list[Path], upstream: list[Path]) -> bool:
    """Return True only when *own.parent* matches the viewer's TopPIC layout without symlinks or .raw files."""
    parent = own.parent
    if path_bounds.is_link_or_junction(own) or path_bounds.is_link_or_junction(parent):
        return False
    layout_dirs = (parent / name for name in _VIEWER_TOPPIC_LAYOUT_DIRS)
    if not any(d.is_dir() and not path_bounds.is_link_or_junction(d) for d in layout_dirs):
        return False
    if not all(path_bounds.is_within_nofollow(parent, p) for p in (*present, *upstream)):
        return False
    for dirpath, dirnames, filenames in os.walk(parent, followlinks=False):
        _check_budget()
        dirnames[:] = [d for d in dirnames if d not in (RUN_SUBDIR, ".viewer-stage")]
        has_link = any(path_bounds.is_link_or_junction(Path(dirpath, name)) for name in (*dirnames, *filenames))
        if has_link or any(fname.lower().endswith(".raw") for fname in filenames):
            return False
    return True


def _decide(node: Any, inputs: list[str],
            base: list[tuple[str, str | None]], scope: SessionScope | None = None) -> tuple[list[tuple[str, str | None]], str | None]:
    if scope is None:
        raise PermissionError("会话身份不可用 / Session identity is required")
    _check_unique_trees(scope, [node.output_dir, *(path for path, _ in base)])
    scope.check_many(inputs)
    scope.check_many(list(getattr(node, "output_files", None) or ()))
    recorded = [p for p in inputs if _is_mzml(p)]
    if not recorded:
        return [], NO_MZML_REASON
    present = [Path(p) for p in recorded if Path(p).is_file()]
    if not present:
        return [], MZML_GONE_REASON

    own = Path(node.output_dir)
    upstream = [Path(p) for p in inputs if _is_topfd_product(p) and Path(p).is_file()]
    if node.job_group_id and _parent_ready_for_viewer(own, present, upstream):
        return base, None

    run = _run_root(node.output_dir)
    if run is None:
        return [], NO_RUN_DIR_REASON
    stage = run / ".viewer-stage" / node.node_id
    _build(node, present, upstream, stage, scope)
    _verify_stage_tree(run, stage)
    return [(str(stage), t) for t in _TOPPIC_TYPES], None


async def plan_import(store: Any, node: Any,
                      base: list[tuple[str, str | None]], scope: SessionScope | None = None) -> tuple[list[tuple[str, str | None]], str | None]:
    """``(candidates, reason)`` for *node*; a non-empty reason means "do not ask the viewer"."""
    try:
        if scope is None:
            raise PermissionError("会话身份不可用 / Session identity is required")
        await scope.include_node(store, node)
        if not base or not viewer_client.viewer_of(node.tool).staged_chain or not getattr(node, "output_dir", None):
            await _run_bounded(_check_unique_trees, scope, [path for path, _ in base])
            return base, None
        inputs = await _chain_inputs(store, node, scope)
        return await _run_bounded(_decide, node, inputs, base, scope)
    except StageTimeoutError:
        return [], STAGE_TIMEOUT_REASON
    except (staging.StagingNoSpace, OSError) as exc:   # RemovalRefused is an OSError
        return [], _stage_failed_reason(exc)


def _autosearch_run_dir(own: Path, scope: SessionScope) -> Path | None:
    cur = own.resolve()
    for ancestor in (cur, *list(cur.parents)[:4]):
        _check_budget()
        for name in ("config.yaml", "config.json"):
            cfg = ancestor / name
            try:
                scope.check(cfg)
            except PermissionError:
                continue
            if cfg.is_file() and ((ancestor / "trials").exists() or
                                  (cur != ancestor and os.path.normcase(cur.parent.name)
                                   in (os.path.normcase("final"), os.path.normcase("trials")))):
                return ancestor
    return None


def _companion_mzml_for_msalign(msalign: Path, scope: SessionScope) -> Path | None:
    low = msalign.name.lower()
    if not low.endswith("_ms2.msalign"):
        return None
    stem = msalign.name[: -len("_ms2.msalign")]
    for folder in (msalign.parent, msalign.parent.parent / "msconvert", msalign.parent.parent):
        for ext in (".mzML", ".mzml", ".mzML.gz", ".mzml.gz"):
            _check_budget()
            cand = folder / f"{stem}{ext}"
            try:
                scope.check(cand)
            except PermissionError:
                continue
            if cand.is_file():
                return cand
    return None


def _decide_path(path: str,
                 base: list[tuple[str, str | None]], scope: SessionScope | None = None) -> tuple[list[tuple[str, str | None]], str | None]:
    if scope is None:
        raise PermissionError("会话身份不可用 / Session identity is required")
    _check_budget()
    own = Path(path)
    own_checked = scope.check(path)
    if not own_checked.is_dir():
        _check_unique_trees(scope, [path, *(candidate for candidate, _ in base)])
        return base, None
    prefetched = (
        scope._prefetched_scans.pop(os.path.normcase(str(own_checked)), None)
        if hasattr(scope, "_prefetched_scans")
        else None
    )
    if prefetched is not None:
        own_files, has_mzml = prefetched
    else:
        own_files, has_mzml = scope._scan_dir_tree(own_checked, collect_regular=True)
    extra_trees: list[str] = []
    for candidate, _ in base:
        _check_budget()
        cand_real = scope.check(candidate)
        if not path_bounds.is_within(own_checked, cand_real):
            extra_trees.append(candidate)
    if extra_trees:
        _check_unique_trees(scope, extra_trees)
    if has_mzml:
        return base, None
    run_dir = _autosearch_run_dir(own, scope)
    if run_dir is None:
        return base, None
    try:
        config_path = run_dir / "config.yaml"
        scope.check(config_path)
        if not config_path.is_file():
            config_path = run_dir / "config.json"
        scope.check(config_path)
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return base, None
    if not isinstance(cfg, dict):
        return base, None

    mzml_raw = cfg.get("mzml_path")
    ds_raw = cfg.get("dataset_path")
    feat_raw = cfg.get("feature_path")

    for raw, check_ext in ((mzml_raw, _is_mzml), (ds_raw, _is_msalign), (feat_raw, _is_feature)):
        if isinstance(raw, str) and raw:
            scope.check(raw)
            if check_ext(raw):
                continue
            if raw is mzml_raw and _is_other_spectrum(raw):
                # A legal spectrum format the viewer cannot read: unsupported, not restricted.
                # Fall back to the companion mzML (if any), else NO_MZML_REASON.
                mzml_raw = None
                continue
            raise PermissionError("路径不可用于可视化 / Path is restricted")

    mzml_files: list[Path] = []
    if isinstance(mzml_raw, str) and mzml_raw:
        mp = Path(mzml_raw)
        if not mp.is_file():
            return [], MZML_GONE_REASON
        mzml_files.append(mp)
    elif isinstance(ds_raw, str) and ds_raw:
        companion = _companion_mzml_for_msalign(Path(ds_raw), scope)
        if companion is not None:
            scope.check(companion)
            mzml_files.append(companion)
    if not mzml_files:
        return [], NO_MZML_REASON

    upstream: list[Path] = []
    for raw in (ds_raw, feat_raw):
        if isinstance(raw, str) and raw and Path(raw).is_file():
            upstream.append(Path(raw))

    own_real = own.resolve()
    safe_leaf = re.sub(r"[^A-Za-z0-9._-]+", "-", own.name).strip("-") or "trial"
    stage = run_dir / ".viewer-stage" / safe_leaf
    sources = [*own_files, *mzml_files, *upstream]
    items: list[tuple[Path, Path]] = [
        (src, stage / "toppic" / _relative_to_own(src, own, own_real=own_real))
        for src in own_files
    ]
    items.extend((src, stage / "topfd" / src.name) for src in upstream)
    items.extend((src, stage / "msconvert" / src.name) for src in mzml_files)
    _stage_dir(run_dir, stage, stage=stage)
    _verify_stage_tree(run_dir, stage)
    with staging.run_scope(stage, sources, None, {}):
        _place_batch(items, stage, sources, scope)
        _stage_dir(run_dir, stage / "toppic", stage=stage)
        _stage_dir(run_dir, stage / "topfd", stage=stage)
    _verify_stage_tree(run_dir, stage)
    return [(str(stage), t) for t in _TOPPIC_TYPES], None


async def plan_path_import(
    path: str, import_type: str, base: list[tuple[str, str | None]], scope: SessionScope | None = None,
) -> tuple[list[tuple[str, str | None]], str | None]:
    """Stage upstream mzML/msalign automatically when *path* is an AutoSearch trial directory."""
    try:
        if scope is None:
            raise PermissionError("会话身份不可用 / Session identity is required")
        if not base or import_type not in _TOPPIC_TYPES:
            await _run_bounded(_check_unique_trees, scope, [path, *(candidate for candidate, _ in base)])
            return base, None
        return await _run_bounded(_decide_path, path, base, scope)
    except StageTimeoutError:
        return [], STAGE_TIMEOUT_REASON
    except (staging.StagingNoSpace, OSError) as exc:
        return [], _stage_failed_reason(exc)


def _has_symlink(root: Path) -> bool:
    cur = root.absolute()
    if any(path_bounds.is_link_or_junction(p) for p in (cur, *cur.parents)):
        return True
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        _check_budget()
        base = Path(dirpath)
        if any(path_bounds.is_link_or_junction(base / name) for name in (*dirnames, *filenames)):
            return True
    return False


# Format adaptation hands the viewer <stage>/source while keeping .run/staging-created.json above it.
ADAPT_SOURCE_SUBDIR = "source"


def _holds_run_records(directory: Path) -> bool:
    if _is_internal_adapt_part(directory):
        return True
    for dirpath, dirnames, filenames in os.walk(directory, followlinks=False):
        _check_budget()
        entries = (*dirnames, *filenames)
        if {RUN_SUBDIR, ".viewer-stage"}.intersection(entries):
            return True
        if Path(dirpath).name == layout.PRODUCT_DIR and "state" in entries:
            return True
    return False


def _adapt_stage_target(own: Path, scope: SessionScope, label: str) -> tuple[Path, Path, tuple[Path, ...]]:
    if (run := _run_root(str(own))) is not None:
        return run, run / ".viewer-stage" / label, (run / ".viewer-stage",)
    anchor = Path(scope.workspace_root).resolve() if scope.workspace_root else (scope.roots[0] if scope.roots else None)
    if anchor is None:
        raise PermissionError("找不到所属运行目录 / Run directory is unavailable")
    base = layout.thread_state_dir(anchor, scope.thread_id)
    beneath_io.ensure_root_dir(base, anchor=anchor)
    digest = hashlib.sha1(str(own).encode()).hexdigest()[:8]
    return base, base / ".viewer-stage" / f"{label}-{digest}", (base, anchor / layout.STATE_DIR)


def _commit_stage(base: Path, stage: Path, subdir: Path, items: list[tuple[Path, Path]], scope: SessionScope) -> str:
    sources = [src for src, _ in items]
    _stage_dir(base, stage, stage=stage)
    _verify_stage_tree(base, stage)
    with staging.run_scope(stage, sources, None, {}):
        _stage_dir(base, subdir, stage=stage)
        _place_batch(items, stage, sources, scope)
    _verify_stage_tree(base, stage)
    return str(stage / ADAPT_SOURCE_SUBDIR)


def _resolve_adapt_source(cand: Path, base: Path, root: Path, scope: SessionScope, in_run: bool) -> Path | None:
    if not path_bounds.is_link_or_junction(cand):
        return cand
    try:
        if os.path.islink(cand) and _is_internal_adapt_part(Path(os.readlink(cand))):
            return None
        src = cand.resolve()
    except (OSError, RuntimeError):   # a link loop
        return None
    if _is_internal_adapt_part(src) or path_bounds.is_within(root if in_run else base, src):
        return None
    allowed = path_bounds.is_within(base, src) if in_run else any(path_bounds.is_within(r, src) for r in scope.roots)
    return src if allowed and (in_run or not _entry_is_sensitive(src, workspace_root=scope.workspace_root)) else None


def _is_adapt_file(raw: Any, exclude: Path | None = None) -> bool:
    p = Path(raw)
    return (p.is_file() and not path_bounds.is_link_or_junction(p) and not _is_internal_adapt_part(p)
            and not _is_internal_adapt_part(p.resolve())
            and not (exclude is not None and exclude.is_dir() and path_bounds.is_within(exclude, p)))


def _iter_adapt_candidates(own: Path, skip_bases: tuple[Path, ...]) -> Any:
    for dirpath, dirnames, filenames in os.walk(own, followlinks=False):
        _check_budget()
        base_dir = Path(dirpath)
        if _is_internal_adapt_part(base_dir) or any(path_bounds.is_within(sb, base_dir) for sb in skip_bases):
            dirnames[:] = []
            continue
        skip = {RUN_SUBDIR, ".viewer-stage"} | ({"state"} if base_dir.name == layout.PRODUCT_DIR else set())
        dirnames[:] = [d for d in dirnames if d not in skip]
        for fname in filenames:
            _check_budget()
            if fname not in skip:
                yield base_dir / fname


async def _run_adapt_stage(fn: Any, *args: Any, scope: SessionScope | None) -> tuple[str | None, str | None]:
    try:
        if scope is None:
            raise PermissionError("会话身份不可用 / Session identity is required")
        staged = await _run_bounded(fn, *args, scope)
        await _run_bounded(scope.check, staged, tree=True)
        return staged, None
    except StageTimeoutError:
        return None, STAGE_TIMEOUT_REASON
    except (staging.StagingNoSpace, OSError) as exc:
        return None, _stage_failed_reason(exc)


def _build_adaptation_stage(node: Any, inputs: list[str], scope: SessionScope | None = None) -> str:
    if scope is None:
        raise PermissionError("会话身份不可用 / Session identity is required")
    _check_budget()
    own = Path(node.output_dir)
    _ensure_adaptable_path(own, scope.check(own, tree=True))
    output_files = list(getattr(node, "output_files", None) or ())
    scope.check_many([*inputs, *output_files])
    present_inputs = [Path(p) for p in inputs if _is_adapt_file(p)]
    if not own.exists() and not present_inputs:
        return str(own)
    external_inputs = [p for p in present_inputs if not (own.exists() and path_bounds.is_within(own, p))]
    if own.is_dir() and not external_inputs and not _has_symlink(own) and not _holds_run_records(own):
        return str(own)
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "-", str(getattr(node, "node_id", "node"))).strip("-") or "node"
    stage_base, stage, skip_bases = _adapt_stage_target(own, scope, f"{safe_id}-adapt")
    own_files = [c for c in _iter_adapt_candidates(own, skip_bases) if _is_adapt_file(c)] if own.is_dir() else []
    tree, own_real = stage / ADAPT_SOURCE_SUBDIR, own.resolve() if own.is_dir() else own
    items = [(src, tree / "outputs" / _relative_to_own(src, own, own_real=own_real)) for src in own_files]
    items.extend((Path(f), tree / "outputs" / Path(f).name) for f in output_files if _is_adapt_file(f, own))
    for s in external_inputs:
        sub = "spectra" if _is_mzml(str(s)) else ("fasta" if str(s).lower().endswith(_FASTA) else "upstream")
        items.append((s, tree / sub / s.name))
    return _commit_stage(stage_base, stage, tree / "outputs", items, scope)


async def stage_for_adaptation(store: Any, node: Any, scope: SessionScope | None = None) -> tuple[str | None, str | None]:
    """Build a symlink-free source tree (node outputs + upstream spectra/FASTA) for format adaptation."""
    target = (await resolve_origin(store, node)).node or node
    if target is None or not getattr(target, "output_dir", None):
        return None, NO_RUN_DIR_REASON
    if scope is None:
        return None, _stage_failed_reason(PermissionError("会话身份不可用 / Session identity is required"))
    inputs = await _chain_inputs(store, target, scope)
    return await _run_adapt_stage(_build_adaptation_stage, target, inputs, scope=scope)


def _build_path_adaptation_stage(path: str, scope: SessionScope) -> str:
    """Return *path* or a link-free/record-free ``<stage>/source`` copy for format adaptation."""
    _check_budget()
    own = scope.check(path)
    _ensure_adaptable_path(Path(path), own)
    if not own.is_dir() or (not _has_symlink(own) and not _holds_run_records(own)):
        return str(own)
    run = _run_root(str(own))
    leaf = (("run" if os.path.relpath(own, run) == "." else os.path.relpath(own, run)) if run is not None
            else ("workspace" if scope.workspace_root and own == Path(scope.workspace_root).resolve() else own.name))
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", leaf).strip("-.") or "dir"
    stage_base, stage, skip_bases = _adapt_stage_target(own, scope, f"path-{safe}-adapt")
    tree, items = stage / ADAPT_SOURCE_SUBDIR, []
    for cand in _iter_adapt_candidates(own, skip_bases):
        if (src := _resolve_adapt_source(cand, stage_base, stage.parent, scope, run is not None)) and src.is_file():
            rel = os.path.relpath(cand, own)
            if Path(rel).is_absolute() or any(part in (".", "..") for part in Path(rel).parts):
                raise PermissionError("暂存相对路径非法 / Invalid stage relative path")
            items.append((src, tree / rel))
    return _commit_stage(stage_base, stage, tree, items, scope)


async def stage_path_for_adaptation(path: str, scope: SessionScope | None = None) -> tuple[str | None, str | None]:
    """``(source_path, reason)`` for adapting *path*: a link-free/record-free ``<stage>/source`` when needed."""
    return await _run_adapt_stage(_build_path_adaptation_stage, path, scope=scope)
