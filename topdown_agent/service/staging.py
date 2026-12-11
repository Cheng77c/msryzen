"""How a tool's inputs are put in its node directory: symlink by default, copy when declared.

A copy never falls back to a link. Before it starts, `check_space` asks the disk for what
the copy needs and refuses with `StagingNoSpace` (error code STAGING_NO_SPACE).

Places that stage a file from inside a tool's command builder or step plan go through
`link_or_copy` (defaulting to CoW clone or symlink, copying when `mode="copy"`).
"""
from __future__ import annotations

import contextlib
import contextvars
import errno
import os
import shutil
import stat
import logging
import threading
import tempfile
import uuid
from pathlib import Path
from typing import Any, Iterable

from topdown_agent.common.atomic import commit_atomic
from topdown_agent.path_bounds import is_within_nofollow, str_within
from topdown_agent.platform_layer import fs
from topdown_agent.runtime.run_records import RUN_SUBDIR
from topdown_agent.service import bounded_walk

#: Free space must cover the bytes to copy plus 5 %, plus this much.
_HEADROOM = 256 * 1024 * 1024
LEGACY_SUBDIR = ".staging-legacy"
STAGING_INPUTS_SUBDIR = ".staging-inputs"
RESERVED_OUTPUT_DIRS: frozenset[str] = frozenset({RUN_SUBDIR, LEGACY_SUBDIR})
RESERVED_STAGE_AS_DIRS: frozenset[str] = RESERVED_OUTPUT_DIRS | frozenset({STAGING_INPUTS_SUBDIR})
_RESERVED_OUTPUT_LOWER: frozenset[str] = frozenset(d.lower() for d in RESERVED_OUTPUT_DIRS)
_RESERVED_STAGE_AS_LOWER: frozenset[str] = frozenset(d.lower() for d in RESERVED_STAGE_AS_DIRS)


def reserved_output_dir(rel_path: str | Iterable[str], *, allow_staging_inputs: bool = False) -> str | None:
    """Return the reserved leading directory segment when *rel_path* enters a platform-reserved dir."""
    import re

    parts = re.split(r"[\\/]", rel_path) if isinstance(rel_path, str) else list(rel_path)
    first = next((p for p in parts if p not in ("", ".")), "")
    if not first:
        return None
    blocked = _RESERVED_OUTPUT_LOWER if allow_staging_inputs else _RESERVED_STAGE_AS_LOWER
    return first if first.lower() in blocked else None


_log = logging.getLogger(__name__)


class StagingNoSpace(Exception):
    """The copy the tool's inputs need does not fit on the disk (or stopped fitting)."""

    code = "STAGING_NO_SPACE"


_noted = threading.local()


def note_method(method: str) -> None:
    """The staging act that just happened was this ("cow" or "copy"; links are told by the file)."""
    _noted.method = method


def take_method() -> str | None:
    method, _noted.method = getattr(_noted, "method", None), None
    return method


def try_clone(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> bool:
    """Copy-on-write first, before any link or copy: a file the volume can clone
    gets an independent copy that costs no bytes. False (nothing left at `dst`) otherwise."""
    if not os.path.isfile(src) or not fs.clone_file(src, dst):
        return False
    with contextlib.suppress(OSError):
        shutil.copystat(src, dst)
    writable_copy(dst)
    note_method("cow")
    return True


def writable_copy(dst: str | os.PathLike[str]) -> None:
    """A copy is the tool's to write: copystat may have carried a read-only source's mode
    (hardened by the read-only layer) onto it; give the owner write back."""
    with contextlib.suppress(OSError):
        mode = stat.S_IMODE(os.lstat(dst).st_mode)
        if not mode & stat.S_IWUSR:
            os.chmod(dst, mode | stat.S_IWUSR)


# ---- sizes and the disk ------------------------------------------------------------------

def tree_bytes(path: str | os.PathLike[str]) -> int:
    """Bytes a copy of `path` (a file or a directory tree) would write. Links are not followed."""
    p = os.fspath(path)
    try:
        if not os.path.isdir(p):
            return os.stat(p).st_size
    except OSError:
        return 0
    total = 0
    # shutil.copytree (and so the copy) follows links: count what it will write.
    for dp, _dn, files in bounded_walk.walk(p, followlinks=True):
        for f in files:
            with contextlib.suppress(OSError):
                total += os.stat(os.path.join(dp, f)).st_size
    return total


def _human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.0f} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def check_space(sources: Iterable[str | os.PathLike[str]], where: str | os.PathLike[str]) -> None:
    """Raise `StagingNoSpace` unless `where` has room to copy `sources`: free >= need * 1.05 + 256 MiB."""
    need = sum(tree_bytes(s) for s in sources)
    required = int(need * 1.05) + _HEADROOM
    free = shutil.disk_usage(os.fspath(where)).free
    if free >= required:
        return
    if free >= _HEADROOM and _clones_here(sources, where):
        return                  # a clone shares the blocks: only the metadata is new
    raise StagingNoSpace(
        f"输入暂存需要 {_human(need)}（含余量共需 {_human(required)}），所在磁盘（{where}）可用 {_human(free)}，"
        "没有改用链接，也没有复制一半。可以：（1）腾出磁盘空间后重试；"
        "（2）在工具设置里确认「此工具不改写输入」（由用户担责，记入运行记录）；"
        "（3）先完成该工具的实测，实测通过后无需复制。")


def _clones_here(sources: Iterable[str | os.PathLike[str]], where: str | os.PathLike[str]) -> bool:
    """Whether the first plain file among `sources` can be cloned into `where`, tried on a probe file."""
    hold = Path(tempfile.mkdtemp(prefix=".clone-probe-", dir=where))
    ledger = manifest_of(where, hold)
    try:
        for src in sources:
            if os.path.isfile(src):
                return fs.clone_file(src, hold / "probe")
        return False
    finally:
        discard(hold, root=where, manifest=ledger)


def is_out_of_space(exc: BaseException) -> bool:
    """ENOSPC / EDQUOT, also inside the shutil.Error that copytree makes of them (errno None)."""
    full = (errno.ENOSPC, getattr(errno, "EDQUOT", -1))
    if isinstance(exc, OSError) and exc.errno in full:
        return True
    if isinstance(exc, shutil.Error):
        words = tuple(os.strerror(e) for e in full)
        return any(w in str(exc.args) for w in words)
    return False


# ---- the staging act for sites that have no spec in hand ---------------------------------

def copy_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    """Copy one file, as a clone where the volume can (platform_layer.fs.clone_file)."""
    if fs.clone_file(src, dst):
        shutil.copystat(src, dst)
    else:
        with open(src, "rb") as incoming, open(dst, "xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        shutil.copystat(src, dst)
    writable_copy(dst)


def copy_directory(src, dst, *, copy_function=copy_file):
    """Claim the final directory exclusively; remove only our partial copy."""
    dst = Path(dst)
    root = creation_root(dst)
    if not is_within_nofollow(root, dst, allow_root=False):
        raise RemovalRefused(f"目录暂存路径越界：{dst}")
    dst.mkdir()  # EEXIST leaves an existing entry completely untouched.
    ledger = manifest_of(root, dst)
    try:
        shutil.copytree(src, dst, copy_function=copy_function, dirs_exist_ok=True)
    except BaseException as exc:
        discard(dst, exc, root=root, sources=(src,), manifest=ledger)
        if is_out_of_space(exc):
            raise StagingNoSpace(f"复制 {Path(src).name} 时磁盘空间用尽：{exc}") from exc
        raise
    register_created(src, dst, "copy")


def copy_path(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    """Copy a file or a directory tree to `dst` (which must not exist), disk-checked, or leave nothing."""
    parent = Path(dst).parent
    check_space([src], parent)
    if os.path.isdir(src):
        copy_directory(src, dst)
        return
    hold = Path(tempfile.mkdtemp(prefix=".copy-", dir=parent))
    ledger = manifest_of(parent, hold)
    try:
        copy_file(src, hold / "data")
        remove_staged(dst, output_root=parent, sources=(src,), manifest={}, replace_with=hold / "data")
    except BaseException as exc:
        discard(hold, exc, root=parent, sources=(src,), manifest=ledger)
        if is_out_of_space(exc):
            raise StagingNoSpace(f"复制 {Path(src).name} 时磁盘空间用尽：{exc}") from exc
        raise
    discard(hold, root=parent, sources=(src,), manifest=ledger)
    register_created(src, dst, "copy")


def stage_indexed_database(src: Path, work: Path, *, root: Path | None = None) -> Path:
    """Give each search its own real database entry and hence its own index path."""
    src, work = Path(src), Path(work)
    safe_name = (src.name.isascii() and len(src.name) <= 120
                 and all(c.isalnum() or c in "._-" for c in src.name))
    name = src.name if safe_name else "database" + src.suffix.lower()
    target = work / f".staged-db-{uuid.uuid4().hex}-{name}"
    if not is_within_nofollow(root or work, target, allow_root=False):
        raise RemovalRefused(f"database staging escapes work directory: {target}")
    copy_path(src, target)
    return target


def indexed_database_context(src: Path, work: Path, staged: Path | None = None) -> str:
    """Hints collected without writing to, or removing anything from, either directory."""
    src, work = Path(src), Path(work)
    source_index = os.path.lexists(src.with_name(src.name + "_idx"))
    try:
        prior_index = os.path.lexists(work / (src.name + "_idx")) or any(
            p.name.startswith(".staged-db-") and p.name.endswith("_idx")
            for p in work.iterdir()
        )
    except OSError:
        prior_index = "unknown"
    return (f"source={src}; source_dir_writable={os.access(src.parent, os.W_OK)}; "
            f"source_index_exists={source_index}; previous_attempt_index_exists={prior_index}; "
            f"staged_dir_writable={os.access(work, os.W_OK)}; "
            f"staged_index_exists={os.path.lexists(staged.with_name(staged.name + '_idx')) if staged else 'unknown'} "
            "(writability is an access check)")


def _link_or_copy(src: str | os.PathLike[str], dst: str | os.PathLike[str], *,
                 mode: str | None = None) -> str:
    """`fs.link_or_copy`, unless `mode` is "copy"; returns how."""
    # A relative src is relative to dst's directory, as for a symbolic link.
    full = os.path.join(os.path.dirname(os.path.abspath(dst)), os.fspath(src))
    if try_clone(full, dst):
        return "cow"
    if (mode or "link") != "copy":
        return fs.link_or_copy(src, dst)
    copy_path(full, dst)
    return "copy"


class RemovalRefused(OSError):
    """``remove_staged`` would not delete this: outside the root, a source (or an alias of one),
    not built by this system, or an identity check that could not be completed."""


_BUILT_KINDS = ("cow", "hardlink", "symlink", "copy")


def manifest_of(output_root: str | os.PathLike[str], *paths: str | os.PathLike[str],
                kind: str = "copy") -> dict[str, dict[str, Any]]:
    """A ledger entry for each of ``paths``, which the caller has just made itself (a scratch
    file or a successfully created copy/link). Never call this to claim an old item."""
    result = {}
    for path in paths:
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            continue
        result[_ledger_key(output_root, path)] = {"kind": kind, "device": st.st_dev, "inode": st.st_ino}
    return result


def _ledger_key(output_root: str | os.PathLike[str], path: str | os.PathLike[str]) -> str:
    """The path relative to the root, with the directory part resolved (so an alias of the
    parent names the same entry) and the entry itself left alone (a link is not followed)."""
    p = Path(path)
    shown = os.path.join(os.path.realpath(p.parent), p.name)
    return os.path.relpath(shown, os.path.realpath(output_root)).replace(os.sep, "/")


def _entry(path: str | os.PathLike[str]) -> tuple[str, str]:
    p = Path(path)
    return os.path.normcase(os.path.realpath(p.parent, strict=True)), os.path.normcase(p.name)


def _link(path: Path) -> bool:
    return path.is_symlink() or getattr(os.path, "isjunction", lambda p: False)(path)


def is_source_itself(source: str | os.PathLike[str], path: str | os.PathLike[str]) -> bool:
    """Compare directory entries, including aliases of their parents. Missing targets alone are OK."""
    p, s = Path(path), Path(source)
    try:
        p.lstat()
    except FileNotFoundError:
        return False
    try:
        source_entry = _entry(s)
    except FileNotFoundError:
        if not _link(p):
            raise
        source_entry = (os.path.normcase(os.path.realpath(s.parent)), os.path.normcase(s.name))
    if source_entry == _entry(p):
        return True
    # samefile on the parents also catches bind aliases not resolved by realpath.
    if os.path.normcase(s.name) == os.path.normcase(p.name):
        try:
            if os.path.samefile(s.parent, p.parent):
                return True
        except FileNotFoundError:
            if not _link(p):
                raise
    if _link(p):
        return False  # a dangling target does not prevent unlinking the pointer
    ss = s.stat()   # real copies still fail closed on a missing/unreadable source
    return p.is_dir() and os.path.samestat(p.stat(), ss)


_context: contextvars.ContextVar[Any] = contextvars.ContextVar("staging_run", default=None)


@contextlib.contextmanager
def run_scope(root, sources, run_id, execution):
    token = _context.set((Path(root), tuple(sources), run_id or uuid.uuid4().hex, execution))
    try:
        yield
    finally:
        _context.reset(token)


def all_sources(sources=()):
    ctx = _context.get()
    return tuple(dict.fromkeys((*sources, *(ctx[1] if ctx else ()))))


_protect_index: contextvars.ContextVar[Any] = contextvars.ContextVar("staging_protect_index", default=None)


@contextlib.contextmanager
def protect_index():
    """Opt-in batch scope: replacing K staged regular files against N sources compares each
    file with an index of the sources built once (O(N + K)) instead of walking all N sources
    per file (O(N x K)). The verdicts are the ones ``_protect`` gives; whatever the index
    cannot answer identically (a missing or unreadable source, a directory, a link, a
    hard-link entry) takes the unchanged per-source path."""
    token = _protect_index.set({})
    try:
        yield
    finally:
        _protect_index.reset(token)


def _build_source_index(sources: tuple) -> dict[str, Any] | None:
    entries: dict[tuple[str, str], Path] = {}
    name_parents: dict[str, list[tuple[tuple[int, int], Path]]] = {}
    ids: dict[tuple[int, int], Path] = {}
    reals: dict[str, Path] = {}
    try:
        for source in sources:
            src = Path(source)
            entries.setdefault(_entry(src), src)
            pst = os.stat(src.parent)
            name_parents.setdefault(os.path.normcase(src.name), []).append(((pst.st_dev, pst.st_ino), src))
            st = os.stat(src)
            ids.setdefault((st.st_dev, st.st_ino), src)
            reals.setdefault(os.path.normcase(os.path.realpath(src, strict=True)), src)
    except OSError:
        return None
    return {"entries": entries, "name_parents": name_parents, "ids": ids, "reals": reals}


def _protect_fast(p: Path, sources, kind: str) -> bool:
    """True when the index proved *p* (a regular, non-link file) is no source and no alias of
    one; raises RemovalRefused when it is; False to use the per-source path."""
    cache = _protect_index.get()
    if cache is None or kind == "hardlink":
        return False
    try:
        if _link(p) or not stat.S_ISREG(os.lstat(p).st_mode):
            return False
    except OSError:
        return False
    key = all_sources(sources)
    if key not in cache:
        cache[key] = _build_source_index(key)
    idx = cache[key]
    if idx is None:
        return False
    try:
        hit = idx["entries"].get(_entry(p))
        if hit is None:
            pst = os.stat(p.parent)
            for pid, src in idx["name_parents"].get(os.path.normcase(p.name), ()):
                if pid == (pst.st_dev, pst.st_ino):
                    hit = src
                    break
        if hit is not None:
            raise RemovalRefused(f"{p} is a source input ({hit}); not removed or moved")
        st = os.stat(p)
        hit = idx["ids"].get((st.st_dev, st.st_ino)) or idx["reals"].get(
            os.path.normcase(os.path.realpath(p, strict=True)))
    except OSError:
        return False
    if hit is not None:
        raise RemovalRefused(f"{p} is a source alias or contains source {hit}")
    return True


def _protect(p: Path, sources, kind: str, *, moving: bool = False,
             aliases: list[tuple[Path, Path]] | None = None) -> None:
    """Links protect entries, copies protect identities and descendants.

    ``aliases``: when given (deleting a directory), a regular file inside ``p`` that is a hard
    link of a source is listed there as (entry, source) instead of refusing: the deletion
    unlinks only that entry (hard-link files) and the source keeps its own name,
    which the checks above have already placed outside ``p``."""
    def inspect_failed(exc):
        raise exc

    if _protect_fast(p, sources, kind):
        return

    empty_dir = False
    if p.is_dir() and not _link(p):
        with os.scandir(p) as it:
            empty_dir = next(it, None) is None

    for source in all_sources(sources):
        src = Path(source)
        if is_source_itself(src, p):
            raise RemovalRefused(f"{p} is a source input ({src}); not removed or moved")
        # Registered links only unlink this directory entry, never follow it.
        if p.is_dir() and not _link(p):
            source_entry = Path(_entry(src)[0]) / src.name
            if str_within(os.path.realpath(p, strict=True), str(source_entry)):
                raise RemovalRefused(f"{p} contains source entry {src}")
        # A hardlink entry whose path is where the source resolves is the data itself.
        if (not moving and kind == "hardlink" and not _link(p)
                and os.path.realpath(src) == os.path.realpath(p)):
            raise RemovalRefused(f"{p} is what source {src} resolves to; not removed")
        if not moving and (_link(p) or kind == "hardlink"):
            continue
        same = os.path.samefile(src, p)
        real = Path(os.path.realpath(p, strict=True))
        source_real = Path(os.path.realpath(src, strict=True))
        if same or real == source_real or (p.is_dir() and str_within(str(real), str(source_real))):
            raise RemovalRefused(f"{p} is a source alias or contains source {src}")
        if p.is_dir() and not _link(p) and not empty_dir:
            # Hardlink/bind aliases inside a directory are not found by lexical ancestry.
            for directory, dirs, files in bounded_walk.walk(p, followlinks=False, onerror=inspect_failed):
                for name in dirs + files:
                    child = Path(directory) / name
                    if _link(child):
                        continue  # rmtree and rename do not follow child links
                    if os.path.samefile(child, src):
                        # Only another name of a file the source also names elsewhere: a directory
                        # alias realpath cannot merge (bind mount, second mount point) is the source.
                        if (aliases is not None and stat.S_ISREG(os.lstat(child).st_mode)
                                and os.stat(src).st_nlink >= 2 and not is_source_itself(src, child)):
                            if all(child != entry for entry, _ in aliases):
                                aliases.append((child, src))
                            continue
                        raise RemovalRefused(f"{p} contains source alias {child} ({src})")


def remove_staged(path: str | os.PathLike[str], *, output_root: str | os.PathLike[str],
                  sources: Iterable[str | os.PathLike[str]] = (),
                  manifest: dict[str, dict[str, Any]], replace_with: str | os.PathLike[str] | None = None,
                  preserve: bool = False, run_id: str | None = None,
                  replacement_kind: str = "copy") -> bool:
    """Only deletion entry. Unknown old items can only be preserved, never claimed here."""
    p = Path(path)
    try:
        if not is_within_nofollow(output_root, p, allow_root=False):
            raise RemovalRefused(f"{p} is not inside {output_root}")
        try:
            p.lstat()
        except FileNotFoundError:
            if replace_with is not None:
                if not is_within_nofollow(output_root, replace_with, allow_root=False):
                    raise RemovalRefused(f"replacement escapes {output_root}: {replace_with}")
                _protect(Path(replace_with), sources, replacement_kind)
                fs.rename_noreplace(replace_with, p, managed_root=output_root)
                return True
            return False
        entry = manifest.get(_ledger_key(output_root, p), {})
        kind = entry.get("kind")
        # Old links need no provenance, but never unlink a source entry.
        source_paths = all_sources(sources)
        link_entry = _link(p)
        if not link_entry and not p.is_dir() and kind not in ("copy", "cow"):
            for source in source_paths:
                try:
                    # samefile follows a symlinked source; the file it resolves to is no alias.
                    if os.path.samefile(p, source) and os.path.realpath(source) != os.path.realpath(p):
                        link_entry = True
                        kind = "hardlink"
                        break
                except FileNotFoundError:
                    continue
        if link_entry:
            preserve = False
            kind = "symlink" if _link(p) else "hardlink"
        if not preserve and not link_entry and kind not in _BUILT_KINDS:
            raise RemovalRefused(f"{p} is not recorded as built by this system; not removed")
        if not preserve and not link_entry:
            st = p.lstat()
            if entry.get("inode") != st.st_ino:
                raise RemovalRefused(f"{p} no longer matches its creation record")
        aliases: list[tuple[Path, Path]] = []
        _protect(p, sources, kind, moving=preserve, aliases=None if preserve else aliases)
        if not preserve and not _link(p):
            if p.is_dir() and kind not in ("copy", "cow"):
                raise RemovalRefused(f"{p} is a directory recorded as {kind}; not removed")
            if not p.is_dir() and kind not in ("copy", "cow", "hardlink"):
                raise RemovalRefused(f"{p} is a real file recorded as {kind}; not removed")
        if preserve:
            ctx = _context.get()
            ident = run_id or (ctx[2] if ctx else uuid.uuid4().hex)
            from topdown_agent.path_bounds import check_ident
            check_ident(ident, "staging run id")
            legacy = Path(output_root) / LEGACY_SUBDIR / ident
            if _link(legacy.parent) or _link(legacy):
                raise RemovalRefused(f"legacy directory must not be a link: {legacy}")
            if not is_within_nofollow(output_root, legacy / p.name):
                raise RemovalRefused(f"legacy directory escapes {output_root}: {legacy}")
            # Refuse a conflicting retention destination rather than write into a source.
            # Check both existing levels before the first mkdir, move, or JSON write.
            for directory in (legacy.parent, legacy):
                try:
                    directory.lstat()
                except FileNotFoundError:
                    continue
                _protect(directory, sources, "copy", moving=True)
            legacy.mkdir(parents=True, exist_ok=True)
            target = legacy / (p.name + "-" + uuid.uuid4().hex)
            fs.rename_noreplace(p, target, managed_root=output_root)
            record = {"path": str(p), "preserved": str(target), "bytes": tree_bytes(target)}
            if ctx:
                ctx[3].setdefault("staging_legacy", []).append(record)
            from topdown_agent.runtime import run_records
            run_records.write_json_atomic(legacy / (target.name + ".json"), record)
            # Retained items are unprovable; no generation is ever pruned here.
            _log.warning("旧暂存项已保留：%s -> %s", p, target)
            return True
    except RemovalRefused:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        raise RemovalRefused(f"could not establish what {p} is ({exc}); not removed") from exc
    if replace_with is not None:
        if not is_within_nofollow(output_root, replace_with, allow_root=False):
            raise RemovalRefused(f"replacement escapes {output_root}: {replace_with}")
        _protect(Path(replace_with), sources, replacement_kind)
        if p.is_dir() and not _link(p):
            raise RemovalRefused(f"{p} is a directory; it is not overwritten")
        commit_atomic(replace_with, p, sync_file=replacement_kind in ("copy", "cow"))
    elif getattr(os.path, "isjunction", lambda p: False)(p):
        os.rmdir(p)
    elif p.is_symlink():
        os.unlink(p)
    elif p.is_dir():
        # A source's hard link inside an owned copy (an NTFS staging of an upstream
        # product on the same volume) loses only this entry; the source must keep its own.
        for alias, source in aliases:
            try:
                before = os.stat(source)
                st = os.lstat(alias)
                if not stat.S_ISREG(st.st_mode) or not os.path.samestat(st, before):
                    raise RemovalRefused(f"{alias} is no longer a hard link of {source}; not removed")
                if before.st_nlink < 2 or is_source_itself(source, alias):
                    raise RemovalRefused(f"{alias} is {source} itself, not another link of it; not removed")
                os.unlink(alias)
                after = os.stat(source)
            except RemovalRefused:
                raise
            except OSError as exc:
                raise RemovalRefused(f"could not unlink source alias {alias} ({exc}); not removed") from exc
            if (not os.path.samestat(after, before) or after.st_size != before.st_size
                    or after.st_mtime_ns != before.st_mtime_ns or after.st_nlink != before.st_nlink - 1):
                raise RemovalRefused(f"source {source} changed while its alias {alias} was unlinked; "
                                     f"{p} not removed")
        shutil.rmtree(p)
    else:
        os.unlink(p)
    return True


def remove_leftover(path: str | os.PathLike[str], *sources: str | os.PathLike[str],
                    root: str | os.PathLike[str] | None = None,
                    manifest: dict[str, dict[str, Any]] | None = None) -> bool:
    """Use a creation ledger, or retain an unowned old entry under the fixed output root."""
    p = Path(path)
    ctx = _context.get()
    base = Path(root) if root is not None else (ctx[0] if ctx else p.parent)
    owned = created_manifest(base) if manifest is None else manifest
    return remove_staged(p, output_root=base, sources=sources, manifest=owned,
                         preserve=_ledger_key(base, p) not in owned)


def discard(path: str | os.PathLike[str], primary: BaseException | None = None, *,
            root: str | os.PathLike[str] | None = None, sources: Iterable[str | os.PathLike[str]] = (),
            manifest: dict[str, dict[str, Any]] | None = None) -> None:
    """Dispose of a freshly created scratch item; errors propagate or annotate the primary error."""
    p = Path(path)
    base = Path(root) if root is not None else p.parent
    try:
        remove_staged(p, output_root=base, sources=sources,
                      manifest=manifest if manifest is not None else {})
    except OSError as exc:
        if primary is None:
            raise
        primary.add_note(f"清理失败，遗留：{p}（{exc}）")
        _log.warning("could not remove %s: %s", p, exc)


def replace_staged(dst: str | os.PathLike[str], src: str | os.PathLike[str], fill: Any, *,
                   output_root: str | os.PathLike[str], manifest: dict[str, dict[str, Any]]) -> Path:
    dst = Path(dst)
    if not is_within_nofollow(output_root, dst, allow_root=False):
        raise RemovalRefused(f"{dst} is not inside {output_root}")
    if is_source_itself(src, dst):
        return dst
    if _ledger_key(output_root, dst) not in manifest:
        remove_leftover(dst, src, root=output_root, manifest=manifest)
        fill(dst)
        return dst
    if os.path.isdir(src):
        remove_staged(dst, output_root=output_root, sources=(src,), manifest=manifest)
        fill(dst)
        return dst
    hold = Path(tempfile.mkdtemp(prefix=".stg-", dir=dst.parent))
    hold_manifest = manifest_of(dst.parent, hold)
    try:
        fill(hold / "f")
        replacement_kind = ("symlink" if _link(hold / "f") else
                            "hardlink" if os.path.samefile(src, hold / "f") else "copy")
        replacement_manifest = manifest_of(hold, hold / "f", kind=replacement_kind)
        remove_staged(dst, output_root=output_root, sources=(src,), manifest=manifest,
                      replace_with=hold / "f",
                      replacement_kind=replacement_kind)
        # POSIX rename is a no-op when both hardlinks already name the same inode.
        discard(hold / "f", root=hold, sources=(src,), manifest=replacement_manifest)
    except BaseException as exc:
        discard(hold, exc, root=dst.parent, sources=(src,), manifest=hold_manifest)
        raise
    discard(hold, root=dst.parent, sources=(src,), manifest=hold_manifest)
    register_created(src, dst, "symlink" if _link(dst) else "hardlink" if os.path.samefile(src, dst) else "copy")
    return dst


def pipeline_mode() -> str:
    """The placement mode for a pipeline that stages inputs outside any tool run."""
    return "link"


def symlink_input(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    """Link-only placement for sandboxes that must see a symlink, never a clone or copy; not ledgered."""
    fs.link_or_copy(src, dst)


def pipeline_link_or_copy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> str:
    return link_or_copy(src, dst, mode=pipeline_mode())


_creation_lock = threading.RLock()


def creation_root(dst):
    """Use the same ledger root for creation and later replacement."""
    ctx = _context.get()
    return ctx[0] if ctx and is_within_nofollow(ctx[0], dst, allow_root=False) else Path(dst).parent


def register_created_batch(
    items: Iterable[tuple[str | os.PathLike[str], str | os.PathLike[str], str]],
) -> None:
    """Batch-record newly created entries in ``.run/staging-created.json`` (one atomic rewrite per root)."""
    from topdown_agent.runtime import run_records
    grouped: dict[Path, list[tuple[str, Path, str]]] = {}
    for src, dst, kind in items:
        dst_p = Path(dst)
        root = creation_root(dst_p)
        grouped.setdefault(root, []).append((str(src), dst_p, kind))
    if not grouped:
        return
    with _creation_lock:
        for root, entries in grouped.items():
            record_path = Path(root) / ".run" / "staging-created.json"
            if _link(record_path.parent) or not is_within_nofollow(root, record_path, allow_root=False):
                raise RemovalRefused(f"creation ledger escapes {root}: {record_path}")
            records = _read_created(record_path)
            for src_str, dst_p, kind in entries:
                st = dst_p.lstat()
                record: dict[str, Any] = {
                    "kind": kind,
                    "source": src_str,
                    "device": st.st_dev,
                    "inode": st.st_ino,
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                }
                if dst_p.is_dir() and not _link(dst_p):
                    record["children"] = _directory_inventory(dst_p)
                records[_ledger_key(root, dst_p)] = record
            run_records.write_json_atomic(record_path, records)


def register_created(src, dst, kind):
    """Called only after successful creation, never while inspecting an existing item."""
    register_created_batch(((src, dst, kind),))


def _directory_inventory(path):
    """No-follow inventory: refuse to reclaim a directory with added/changed entries."""
    result = {}
    def failed(exc):
        raise exc
    for directory, dirs, files in bounded_walk.walk(path, followlinks=False, onerror=failed):
        for name in dirs + files:
            child = Path(directory) / name
            st = child.lstat()
            result[child.relative_to(path).as_posix()] = [st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns]
    return result


def matches_created(entry, p):
    st = p.lstat()
    if entry.get("inode") != st.st_ino:
        return False
    if p.is_dir() and not _link(p):
        return entry.get("children") == _directory_inventory(p)
    if entry.get("kind") in ("copy", "cow"):
        return (entry.get("size"), entry.get("mtime_ns")) == (st.st_size, st.st_mtime_ns)
    return entry.get("kind") in _BUILT_KINDS


def _read_created(path):
    import json
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}


def created_manifest(root):
    """Only previously recorded entries whose actual identity still agrees; no mtime guessing."""
    record_path = Path(root) / ".run" / "staging-created.json"
    if _link(record_path.parent) or not is_within_nofollow(root, record_path, allow_root=False):
        raise RemovalRefused(f"creation ledger escapes {root}: {record_path}")
    records = _read_created(record_path)
    found = {}
    for key, entry in records.items():
        p = Path(root) / key
        if not (isinstance(entry, dict) and is_within_nofollow(root, p, allow_root=False)):
            continue
        with contextlib.suppress(FileNotFoundError):
            if matches_created(entry, p):
                found[key] = entry
    return found


def staged_source(root: Path, path: Path) -> Path | None:
    """Original upstream source recorded for ``path`` inside ``root``, if any."""
    src = created_manifest(root).get(_ledger_key(root, path), {}).get("source")
    return Path(src) if isinstance(src, str) else None


def clone_into_dir_fd(
    src_fd: int, parent_fd: int, target_path: Path, *, src_st: os.stat_result, output_root: Path, src_path: Path,
) -> bool:
    """Try CoW clone from *src_fd* to *target_path* under *parent_fd*; deletes/publish go through remove_staged."""
    from topdown_agent.platform_layer import fd as fd_helpers

    if not fd_helpers.use_dir_fd():
        return False
    tmp = f".real-{uuid.uuid4().hex[:12]}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    out_fd, cloned = os.open(tmp, flags, 0o600, dir_fd=parent_fd), False
    try:
        cloned = fs.clone_fd(src_fd, out_fd)
        if cloned:
            with contextlib.suppress(OSError):
                os.fchmod(out_fd, stat.S_IMODE(src_st.st_mode) | stat.S_IWUSR)
                os.utime(out_fd, ns=(src_st.st_atime_ns, src_st.st_mtime_ns))
    finally:
        os.close(out_fd)
    tmp_path = target_path.with_name(tmp)
    tmp_ledger = manifest_of(output_root, tmp_path, kind="cow")
    if not cloned:
        discard(tmp_path, root=output_root, sources=(src_path,), manifest=tmp_ledger)
        return False
    try:
        remove_staged(
            target_path, output_root=output_root, sources=(src_path,),
            manifest={}, replace_with=tmp_path, replacement_kind="cow",
        )
    except BaseException as exc:
        discard(tmp_path, exc, root=output_root, sources=(src_path,), manifest=tmp_ledger)
        raise
    note_method("cow")
    return True


def link_or_copy(src, dst, *, mode=None):
    kind = _link_or_copy(src, dst, mode=mode)
    register_created(src, dst, kind)
    return kind
