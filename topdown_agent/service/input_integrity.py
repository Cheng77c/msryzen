"""Before/after comparison of a run's inputs, and the optional read-only layer.

Every input of every run (bundled tools too) is described before the run starts and again
when it has ended, however it ended. The description is the source's, not the staged item's:
a staged copy may be rewritten harmlessly, a link is the source. A file is its size, its
modification time (ns) and its file id ``(st_dev, st_ino)`` — on Windows the volume serial
and the NTFS file number — so a file replaced under the same name with the same size and
time still reads as changed, while the two names of one hard link read as the same file.
A directory is the same for every entry under it (links not followed).

Where a source comes from decides what is done about a change: the nearest directory above
it that holds a finished run's record (``.run/result-*.json``) is the upstream node that
made it; anything else is the user's own data. ``InputSpec.source_node_id`` cannot decide
this: the workflow runner fills it in for every input of a step that has a parent.

All of it is blocking file IO: call through ``asyncio.to_thread``.
"""
from __future__ import annotations

from . import bounded_walk

import datetime as _dt
import os
import stat
from pathlib import Path
from typing import Any, Iterable

#: Patched by tests to make a source unreadable at a chosen moment.
_stat = os.stat

#: How far up from a source the node directory is looked for.
_NODE_SEARCH_DEPTH = 12

CODE_MODIFIED = "INPUT_MODIFIED"
CODE_MODIFIED_USER = "INPUT_MODIFIED_USER"
CODE_UNCONFIRMED = "INPUT_UNCONFIRMED"
CODES = frozenset({CODE_MODIFIED, CODE_MODIFIED_USER, CODE_UNCONFIRMED})


def _is_root() -> bool:
    """POSIX root: permission bits stop nothing, so the read-only layer is skipped."""
    return hasattr(os, "geteuid") and os.geteuid() == 0


# ---- describing a source --------------------------------------------------------------

def state_of(path: str | os.PathLike[str], *, skip: str | None = None) -> dict[str, Any]:
    """What ``path`` is now. Follows the link the input may be given by; raises OSError.
    ``skip`` (a real path) is a directory left out of a directory's inventory: the run's own
    output directory, when an input directory holds it."""
    st = _stat(path)
    if stat.S_ISDIR(st.st_mode):
        return {"kind": "dir", "file_id": [st.st_dev, st.st_ino], "children": _children(path, skip)}
    return {"kind": "file", "size": st.st_size, "mtime_ns": st.st_mtime_ns,
            "file_id": [st.st_dev, st.st_ino]}


def _children(path: str | os.PathLike[str], skip: str | None = None) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}

    def failed(exc: OSError) -> None:
        raise exc
    for directory, dirs, files in bounded_walk.walk(path, followlinks=False, onerror=failed):
        if skip is not None:
            # The run writes its products there: neither the directory nor the way to it counts.
            dirs[:] = [d for d in dirs if not _holds(os.path.join(directory, d), skip)]
        for name in dirs + files:
            child = os.path.join(directory, name)
            st = os.lstat(child)
            rel = os.path.relpath(child, path).replace(os.sep, "/")
            if stat.S_ISDIR(st.st_mode):
                out[rel] = ["d", st.st_dev, st.st_ino]
            else:
                out[rel] = ["l" if stat.S_ISLNK(st.st_mode) else "f",
                            st.st_size, st.st_mtime_ns, st.st_dev, st.st_ino]
    return out


def _real(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(path))


def _holds(directory: str, inner: str) -> bool:
    """Whether the real path ``inner`` is ``directory`` or lies under it."""
    from topdown_agent.path_bounds import str_within
    return str_within(_real(directory), inner)


def in_own_dir(path: str | os.PathLike[str], own_dir: str | os.PathLike[str] | None) -> bool:
    """A source inside the run's own output directory: that directory is the tool's to write
    (a node run again in place reads what it wrote before), so it is not compared."""
    return own_dir is not None and _holds(os.fspath(own_dir), _real(path))


def snapshot(paths: Iterable[str | os.PathLike[str]], *,
             own_dir: str | os.PathLike[str] | None = None) -> dict[str, dict[str, Any] | None]:
    """``{path: state}`` before the run. A path that does not exist has nothing to protect
    (None); one that cannot be read is recorded as such and cannot be confirmed afterwards.
    Sources inside ``own_dir`` are left out (see ``in_own_dir``)."""
    out: dict[str, dict[str, Any] | None] = {}
    skip = _real(own_dir) if own_dir is not None else None
    for p in dict.fromkeys(os.fspath(x) for x in paths):
        if in_own_dir(p, own_dir):
            continue
        try:
            out[p] = state_of(p, skip=skip)
        except FileNotFoundError:
            out[p] = None
        except OSError as exc:
            out[p] = {"error": str(exc)}
    return out


def node_dir_of(path: str | os.PathLike[str]) -> str | None:
    """The real path of the nearest node directory holding ``path`` (or being it), else None."""
    try:
        p = Path(os.path.realpath(path))
    except (OSError, ValueError):
        return None
    candidates = [p] if p.is_dir() else []
    candidates += list(p.parents)[:_NODE_SEARCH_DEPTH]
    for d in candidates:
        run = d / ".run"
        try:
            if run.is_dir() and not run.is_symlink() and any(bounded_walk.glob(run, "result-*.json")):
                return str(d)
        except OSError:
            continue
    return None


def compare(before: dict[str, dict[str, Any] | None], *,
            own_dir: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    """The inputs that are no longer what they were: ``status`` "modified" or "unconfirmed",
    ``origin`` "upstream" (with ``node_dir``) or "user". ``own_dir`` must be the one the
    snapshot was taken with."""
    own = os.path.realpath(own_dir) if own_dir is not None else None
    skip = _real(own_dir) if own_dir is not None else None
    findings: list[dict[str, Any]] = []
    for path, was in before.items():
        if was is None:
            continue
        entry: dict[str, Any] = {"path": path, "before": was}
        if "error" in was:
            entry.update(status="unconfirmed", error=f"运行前就无法读取：{was['error']}")
        else:
            try:
                now = state_of(path, skip=skip)
            except OSError as exc:
                entry.update(status="unconfirmed", error=str(exc))
            else:
                if now == was:
                    continue
                entry.update(status="modified", after=now)
        node = node_dir_of(path)
        if node is not None and node == own:
            node = None
        entry["origin"] = "upstream" if node else "user"
        entry["node_dir"] = node
        findings.append(entry)
    return findings


# ---- words -----------------------------------------------------------------------------

def _when(ns: Any) -> str:
    try:
        return _dt.datetime.fromtimestamp(int(ns) / 1e9).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OverflowError, OSError):
        return "未知"


def _side(state: dict[str, Any] | None) -> str:
    if not state:
        return "无"
    if state.get("kind") == "dir":
        return f"目录，{len(state.get('children') or {})} 项"
    return f"{state.get('size')} 字节，修改时间 {_when(state.get('mtime_ns'))}"


def describe(f: dict[str, Any]) -> str:
    name = os.path.basename(f["path"].rstrip("/\\")) or f["path"]
    if f["status"] == "unconfirmed":
        return f"{name}（{f['path']}）运行后无法确认是否被改动：{f.get('error')}"
    before, after = f["before"], f.get("after") or {}
    if before.get("kind") == "dir" and after.get("kind") == "dir":
        old, new = before.get("children") or {}, after.get("children") or {}
        added = len(set(new) - set(old))
        removed = len(set(old) - set(new))
        changed = sum(1 for k in set(old) & set(new) if old[k] != new[k])
        what = f"目录内容变了（新增 {added} 项、删除 {removed} 项、改动 {changed} 项）"
    elif before.get("file_id") != after.get("file_id") and before.get("size") == after.get("size") \
            and before.get("mtime_ns") == after.get("mtime_ns"):
        what = f"被同名的另一个文件替换（{_side(before)}）"
    else:
        what = f"运行前 {_side(before)}；运行后 {_side(after)}"
    return f"{name}（{f['path']}）：{what}"


def verdict(findings: list[dict[str, Any]], tool: str) -> tuple[str | None, str]:
    """(error code, message) for the findings; (None, "") when there are none."""
    modified = [f for f in findings if f["status"] == "modified"]
    unconfirmed = [f for f in findings if f["status"] == "unconfirmed"]
    user = [f for f in modified if f["origin"] == "user"]
    lines = [describe(f) for f in (user + [f for f in modified if f not in user] + unconfirmed)]
    if user:
        return CODE_MODIFIED_USER, (
            f"{tool} 改写了用户原始数据，运行已停止：" + "；".join(lines)
            + "。原文件已被改动，建议从备份恢复。此后该工具一律先复制输入再运行。")
    if modified:
        return CODE_MODIFIED, (
            f"{tool} 改写了上游步骤的产物，本次运行判为失败，被改动的上游产物已作废、下次会重新运行："
            + "；".join(lines) + "。此后该工具一律先复制输入再运行。")
    if unconfirmed:
        return CODE_UNCONFIRMED, (
            f"{tool} 运行后无法确认输入是否完好，本次运行判为失败：" + "；".join(lines)
            + "。用到的上游产物在核实之前不会被复用。")
    return None, ""


# ---- staged copies (a rewritten copy means the tool rewrites inputs) ----

def copies_changed(output_root: str | os.PathLike[str], entries: Iterable[dict[str, Any]]) -> list[str]:
    """The staged copies (method copy or cow) that are no longer what was staged."""
    root = Path(output_root)
    out: list[str] = []
    for e in entries:
        if e.get("method") not in ("copy", "cow") or not isinstance(e.get("path"), str):
            continue
        p = root / e["path"]
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            out.append(e["path"])
            continue
        except OSError:
            continue
        if e.get("inode") is not None and st.st_ino != e.get("inode"):
            out.append(e["path"])
        elif "children" in e:
            from . import staging
            try:
                if staging._directory_inventory(p) != e["children"]:
                    out.append(e["path"])
            except OSError:
                continue
        elif (e.get("size"), e.get("mtime_ns")) != (st.st_size, st.st_mtime_ns):
            out.append(e["path"])
    return out


# ---- the read-only layer (switched off by default) ------------

_READONLY_LEDGER = "readonly.json"
_WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH


def _ledger(output_root: Path) -> Path:
    from topdown_agent.runtime import run_records
    return run_records.run_dir(output_root) / _READONLY_LEDGER


def _product_files(output_root: Path, paths: Iterable[str | os.PathLike[str]]) -> list[Path]:
    """Regular files of the products, inside ``output_root`` without following any link."""
    from topdown_agent.path_bounds import is_within_nofollow
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if not is_within_nofollow(output_root, p):
            continue
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode):
            for directory, _dirs, files in bounded_walk.walk(p, followlinks=False):
                out += [Path(directory) / f for f in files]
        elif stat.S_ISREG(st.st_mode):
            out.append(p)
    return out


def harden_products(output_root: str | os.PathLike[str], paths: Iterable[str | os.PathLike[str]],
                    run_id: str) -> bool:
    """Make a finished node's product files read-only. False (nothing done) under POSIX root.

    Never a file with more than one name (it may share its inode, and so its attributes,
    with the user's own data), never through a link. What was changed is written to
    ``.run/readonly.json`` with the old mode, so a rerun in the same directory can undo it.
    """
    if _is_root():
        return False
    from topdown_agent.runtime import run_records
    root = Path(output_root)
    done: dict[str, dict[str, Any]] = {}
    for f in _product_files(root, paths):
        try:
            st = os.lstat(f)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                continue
            mode = stat.S_IMODE(st.st_mode)
            os.chmod(f, mode & ~_WRITE_BITS)
        except OSError:
            continue
        done[os.path.relpath(f, root).replace(os.sep, "/")] = {"inode": st.st_ino, "mode": mode}
    run_records.write_json_atomic(_ledger(root), {"run_id": run_id, "files": done})
    return True


def release_products(output_root: str | os.PathLike[str]) -> None:
    """Before a node directory is run again: give back the write bit this layer took, only
    on the very files it took it from (same inode, still one name, not a link)."""
    import json
    from topdown_agent.runtime import run_records
    root = Path(output_root)
    ledger = _ledger(root)
    try:
        data = json.loads(ledger.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, dict) or not files:
        return
    from topdown_agent.path_bounds import is_within_nofollow
    for rel, rec in files.items():
        if not isinstance(rel, str) or not isinstance(rec, dict):
            continue
        p = root / rel
        if not is_within_nofollow(root, p):
            continue
        try:
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_ino != rec.get("inode"):
                continue
            mode = rec.get("mode") if isinstance(rec.get("mode"), int) else stat.S_IMODE(st.st_mode)
            os.chmod(p, mode | stat.S_IWUSR)
        except OSError:
            continue
    run_records.write_json_atomic(ledger, {"run_id": data.get("run_id"), "files": {}})
