"""路径分类:把一个文件路径分成记忆/工作区/域外四类。

纯同步,不解析 thread。线程隔离 = 调用方只传"当前 thread 的 workspace_root";
别的 thread 的 root 永不会被传进来,故其 .td_memory 落 OUT_OF_SCOPE。
"""
from __future__ import annotations

import enum
from pathlib import Path

from topdown_agent.path_bounds import str_within
from topdown_agent.workspace import layout


class Category(enum.Enum):
    MEMORY_GLOBAL = "memory_global"
    MEMORY_THREAD = "memory_thread"
    WORKSPACE_NONMEMORY = "workspace_nonmemory"
    OUT_OF_SCOPE = "out_of_scope"


def _resolved(p: str | Path) -> Path:
    # resolve() 折叠 `..` 和软链,防越界
    return Path(p).expanduser().resolve()


def _under(child: Path, parent: Path) -> bool:
    # Both sides are taken as given, NOT resolved again: `parent` may be `ws/.td_memory`, and if that
    # directory is itself a link to somewhere else, following it would make that place "our" memory.
    return str_within(str(parent), str(child))


def classify_path(
    path: str | Path,
    *,
    workspace_root: str | None,
    memory_root: Path,
) -> Category:
    target = _resolved(path)
    mem = memory_root.expanduser().resolve()
    if _under(target, mem):
        return Category.MEMORY_GLOBAL
    if workspace_root:
        ws = _resolved(workspace_root)
        td = ws / layout.MEMORY_DIR
        if _under(target, td):
            return Category.MEMORY_THREAD
        if _under(target, ws):
            return Category.WORKSPACE_NONMEMORY
    return Category.OUT_OF_SCOPE
