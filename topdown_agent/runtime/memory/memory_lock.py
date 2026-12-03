"""按文件的跨进程独占锁(platform_layer.file_lock)。跨文件并发、同文件串行。

拿不到锁（超时）时抛 ``LockTimeout`` 并记一条 ERROR 日志，不再静默：它不是
``OSError``，调用方用来兜 IO 故障的 ``except OSError`` 接不住它，写入不会在
「没拿到锁」时被悄悄丢掉。
"""
from __future__ import annotations

import contextlib
import logging
from pathlib import Path

from topdown_agent.platform_layer.file_lock import LockTimeout, exclusive

_log = logging.getLogger(__name__)

__all__ = ["LockTimeout", "memory_lock"]


@contextlib.contextmanager
def memory_lock(target: str | Path):
    target = Path(target)
    locks_dir = target.parent / ".locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    try:
        with exclusive(locks_dir / f"{target.name}.lock"):
            yield
    except LockTimeout as exc:
        _log.error("memory lock not acquired for %s: %s", target, exc)
        raise
