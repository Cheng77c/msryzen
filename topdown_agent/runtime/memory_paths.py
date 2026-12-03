"""Resolve the persistent *memory root* for user-scoped long-lived memory.

Single source of truth for where long-lived user memory files live. Skill
cards are not among them: they ship with the package and are read-only at
runtime.

Resolution:
  * ``STUDIO_MEMORY_DIR`` if set -> that directory.
  * else ``studio_state_dir() / "memory" / "user"``.
"""
from __future__ import annotations

import os
from pathlib import Path

from topdown_agent.config import settings


def memory_root() -> Path:
    """Return the persistent user memory root directory (not created here)."""
    explicit = os.environ.get("STUDIO_MEMORY_DIR")
    if explicit:
        return Path(explicit)
    return settings.studio_state_dir() / "memory" / "user"


def user_memory_base() -> tuple[Path | None, tuple[str, ...]]:
    """Return ``(base_dir, segments_to_root)`` for validating ``memory_root()``."""
    root = memory_root()
    state_base = settings.studio_state_dir()
    if root == state_base / "memory" / "user":
        return state_base, ("memory", "user")
    if root.parent == root:
        return None, ()
    return root.parent, (root.name,)


__all__ = [
    "memory_root",
    "user_memory_base",
]
