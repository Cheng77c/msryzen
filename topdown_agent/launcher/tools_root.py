"""Where imported tool packs live: the ordered lookup roots and the one writable import root.

Precedence (one rule for lookup and import, never both locations at once):

* ``STUDIO_TOOLS_ROOT`` set (the Windows desktop sets it to its private ``<ProgramData>\\Topdown-<sid>\\tools``):
  it is the only pack root. It replaces ``$MSRYZEN_DATA_DIR/tools`` and ``$STUDIO_STATE_DIR/tools`` for lookup,
  an import goes there or fails (no fallback into the generation's state dir), and a different explicit import
  root is refused. Set but unusable (relative, a symlink or junction, not a directory, overlapping the workspace):
  refused, so lookup finds no packs and an import fails.
* Unset (Linux installs): ``$MSRYZEN_DATA_DIR/tools`` then ``$STUDIO_STATE_DIR/tools`` for lookup; an import
  prefers the requested root and falls back to ``<state_dir>/tools`` when that one is read-only.

Explicit roots passed by a caller are searched first only when the setting is unset. ``pack_roots`` is the one
resolver; ``LauncherPaths.tools_dir``, config_gen, the launcher doctor and the restricted-import views go through it.
No migration of an old ``state.N\\tools``: installs predating the setting are reinstalled, not migrated.
"""
from __future__ import annotations

import logging
import tempfile
from collections.abc import Sequence
from pathlib import Path

from topdown_agent import path_bounds
from topdown_agent.config import settings

logger = logging.getLogger(__name__)


class ToolsRootError(RuntimeError):
    """Raised when no usable tools root is available for an import."""


def _probe_writable_dir(target: Path) -> bool:
    try:
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target, prefix=".write-probe-", delete=True):
            pass
    except OSError:
        return False
    return True


def resolve_writable_tools_root(preferred: Path, fallback: Path | None = None) -> Path:
    """Return ``preferred`` when writable, else fall back to ``fallback`` (user state dir)."""
    if _probe_writable_dir(preferred):
        return preferred
    if fallback is not None and _probe_writable_dir(fallback):
        return fallback
    raise ToolsRootError(f"no writable tools root available (tried {preferred} and {fallback})")


def _unusable_reason(root: Path) -> str | None:
    if not root.is_absolute():
        return "is not an absolute path"
    if path_bounds.is_link_or_junction(root):
        return "is a symlink or junction"
    if root.exists() and not root.is_dir():
        return "is not a directory"
    workspace = settings.studio_workspace()
    if path_bounds.is_within(workspace, root) or path_bounds.is_within(root, workspace):
        return "overlaps the workspace, where sandboxed commands may write"
    return None


def configured_tools_root() -> Path | None:
    """``STUDIO_TOOLS_ROOT`` when set and usable, None when unset; raises ``ToolsRootError`` when unusable."""
    root = settings.studio_tools_root_env()
    if root is None:
        return None
    if (why := _unusable_reason(root)) is not None:
        raise ToolsRootError(f"STUDIO_TOOLS_ROOT={root} {why}; refusing to use it")
    return root


def _dedupe(paths: Sequence[Path]) -> tuple[Path, ...]:
    return tuple(dict.fromkeys(paths))


def pack_roots(data_dir: Path | None, state_dir: Path | None, extra: Sequence[Path] = ()) -> tuple[Path, ...]:
    """The one precedence rule for pack lookup (see the module docstring).

    ``STUDIO_TOOLS_ROOT`` set: that root alone (``extra`` ignored), or none when it is unusable.
    Unset: ``extra``, then ``<data_dir>/tools``, then ``<state_dir>/tools``.
    """
    try:
        configured = configured_tools_root()
    except ToolsRootError as exc:
        logger.warning("%s", exc)
        return ()
    if configured is not None:
        return (configured,)
    raw = [*extra, *(d / "tools" for d in (data_dir, state_dir) if d is not None)]
    return _dedupe(raw)


def candidate_tools_roots(extra: Sequence[Path] = ()) -> tuple[Path, ...]:
    """``pack_roots`` for this process's ``MSRYZEN_DATA_DIR`` and ``STUDIO_STATE_DIR``."""
    data_raw = (settings.env_var("MSRYZEN_DATA_DIR") or "").strip()
    state_raw = (settings.env_var("STUDIO_STATE_DIR") or "").strip()
    return pack_roots(Path(data_raw) if data_raw else None, Path(state_raw) if state_raw else None, extra)


def primary_tools_dir(data_dir: Path) -> Path:
    """Where a launcher layout writes tools: ``STUDIO_TOOLS_ROOT`` when set (raises if unusable), else data dir."""
    return configured_tools_root() or data_dir / "tools"


def _is_safe_child_root(configured: Path, requested: Path) -> bool:
    if not requested.is_absolute() or ".." in requested.parts:
        return False
    if path_bounds.is_link_or_junction(requested):
        return False
    if requested.exists() and not requested.is_dir():
        return False
    return path_bounds.is_within_nofollow(configured, requested)


def import_root(requested: Path | None, fallback: Path | None, *, allow_child: bool = False) -> Path:
    """The one writable root an import commits into (see the module docstring)."""
    configured = configured_tools_root()
    if configured is None:
        if requested is None:
            if fallback is None:
                raise ToolsRootError("no tools root given")
            return resolve_writable_tools_root(fallback)
        return resolve_writable_tools_root(requested, fallback)
    if requested is not None and path_bounds.path_key(requested) != path_bounds.path_key(configured):
        if allow_child and _is_safe_child_root(configured, requested):
            return resolve_writable_tools_root(requested)
        raise ToolsRootError(f"tools root {requested} conflicts with STUDIO_TOOLS_ROOT={configured}")
    return resolve_writable_tools_root(configured)
