"""Fail-soft binary lookup inside imported offline tool packs under ``tools_root``."""
from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from topdown_agent.launcher import tools_root

logger = logging.getLogger(__name__)
_MAX_SCAN_DEPTH = 4


def _safe_real_dir(path: Path) -> bool:
    """Return True when ``path`` is an accessible, non-symlink directory; log and fail soft on OSError."""
    try:
        return not path.is_symlink() and path.is_dir()
    except OSError as exc:
        logger.warning("skipping unreadable offline pack directory %s: %s", path, exc)
        return False


def _safe_real_file(path: Path) -> bool:
    """Return True when ``path`` is an accessible, non-symlink regular file; log and fail soft on OSError."""
    try:
        return not path.is_symlink() and path.is_file()
    except OSError as exc:
        logger.warning("skipping unreadable offline pack file %s: %s", path, exc)
        return False


def _iter_pack_files(base: Path, max_depth: int = _MAX_SCAN_DEPTH) -> Iterable[Path]:
    if not _safe_real_dir(base):
        return
    base_depth = len(base.parts)

    def _on_walk_error(exc: OSError) -> None:
        logger.warning("skipping unreadable offline pack path %s: %s", exc.filename or base, exc)

    for dirpath, dirnames, filenames in os.walk(base, onerror=_on_walk_error):
        cur = Path(dirpath)
        depth = len(cur.parts) - base_depth
        if depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = sorted(d for d in dirnames if _safe_real_dir(cur / d))
        for name in sorted(filenames):
            full = cur / name
            if _safe_real_file(full):
                yield full


def _find_in_pack_dir(pack_dir: Path, wanted: list[str]) -> Path | None:
    if not _safe_real_dir(pack_dir):
        return None
    for sub in ("payload", "env"):
        hits: list[tuple[int, int, Path]] = []
        for path in _iter_pack_files(pack_dir / sub):
            low = path.name.lower()
            if low in wanted:
                hits.append((0 if os.access(path, os.X_OK) else 1, wanted.index(low), path))
        if hits:
            hits.sort(key=lambda item: (item[0], item[1], str(item[2])))
            return hits[0][2]
    return None


def find_installed_pack_binary(
    suite_id: str,
    version: str,
    filenames: Sequence[str],
    *,
    tools_roots: Sequence[Path] | None = None,
) -> Path | None:
    """Locate a regular binary matching ``filenames`` inside ``<tools_root>/<suite_id>/<version>/``."""
    if not suite_id or not version or not filenames:
        return None
    wanted = [f.lower() for f in filenames if f]
    roots = tuple(tools_roots) if tools_roots is not None else tools_root.candidate_tools_roots()
    for root in roots:
        found = _find_in_pack_dir(root / suite_id / version, wanted)
        if found is not None:
            return found
    return None


def find_spec_binary(spec: Any, is_startable_fn: Any) -> tuple[str, str] | None:
    """Return ``(binary_path, suite_version)`` from an imported offline pack for ``spec``, or None."""
    pack = getattr(spec, "pack", None)
    if pack is None:
        return None
    under = getattr(spec, "binary_under", None)
    base_name = getattr(spec, "binary_program", None) or (
        os.path.basename(under[1]) if under else os.path.basename(spec.default_binary)
    )
    if not base_name:
        return None
    cands = (base_name, f"{base_name}.exe") if not base_name.lower().endswith(".exe") else (base_name, base_name[:-4])
    found = find_installed_pack_binary(pack.suite_id, pack.suite_version, cands)
    if found is None or not is_startable_fn(str(found)):
        return None
    return str(found), pack.suite_version
