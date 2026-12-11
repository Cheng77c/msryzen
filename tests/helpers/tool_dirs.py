"""Locate builtin tool directories and declarations under ``packs/``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from topdown_agent import yaml_fast

REPO_ROOT = Path(__file__).resolve().parents[2]


def _validate_name(name: str) -> None:
    if not name or name in (".", "..") or any(ch in name for ch in ("/", "\\", "*", "?", "[")):
        raise ValueError(f"Invalid tool name: {name!r}")


def tool_dir(name: str, *, repo: Path | None = None) -> Path:
    """Return the directory for ``name`` under ``packs/*/*/tools/<name>``."""
    _validate_name(name)
    root = REPO_ROOT if repo is None else Path(repo)
    packs_root = root / "packs"
    matches = sorted(p for p in packs_root.glob(f"*/*/tools/{name}") if p.is_dir()) if packs_root.is_dir() else []
    if not matches:
        raise FileNotFoundError(f"Tool directory for {name!r} not found under {packs_root}")
    if len(matches) > 1:
        joined = ", ".join(str(p) for p in matches)
        raise ValueError(f"Multiple tool directories found for {name!r}: {joined}")
    return matches[0]


def tool_decl(name: str, *, repo: Path | None = None) -> dict[str, Any] | None:
    """Return the parsed ``meta.yml`` mapping for ``name`` under ``packs/``."""
    d = tool_dir(name, repo=repo)
    meta_path = d / "meta.yml"
    if meta_path.is_file():
        return yaml_fast.safe_load(meta_path.read_text(encoding="utf-8"))
    return None
