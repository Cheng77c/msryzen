"""Invariant tests ensuring CLAUDE.md budgets, entry maps, and ci/core-paths.txt never rot."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT_CLAUDE_MAX_LINES = 200
ROOT_CLAUDE_MAX_BYTES = 16_384
SUBDIR_CLAUDE_MAX_LINES = 80
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_SKIP_PARTS = frozenset({".git", "node_modules", ".next", ".venv", "__pycache__"})


def _iter_subdir_claudes(root: Path) -> list[Path]:
    found: list[Path] = []
    for path in sorted(root.rglob("CLAUDE.md")):
        rel = path.relative_to(root)
        if len(rel.parts) == 1 or any(p in _SKIP_PARTS for p in rel.parts):
            continue
        found.append(path)
    return found


def check_doc_budgets(root: Path) -> list[str]:
    """Verify root and subdirectory CLAUDE.md files stay within context size budgets."""
    errors: list[str] = []
    root_doc = root / "CLAUDE.md"
    if not root_doc.is_file():
        return ["missing root CLAUDE.md"]
    text = root_doc.read_text(encoding="utf-8")
    lines = text.splitlines()
    size = len(text.encode("utf-8"))
    if len(lines) > ROOT_CLAUDE_MAX_LINES or size > ROOT_CLAUDE_MAX_BYTES:
        errors.append(f"CLAUDE.md exceeds budget: {len(lines)} lines, {size} bytes")
    for sub in _iter_subdir_claudes(root):
        sub_lines = sub.read_text(encoding="utf-8").splitlines()
        if len(sub_lines) > SUBDIR_CLAUDE_MAX_LINES:
            errors.append(f"{sub.relative_to(root)} exceeds {SUBDIR_CLAUDE_MAX_LINES} lines ({len(sub_lines)})")
    return errors


def check_core_paths(core_file: Path, root: Path) -> list[str]:
    """Verify every path or glob in ci/core-paths.txt resolves to at least one file."""
    errors: list[str] = []
    for lineno, raw in enumerate(core_file.read_text(encoding="utf-8").splitlines(), 1):
        entry = raw.strip()
        if not entry or entry.startswith("#"):
            continue
        if any(ch in entry for ch in "*?[]"):
            if not any(root.glob(entry)):
                errors.append(f"{core_file.name}:{lineno} glob matched 0 files: {entry}")
        elif not (root / entry).exists():
            errors.append(f"{core_file.name}:{lineno} path does not exist: {entry}")
    return errors


_PAREN_GROUP_RE = re.compile(r"`([^`]+/)`\s*\(([^)]+)\)")


def _extract_map_tokens(doc_text: str) -> list[str]:
    in_map = False
    tokens: list[str] = []
    for line in doc_text.splitlines():
        if line.startswith("## Key ") and "Map" in line:
            in_map = True
            continue
        if in_map and line.startswith("## "):
            break
        if not (in_map and line.lstrip().startswith("- ")):
            continue
        head = line.split("—", 1)[0]
        for dir_tok, inner in _PAREN_GROUP_RE.findall(head):
            tokens.append(dir_tok)
            tokens.extend(f"{dir_tok}{child}" for child in _BACKTICK_RE.findall(inner))
        stripped = _PAREN_GROUP_RE.sub("", head)
        tokens.extend(_BACKTICK_RE.findall(stripped))
    return tokens


def _token_exists(token: str, base_dir: Path, root: Path) -> bool:
    cleaned = token.strip()
    if any(ch in cleaned for ch in "*?[]"):
        return any(base_dir.glob(cleaned)) or any(root.glob(cleaned))
    if (base_dir / cleaned).exists() or (root / cleaned).exists():
        return True
    return any((base_dir / p).exists() for p in (f"{cleaned}.py",))


def check_subdir_entry_maps(root: Path) -> list[str]:
    """Verify every file/dir listed in subdirectory CLAUDE.md Key Maps exists on disk."""
    errors: list[str] = []
    for sub in _iter_subdir_claudes(root):
        base_dir = sub.parent
        rel_doc = sub.relative_to(root)
        for token in _extract_map_tokens(sub.read_text(encoding="utf-8")):
            if " " in token or token.startswith(("scripts/", "ci/")):
                continue
            if not _token_exists(token, base_dir, root):
                errors.append(f"{rel_doc}: map entry not found: {token}")
    return errors


def test_claude_docs_stay_within_size_budgets() -> None:
    """Root CLAUDE.md stays under 200 lines / 16KB and subdir CLAUDE.md files stay under 80 lines."""
    assert check_doc_budgets(REPO_ROOT) == []


def test_core_paths_entries_resolve_to_existing_files() -> None:
    """Every literal path and glob in ci/core-paths.txt must match existing repository files."""
    assert check_core_paths(REPO_ROOT / "ci" / "core-paths.txt", REPO_ROOT) == []


def test_subdir_claude_entry_maps_have_no_dead_paths() -> None:
    """Every file/dir listed in subdirectory CLAUDE.md entry maps must exist on disk."""
    assert check_subdir_entry_maps(REPO_ROOT) == []


def test_the_criterion_flags_stale_paths_and_oversized_docs(tmp_path: Path) -> None:
    """Prove the freshness checks fail on missing paths, dead globs, and oversized docs (T-5)."""
    (tmp_path / "CLAUDE.md").write_text("x\n" * (ROOT_CLAUDE_MAX_LINES + 5), encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "CLAUDE.md").write_text(
        "# Pkg\n\n## Key File Map\n- `missing_mod.py` — gone\n\n## Rules\n- ok\n",
        encoding="utf-8",
    )
    core = tmp_path / "core-paths.txt"
    core.write_text("pkg/does_not_exist.py\npkg/no_match_*.py\n", encoding="utf-8")

    assert len(check_doc_budgets(tmp_path)) == 1
    assert len(check_core_paths(core, tmp_path)) == 2
    assert len(check_subdir_entry_maps(tmp_path)) == 1
