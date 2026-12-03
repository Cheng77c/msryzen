"""Ensure shipped user-facing assets consistently use 「自上而下」 instead of 「(自)顶向下」."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime.skills import discover, load_body, reset_cache_for_tests

ROOT = Path(__file__).resolve().parents[2]
_DISALLOWED = "顶向下"

_SCAN_ROOTS = (
    ROOT / "topdown_agent",
    ROOT / "agent-chat-ui" / "src",
    ROOT / "docs" / "reviewer-guide",
)
_SUFFIXES = {".py", ".md", ".ts", ".tsx"}


def _iter_asset_files() -> list[Path]:
    files: list[Path] = []
    for base in _SCAN_ROOTS:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in _SUFFIXES and "node_modules" not in path.parts:
                files.append(path)
    return files


def find_disallowed_topdown_terms(text: str) -> list[tuple[int, str]]:
    """Return 1-based (line_no, line_text) pairs where 「(自)顶向下」 appears."""
    hits: list[tuple[int, str]] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        if _DISALLOWED in line:
            hits.append((idx, line.strip()))
    return hits


def test_shipped_assets_use_consistent_topdown_terminology() -> None:
    files = _iter_asset_files()
    assert len(files) >= 50
    violations: list[str] = []
    for path in files:
        hits = find_disallowed_topdown_terms(path.read_text(encoding="utf-8", errors="replace"))
        for line_no, snippet in hits:
            violations.append(f"{path.relative_to(ROOT)}:{line_no}: {snippet}")
    assert violations == [], "\n".join(violations)


def test_autosearch_skill_loads_and_preserves_topdown_wording(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(tmp_path / "memory"))
    reset_cache_for_tests()
    try:
        body = load_body("autosearch") or ""
        assert "自上而下蛋白质组数据" in body
        assert _DISALLOWED not in body
        catalog = discover()
        assert "autosearch" in catalog
    finally:
        reset_cache_for_tests()


def test_terminology_checker_catches_both_variants() -> None:
    assert find_disallowed_topdown_terms("自顶向下和顶向下都会被检出") == [(1, "自顶向下和顶向下都会被检出")]
    assert find_disallowed_topdown_terms("自上而下与自下而上蛋白质组学") == []
