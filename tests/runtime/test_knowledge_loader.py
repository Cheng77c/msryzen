"""Tests for ``runtime/knowledge_loader.py``.

The loader is the single backend behind both knowledge consumers:
- Main agent's ``load_skill`` tool
- Param-suggester subagent's pre-injection step

It is now a thin compatibility layer over the skills store (cards live as
``skills/<name>/SKILL.md``); discovery and caching are covered by the skills
tests. What stays here is the loader's own contract: missing-card → None,
read failure → None, and the production cards being reachable.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime import knowledge_loader as kl


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    kl.reset_cache_for_tests()
    yield
    kl.reset_cache_for_tests()


def test_missing_card_returns_none(tmp_path: Path) -> None:
    assert kl.load_card("nonexistent", base_dir=tmp_path) is None


def test_oserror_during_read_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = tmp_path / "toppic.md"
    card.write_text("body", encoding="utf-8")

    def boom(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise OSError("simulated read failure")

    monkeypatch.setattr(Path, "read_text", boom)
    assert kl.load_card("toppic", base_dir=tmp_path) is None


# ── list_card_index ─────────────────────────────────────────────────────────

def test_list_card_index_empty_dir_returns_empty(tmp_path: Path) -> None:
    assert kl.list_card_index(base_dir=tmp_path) == []


def test_list_card_index_real_cards_reachable() -> None:
    """Smoke: production cards on disk are listed."""
    out = kl.list_card_index()
    tools = {t for t, _ in out}
    assert {"tool:toppic", "tool:topfd", "flashdeconv", "mspathfindert"} <= tools
    assert all(headline.strip() for _, headline in out)
