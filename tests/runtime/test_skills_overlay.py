"""Skill discovery reads the shipped seed dir; an explicit base_dir is the only dir read."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime import skills


def _write_skill(skill_dir: Path, name: str, description: str, body: str) -> None:
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\nallowed-tools: []\n"
        f"tool: {name}\nlast_updated: 2026-06-10\n---\n\n{body}",
        encoding="utf-8",
    )


@pytest.fixture(autouse=True)
def _reset() -> None:
    skills.reset_cache_for_tests()
    yield
    skills.reset_cache_for_tests()


def test_seed_only_skill_is_discovered(monkeypatch, tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    overlay = tmp_path / "overlay"
    _write_skill(seed / "topfd", "topfd", "seed topfd.", "# seed body\n")
    monkeypatch.setattr(skills, "_DEFAULT_DIR", seed)
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(tmp_path / "m"))  # overlay empty

    found = skills.discover()
    assert "topfd" in found
    assert "seed body" in found["topfd"].body


def test_explicit_base_dir_is_single_dir(monkeypatch, tmp_path: Path) -> None:
    # When base_dir is passed explicitly, no overlay merge happens.
    seed = tmp_path / "seed"
    _write_skill(seed / "topfd", "topfd", "seed.", "# seed\n")
    overlay = tmp_path / "m" / "skills"
    _write_skill(overlay / "topfd", "topfd", "overlay.", "# overlay\n")
    monkeypatch.setattr(skills, "_DEFAULT_DIR", tmp_path / "unused")
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(tmp_path / "m"))

    found = skills.discover(base_dir=seed)
    assert found["topfd"].description == "seed."  # overlay NOT merged
