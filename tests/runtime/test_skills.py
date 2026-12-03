"""Tests for the SKILL.md manifest layer (runtime/skills.py)."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime import skills


def _write_skill(skill_dir: Path, frontmatter: str, body: str = "# Title\n\nbody\n") -> None:
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(f"---\n{frontmatter}---\n\n{body}", encoding="utf-8")


def test_parse_manifest_reads_valid_skill(tmp_path: Path) -> None:
    d = tmp_path / "toppic"
    _write_skill(
        d,
        "name: toppic\n"
        "description: Use when interpreting TopPIC identification metrics.\n"
        "allowed-tools: []\n"
        "tool: toppic\n"
        "last_updated: 2026-05-12\n",
        body="# TopPIC 知识卡\n\nmetric rules here\n",
    )

    m = skills.parse_manifest(d)

    assert m.name == "toppic"
    assert m.description == "Use when interpreting TopPIC identification metrics."
    assert m.allowed_tools == []
    assert "TopPIC 知识卡" in m.body
    assert m.body.lstrip().startswith("# TopPIC")  # frontmatter stripped from body


def test_parse_manifest_rejects_missing_frontmatter(tmp_path: Path) -> None:
    d = tmp_path / "x"
    d.mkdir()
    (d / "SKILL.md").write_text("# no frontmatter\n", encoding="utf-8")
    with pytest.raises(skills.SkillManifestError):
        skills.parse_manifest(d)


def test_parse_manifest_rejects_name_mismatch(tmp_path: Path) -> None:
    d = tmp_path / "toppic"
    _write_skill(d, "name: wrong\ndescription: d.\n")
    with pytest.raises(skills.SkillManifestError):
        skills.parse_manifest(d)


def test_parse_manifest_rejects_empty_description(tmp_path: Path) -> None:
    d = tmp_path / "toppic"
    _write_skill(d, "name: toppic\ndescription: ''\n")
    with pytest.raises(skills.SkillManifestError):
        skills.parse_manifest(d)


def test_parse_manifest_rejects_missing_name(tmp_path: Path) -> None:
    d = tmp_path / "toppic"
    _write_skill(d, "description: only desc.\n")
    with pytest.raises(skills.SkillManifestError):
        skills.parse_manifest(d)


def test_discover_scans_skill_dirs(tmp_path: Path) -> None:
    _write_skill(tmp_path / "toppic", "name: toppic\ndescription: a.\n")
    _write_skill(tmp_path / "topfd", "name: topfd\ndescription: b.\n")
    found = skills.discover(base_dir=tmp_path)
    assert set(found) == {"toppic", "topfd"}
    assert found["toppic"].description == "a."


def test_discover_skips_invalid_skill(tmp_path: Path) -> None:
    _write_skill(tmp_path / "good", "name: good\ndescription: ok.\n")
    _write_skill(tmp_path / "bad", "description: no name.\n")  # invalid
    found = skills.discover(base_dir=tmp_path)
    assert set(found) == {"good"}  # invalid silently skipped


def test_load_body_returns_body(tmp_path: Path) -> None:
    _write_skill(tmp_path / "toppic", "name: toppic\ndescription: a.\n",
                 body="# Card\n\nrules\n")
    assert "rules" in skills.load_body("toppic", base_dir=tmp_path)


def test_load_body_missing_returns_none(tmp_path: Path) -> None:
    assert skills.load_body("nope", base_dir=tmp_path) is None


def test_validate_allowed_tools_flags_unknown(tmp_path: Path) -> None:
    _write_skill(tmp_path / "ptm",
                 "name: ptm\ndescription: d.\nallowed-tools: [real_tool, ghost_tool]\n")
    m = skills.parse_manifest(tmp_path / "ptm")
    unknown = skills.validate_allowed_tools(m, known_tools={"real_tool"})
    assert unknown == ["ghost_tool"]
