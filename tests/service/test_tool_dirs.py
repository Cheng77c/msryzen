"""Unit tests for tests.helpers.tool_dirs path and declaration helpers."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.tool_dirs import tool_decl, tool_dir


def _make_pack_tool(root: Path, suite: str, version: str, name: str) -> Path:
    d = root / "packs" / suite / version / "tools" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_tool_dir_resolves_packs_directory(tmp_path: Path) -> None:
    expected = _make_pack_tool(tmp_path, "toppic-suite", "1.8.1", "toppic")
    assert tool_dir("toppic", repo=tmp_path) == expected


def test_tool_dir_missing_raises_with_name(tmp_path: Path) -> None:
    _make_pack_tool(tmp_path, "sage", "0.14.7", "sage")
    with pytest.raises(FileNotFoundError, match="ghost-tool"):
        tool_dir("ghost-tool", repo=tmp_path)


def test_tool_dir_duplicate_across_packs_raises_with_name(tmp_path: Path) -> None:
    _make_pack_tool(tmp_path, "toppic-suite", "1.8.1", "toppic")
    _make_pack_tool(tmp_path, "toppic-suite", "2.0.0", "toppic")
    with pytest.raises(ValueError, match="toppic"):
        tool_dir("toppic", repo=tmp_path)


@pytest.mark.parametrize("bad_name", ["", "a/b", "a\\b", ".", ".."])
def test_tool_dir_rejects_invalid_tool_name(tmp_path: Path, bad_name: str) -> None:
    with pytest.raises(ValueError):
        tool_dir(bad_name, repo=tmp_path)


def test_tool_decl_reads_meta_yml_when_present(tmp_path: Path) -> None:
    d = _make_pack_tool(tmp_path, "demo-suite", "1.0", "demo")
    (d / "meta.yml").write_text("id: demo\n", encoding="utf-8")
    assert tool_decl("demo", repo=tmp_path) == {"id": "demo"}


def test_tool_decl_returns_none_when_meta_yml_absent(tmp_path: Path) -> None:
    _make_pack_tool(tmp_path, "demo-suite", "1.0", "demo")
    assert tool_decl("demo", repo=tmp_path) is None


def test_helpers_default_to_repo_checkout_for_builtin_tools() -> None:
    sage_dir = tool_dir("sage")
    assert sage_dir.is_dir() and (sage_dir / "meta.yml").is_file()
    msf_dir = tool_dir("msfragger-closed")
    assert (msf_dir / "scripts" / "run.py").is_file()
    decl = tool_decl("decoy-database")
    assert decl is not None and decl["id"] == "decoy-database"
