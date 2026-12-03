import pytest
from topdown_agent.agent.tools.file_ops import _apply_edit


def test_replace_unique(tmp_path):
    f = tmp_path / "f.md"
    f.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    _apply_edit(f, "beta", "BETA")
    assert f.read_text() == "alpha\nBETA\ngamma\n"


def test_ambiguous_match_raises(tmp_path):
    f = tmp_path / "f.md"
    f.write_text("x\nx\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not unique"):
        _apply_edit(f, "x", "y")


def test_missing_match_raises(tmp_path):
    f = tmp_path / "f.md"
    f.write_text("hello\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not found"):
        _apply_edit(f, "nope", "y")
