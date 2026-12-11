"""Tests verifying missing_path_hint emits POSIX '/' separators across platforms."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.workspace import _closest_in_same_dir, missing_path_hint


def test_missing_path_hint_uses_posix_separators(tmp_path: Path) -> None:
    """Relative hints in missing_path_hint and _closest_in_same_dir must always use '/'."""
    ws = tmp_path / "ws"
    (ws / "数据" / "nested").mkdir(parents=True)
    (ws / "数据" / "s1.mzML").write_text("x", encoding="utf-8")
    (ws / "数据" / "nested" / "s1.mzML").write_text("y", encoding="utf-8")
    (ws / "数据" / "nested" / "sample_a1.mzML").write_text("z", encoding="utf-8")

    hint = missing_path_hint(ws, str(ws / "elsewhere" / "s1.mzML"))
    assert "数据/" in hint
    assert "same-named files: 数据/s1.mzML, 数据/nested/s1.mzML" in hint
    assert "\\" not in hint.split("same-named files:", 1)[1]

    close = _closest_in_same_dir(ws, "数据/nested/sample_a2.mzML")
    assert "closest existing files in 数据/nested/:" in close
    assert "sample_a1.mzML" in close
    assert "\\" not in close
