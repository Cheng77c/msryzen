"""Tests for topdown_agent.common.jsonio."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.common.jsonio import StateFileCorrupt, dumps, read_json


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b'{"truncated": ',
        b"",
        b"   \n",
        b"\xff\xfe\xfd",
    ],
)
def test_read_json_corrupt_raises_StateFileCorrupt(tmp_path: Path, raw_bytes: bytes) -> None:
    target = tmp_path / "corrupt.json"
    target.write_bytes(raw_bytes)

    with pytest.raises(StateFileCorrupt) as exc_info:
        read_json(target)

    assert exc_info.value.code == "STATE_FILE_CORRUPT"


def test_read_json_unreadable_directory_raises_StateFileCorrupt(tmp_path: Path) -> None:
    target = tmp_path / "subdir"
    target.mkdir()

    with pytest.raises(StateFileCorrupt) as exc_info:
        read_json(target)

    assert exc_info.value.code == "STATE_FILE_CORRUPT"


def test_read_json_missing_ok_behavior(tmp_path: Path) -> None:
    missing = tmp_path / "absent.json"
    assert read_json(missing, missing_ok=True) is None
    with pytest.raises(FileNotFoundError):
        read_json(missing, missing_ok=False)


def test_read_json_unexpected_type_raises_StateFileCorrupt(tmp_path: Path) -> None:
    target = tmp_path / "list.json"
    target.write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(StateFileCorrupt) as exc_info:
        read_json(target, expected_type=dict, base_dir=tmp_path)

    assert exc_info.value.code == "STATE_FILE_CORRUPT"
    assert exc_info.value.path.name == "list.json"
    assert exc_info.value.detail
    assert "list.json" in str(exc_info.value)
    assert str(tmp_path) not in str(exc_info.value)

    other_base = tmp_path / "other_root"
    other_base.mkdir()
    with pytest.raises(StateFileCorrupt) as outside_exc:
        read_json(target, expected_type=dict, base_dir=other_base)
    assert str(outside_exc.value.path) == "list.json"


def test_dumps_defaults_ensure_ascii_false() -> None:
    text = dumps({"msg": "café-αβγ-µ"})
    assert "café-αβγ-µ" in text
    assert "\\u" not in text
