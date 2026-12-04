"""Unit and boundary tests for local academic profile persistence."""
from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from topdown_agent.launcher.academic_profile import (
    ACADEMIC_PROFILE_FILENAME,
    AcademicProfile,
    academic_profile_path,
    load_academic_profile,
    save_academic_profile,
    validate_academic_profile,
)
from topdown_agent.launcher.paths import LauncherError


def test_missing_academic_profile_returns_none(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    assert load_academic_profile(state_dir) is None


def test_save_and_load_academic_profile_roundtrips_with_0600_mode(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    profile = AcademicProfile(
        first_name="Ada",
        last_name="Lovelace",
        email="ada.lovelace@example.org",
        institution="Analytical Engine Institute",
    )
    saved_path = save_academic_profile(state_dir, profile)
    assert saved_path == academic_profile_path(state_dir)
    assert saved_path.name == ACADEMIC_PROFILE_FILENAME
    assert stat.S_IMODE(saved_path.stat().st_mode) == 0o600

    raw = json.loads(saved_path.read_text(encoding="utf-8"))
    assert raw == {
        "schema": 1,
        "first_name": "Ada",
        "last_name": "Lovelace",
        "email": "ada.lovelace@example.org",
        "institution": "Analytical Engine Institute",
    }

    loaded = load_academic_profile(state_dir)
    assert loaded == profile


def test_save_academic_profile_strips_surrounding_whitespace(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    profile = AcademicProfile(
        first_name="  Ada  ",
        last_name="  Lovelace ",
        email=" ada@example.org ",
        institution="  State University ",
    )
    save_academic_profile(state_dir, profile)
    loaded = load_academic_profile(state_dir)
    assert loaded == AcademicProfile(
        first_name="Ada",
        last_name="Lovelace",
        email="ada@example.org",
        institution="State University",
    )


@pytest.mark.parametrize(
    ("kwargs", "error_substr"),
    [
        ({"first_name": "", "last_name": "L", "email": "a@example.org", "institution": "Uni"}, "first_name"),
        ({"first_name": "A", "last_name": "   ", "email": "a@example.org", "institution": "Uni"}, "last_name"),
        ({"first_name": "A", "last_name": "L", "email": "", "institution": "Uni"}, "email"),
        ({"first_name": "A", "last_name": "L", "email": "a@example.org", "institution": ""}, "institution"),
        ({"first_name": "A\nB", "last_name": "L", "email": "a@example.org", "institution": "Uni"}, "control"),
        ({"first_name": "A", "last_name": "L\x00", "email": "a@example.org", "institution": "Uni"}, "control"),
        ({"first_name": "A", "last_name": "L", "email": "a@example.org", "institution": "Uni\r\nX"}, "control"),
        ({"first_name": "A" * 101, "last_name": "L", "email": "a@example.org", "institution": "Uni"}, "length"),
        ({"first_name": "A", "last_name": "L", "email": "a@example.org", "institution": "U" * 201}, "length"),
        ({"first_name": "A", "last_name": "L", "email": "not-an-email", "institution": "Uni"}, "email"),
        ({"first_name": "A", "last_name": "L", "email": "ada@localhost", "institution": "Uni"}, "email"),
        ({"first_name": "A", "last_name": "L", "email": "ada lovelace@example.org", "institution": "Uni"}, "email"),
        ({"first_name": "A", "last_name": "L", "email": "@example.org", "institution": "Uni"}, "email"),
    ],
)
def test_invalid_academic_profile_rejected(kwargs: dict[str, str], error_substr: str) -> None:
    profile = AcademicProfile(**kwargs)
    with pytest.raises(LauncherError, match=error_substr):
        validate_academic_profile(profile)


@pytest.mark.parametrize(
    "corrupt_content",
    [
        "{not-json",
        "[]",
        json.dumps({"schema": 2, "first_name": "A", "last_name": "B", "email": "a@example.org", "institution": "U"}),
        json.dumps({"schema": 1, "first_name": "A", "last_name": "B", "email": "bad-email", "institution": "U"}),
        json.dumps({"schema": 1, "first_name": "A"}),
    ],
)
def test_corrupt_academic_profile_file_raises_launcher_error(tmp_path: Path, corrupt_content: str) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    academic_profile_path(state_dir).write_text(corrupt_content, encoding="utf-8")
    with pytest.raises(LauncherError):
        load_academic_profile(state_dir)
