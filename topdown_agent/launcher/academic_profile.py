"""Local academic profile validation and 0o600 atomic persistence."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from topdown_agent.common.atomic import StateFileWriteError, write_json_atomic
from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.launcher.paths import LauncherError

ACADEMIC_PROFILE_FILENAME = "academic-profile.json"
ACADEMIC_PROFILE_SCHEMA = 1

_MAX_NAME_LEN = 100
_MAX_EMAIL_LEN = 254
_MAX_INSTITUTION_LEN = 200
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_EMAIL_RE = re.compile(
    r"^[^\s@<>()\[\]\\,;:\"]{1,64}@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
)


@dataclass(frozen=True)
class AcademicProfile:
    """User-supplied academic registration identity (never stores secrets or tokens)."""

    first_name: str
    last_name: str
    email: str
    institution: str


def academic_profile_path(state_dir: Path) -> Path:
    """Return the path to ``academic-profile.json`` inside ``state_dir``."""
    return state_dir / ACADEMIC_PROFILE_FILENAME


def _validate_text_field(value: object, field_name: str, *, max_len: int) -> str:
    if not isinstance(value, str):
        raise LauncherError(f"academic profile '{field_name}' must be a string")
    if _CTRL_CHAR_RE.search(value):
        raise LauncherError(f"academic profile '{field_name}' must not contain control characters")
    cleaned = value.strip()
    if not cleaned:
        raise LauncherError(f"academic profile '{field_name}' is required")
    if len(cleaned) > max_len:
        raise LauncherError(f"academic profile '{field_name}' exceeds maximum length ({max_len})")
    return cleaned


def validate_academic_profile(profile: AcademicProfile) -> AcademicProfile:
    """Validate and return a normalized ``AcademicProfile`` with stripped fields."""
    first_name = _validate_text_field(profile.first_name, "first_name", max_len=_MAX_NAME_LEN)
    last_name = _validate_text_field(profile.last_name, "last_name", max_len=_MAX_NAME_LEN)
    email = _validate_text_field(profile.email, "email", max_len=_MAX_EMAIL_LEN)
    institution = _validate_text_field(profile.institution, "institution", max_len=_MAX_INSTITUTION_LEN)
    if not _EMAIL_RE.fullmatch(email):
        raise LauncherError("academic profile 'email' must be a valid email address")
    return AcademicProfile(
        first_name=first_name,
        last_name=last_name,
        email=email,
        institution=institution,
    )


def save_academic_profile(state_dir: Path, profile: AcademicProfile) -> Path:
    """Validate and atomically persist ``profile`` to ``state_dir/academic-profile.json`` (mode 0o600)."""
    normalized = validate_academic_profile(profile)
    target = academic_profile_path(state_dir)
    payload = {
        "schema": ACADEMIC_PROFILE_SCHEMA,
        "first_name": normalized.first_name,
        "last_name": normalized.last_name,
        "email": normalized.email,
        "institution": normalized.institution,
    }
    try:
        write_json_atomic(target, payload)
        os.chmod(target, 0o600)
    except (StateFileWriteError, OSError) as exc:
        raise LauncherError(f"failed to save academic profile to {target}: {exc}") from exc
    return target


def load_academic_profile(state_dir: Path) -> AcademicProfile | None:
    """Load and validate ``academic-profile.json``, returning ``None`` if absent."""
    target = academic_profile_path(state_dir)
    try:
        raw = read_json(target, missing_ok=True, expected_type=dict)
    except StateFileCorrupt as exc:
        raise LauncherError(f"corrupt academic profile {target}: {exc.detail}") from exc
    if raw is None:
        return None
    schema = raw.get("schema")
    if isinstance(schema, bool) or schema != ACADEMIC_PROFILE_SCHEMA:
        raise LauncherError(f"unsupported academic profile schema {schema!r} in {target}")
    profile = AcademicProfile(
        first_name=raw.get("first_name"),
        last_name=raw.get("last_name"),
        email=raw.get("email"),
        institution=raw.get("institution"),
    )
    return validate_academic_profile(profile)
