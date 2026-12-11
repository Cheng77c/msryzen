"""Schema version invariant: any change to schema.sql must bump SCHEMA_VERSION."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from topdown_agent.db.bootstrap import SCHEMA_PATH, SCHEMA_VERSION

#: Recorded {SCHEMA_VERSION: sha256(schema.sql)} history; bump SCHEMA_VERSION on every DDL change.
SCHEMA_HASHES: dict[int, str] = {
    1: "712a73618142010eafefc51da13fb763632cb1b37adc42ea27d997f52f006447",
    2: "298c327aabdf73d4ef5dec45883f516d453f417b275899157a253ce97445a241",
}


def check_schema_version(
    schema_version: int,
    schema_bytes: bytes,
    recorded: dict[int, str] = SCHEMA_HASHES,
) -> None:
    """Assert schema_version matches the recorded digest of schema.sql."""
    if len(set(recorded.values())) != len(recorded):
        raise AssertionError("SCHEMA_HASHES contains duplicate digests across versions")
    if schema_version not in recorded:
        digest = hashlib.sha256(schema_bytes).hexdigest()
        raise AssertionError(
            f"SCHEMA_VERSION={schema_version} is not recorded in SCHEMA_HASHES; "
            f"record {schema_version}: {digest!r}"
        )
    actual_digest = hashlib.sha256(schema_bytes).hexdigest()
    if actual_digest != recorded[schema_version]:
        raise AssertionError(
            f"schema.sql changed without bumping SCHEMA_VERSION (still {schema_version}): "
            f"bump SCHEMA_VERSION and record the new sha256 {actual_digest!r}"
        )


def test_schema_version_matches_recorded_hash() -> None:
    check_schema_version(SCHEMA_VERSION, Path(SCHEMA_PATH).read_bytes())


def test_schema_version_fails_when_sql_changes_without_bump() -> None:
    mutated = Path(SCHEMA_PATH).read_bytes() + b"\nCREATE TABLE rogue (id INT) STRICT;\n"
    with pytest.raises(AssertionError, match="bump SCHEMA_VERSION"):
        check_schema_version(SCHEMA_VERSION, mutated)


def test_schema_version_fails_when_version_unrecorded_or_duplicate() -> None:
    schema_bytes = Path(SCHEMA_PATH).read_bytes()
    with pytest.raises(AssertionError, match="not recorded"):
        check_schema_version(SCHEMA_VERSION + 1, schema_bytes)
    with pytest.raises(AssertionError, match="duplicate digests"):
        check_schema_version(1, schema_bytes, recorded={1: "abc", 2: "abc"})
