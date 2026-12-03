"""Importing a test's helper script must not rewrite the environment of the run.

tests/e2e/test_complex_bu.py imports scripts that set STUDIO_WORKSPACE and
STUDIO_DB_PATH at import (setdefault / assignment, pointing at a developer's e2e
workspace). Every xdist worker imports every test module while collecting, so
every worker then ran its whole session with those values: tests/api and others
that fall back to the default state DB shared one database across workers
("UNIQUE constraint failed", "database is locked", "no such table") and wrote
into the e2e workspace. tests/conftest.py puts the environment back after
collection.
"""
from __future__ import annotations

import os

from tests.conftest import _ENV_AT_START


def test_collecting_the_suite_does_not_change_the_state_environment():
    for key in ("STUDIO_WORKSPACE", "STUDIO_STATE_DIR", "STUDIO_DB_PATH"):
        assert os.environ.get(key) == _ENV_AT_START.get(key), key
