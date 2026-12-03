"""Stand-in programs the §5.1 trust matrix accepts, for tests about something else.

On Windows the tool-channel verdict (``service/trust.py``) refuses, at load,
preview, smoke, register and run, a program that cannot be found or that the
user has not confirmed. Tests whose subject is a loader, a preview, a builder
or the runner built their packs on POSIX programs (``/bin/true``, ``python3``,
``/opt/...``) and were refused before reaching what they test (desk-S2B2,
c3-logs/desk-s2b2-wire/winpc/fail-trust.txt).

This module gives them what a Windows user has: a program that exists
(:data:`STAND_IN`) and a confirmation of it, written the way the settings page
writes one — :func:`trust.confirm` into a per-test ``STUDIO_TRUST_DIR``. The
matrix stays on; only the records it reads are the test's own.

On Linux the matrix does not apply and :data:`STAND_IN` stays ``/bin/true``,
so the tests there are what they were; the records are written all the same.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from topdown_agent.service import trust

WINDOWS = sys.platform == "win32"

#: A program that exists and ignores what it is given. Windows has no
#: /bin/true; the interpreter running the tests is a real program there.
STAND_IN = sys.executable if WINDOWS else "/bin/true"


def confirm(monkeypatch: pytest.MonkeyPatch, root: Path, *programs: str) -> Path:
    """Point ``STUDIO_TRUST_DIR`` at ``root`` and confirm each program there.

    A bare name is looked up on PATH. On Windows a program that cannot be
    found raises: a test that needs a program the machine lacks says so instead
    of passing on a record about nothing. Elsewhere the matrix reads no record,
    so a missing one is skipped.
    """
    monkeypatch.setenv(trust.ENV_TRUST_DIR, str(root))
    for program in programs:
        path = os.path.abspath(program) if os.path.isabs(program) else shutil.which(program)
        if path is None or not Path(path).is_file():
            if WINDOWS:
                raise FileNotFoundError(f"no program {program!r} to confirm on this machine")
            continue
        trust.confirm(path, root=root)
    return root
