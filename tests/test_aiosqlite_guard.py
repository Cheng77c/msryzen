"""The session-end guard names the test that leaves an aiosqlite connection open.

Run in a child pytest: a leaked connection is exactly what hangs a process at
exit, so the child must also terminate (the timeout below is the hang check).
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent

_LEAKY = textwrap.dedent('''
    import aiosqlite, pytest

    _HELD = []  # still referenced at exit; a dropped connection stops its own thread

    @pytest.mark.asyncio
    async def test_leaves_a_connection_open(tmp_path):
        _HELD.append(await aiosqlite.connect(str(tmp_path / "a.db")))

    @pytest.mark.asyncio
    async def test_closes_its_connection(tmp_path):
        conn = await aiosqlite.connect(str(tmp_path / "b.db"))
        await conn.close()
''')

_CLEAN = textwrap.dedent('''
    import aiosqlite, pytest

    @pytest.mark.asyncio
    async def test_closes_its_connection(tmp_path):
        async with aiosqlite.connect(str(tmp_path / "b.db")) as conn:
            await conn.execute("select 1")
''')


def _run(tmp_path: Path, source: str) -> subprocess.CompletedProcess:
    f = tmp_path / "test_child.py"
    f.write_text(source)
    return subprocess.run(
        [sys.executable, "-m", "pytest", str(f), "-q", "-p", "no:cacheprovider",
         "-p", "tests.conftest", "--rootdir", str(tmp_path)],
        cwd=_REPO, capture_output=True, text=True, timeout=120,
    )


def test_leaked_connection_is_named_and_fails_the_session(tmp_path: Path) -> None:
    proc = _run(tmp_path, _LEAKY)
    assert "2 passed" in proc.stdout, proc.stdout + proc.stderr
    assert "LEAKED aiosqlite connections" in proc.stderr, proc.stdout + proc.stderr
    assert "test_leaves_a_connection_open" in proc.stderr
    assert "test_closes_its_connection" not in proc.stderr
    assert proc.returncode == 1


def test_clean_session_reports_nothing(tmp_path: Path) -> None:
    proc = _run(tmp_path, _CLEAN)
    assert "1 passed" in proc.stdout, proc.stdout + proc.stderr
    assert "LEAKED" not in proc.stderr
    assert proc.returncode == 0
