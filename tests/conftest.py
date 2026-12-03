from __future__ import annotations

import locale
import os
import subprocess
from pathlib import Path

import pytest

# The environment pytest was started with, before any test module is imported.
_ENV_AT_START: dict[str, str] = dict(os.environ)

# S13: the API lifespan scans the machine for tools at startup; tests that open a
# TestClient must not (and must not write the scan cache under a shared workspace).
os.environ.setdefault("TOPDOWN_TOOL_DETECT", "0")

# ---------------------------------------------------------------------------
# Demo data paths
# ---------------------------------------------------------------------------

_DEMO_ROOT = Path(os.environ.get("TOPDOWN_DEMO_DIR", "/nonexistent/topdown_demo"))
_DEMO_MZML = _DEMO_ROOT / "converted/st_1.mzML"
_DEMO_FASTA = _DEMO_ROOT / "database/demo_database.fasta"
_DEMO_MSALIGN = _DEMO_ROOT / "deconv/st_1_ms2.msalign"
_DEMO_TOPPIC_PRSM_SINGLE = _DEMO_ROOT / "search/st_1_ms2_toppic_prsm_single.tsv"
_DEMO_MS2_FEATURE = _DEMO_ROOT / "converted/st_1_ms2.feature"
_DEMO_TOPPIC_PROTEOFORM_SINGLE = _DEMO_ROOT / "search/st_1_ms2_toppic_proteoform_single.tsv"

_MSCONVERT_BIN = Path("/opt/mamba/bin/msconvert")
_TOPFD_BIN = Path("/usr/bin/topfd")
_TOPPIC_BIN = Path("/usr/bin/toppic")


# ---------------------------------------------------------------------------
# Session hooks
# ---------------------------------------------------------------------------

def pytest_configure(config: pytest.Config) -> None:
    from tests import _aiosqlite_guard
    _aiosqlite_guard.install()


@pytest.hookimpl(hookwrapper=True)
def pytest_collection(session: pytest.Session):
    """Importing test modules imports helper scripts, some of which assign
    STUDIO_WORKSPACE / STUDIO_DB_PATH at import. Collection must not leave the
    environment different (tests/test_collection_leaves_env_alone.py)."""
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


SLOW_LIST = Path(__file__).with_name("slow-list.txt")


def read_slow_list(path: Path = SLOW_LIST) -> list[tuple[str, str]]:
    """The entries of tests/slow-list.txt as ``(node id or file path, criterion)``.

    One entry per line, ``<node id or file path>  # <criterion>``; blank lines and lines
    starting with ``#`` are ignored; any other line without a criterion raises ``ValueError``. A bare file path marks every test in the file.
    """
    entries: list[tuple[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        target, sep, criterion = line.rpartition("#")
        if not sep or not target.strip() or not criterion.strip():
            raise ValueError(f"{path}: line without a '# <criterion>' tail: {raw!r}")
        entries.append((target.strip(), criterion.strip()))
    return entries


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Apply policy markers: ``slow`` (900s timeout) from tests/slow-list.txt and ``e2e`` under tests/e2e/**."""
    entries = read_slow_list(SLOW_LIST)
    files = {target for target, _ in entries if "::" not in target}
    nodes = {target for target, _ in entries if "::" in target}
    for item in items:
        rel_path = item.nodeid.split("::", 1)[0]
        base = item.nodeid.split("[", 1)[0]
        if rel_path in files or item.nodeid in nodes or base in nodes:
            item.add_marker(pytest.mark.slow)
            get_marker = getattr(item, "get_closest_marker", None)
            if get_marker is None or get_marker("timeout") is None:
                item.add_marker(pytest.mark.timeout(900))
        if rel_path.startswith("tests/e2e/"):
            item.add_marker(pytest.mark.e2e)


# ---------------------------------------------------------------------------
# Session-scoped demo data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def demo_mzml() -> Path:
    """Path to the demo mzML file (41 MB, ~2799 spectra)."""
    if not _DEMO_MZML.exists():
        pytest.skip(f"demo mzML not found: {_DEMO_MZML}")
    return _DEMO_MZML


@pytest.fixture(scope="session")
def demo_fasta() -> Path:
    """Path to the demo FASTA database (3 proteins, ~950 bytes)."""
    if not _DEMO_FASTA.exists():
        pytest.skip(f"demo FASTA not found: {_DEMO_FASTA}")
    return _DEMO_FASTA


@pytest.fixture(scope="session")
def demo_msalign() -> Path:
    """Path to the pre-deconvolved demo msalign (1381 spectra, ~633 KB)."""
    if not _DEMO_MSALIGN.exists():
        pytest.skip(f"demo msalign not found: {_DEMO_MSALIGN}")
    return _DEMO_MSALIGN


@pytest.fixture(scope="session")
def demo_toppic_prsm_single() -> Path:
    """Path to the demo TopPIC prsm_single TSV (134 rows, TARGET+DECOY)."""
    if not _DEMO_TOPPIC_PRSM_SINGLE.exists():
        pytest.skip(f"demo toppic TSV not found: {_DEMO_TOPPIC_PRSM_SINGLE}")
    return _DEMO_TOPPIC_PRSM_SINGLE


@pytest.fixture(scope="session")
def demo_ms2_feature() -> Path:
    """Path to the demo TopFD ms2.feature file (1353 spectra)."""
    if not _DEMO_MS2_FEATURE.exists():
        pytest.skip(f"demo ms2.feature not found: {_DEMO_MS2_FEATURE}")
    return _DEMO_MS2_FEATURE


@pytest.fixture(scope="session")
def demo_toppic_proteoform_single() -> Path:
    """Path to the demo TopPIC proteoform_single TSV (81 proteoforms)."""
    if not _DEMO_TOPPIC_PROTEOFORM_SINGLE.exists():
        pytest.skip(f"demo proteoform TSV not found: {_DEMO_TOPPIC_PROTEOFORM_SINGLE}")
    return _DEMO_TOPPIC_PROTEOFORM_SINGLE


@pytest.fixture(scope="session")
def small_msalign(tmp_path_factory: pytest.TempPathFactory, demo_msalign: Path) -> Path:
    """
    A small msalign subset (first 50 spectra from st_1_ms2.msalign) created once
    per test session via pure Python parsing.  toppic completes in seconds on this.
    """
    out_dir = tmp_path_factory.mktemp("small_msalign")
    out_file = out_dir / demo_msalign.name  # keep same stem so toppic output naming is predictable

    blocks: list[str] = []
    current: list[str] = []
    in_block = False
    with demo_msalign.open() as fh:
        for line in fh:
            stripped = line.rstrip("\n")
            if stripped == "BEGIN IONS":
                in_block = True
                current = [line]
                continue
            if in_block:
                current.append(line)
                if stripped == "END IONS":
                    blocks.append("".join(current))
                    in_block = False
                    if len(blocks) >= 50:
                        break

    if not blocks:
        pytest.skip("could not extract any spectra from demo msalign")

    out_file.write_text("".join(blocks))
    return out_file


@pytest.fixture(scope="session")
def small_mzml(tmp_path_factory: pytest.TempPathFactory, demo_mzml: Path) -> Path:
    """
    A small mzML subset (first 100 spectra from st_1.mzML) created once per
    test session.  TopFD can process this in a few seconds instead of minutes.

    Created via direct subprocess call (bypassing the spec wrapper) because
    this is test infrastructure, not the subject under test.
    """
    if not _MSCONVERT_BIN.exists():
        pytest.skip(f"msconvert binary not found: {_MSCONVERT_BIN}")

    out_dir = tmp_path_factory.mktemp("small_mzml")
    proc = subprocess.run(
        [
            str(_MSCONVERT_BIN),
            str(demo_mzml),
            "--mzML",
            "--filter", "index [0,99]",
            "-o", str(out_dir),
            "-v",
            "--64",
            "-z",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        pytest.skip(
            f"msconvert failed while creating small_mzml fixture "
            f"(exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    outputs = list(out_dir.glob("*.mzML"))
    if not outputs:
        pytest.skip("msconvert produced no .mzML file for small_mzml fixture")
    return outputs[0]


# ---------------------------------------------------------------------------
# Session teardown: drain the process-wide state-DB stores (D124)
# ---------------------------------------------------------------------------

def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Close the cached SQLite stores so the interpreter can actually exit.

    aiosqlite's per-connection worker is a non-daemon thread. A store left
    open in the ``state_db`` lru_cache keeps that thread parked forever, so
    ``threading._shutdown()`` blocks and pytest hangs *after* printing its
    summary line — often losing the whole run's buffered output with it.

    Any suite can populate that cache indirectly (the api and agent layers
    call ``get_job_store()`` / ``get_thread_store()`` on their own), so the
    drain lives in the top-level conftest rather than in a per-suite one.
    """
    import asyncio

    from topdown_agent.runtime.state_db import aclose_stores

    asyncio.run(aclose_stores())

    # Anything still open now was never closed by its test or fixture. Name the
    # owner, stop the thread so the interpreter can exit, and fail the session:
    # a leak must not pass just because the hang was papered over.
    from tests import _aiosqlite_guard

    leaked = _aiosqlite_guard.stop_leaked()
    if leaked:
        import sys
        print("\nLEAKED aiosqlite connections (opened by, never closed):\n  "
              + "\n  ".join(leaked), file=sys.stderr)
        if session.exitstatus == 0:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


_LC_CTYPE_AT_START = locale.setlocale(locale.LC_CTYPE)


def restore_lc_ctype() -> None:
    """Put ``LC_CTYPE`` back to what the session started with."""
    if locale.setlocale(locale.LC_CTYPE) != _LC_CTYPE_AT_START:
        locale.setlocale(locale.LC_CTYPE, _LC_CTYPE_AT_START)


@pytest.fixture(autouse=True)
def _restore_lc_ctype():
    """Importing pyOpenMS sets the process ``LC_CTYPE`` to C, after which every read or write
    without an explicit encoding in the same worker fails with ``UnicodeDecodeError: 'ascii'``
    (tests/mcp/conftest.py has the same guard for its own directory). Put the locale the
    session started with back before each test and after it."""
    restore_lc_ctype()
    yield
    restore_lc_ctype()
