"""Guards for the test-suite layering of P0-0: process-level state is put back after a
test, and tests/slow-list.txt only names tests that exist.

The locale guard calls the same restore step as the autouse fixture in tests/conftest.py.
"""
from __future__ import annotations

import locale
import re
from pathlib import Path

import pytest

from tests.conftest import SLOW_LIST, read_slow_list

REPO = Path(__file__).resolve().parents[1]
CRITERIA = {">5s", "real-backend", "real-process", "real-tool", "isolation", ">3s-budget"}


def test_locale_is_restored_after_a_test_changes_it(tmp_path: Path) -> None:
    """One test, so no worker split or ordering can make it pass vacuously: change the locale the
    way importing pyOpenMS does, run the restore step the autouse fixture runs, then read UTF-8."""
    from tests.conftest import restore_lc_ctype

    locale.setlocale(locale.LC_CTYPE, "C")
    assert locale.getencoding().lower() != "utf-8"          # the damage is real
    restore_lc_ctype()
    path = tmp_path / "owner.txt"
    path.write_bytes("负责人：李工\n".encode("utf-8"))
    assert path.read_text() == "负责人：李工\n"      # no encoding on purpose


def test_slow_list_entries_resolve() -> None:
    """A renamed or deleted test must not leave an entry that marks nothing."""
    missing = []
    for target, _ in read_slow_list(SLOW_LIST):
        file, _, rest = target.partition("::")
        path = REPO / file
        if not path.is_file():
            missing.append(target)
            continue
        if rest:
            name = re.split(r"[\[]", rest.split("::")[-1])[0]
            if not re.search(rf"^\s*(async\s+)?def {re.escape(name)}\(", path.read_text(encoding="utf-8"), re.M):
                missing.append(target)
    assert missing == []


def test_parametrized_slow_list_entries_exist_in_the_collection() -> None:
    """An id such as ``tests/x.py::test_y[param]`` goes stale when the parameter is renamed;
    collect the files that have such entries and look every one of them up."""
    import subprocess
    import sys

    wanted = {t for t, _ in read_slow_list(SLOW_LIST) if "[" in t}
    files = sorted({t.split("::")[0] for t in wanted})
    if not files:
        return
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-m", "", *files],
        cwd=REPO, capture_output=True, text=True, timeout=600,
    )
    collected = set(done.stdout.splitlines())
    assert wanted - collected == set(), sorted(wanted - collected)


def test_a_slow_list_line_without_a_criterion_is_an_error(tmp_path: Path) -> None:
    listing = tmp_path / "slow.txt"
    listing.write_text("tests/a.py\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_slow_list(listing)


def test_slow_list_entries_carry_a_known_criterion() -> None:
    bad = [(t, c) for t, c in read_slow_list(SLOW_LIST) if c not in CRITERIA]
    assert bad == []


def test_slow_list_has_no_duplicate_entries() -> None:
    targets = [t for t, _ in read_slow_list(SLOW_LIST)]
    assert len(targets) == len(set(targets))


def test_slow_list_reader_splits_target_and_criterion(tmp_path: Path) -> None:
    listing = tmp_path / "slow.txt"
    listing.write_text("# comment\n\ntests/a.py  # real-tool\ntests/b.py::t[x y]  # >5s\n", encoding="utf-8")
    assert read_slow_list(listing) == [("tests/a.py", "real-tool"), ("tests/b.py::t[x y]", ">5s")]


def test_the_list_marks_files_node_ids_and_parametrized_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import tests.conftest as top

    listing = tmp_path / "slow.txt"
    listing.write_text("tests/a.py  # real-tool\ntests/b.py::t_one  # >5s\ntests/c.py::t_two[x]  # >5s\n",
                       encoding="utf-8")
    monkeypatch.setattr(top, "SLOW_LIST", listing)

    class Item:
        def __init__(self, nodeid: str) -> None:
            self.nodeid, self.marks = nodeid, []

        def add_marker(self, mark) -> None:
            self.marks.append(mark.name)

    items = [Item(n) for n in ("tests/a.py::any", "tests/b.py::t_one", "tests/b.py::t_one[p]",
                               "tests/b.py::t_other", "tests/c.py::t_two[x]", "tests/c.py::t_two[y]")]
    top.pytest_collection_modifyitems(None, items)
    assert [i.nodeid for i in items if i.marks] == [
        "tests/a.py::any", "tests/b.py::t_one", "tests/b.py::t_one[p]", "tests/c.py::t_two[x]"]
