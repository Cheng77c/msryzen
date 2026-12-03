"""X-P2B: pack_check path hints, unreadable-file matching, and the skipped-smoke reason."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.pack_check import (
    _UNREADABLE_FILE_RE,
    SMOKE_SKIPPED,
    _param_path_hint,
)


@pytest.mark.parametrize("value", ["a/../../x", "sub/../../../etc/x", "a/../../x.fa"])
def test_nonexistent_value_escaping_example_via_dotdot_gets_a_hint(tmp_path: Path, value: str) -> None:
    hint = _param_path_hint(tmp_path / "example", "db", value)
    assert hint is not None and "outside example/" in hint


@pytest.mark.parametrize("value", ["1/2", "target/decoy", "./"])
def test_ratio_and_label_values_still_get_no_hint(tmp_path: Path, value: str) -> None:
    assert _param_path_hint(tmp_path / "example", "k", value) is None


def test_tilde_value_is_a_host_path_not_an_example_relative_one(tmp_path: Path) -> None:
    (tmp_path / "example").mkdir()
    hint = _param_path_hint(tmp_path / "example", "db", "~/x")
    assert hint is not None
    assert "outside example/" in hint or "host file path" in hint
    assert "resolved to example/" not in hint


@pytest.mark.parametrize("line", [
    "0 records not found in the blacklist",
    "Warning: peak 12 does not exist in the library, continuing",
    "adduct not found, using default",
])
def test_benign_log_lines_are_not_unreadable_file_failures(line: str) -> None:
    assert _UNREADABLE_FILE_RE.search(line) is None


@pytest.mark.parametrize("line", [
    "Error: input file not found: db.fasta",
    "the file /x/db.fa does not exist",
    "No such file or directory",
    "cannot open db.fasta",
])
def test_real_unreadable_file_failures_still_match(line: str) -> None:
    assert _UNREADABLE_FILE_RE.search(line) is not None


def test_skipped_reason_is_english() -> None:
    assert SMOKE_SKIPPED.isascii()
    assert "example" in SMOKE_SKIPPED.lower()


def test_filename_starting_with_tilde_is_not_a_home_path(tmp_path: Path) -> None:
    (tmp_path / "example").mkdir()
    hint = _param_path_hint(tmp_path / "example", "db", "~foo.txt")
    assert hint is not None
    assert "outside example/" not in hint and "host file path" not in hint


@pytest.mark.parametrize("value", ["~", "~/x", "~user/x"])
def test_real_home_forms_are_host_paths(tmp_path: Path, value: str) -> None:
    from topdown_agent.service.pack_check import _param_path_detail

    detail = _param_path_detail(tmp_path / "example", value)
    assert "outside example/" in detail or "host file" in detail


def test_dotdot_that_stays_inside_still_hints_like_before(tmp_path: Path) -> None:
    (tmp_path / "example").mkdir()
    assert _param_path_hint(tmp_path / "example", "db", "a/../b") is not None


def test_ptm_gain_wording_does_not_call_the_prefix_choice_a_gate() -> None:
    root = Path(__file__).resolve().parents[2]
    for rel in ("scripts/experimentalist/README.md", "topdown_agent/runtime/experimentalist/ptm_evidence.py"):
        assert "stricter gate" not in (root / rel).read_text(encoding="utf-8")


def test_tilde_user_path_existing_inside_example_resolves_inside_example(tmp_path: Path) -> None:
    ex = tmp_path / "example"
    (ex / "~user").mkdir(parents=True)
    (ex / "~user" / "x").write_text("1")
    hint = _param_path_hint(ex, "db", "~user/x")
    assert hint is not None
    assert "inside example/" in hint and "host file path" not in hint
