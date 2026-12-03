"""Unclaimed files are counted on every run, not only on failed ones."""
from __future__ import annotations


from pathlib import Path

from topdown_agent.service.observation import MAX_UNCLAIMED, collect


def _collect(root: Path, claimed: tuple[str, ...]) -> dict:
    return collect(
        tool="t", status="completed", exit_code=0, elapsed_seconds=1.0,
        output_files=claimed, output_root=root, log_file=root / "t_stdout.log",
        runtime_params={},
    )


def test_a_successful_run_reports_files_nobody_claimed(tmp_path: Path) -> None:
    (tmp_path / "result.tsv").write_text("a\tb\n1\t2\n")
    (tmp_path / "scratch.tmp").write_text("x")
    (tmp_path / "t_stdout.log").write_text("log")
    obs = _collect(tmp_path, (str(tmp_path / "result.tsv"),))
    assert [u["path"] for u in obs["unregistered_outputs"]] == [str(tmp_path / "scratch.tmp")]
    assert obs["unregistered_status"] == "ok"


def test_a_claimed_directory_claims_its_contents(tmp_path: Path) -> None:
    idx = tmp_path / "db.fasta_idx"
    idx.mkdir()
    (idx / "part_1").write_text("x")
    obs = _collect(tmp_path, (str(idx),))
    assert obs["unregistered_outputs"] == []


def test_the_list_is_capped_and_says_so(tmp_path: Path) -> None:
    for i in range(MAX_UNCLAIMED + 5):
        (tmp_path / f"f{i:03d}.tmp").write_text("x")
    obs = _collect(tmp_path, ())
    assert len(obs["unregistered_outputs"]) == MAX_UNCLAIMED
    assert obs["unregistered_status"] == f"capped({MAX_UNCLAIMED})"


def test_run_records_are_not_unclaimed_products(tmp_path: Path) -> None:
    # The runner heartbeat writes .run/status.json while the tool runs.
    (tmp_path / ".run").mkdir()
    (tmp_path / ".run" / "status.json").write_text("{}")
    (tmp_path / "t_stdout.log").write_text("log")
    obs = _collect(tmp_path, ())
    assert obs["unregistered_outputs"] == []
