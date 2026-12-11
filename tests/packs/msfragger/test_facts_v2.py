"""Per-suite tests split from tests/service/test_facts_v2.py."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from tests.service.test_facts import _outputs
from tests.service.test_facts_v2 import PEPXML
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def _msfragger(tmp_path: Path) -> dict:
    return compute_facts(TOOL_SPECS["msfragger-closed"],
                         output_files=_outputs("msfragger-closed", tmp_path), input_paths=(), params={})

def test_a_hard_link_is_one_file(tmp_path: Path) -> None:
    (tmp_path / "s_rank1.pepXML").write_text(PEPXML)
    os.link(tmp_path / "s_rank1.pepXML", tmp_path / "t_rank1.pepXML")
    psm = _msfragger(tmp_path)["psm"]
    assert psm["count"] == 3 and len(psm["files"]) == 1
    (drop,) = psm["dedupe"]["dropped"]
    assert drop["by"] == "inode" and drop["same_as"].endswith("s_rank1.pepXML")
    assert psm["coverage"]["files_considered"] == psm["coverage"]["files_read"] == 1

def test_a_symlink_to_a_file_is_one_file(tmp_path: Path) -> None:
    (tmp_path / "s_rank1.pepXML").write_text(PEPXML)
    os.symlink(tmp_path / "s_rank1.pepXML", tmp_path / "t_rank1.pepXML")
    assert _msfragger(tmp_path)["psm"]["count"] == 3

def test_two_different_samples_with_the_same_bytes_are_two_files(tmp_path: Path) -> None:
    """De-duplication is by file identity, not by content: a copied sample is another sample."""
    (tmp_path / "s_rank1.pepXML").write_text(PEPXML)
    shutil.copy(tmp_path / "s_rank1.pepXML", tmp_path / "t_rank1.pepXML")
    psm = _msfragger(tmp_path)["psm"]
    assert psm["count"] == 6 and len(psm["files"]) == 2 and "dedupe" not in psm

def test_rank_files_of_different_content_are_summed(tmp_path: Path) -> None:
    (tmp_path / "s_rank1.pepXML").write_text(PEPXML)
    (tmp_path / "s_rank2.pepXML").write_text("<x>\n<spectrum_query/>\n</x>\n")
    psm = _msfragger(tmp_path)["psm"]
    assert psm["count"] == 4 and psm["coverage"]["files_read"] == 2

def test_one_unreadable_file_does_not_take_the_others_numbers(tmp_path: Path) -> None:
    (tmp_path / "s_rank1.pepXML").write_text(PEPXML)
    (tmp_path / "s_rank2.pepXML").write_text(PEPXML)
    out = _outputs("msfragger-closed", tmp_path)
    (tmp_path / "s_rank2.pepXML").unlink()
    (tmp_path / "s_rank2.pepXML").mkdir()                          # present, but not a file
    psm = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=out, input_paths=(),
                        params={})["psm"]
    assert psm["count"] == 3
    cov = psm["coverage"]
    assert cov["complete"] is False and cov["files_considered"] == 2 and cov["files_read"] == 1
    assert cov["why"].startswith("unreadable:") and cov["rows_total"] is None

def test_all_files_unreadable_is_an_error_fact_not_a_zero(tmp_path: Path) -> None:
    (tmp_path / "s.pepXML").write_text(PEPXML)
    out = _outputs("msfragger-closed", tmp_path)
    (tmp_path / "s.pepXML").unlink()
    (tmp_path / "s.pepXML").mkdir()
    f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=out, input_paths=(), params={})
    assert "psm" not in f and f["facts_status"].startswith("error:")
