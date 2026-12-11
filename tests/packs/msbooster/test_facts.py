"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_msbooster_counts_the_rescored_pin_rows(tmp_path: Path) -> None:
    (tmp_path / "s_edited.pin").write_text(
        "SpecId\tLabel\tScanNr\na\t1\t1\nb\t-1\t2\nc\t1\t3\n")
    facts = compute_facts(TOOL_SPECS["msbooster"], output_files=_outputs("msbooster", tmp_path),
                          input_paths=(), params={})
    assert facts["psm"]["count"] == 3
