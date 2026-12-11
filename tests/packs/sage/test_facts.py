"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

from pathlib import Path

from tests.helpers.tool_dirs import tool_dir
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_sage_example_psm_counts() -> None:
    # The example is a stratified sample of the real run: all 331 decoys + the first 300 targets.
    out = tool_dir("sage") / "example/results.sage.tsv"
    f = compute_facts(TOOL_SPECS["sage"], output_files=(str(out),), input_paths=(), params={})
    assert f["facts_status"] == "ok"
    assert (f["psm"]["rows"], f["psm"]["target"], f["psm"]["decoy"], f["psm"]["target_at_q"]) == (631, 300, 331, 300)
    assert f["psm"]["q_in_range"] is True

def test_facts_never_raise(tmp_path: Path) -> None:
    junk = tmp_path / "results.sage.tsv"
    junk.write_bytes(b"\x00\x01not a table")
    f = compute_facts(TOOL_SPECS["sage"], output_files=(str(junk),), input_paths=(), params={})
    # Junk bytes carry no q-value column: the psm item fails, is recorded, and is omitted.
    assert f["facts_status"].startswith("error:")
    assert "psm" not in f
