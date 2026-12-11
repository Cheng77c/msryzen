"""Per-suite tests split from tests/service/test_claiming.py."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.service.claiming import claim_outputs, judge
from topdown_agent.service.specs import TOOL_SPECS


def test_topfd_nested_msalign_and_html_directory_are_claimed(tmp_path: Path) -> None:
    # Required outputs must be non-empty files; file contents remain unread.
    (tmp_path / "s_file").mkdir()
    (tmp_path / "s_file" / "s_ms1.msalign").write_text("x")
    (tmp_path / "s_html").mkdir()
    for name in ("s_ms2.msalign", "s_ms1.feature", "s_ms2.feature", "s_stdout.log"):
        (tmp_path / name).write_text("x")
    spec = TOOL_SPECS["topfd"]
    claimed = claim_outputs(spec, tmp_path)
    assert claimed == tuple(sorted(str(tmp_path / n) for n in (
        "s_file/s_ms1.msalign", "s_html", "s_ms1.feature", "s_ms2.feature", "s_ms2.msalign")))
    assert judge(spec, 0, claimed, tmp_path).status == "completed"
