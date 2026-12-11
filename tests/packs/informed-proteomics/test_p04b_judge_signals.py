"""Per-suite tests split from tests/service/test_p04b_judge_signals.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.invariants import _support_i347 as S
from tests.service.test_p04b_judge_signals import HASH_EXITS
from topdown_agent.service import claiming
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.parametrize("code", [193, 2203263403])
def test_mspathfindert_real_baseline_exits_stay_completed(code, tmp_path: Path) -> None:
    """Real records: Wine exit 193 (phase1/p0-4/a100/nm/results.json), Windows exit 2203263403
    (phase0/z5-winbaseline/tool-matrix/results.json): the FDR step failed, the target table was written."""
    spec = TOOL_SPECS["mspathfindert"]
    files = []
    for rel in S.required_files(spec):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("content")
        files.append(str(f))
    v = claiming.judge(spec, code, tuple(files), tmp_path)
    assert v.status == "completed", v

@pytest.mark.parametrize("name", sorted(HASH_EXITS))
def test_mspathfindert_hash_exit_codes_in_the_crash_range_stay_completed(name, tmp_path: Path) -> None:
    spec = TOOL_SPECS["mspathfindert"]
    f = tmp_path / f"{name.rsplit('.', 1)[0]}_IcTarget.tsv"
    f.write_text("Scan\tSequence\n")
    v = claiming.judge(spec, HASH_EXITS[name], (str(f),), tmp_path)
    assert v.status == "completed", v
