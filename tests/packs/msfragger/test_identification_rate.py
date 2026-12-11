"""Per-suite tests split from tests/service/test_identification_rate.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_identification_rate import _REPORT, _fx
from topdown_agent.service import facts as F
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_dia_gets_no_rate(tmp_path: Path) -> None:
    mz = tmp_path / "a.mzML"
    mz.write_text('<spectrum><cvParam name="ms level" value="2"/></spectrum>' * 200)
    for dt, expect_dia in ((0, False), (3, False), (1, True), (2, True)):
        f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(), input_paths=(str(mz),),
                          params={"data_type": dt})
        assert bool(f["input_spectra"].get("dia")) is expect_dia, dt
    # below 1, so only the DIA skip can keep it out (the rate itself would be 3 %, then flagged normal)
    assert F.identification_rate([_fx(input_spectra={"count": 500, "dia": True}), _REPORT(15)]) is None
    assert F.identification_rate([_fx(input_spectra={"count": 500}), _REPORT(15)])["rate"] == 0.03
    assert F.identification_rate([_fx(input_spectra={"count": 500, "dia": True}), _REPORT(1500)]) is None
