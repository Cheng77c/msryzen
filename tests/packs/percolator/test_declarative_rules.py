"""Declarative progress and input-validation contracts for percolator."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


def test_percolator_has_no_python_hooks() -> None:
    pack = TOOL_SPECS["percolator"].pack
    assert pack is not None
    assert "hooks" not in pack.meta
    assert not (pack.tool_dir / "hooks.py").exists()


def test_percolator_declarative_progress_emits_utc_timestamp() -> None:
    spec = TOOL_SPECS["percolator"]
    p1 = checks.parse_progress(spec, "Iteration 3 :\tspace before colon", {}, "", 12.5)
    assert p1 is not None
    assert p1.tool == "percolator"
    assert p1.status == "running"
    assert p1.current == 3
    assert p1.total == 10
    assert p1.percent == 30.0
    assert p1.message == "SVM iteration 3"
    assert p1.timestamp.endswith(("+00:00", "Z")) and "T" in p1.timestamp

    p15 = checks.parse_progress(spec, "Iteration 15:\t" + ("x" * 250), {}, "", 12.5)
    assert p15 is not None
    assert p15.percent == 100.0
    assert len(p15.last_log_line) == 200

    assert checks.parse_progress(spec, "  Iteration 4:\tleading spaces", {}, "", 12.5) is None
    assert checks.parse_progress(spec, "iteration 5:\tlower case", {}, "", 12.5) is None


def test_percolator_declarative_validate_inputs_preserves_bodies(tmp_path: Path) -> None:
    spec = TOOL_SPECS["percolator"]
    pin = tmp_path / "run.pin"
    pin.write_text("SpecId\n", encoding="utf-8")
    pin2 = tmp_path / "run2.pin"
    pin2.write_text("SpecId\n", encoding="utf-8")
    tsv = tmp_path / "run.tsv"
    tsv.write_text("SpecId\n", encoding="utf-8")
    mzml = tmp_path / "run.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    missing = tmp_path / "missing.pin"

    checks.validate_inputs(spec, (pin,), {})
    checks.validate_inputs(spec, (tsv,), {})

    cases = [
        ((), "percolator takes exactly one .pin input, got 0"),
        ((pin, pin2), "percolator takes exactly one .pin input, got 2"),
        ((mzml,), "percolator input must be .pin (or .tsv), got run.mzML"),
        ((missing,), f"pin file does not exist: {missing}"),
    ]
    for bad_inputs, expected_body in cases:
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(spec, bad_inputs, {})
        assert str(exc.value).endswith(f": {expected_body}")
        assert str(exc.value).startswith("step 'percolator' [inputs.")
