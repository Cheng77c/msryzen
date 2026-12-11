"""Declarative input validation contract for diatracer (replaces validate_inputs hook)."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks, input_rules
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


def _make_d_dir(tmp_path: Path, name: str = "sample.d", *, empty: bool = False) -> Path:
    d_dir = tmp_path / name
    d_dir.mkdir()
    if not empty:
        (d_dir / "analysis.tdf").write_text("", encoding="utf-8")
    return d_dir


def test_diatracer_validate_inputs_is_declarative() -> None:
    """diatracer uses declarative input_rules with order=per_input and no hooks."""
    spec = TOOL_SPECS["diatracer"]
    assert input_rules.has_input_rules(spec) is True
    assert spec.pack is not None
    assert spec.pack.meta.get("input_rules", {}).get("order") == "per_input"
    assert spec.pack.meta.get("run", {}).get("form") == "steps"
    assert not spec.pack.meta.get("hooks")
    assert not (spec.pack.tool_dir / "hooks.py").exists()


@pytest.mark.parametrize(("name", "empty"), [("sample.d", False), ("Run_01.D", True)])
def test_diatracer_accepts_single_d_directory(tmp_path: Path, name: str, empty: bool) -> None:
    """Valid .d/.D directories (including empty directories) pass declarative validation."""
    d_dir = _make_d_dir(tmp_path, name, empty=empty)
    checks.validate_inputs(TOOL_SPECS["diatracer"], (d_dir,), {})


def test_diatracer_exact_refusal_messages(tmp_path: Path) -> None:
    """Every former validate_inputs hook refusal keeps exact body and InputError type."""
    spec = TOOL_SPECS["diatracer"]
    d1 = _make_d_dir(tmp_path, "a.d")
    d2 = _make_d_dir(tmp_path, "b.d")
    mzml = tmp_path / "a.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    missing_d = tmp_path / "ghost.d"
    file_d = tmp_path / "x.d"
    file_d.write_text("not a directory", encoding="utf-8")

    cases = [
        ((), "step 'diatracer' [inputs.count]: diatracer takes exactly 1 .d input, got 0"),
        ((d1, d2), "step 'diatracer' [inputs.count]: diatracer takes exactly 1 .d input, got 2"),
        (
            (mzml,),
            "step 'diatracer' [inputs.reject_unmatched]: diatracer input must be Bruker .d directory, got a.mzML",
        ),
        ((missing_d,), f"step 'diatracer' [inputs.spectra.exists]: .d directory does not exist: {missing_d}"),
        (
            (file_d,),
            f"step 'diatracer' [inputs.spectra.exists]: .d must be a directory (Bruker native format), got {file_d}",
        ),
    ]
    for bad_inputs, expected in cases:
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(spec, bad_inputs, {})
        assert str(exc.value) == expected
