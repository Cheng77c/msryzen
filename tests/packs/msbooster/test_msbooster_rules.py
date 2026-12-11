"""msbooster input refusals and progress through the public checks entrypoints."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS

_FRAGGER = "database_name = db.fasta\nprecursor_mass_lower = -20\n"


def _bundle(tmp_path: Path) -> dict[str, Path]:
    files = {
        "pin": tmp_path / "ms" / "r1.pin",
        "mzml": tmp_path / "ms" / "r1.mzML",
        "params": tmp_path / "ms" / "fragger.params",
    }
    files["pin"].parent.mkdir(parents=True, exist_ok=True)
    files["pin"].write_text("SpecId\tLabel\n", encoding="utf-8")
    files["mzml"].write_text("<mzML/>", encoding="utf-8")
    files["params"].write_text(_FRAGGER, encoding="utf-8")
    return files


def _refusal(inputs: tuple[Path, ...]) -> str:
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(TOOL_SPECS["msbooster"], inputs, {})
    return str(exc.value)


@pytest.mark.parametrize(("drop", "message"), [
    ("pin", "step 'msbooster' [inputs.groups.pin]: msbooster requires a .pin input (MSFragger output)"),
    ("mzml", "step 'msbooster' [inputs.groups.spectra]: msbooster requires an mzML/mzXML spectra input"),
    ("params", "step 'msbooster' [inputs.groups.fragger_params]: "
               "msbooster requires fragger.params from the search step"),
])
def test_missing_kind_keeps_the_hook_wording(drop: str, message: str, tmp_path: Path) -> None:
    files = _bundle(tmp_path)
    assert _refusal(tuple(p for k, p in files.items() if k != drop)) == message


def test_no_inputs_reports_the_pin_first() -> None:
    assert _refusal(()) == (
        "step 'msbooster' [inputs.groups.pin]: msbooster requires a .pin input (MSFragger output)"
    )


def test_pin_missing_on_disk_names_the_path(tmp_path: Path) -> None:
    files = _bundle(tmp_path)
    files["pin"].unlink()
    assert _refusal(tuple(files.values())) == (
        f"step 'msbooster' [inputs.pin.exists]: input does not exist: {files['pin']}"
    )


def test_params_found_by_name_and_mzxml_spectra_pass(tmp_path: Path) -> None:
    files = _bundle(tmp_path)
    by_name = files["params"].with_name("Fragger_run.txt")
    files["params"].rename(by_name)
    mzxml = files["mzml"].with_suffix(".mzXML")
    files["mzml"].rename(mzxml)
    checks.validate_inputs(TOOL_SPECS["msbooster"], (files["pin"], mzxml, by_name), {})


def test_non_fragger_params_keeps_hook_wording_under_declarative_prefix(tmp_path: Path) -> None:
    files = _bundle(tmp_path)
    other = files["params"].with_name("other.params")
    other.write_text("foo = 1\n", encoding="utf-8")
    assert _refusal((files["pin"], files["mzml"], other)) == (
        "step 'msbooster' [head.contains_any]: "
        "'other.params' does not look like an MSFragger params file (no database_name/precursor_mass_ keys); "
        "wire fragger.params from the msfragger search step, not another .params file."
    )


def test_validate_inputs_is_fully_declarative() -> None:
    pack = TOOL_SPECS["msbooster"].pack
    assert pack is not None
    assert not pack.meta.get("hooks")
    assert pack.meta["run"]["kind"] == "steps"


@pytest.mark.parametrize(
    "marker",
    ["database_name", "precursor_mass_", "fragment_mass_tolerance", "search_enzyme"],
)
def test_fragger_params_accepts_each_marker_within_head_window(tmp_path: Path, marker: str) -> None:
    files = _bundle(tmp_path)
    files["params"].write_text(f"{marker} = 1\n", encoding="utf-8")
    checks.validate_inputs(TOOL_SPECS["msbooster"], tuple(files.values()), {})


def test_fragger_params_rejects_marker_only_beyond_8kb_head(tmp_path: Path) -> None:
    files = _bundle(tmp_path)
    late = files["params"].with_name("other.params")
    late.write_text(("x" * 8200) + "\ndatabase_name = db.fasta\n", encoding="utf-8")
    assert _refusal((files["pin"], files["mzml"], late)) == (
        "step 'msbooster' [head.contains_any]: "
        "'other.params' does not look like an MSFragger params file (no database_name/precursor_mass_ keys); "
        "wire fragger.params from the msfragger search step, not another .params file."
    )


@pytest.mark.parametrize("line", [
    "2026-10-02 07:45:13 [INFO] - MSBooster v1.4.14",
    "2026-10-02 07:45:31 [INFO] - Calculating features for PSMs",
    "2026-10-02 07:45:33 [INFO] - Done",
])
def test_progress_lines_report_running_with_a_utc_timestamp(line: str) -> None:
    progress = checks.parse_progress(TOOL_SPECS["msbooster"], line, {}, "", 12.5)
    assert progress is not None
    assert (progress.tool, progress.status, progress.message) == ("msbooster", "running", line)
    stamp = datetime.fromisoformat(progress.timestamp.replace("Z", "+00:00"))
    assert stamp.utcoffset() == timedelta(0)


@pytest.mark.parametrize("line", ["2026-10-02 07:45:14 [INFO] - Using 8 threads", ""])
def test_other_lines_report_nothing(line: str) -> None:
    assert checks.parse_progress(TOOL_SPECS["msbooster"], line, {}, "", 12.5) is None
