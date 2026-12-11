"""IonQuant `ionmobility` is checked against the data before the run (P16).

`--ionmobility 1` on an mzML without ion mobility loads the first file and dies
with ArrayIndexOutOfBoundsException; the parameter text used to say "Required
for timsTOF LC-MS", which is what led an agent to switch it on for timsTOF data
exported as plain m/z + intensity mzML.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.hookkit import mzml_ion_mobility
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS

_HEAD = '<?xml version="1.0"?>\n<indexedmzML>\n<mzML>\n<run>\n<spectrumList count="1">\n'
_PLAIN = (_HEAD + '<spectrum index="0"><binaryDataArrayList count="2">'
          '<binaryDataArray><cvParam accession="MS:1000514" name="m/z array"/></binaryDataArray>'
          '<binaryDataArray><cvParam accession="MS:1000515" name="intensity array"/></binaryDataArray>'
          "</binaryDataArrayList></spectrum>\n")
_ARRAY = (_HEAD + '<spectrum index="0"><binaryDataArrayList count="3">'
          '<binaryDataArray><cvParam accession="MS:1003006" '
          'name="mean inverse reduced ion mobility array"/></binaryDataArray>'
          "</binaryDataArrayList></spectrum>\n")
_SCAN_VALUE = (_HEAD + '<spectrum index="0"><scanList><scan>'
               '<cvParam accession="MS:1002815" name="inverse reduced ion mobility" value="0.9"/>'
               "</scan></scanList></spectrum>\n")


def _inputs(tmp_path: Path, mzml_text: str, name: str = "run1.mzML") -> tuple[Path, ...]:
    mzml = tmp_path / name
    mzml.write_text(mzml_text)
    psm = tmp_path / "psm.tsv"
    psm.write_text("Spectrum\tIntensity\n")
    return (mzml, psm)


@pytest.mark.parametrize("text, expected", [
    (_PLAIN, False), (_ARRAY, True), (_SCAN_VALUE, True), (_HEAD, None),
])
def test_ion_mobility_detection(tmp_path: Path, text: str, expected: bool | None) -> None:
    f = tmp_path / "x.mzML"
    f.write_text(text)
    assert mzml_ion_mobility(f) is expected


def test_ionmobility_on_plain_mzml_is_refused_with_a_readable_reason(tmp_path: Path) -> None:
    with pytest.raises(InputError) as err:
        checks.validate_inputs(TOOL_SPECS["ionquant"], _inputs(tmp_path, _PLAIN, "day30a_1.mzML"),
                                      {"ionmobility": True})
    message = str(err.value)
    assert "day30a_1.mzML" in message and "no ion mobility" in message
    assert "ionmobility=false" in message


def test_ionmobility_off_accepts_the_same_data(tmp_path: Path) -> None:
    checks.validate_inputs(TOOL_SPECS["ionquant"], _inputs(tmp_path, _PLAIN), {"ionmobility": False})


@pytest.mark.parametrize("text", [_ARRAY, _SCAN_VALUE])
def test_ionmobility_on_data_that_carries_it_is_accepted(tmp_path: Path, text: str) -> None:
    checks.validate_inputs(TOOL_SPECS["ionquant"], _inputs(tmp_path, text), {"ionmobility": True})


def test_no_verdict_without_a_spectrum_in_the_window_does_not_block(tmp_path: Path) -> None:
    checks.validate_inputs(TOOL_SPECS["ionquant"], _inputs(tmp_path, _HEAD), {"ionmobility": True})


def test_the_parameter_text_no_longer_says_timstof_requires_it() -> None:
    text = TOOL_SPECS["ionquant"].param_defs["ionmobility"].description
    assert "Required for timsTOF" not in text
    assert "ion mobility" in text and "false" in text
