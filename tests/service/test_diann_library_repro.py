"""A peptide report receives a format hint and remains eligible for an engine run.

The program stand-in checks submission plumbing; the engine determines whether
an uncertain library is readable. Transition-table inputs remain accepted.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests import _trust_doubles
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService


_FRAGPIPE_COMBINED_PEPTIDE_HEADER = (
    "Peptide Sequence\tPrev AA\tNext AA\tStart\tEnd\tPeptide Length\tCharges\t"
    "Protein\tProtein ID\tGene\tsearch Spectral Count\tsearch Intensity\n"
)
_REALISTIC_DIANN_LIBRARY_HEADER = (
    "ModifiedPeptide\tPrecursorMz\tProductMz\tLibraryIntensity\n"
)


@pytest.fixture(autouse=True)
def _confirmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)


def _service() -> ToolService:
    return ToolService(config=ToolServiceConfig(
        binaries={"diann": ToolBinaryConfig(binary=_trust_doubles.STAND_IN)}), verify_binaries=False)


def _seed_mzml(tmp_path: Path) -> Path:
    mz = tmp_path / "dia_sample.mzML"
    mz.write_text("<mzML></mzML>")
    return mz


async def test_uncertain_library_is_advised_at_submit_validation(tmp_path: Path) -> None:
    mz = _seed_mzml(tmp_path)
    library = tmp_path / "spectral_library.tsv"
    library.write_text(_FRAGPIPE_COMBINED_PEPTIDE_HEADER)
    result = await _service().validate("diann", [str(mz)], params={"library_path": str(library)})

    assert result.valid and result.command_preview, result.errors
    note = " ".join(result.warnings)
    assert "spectral_library.tsv" in note and "fragment m/z column" in note
    assert "not confirmed" in note
    assert "easypqp" not in note and "--gen-spec-lib" not in note


async def test_uncertain_library_reaches_the_runner(tmp_path: Path) -> None:
    mz = _seed_mzml(tmp_path)
    library = tmp_path / "spectral_library.tsv"
    library.write_text(_FRAGPIPE_COMBINED_PEPTIDE_HEADER)
    ispec = InputSpec(path=str(mz), input_type=InputType.PRIMARY, name=mz.name)
    handle = await _service().submit(
        "diann", [ispec], str(tmp_path / "out"), params={"library_path": str(library)})
    result = await handle.wait()
    assert result.exit_code == 0
    assert result.params_used["library_path"] == str(library)


async def test_realistic_library_passes_validation(tmp_path: Path) -> None:
    mz = _seed_mzml(tmp_path)
    library = tmp_path / "spectral_library.tsv"
    library.write_text(_REALISTIC_DIANN_LIBRARY_HEADER)
    result = await _service().validate("diann", [str(mz)], params={"library_path": str(library)})
    assert result.valid, result.errors
