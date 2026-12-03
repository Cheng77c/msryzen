"""Fixtures for the domain MCP server tests.

The data is generated, not checked in: an mzML that peak picking has anything
to find must be *profile* mode, and a centroided one silently yields zero peaks
— which reads exactly like a broken picker.
"""
from __future__ import annotations

import locale
import math
from pathlib import Path

import pytest

from topdown_mcp.workspace import Workspace


def import_pyopenms():
    """``importorskip("pyopenms")`` that puts ``LC_CTYPE`` back afterwards.

    Importing pyOpenMS sets the process locale to C (see
    ``topdown_mcp.ms._pyopenms``). The server guards its own import; a test
    harness importing it raw would poison every later test in the session
    instead — and the symptom, a UnicodeDecodeError while reading templates,
    points at the template loader rather than at this line.
    """
    saved = locale.setlocale(locale.LC_CTYPE)
    module = pytest.importorskip("pyopenms")
    if locale.setlocale(locale.LC_CTYPE) != saved:
        locale.setlocale(locale.LC_CTYPE, saved)
    return module


def _profile_peak(center: float, height: float) -> tuple[list[float], list[float]]:
    """A gaussian sampled densely enough for PeakPickerHiRes to centroid it."""
    mzs, intensities = [], []
    for step in range(-6, 7):
        mz = center + step * 0.004
        mzs.append(mz)
        intensities.append(height * math.exp(-((mz - center) ** 2) / (2 * 0.006 ** 2)))
    return mzs, intensities


@pytest.fixture(scope="session")
def profile_mzml(tmp_path_factory) -> Path:
    pyopenms = import_pyopenms()
    root = tmp_path_factory.mktemp("mzml")
    exp = pyopenms.MSExperiment()
    for index, level in enumerate((1, 2, 2)):
        mzs: list[float] = []
        intensities: list[float] = []
        for center, height in ((400.1, 1000.0), (500.2, 700.0), (600.3, 300.0)):
            peak_mz, peak_int = _profile_peak(center + index, height)
            mzs.extend(peak_mz)
            intensities.extend(peak_int)
        spectrum = pyopenms.MSSpectrum()
        spectrum.setMSLevel(level)
        spectrum.setRT(float(index) * 10.0)
        spectrum.set_peaks((mzs, intensities))
        exp.addSpectrum(spectrum)
    path = root / "profile.mzML"
    pyopenms.MzMLFile().store(str(path), exp)
    return path


MGF_TEXT = """\
BEGIN IONS
TITLE=first
PEPMASS=300.5
CHARGE=2+
100.0 700.0
150.0 200.0
200.0 100.0
END IONS
BEGIN IONS
TITLE=second
PEPMASS=310.5
CHARGE=2+
100.0 600.0
150.0 300.0
210.0 100.0
END IONS
"""


@pytest.fixture
def workspace(tmp_path, profile_mzml) -> Workspace:
    """A workspace holding the mzML and an MGF, plus a file just outside it."""
    root = tmp_path / "ws"
    root.mkdir()
    (root / "profile.mzML").write_bytes(profile_mzml.read_bytes())
    (root / "spectra.mgf").write_text(MGF_TEXT, encoding="utf-8")
    (tmp_path / "outside.mzML").write_bytes(profile_mzml.read_bytes())
    (root / "link-out.mzML").symlink_to(tmp_path / "outside.mzML")
    return Workspace.open(root)


SPEC_A = {"mz": [100.0, 150.0, 200.0], "intensities": [0.7, 0.2, 0.1], "precursor_mz": 300.0}
SPEC_B = {"mz": [100.0, 150.0, 210.0], "intensities": [0.6, 0.3, 0.1], "precursor_mz": 310.0}
