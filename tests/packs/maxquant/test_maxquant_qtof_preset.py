"""Q-TOF instrument selection must bring MaxQuant's own preset companions along.

Expected values are the deltas between MaxQuant 2.8.1.0 `--create --instrumentType TO`
and `--instrumentType BQ/SC/AQ/WQ` output (diffed on the installed build).
"""
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from topdown_agent.service import specs
from topdown_agent.service.executors import script as wrapper_exec

CORE = {
    "maxCharge": "4", "intensityDetermination": "1", "centroidMatchTol": "10",
    "valleyFactor": "1.1", "advancedPeakSplitting": "True", "mainSearchTol": "10",
    "isotopeMatchTol": "0.005", "isotopeMatchTolInPpm": "False",
    "checkMassDeficit": "False", "intensityDependentCalibration": "True",
    "minScoreForCalibration": "40",
}
CENTROIDS = {"useMs1Centroids": "True", "useMs2Centroids": "True"}
ORBITRAP = {
    "maxCharge": "7", "useMs1Centroids": "False", "useMs2Centroids": "False",
    "intensityDetermination": "0", "centroidMatchTol": "8", "valleyFactor": "1.4",
    "advancedPeakSplitting": "False", "mainSearchTol": "4.5", "isotopeMatchTol": "2",
    "isotopeMatchTolInPpm": "True", "checkMassDeficit": "True",
    "intensityDependentCalibration": "False", "minScoreForCalibration": "70",
}


def _pg(**extra):
    with tempfile.TemporaryDirectory(prefix="mq-qtof-") as tmp:
        root_dir = Path(tmp)
        mzml = root_dir / "a.mzML"
        mzml.write_text("<mzML/>\n", encoding="utf-8")
        out = root_dir / "out"
        out.mkdir()
        params = {"fasta_path": "/d/x.fasta", "binary_path": "/opt/mq/MaxQuantCmd.dll", **extra}
        xml = wrapper_exec.dry_run(specs.TOOL_SPECS["maxquant"], params, (mzml,), out).files["mqpar.xml"]
        xml = xml.replace(str(out), "/o")
    root = ET.fromstring(xml)
    return root, root.find("./parameterGroups/parameterGroup")


def _vals(pg, names):
    return {n: pg.find(n).text for n in names}


@pytest.mark.parametrize("instrument,code,extra", [
    ("BrukerTOF", "1", CENTROIDS), ("SciexTOF", "2", {}),
    ("AgilentTOF", "3", CENTROIDS), ("WatersTOF", "6", CENTROIDS),
])
def test_qtof_follows_maxquant_preset(instrument, code, extra):
    _, pg = _pg(ms_instrument=instrument)
    assert pg.find("msInstrument").text == code
    assert _vals(pg, CORE) == CORE
    # Centroid flags follow the preset where it sets them; Sciex leaves them at the Orbitrap value.
    assert _vals(pg, CENTROIDS) == (extra or {"useMs1Centroids": "False", "useMs2Centroids": "False"})


def test_explicit_params_beat_the_preset():
    _, pg = _pg(ms_instrument="BrukerTOF", main_search_tol_ppm=20, first_search_tol_ppm=40,
                max_charge=6, isotope_match_tol=0.01)
    assert pg.find("mainSearchTol").text == "20.0"
    assert pg.find("firstSearchTol").text == "40.0"
    assert pg.find("maxCharge").text == "6"
    assert pg.find("isotopeMatchTol").text == "0.01"
    assert pg.find("centroidMatchTol").text == "10"  # untouched preset companion


def test_extra_mqpar_beats_the_preset():
    _, pg = _pg(ms_instrument="BrukerTOF", extra_mqpar="parameterGroups/parameterGroup/centroidMatchTol = 12")
    assert pg.find("centroidMatchTol").text == "12"


def test_fragment_tolerance_blocks_are_not_touched():
    base, _ = _pg()
    qtof, _ = _pg(ms_instrument="BrukerTOF")
    def frag(root):
        return ET.tostring(root.find("./msmsParamsArray"))
    assert frag(base) == frag(qtof)


def _without_instrument(root):
    return ET.tostring(root).replace(b"<msInstrument>0</msInstrument>", b"").replace(
        b"<msInstrument>5</msInstrument>", b"")


@pytest.mark.parametrize("instrument", ["ThermoOrbitrap", "ThermoAstral"])
def test_non_qtof_instruments_render_like_the_default(instrument):
    base, _ = _pg()
    got, pg = _pg(ms_instrument=instrument)
    assert _vals(pg, ORBITRAP) == ORBITRAP
    assert _without_instrument(got) == _without_instrument(base)
