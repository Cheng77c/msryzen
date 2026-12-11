"""Per-suite tests split from tests/service/test_topdown_param_audit.py."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tests.service.test_topdown_param_audit import _defaults, _fasta
from topdown_agent.service import specs as specs_mod
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import ParamError
from topdown_agent.service.specs import TOOL_SPECS

_SPEC = TOOL_SPECS["maxquant"]
_EXPECTED_RUN_TYPE_FIELDS: dict[str, dict[str, str]] = {
    "Reporter MS2": {"reporterMassTolerance": "0.003", "reporterPif": "0",
                     "reporterFraction": "0", "reporterBasePeakRatio": "0"},
    "Reporter MS3": {"reporterMassTolerance": "0.003", "reporterPif": "0",
                     "reporterFraction": "0", "reporterBasePeakRatio": "0"},
    "FAIMS-Reporter-MS2": {"reporterMassTolerance": "0.003", "reporterPif": "0",
                           "reporterFraction": "0", "reporterBasePeakRatio": "0"},
    "FAIMS-Reporter-MS3": {"reporterMassTolerance": "0.003", "reporterPif": "0",
                           "reporterFraction": "0", "reporterBasePeakRatio": "0"},
    "NeuCode": {"maxLabeledAa": "3", "neucodeMaxPpm": "3", "neucodeResolution": "4",
                "neucodeResolutionInMda": "True", "neucodeInSilicoLowRes": "True"},
    "MaxDIA": {"diaBatchSize": "50", "diaDecoyMode": "3"},
    "TIMS-DDA": {
        "msInstrument": "4", "advancedPeakSplitting": "True", "centroidMatchTol": "10",
        "checkMassDeficit": "False", "intensityDependentCalibration": "True",
        "intensityDetermination": "1", "intensityThresholdMs1Dda": "35",
        "isotopeMatchTol": "0.005", "isotopeMatchTolInPpm": "False",
        "mainSearchTol": "10", "maxCharge": "4", "minScoreForCalibration": "40",
        "valleyFactor": "1.1", "timsHalfWidth": "5", "timsStep": "2",
        "timsResolution": "35000", "timsMinMsmsIntensity": "1.5",
        "diaInitialPrecMassTolPpm": "15", "diaMinMsmsIntensityForQuant": "30",
        "diaChargeNormalizationLibrary": "False", "diaChargeNormalizationSample": "False",
        "diaFragIntensityThreshold1": "15", "diaFragIntensityThreshold2": "15",
        "diaFragIntensityThreshold3": "15", "diaFragIntensityThreshold4": "15",
    },
    "Diagonal DIA": {
        "diaBatchSize": "6", "diaDecoyMode": "3", "diaUseRnnCcsModel": "True",
        "intensityThresholdMs1Dia": "35", "intensityThresholdMs2": "11",
        "timsHalfWidth": "5", "timsStep": "2", "timsResolution": "35000",
    },
}
_EXPECTED_RUN_TYPE_FIELDS["BoxCar MaxDIA"] = {
    **_EXPECTED_RUN_TYPE_FIELDS["TIMS-DDA"], **_EXPECTED_RUN_TYPE_FIELDS["MaxDIA"],
}
_EXPECTED_RUN_TYPE_FIELDS["TIMS-MaxDIA"] = {
    **_EXPECTED_RUN_TYPE_FIELDS["BoxCar MaxDIA"],
    "intensityThresholdMs1Dia": "35", "intensityThresholdMs2": "11", "diaUseRnnCcsModel": "True",
}


def _render_xml(params_over: dict, tmp_path: Path, *, sub: str = "out") -> str:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    raw = src / "a.raw"
    raw.write_bytes(b"x")
    out = tmp_path / sub
    out.mkdir(exist_ok=True)
    params = _defaults("maxquant", {"fasta_path": str(_fasta(tmp_path)), "binary_path": "/opt/mq/MaxQuantCmd.dll"})
    params.update(params_over)
    return wrapper_exec.dry_run(_SPEC, params, (raw,), out).files["mqpar.xml"]


def _render(params_over: dict, tmp_path: Path) -> ET.Element:
    return ET.fromstring(_render_xml(params_over, tmp_path))

class TestMaxQuantExtraMqpar:
    def test_patches_a_root_field(self, tmp_path: Path) -> None:
        root = _render({"extra_mqpar": "pvalThres = 0.001"}, tmp_path)
        assert root.findtext("./pvalThres") == "0.001"

    def test_patches_every_parameter_group(self, tmp_path: Path) -> None:
        root = _render(
            {"extra_mqpar": "parameterGroups/parameterGroup/maxCharge = 5"}, tmp_path)
        groups = root.findall("./parameterGroups/parameterGroup")
        assert groups and all(g.findtext("maxCharge") == "5" for g in groups)

    def test_overrides_a_modelled_param(self, tmp_path: Path) -> None:
        """The hatch is applied last, so it wins over first-class params."""
        root = _render({"threads": 8, "extra_mqpar": "numThreads = 32"}, tmp_path)
        assert root.findtext("./numThreads") == "32"

    def test_reaches_a_field_no_paramdef_models(self, tmp_path: Path) -> None:
        """The fragment-tolerance block is deliberately not modelled (blanket
        overwrites hung the search); it must still be reachable."""
        root = _render(
            {"extra_mqpar": "msmsParamsArray/msmsParams/Deisotope = False"}, tmp_path)
        assert root.findtext("./msmsParamsArray/msmsParams/Deisotope") == "False"

    def test_multiple_entries_and_comments(self, tmp_path: Path) -> None:
        root = _render(
            {"extra_mqpar": "# tune\npvalThres = 0.001\nrtShift = True"}, tmp_path)
        assert root.findtext("./pvalThres") == "0.001"
        assert root.findtext("./rtShift") == "True"

    def test_unmatched_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ParamError, match="matches no element"):
            _render({"extra_mqpar": "noSuchField = 1"}, tmp_path)

    def test_malformed_entry_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ParamError, match="key = value"):
            _render({"extra_mqpar": "numThreads 32"}, tmp_path)

class TestMaxQuantNamesMatchTheBinary:
    """Names we write into mqpar must exist in MaxQuant's own conf/*.xml —
    an unknown modification title is silently unmatched, not an error."""

    CONF = Path("/opt/maxquant/MaxQuant_v2.8.1.0/bin/conf")

    def _titles(self, filename: str, tag: str) -> set[str]:
        path = self.CONF / filename
        if not path.is_file():
            pytest.skip(f"MaxQuant conf not installed: {path}")
        return {e.get("title") for e in ET.parse(path).getroot().iter(tag)}

    def test_enzymes_are_real(self) -> None:
        known = self._titles("enzymes.xml", "enzyme")
        unknown = [e for e in specs_mod.TOOL_SPECS["maxquant"].param_defs["enzyme"].enum_values if e not in known]
        assert not unknown, f"enzyme names MaxQuant does not know: {unknown}"

    def test_isobaric_channel_labels_are_real(self, tmp_path: Path) -> None:
        known = self._titles("modifications.xml", "modification")
        unknown_set: set[str] = set()
        for plex in TOOL_SPECS["maxquant"].param_defs["isobaric_labels"].enum_values:  # type: ignore[index]  reason: dynamic spec lookup
            root = ET.fromstring(_render_xml(
                {"lcms_run_type": "Reporter MS2", "isobaric_labels": plex}, tmp_path, sub=f"out_{plex}",
            ))
            labels = [
                (info.findtext(tag) or "").strip()
                for info in root.findall("./parameterGroups/parameterGroup/isobaricLabels/IsobaricLabelInfo")
                for tag in ("internalLabel", "terminalLabel")
            ]
            unknown_set.update(name for name in labels if name and name not in known)
        assert not sorted(unknown_set), f"label names MaxQuant does not know: {sorted(unknown_set)}"

    def test_default_modifications_are_real(self, tmp_path: Path) -> None:
        known = self._titles("modifications.xml", "modification")
        root = _render({}, tmp_path)
        pg = root.find("./parameterGroups/parameterGroup")
        assert pg is not None
        for tag in ("fixedModifications", "variableModifications"):
            for el in pg.findall(f"{tag}/string"):
                mod = (el.text or "").strip()
                assert mod in known, f"{tag} default names unknown mod {mod!r}"

class TestMaxQuantXPathsResolve:
    """`_mq_set_text` is a no-op when the path is absent, so a typo'd field
    name would silently do nothing — the same class of bug the bottom-up audit
    found in PTM-Shepherd's `glyco_mode`."""

    def test_every_rendered_path_exists_in_the_template(self, tmp_path: Path) -> None:
        root = _render({}, tmp_path)
        pg = root.find("./parameterGroups/parameterGroup")
        assert pg is not None
        missing = [f for d in _EXPECTED_RUN_TYPE_FIELDS.values() for f in d if pg.find(f) is None]
        assert not missing, f"run-type default fields absent from mqpar: {missing}"

    @pytest.mark.parametrize("run_type", sorted(_EXPECTED_RUN_TYPE_FIELDS))
    def test_run_type_defaults_are_written(self, run_type: str, tmp_path: Path) -> None:
        over: dict = {"lcms_run_type": run_type}
        if "Reporter" in run_type:
            over["isobaric_labels"] = "TMT10plex"
        root = _render(over, tmp_path)
        pg = root.find("./parameterGroups/parameterGroup")
        assert pg is not None and pg.findtext("lcmsRunType") == run_type
        for field, value in _EXPECTED_RUN_TYPE_FIELDS[run_type].items():
            assert pg.findtext(field) == value, f"{run_type}: {field} not applied"

class TestDefaultsUnchanged:

    def test_maxquant_default_mqpar_is_unaffected_by_the_hatch(self, tmp_path: Path) -> None:
        without = _render_xml({}, tmp_path, sub="out_a")
        with_empty = _render_xml({"extra_mqpar": ""}, tmp_path, sub="out_b")
        assert without.replace("out_a", "OUT") == with_empty.replace("out_b", "OUT")
