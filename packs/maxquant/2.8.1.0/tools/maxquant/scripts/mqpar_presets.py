"""MaxQuant 2.8.1.0 XML preset tables and isobaric label channel expansion."""
from __future__ import annotations

MQ_DIA_RUN_TYPES = frozenset({"MaxDIA", "TIMS-MaxDIA", "BoxCar MaxDIA", "Diagonal DIA"})
MQ_INSTRUMENTS: dict[str, int] = {
    "ThermoOrbitrap": 0, "BrukerTOF": 1, "SciexTOF": 2, "AgilentTOF": 3,
    "BrukerTIMS": 4, "ThermoAstral": 5, "WatersTOF": 6,
}

_TIMS_DDA_DEFAULTS: dict[str, str] = {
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
}
_REPORTER_DEFAULTS: dict[str, str] = {
    "reporterMassTolerance": "0.003", "reporterPif": "0",
    "reporterFraction": "0", "reporterBasePeakRatio": "0",
}
_MAXDIA_DEFAULTS: dict[str, str] = {"diaBatchSize": "50", "diaDecoyMode": "3"}
_TIMS_DIA_EXTRA: dict[str, str] = {
    "intensityThresholdMs1Dia": "35", "intensityThresholdMs2": "11", "diaUseRnnCcsModel": "True",
}
MQ_RUN_TYPE_DEFAULTS: dict[str, dict[str, str]] = {
    "Reporter MS2": dict(_REPORTER_DEFAULTS),
    "Reporter MS3": dict(_REPORTER_DEFAULTS),
    "FAIMS-Reporter-MS2": dict(_REPORTER_DEFAULTS),
    "FAIMS-Reporter-MS3": dict(_REPORTER_DEFAULTS),
    "NeuCode": {
        "maxLabeledAa": "3", "neucodeMaxPpm": "3", "neucodeResolution": "4",
        "neucodeResolutionInMda": "True", "neucodeInSilicoLowRes": "True",
    },
    "MaxDIA": dict(_MAXDIA_DEFAULTS),
    "TIMS-DDA": dict(_TIMS_DDA_DEFAULTS),
    "BoxCar MaxDIA": {**_TIMS_DDA_DEFAULTS, **_MAXDIA_DEFAULTS},
    "TIMS-MaxDIA": {**_TIMS_DDA_DEFAULTS, **_MAXDIA_DEFAULTS, **_TIMS_DIA_EXTRA},
    "Diagonal DIA": {
        "diaBatchSize": "6", "diaDecoyMode": "3", "diaUseRnnCcsModel": "True",
        "intensityThresholdMs1Dia": "35", "intensityThresholdMs2": "11",
        "timsHalfWidth": "5", "timsStep": "2", "timsResolution": "35000",
    },
}

_MQ_QTOF_PRESET: dict[str, str] = {
    "maxCharge": "4", "intensityDetermination": "1", "centroidMatchTol": "10",
    "valleyFactor": "1.1", "advancedPeakSplitting": "True", "mainSearchTol": "10",
    "isotopeMatchTol": "0.005", "isotopeMatchTolInPpm": "False",
    "checkMassDeficit": "False", "intensityDependentCalibration": "True",
    "minScoreForCalibration": "40", "diaInitialPrecMassTolPpm": "15",
    "diaChargeNormalizationLibrary": "False", "diaChargeNormalizationSample": "False",
}
_MQ_CENTROIDS_ON = {"useMs1Centroids": "True", "useMs2Centroids": "True"}
MQ_INSTRUMENT_DEFAULTS: dict[int, dict[str, str]] = {
    MQ_INSTRUMENTS["BrukerTOF"]: {**_MQ_QTOF_PRESET, **_MQ_CENTROIDS_ON, "diaMinMsmsIntensityForQuant": "30"},
    MQ_INSTRUMENTS["SciexTOF"]: dict(_MQ_QTOF_PRESET),
    MQ_INSTRUMENTS["AgilentTOF"]: {**_MQ_QTOF_PRESET, **_MQ_CENTROIDS_ON},
    MQ_INSTRUMENTS["WatersTOF"]: {**_MQ_QTOF_PRESET, **_MQ_CENTROIDS_ON},
}

_MQ_LABEL_CHANNELS: dict[str, tuple[str, ...]] = {
    "TMT2plex": ("126", "127"),
    "TMT6plex": ("126", "127", "128", "129", "130", "131"),
    "TMT8plex": ("126", "127N", "127C", "128", "129N", "129C", "130", "131"),
    "TMT10plex": ("126", "127N", "127C", "128N", "128C", "129N", "129C", "130N", "130C", "131"),
    "TMT11plex": ("131C",),
    "TMTpro16plex": (
        "126", "127N", "127C", "128N", "128C", "129N", "129C", "130N",
        "130C", "131N", "131C", "132N", "132C", "133N", "133C", "134N",
    ),
    "TMTpro18plex": ("134C", "135N"),
    "TMTpro32plex": (
        "127D", "128ND", "128CD", "129ND", "129CD", "130ND", "130CD",
        "131ND", "131CD", "132ND", "132CD", "133ND", "133CD", "134ND",
    ),
    "TMTpro35plex": ("134CD", "135ND", "135CD"),
    "iTRAQ4plex": ("114", "115", "116", "117"),
    "iTRAQ8plex": ("113", "114", "115", "116", "117", "118", "119", "121"),
    "iodoTMT6plex": ("126", "127", "128", "129", "130", "131"),
}
_MQ_PLEX_CHAIN: dict[str, tuple[str, ...]] = {
    "TMT2plex": ("TMT2plex",),
    "TMT6plex": ("TMT6plex",),
    "TMT8plex": ("TMT8plex",),
    "TMT10plex": ("TMT10plex",),
    "TMT11plex": ("TMT10plex", "TMT11plex"),
    "TMTpro16plex": ("TMTpro16plex",),
    "TMTpro18plex": ("TMTpro16plex", "TMTpro18plex"),
    "TMTpro32plex": ("TMTpro16plex", "TMTpro18plex", "TMTpro32plex"),
    "TMTpro35plex": ("TMTpro16plex", "TMTpro18plex", "TMTpro32plex", "TMTpro35plex"),
    "iTRAQ4plex": ("iTRAQ4plex",),
    "iTRAQ8plex": ("iTRAQ8plex",),
    "iodoTMT6plex": ("iodoTMT6plex",),
}
_MQ_CYS_PLEXES = frozenset({"iodoTMT6plex"})
_MQ_SIMPLE_CORRECTIONS = (
    "correctionFactorM2", "correctionFactorM1", "correctionFactorP1", "correctionFactorP2",
)
_MQ_COMPLEX_CORRECTIONS = (
    "correctionFactorM2X13C", "correctionFactorM13C15N", "correctionFactorM13C",
    "correctionFactorM15N", "correctionFactorP15N", "correctionFactorP13C",
    "correctionFactorP15N13C", "correctionFactorP2X13C",
)


def isobaric_channels(plex: str) -> list[tuple[str, str]]:
    """Expand a MaxQuant isobaric plex name into ``(internalLabel, terminalLabel)`` pairs."""
    site = "Cys" if plex in _MQ_CYS_PLEXES else "Lys"
    pairs: list[tuple[str, str]] = []
    for family in _MQ_PLEX_CHAIN[plex]:
        for channel in _MQ_LABEL_CHANNELS[family]:
            terminal = "" if plex in _MQ_CYS_PLEXES else f"{family}-Nter{channel}"
            pairs.append((f"{family}-{site}{channel}", terminal))
    return pairs


def correction_fields(plex: str) -> tuple[str, ...]:
    """Return the isotope impurity correction XML elements required for ``plex``."""
    return _MQ_COMPLEX_CORRECTIONS if plex.startswith("TMTpro") else _MQ_SIMPLE_CORRECTIONS
