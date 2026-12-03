"""Hooks of the builtin tool maxquant (see tool.yaml `hooks:`)."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from topdown_agent.service import staging as _staging
from topdown_agent.service.hookkit import parse_extra_params as _parse_extra_params
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.models import InputError, ParamError, ToolProgress
from topdown_agent.service.mzml_rewrite import decompress_indexed_copy, has_zlib_arrays, leading_orphan_count
from topdown_agent.service.specs import logger

_MQPAR_TEMPLATE = Path(__file__).parent / "resources" / "mqpar-template-2.8.1.0.xml"


# ── MaxQuant catalogs ────────────────────────────────────────────────────────
# Authoritative source is the shipped binary, not documentation:
#   * run types / instruments: `MaxQuantCmd.dll --create` rejects bad values and
#     prints the valid set; the mqpar text values below were read back off the
#     files it generated for every mode.
#   * labels / enzymes: bin/conf/{modifications,enzymes}.xml.
# These MUST be gated here because MaxQuant itself does not validate them:
# verified via --dryrun that a bogus `lcmsRunType` and a nonexistent label name
# are both accepted silently (the run then misbehaves much later), while a
# malformed XML *shape* is rejected. Enum typos are therefore ours to catch.

_MQ_RUN_TYPES: tuple[str, ...] = (
    "Standard", "Reporter MS2", "Reporter MS3", "NeuCode", "BoxCar",
    "TIMS-DDA", "MaxDIA", "TIMS-MaxDIA", "BoxCar MaxDIA", "Diagonal DIA",
    "FAIMS", "FAIMS-Reporter-MS2", "FAIMS-Reporter-MS3",
)


_MQ_REPORTER_RUN_TYPES = frozenset({
    "Reporter MS2", "Reporter MS3", "FAIMS-Reporter-MS2", "FAIMS-Reporter-MS3",
})


_MQ_DIA_RUN_TYPES = frozenset({
    "MaxDIA", "TIMS-MaxDIA", "BoxCar MaxDIA", "Diagonal DIA",
})


# --instrumentType <code> -> the integer msInstrument written into mqpar.
_MQ_INSTRUMENTS: dict[str, int] = {
    "ThermoOrbitrap": 0, "BrukerTOF": 1, "SciexTOF": 2, "AgilentTOF": 3,
    "BrukerTIMS": 4, "ThermoAstral": 5, "WatersTOF": 6,
}


# Companion fields MaxQuant's own --create writes when a mode is selected. Only
# the deltas vs Standard are listed; they are applied to every parameterGroup
# BEFORE user params, so an explicitly-set param always wins. Measured by
# diffing `--create` output for each mode against the Standard one.
_MQ_RUN_TYPE_DEFAULTS: dict[str, dict[str, str]] = {
    "Reporter MS2": {"reporterMassTolerance": "0.003", "reporterPif": "0",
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


# Reporter MS3 / the FAIMS reporter variants take the same reporter defaults.
for _rt in ("Reporter MS3", "FAIMS-Reporter-MS2", "FAIMS-Reporter-MS3"):
    _MQ_RUN_TYPE_DEFAULTS[_rt] = dict(_MQ_RUN_TYPE_DEFAULTS["Reporter MS2"])


# TIMS-MaxDIA / BoxCar MaxDIA = the TIMS block plus the MaxDIA block.
for _rt in ("TIMS-MaxDIA", "BoxCar MaxDIA"):
    _MQ_RUN_TYPE_DEFAULTS[_rt] = {
        **_MQ_RUN_TYPE_DEFAULTS["TIMS-DDA"], **_MQ_RUN_TYPE_DEFAULTS["MaxDIA"],
    }


_MQ_RUN_TYPE_DEFAULTS["TIMS-MaxDIA"].update(
    {"intensityThresholdMs1Dia": "35", "intensityThresholdMs2": "11",
     "diaUseRnnCcsModel": "True"})


del _rt


# Companion fields MaxQuant's own --create writes for each Q-TOF --instrumentType
# (BQ/SC/AQ/WQ), as deltas vs the Orbitrap (TO) --create output of 2.8.1.0 —
# measured by diffing the generated mqpar files, not chosen here. msInstrument
# itself is written from ms_instrument; the fragment tolerances (msmsParams) are
# not part of the preset and stay per-analyzer. Applied before user params.
_MQ_QTOF_PRESET: dict[str, str] = {
    "maxCharge": "4", "intensityDetermination": "1", "centroidMatchTol": "10",
    "valleyFactor": "1.1", "advancedPeakSplitting": "True", "mainSearchTol": "10",
    "isotopeMatchTol": "0.005", "isotopeMatchTolInPpm": "False",
    "checkMassDeficit": "False", "intensityDependentCalibration": "True",
    "minScoreForCalibration": "40", "diaInitialPrecMassTolPpm": "15",
    "diaChargeNormalizationLibrary": "False", "diaChargeNormalizationSample": "False",
}


_MQ_CENTROIDS_ON = {"useMs1Centroids": "True", "useMs2Centroids": "True"}


_MQ_INSTRUMENT_DEFAULTS: dict[int, dict[str, str]] = {
    _MQ_INSTRUMENTS["BrukerTOF"]: {**_MQ_QTOF_PRESET, **_MQ_CENTROIDS_ON,
                                   "diaMinMsmsIntensityForQuant": "30"},
    _MQ_INSTRUMENTS["SciexTOF"]: dict(_MQ_QTOF_PRESET),
    _MQ_INSTRUMENTS["AgilentTOF"]: {**_MQ_QTOF_PRESET, **_MQ_CENTROIDS_ON},
    _MQ_INSTRUMENTS["WatersTOF"]: {**_MQ_QTOF_PRESET, **_MQ_CENTROIDS_ON},
}


# Reporter-ion channel suffixes per label family (conf/modifications.xml). A
# higher plex EXTENDS the one below it rather than redefining every channel —
# e.g. TMT11plex ships only "131C" and reuses TMT10plex's ten.
_MQ_LABEL_CHANNELS: dict[str, tuple[str, ...]] = {
    "TMT2plex": ("126", "127"),
    "TMT6plex": ("126", "127", "128", "129", "130", "131"),
    "TMT8plex": ("126", "127N", "127C", "128", "129N", "129C", "130", "131"),
    "TMT10plex": ("126", "127N", "127C", "128N", "128C",
                  "129N", "129C", "130N", "130C", "131"),
    "TMT11plex": ("131C",),
    "TMTpro16plex": ("126", "127N", "127C", "128N", "128C", "129N", "129C", "130N",
                     "130C", "131N", "131C", "132N", "132C", "133N", "133C", "134N"),
    "TMTpro18plex": ("134C", "135N"),
    "TMTpro32plex": ("127D", "128ND", "128CD", "129ND", "129CD", "130ND", "130CD",
                     "131ND", "131CD", "132ND", "132CD", "133ND", "133CD", "134ND"),
    "TMTpro35plex": ("134CD", "135ND", "135CD"),
    "iTRAQ4plex": ("114", "115", "116", "117"),
    "iTRAQ8plex": ("113", "114", "115", "116", "117", "118", "119", "121"),
    "iodoTMT6plex": ("126", "127", "128", "129", "130", "131"),
}


# Which families compose each selectable plex, in channel order.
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


_MQ_PLEXES: tuple[str, ...] = tuple(_MQ_PLEX_CHAIN)


# iodoTMT alkylates cysteine, so it has no peptide-N-terminal counterpart: its
# channels carry an internal (Cys) label only, with terminalLabel left empty.
_MQ_CYS_PLEXES = frozenset({"iodoTMT6plex"})


# MaxQuant 2.8 serialises IsobaricLabelInfo in two shapes. The "simple" one
# carries four neighbour-correction factors; TMTpro reagents mix C- and N-type
# reporters, so 2.4.0.0 added a "complex" set naming each isotope contribution
# (CHANGELOG: "support for TMT pro correction factors"). Writing the simple set
# for a TMTpro plex leaves the C/N contributions unaddressable.
_MQ_SIMPLE_CORRECTIONS = (
    "correctionFactorM2", "correctionFactorM1",
    "correctionFactorP1", "correctionFactorP2",
)


_MQ_COMPLEX_CORRECTIONS = (
    "correctionFactorM2X13C", "correctionFactorM13C15N", "correctionFactorM13C",
    "correctionFactorM15N", "correctionFactorP15N", "correctionFactorP13C",
    "correctionFactorP15N13C", "correctionFactorP2X13C",
)


def _mq_isobaric_channels(plex: str) -> list[tuple[str, str]]:
    """Expand a plex name into ordered ``(internalLabel, terminalLabel)`` pairs."""
    site = "Cys" if plex in _MQ_CYS_PLEXES else "Lys"
    pairs: list[tuple[str, str]] = []
    for family in _MQ_PLEX_CHAIN[plex]:
        for channel in _MQ_LABEL_CHANNELS[family]:
            terminal = "" if plex in _MQ_CYS_PLEXES else f"{family}-Nter{channel}"
            pairs.append((f"{family}-{site}{channel}", terminal))
    return pairs


def _mq_correction_fields(plex: str) -> tuple[str, ...]:
    """Correction-factor field names for a plex (TMTpro needs the complex set)."""
    return _MQ_COMPLEX_CORRECTIONS if plex.startswith("TMTpro") else _MQ_SIMPLE_CORRECTIONS


_MQ_INSTRUMENT_NAMES = {v: k for k, v in _MQ_INSTRUMENTS.items()}


# Which instruments can plausibly have produced a given raw format. .d is
# Bruker-native (both the Q-TOF and the timsTOF families write it), .raw is
# Thermo-native; mzML is vendor-neutral and constrains nothing.
_MQ_FORMAT_INSTRUMENTS: dict[str, frozenset[int]] = {
    ".d": frozenset({1, 4}),    # BrukerTOF, BrukerTIMS
    ".raw": frozenset({0, 5}),  # ThermoOrbitrap, ThermoAstral
}


def _mq_effective_instrument(params: dict) -> int:
    """msInstrument that will actually be written (explicit > run-type default)."""
    explicit = params.get("ms_instrument")
    if explicit is not None:
        return _MQ_INSTRUMENTS[str(explicit)]
    run_type = str(params.get("lcms_run_type") or "Standard")
    default = _MQ_RUN_TYPE_DEFAULTS.get(run_type, {}).get("msInstrument")
    return int(default) if default is not None else 0  # template default


def _mq_split_mods(value: object) -> list[str]:
    return [x.strip() for x in str(value or "").split(";") if x.strip()]


def _mq_set_text(parent: ET.Element, path: str, value: object) -> None:
    el = parent.find(path)
    if el is not None:
        el.text = str(value)


def _mq_repopulate(parent: ET.Element, path: str, child_tag: str, values: list[str]) -> None:
    container = parent.find(path)
    if container is None:
        return
    for child in list(container):
        container.remove(child)
    for v in values:
        ET.SubElement(container, child_tag).text = str(v)


def _apply_extra_mqpar(root: ET.Element, extra: Any) -> None:
    """Apply an ``extra_mqpar`` block (``xpath = value``) to the rendered tree.

    mqpar.xml has ~150 root fields and ~280 per parameterGroup; the ParamDefs
    above model the ~50 that matter, so this is the hatch for the rest. Paths
    are ElementTree paths relative to the document root, e.g.
    ``numThreads`` or ``parameterGroups/parameterGroup/maxCharge``; every
    match is set (so a per-group path hits all groups).

    A path that matches nothing raises instead of being dropped — a silently
    ignored knob is exactly the failure mode this hatch exists to avoid.
    """
    for path, value in _parse_extra_params(extra).items():
        rel = path if path.startswith(".") else f"./{path}"
        targets = root.findall(rel)
        if not targets:
            raise ParamError(
                f"extra_mqpar path {path!r} matches no element in mqpar.xml; "
                "use a path relative to the document root, e.g. 'numThreads' "
                "or 'parameterGroups/parameterGroup/maxCharge'"
            )
        for el in targets:
            el.text = value


def _render_maxquant_mqpar(params: dict, raw_files: tuple[Path, ...], output_dir: Path) -> str:
    """Patch the checked-in 2.8.1.0 template with our high-level params -> mqpar.xml string."""
    tree = ET.parse(_MQPAR_TEMPLATE)
    root = tree.getroot()

    _mq_set_text(root, "./fastaFiles/FastaFileInfo/fastaFilePath", params["fasta_path"])
    _mq_set_text(root, "./fastaFiles/FastaFileInfo/identifierParseRule",
                 params.get("fasta_identifier_parse_rule", r">(\S+)"))
    _mq_set_text(root, "./fastaFiles/FastaFileInfo/taxonomyParseRule", "")

    _mq_set_text(root, "./numThreads", int(v) if (v := params.get("threads")) is not None else 8)
    _mq_set_text(root, "./peptideFdr", float(params.get("psm_fdr", 0.01)))
    _mq_set_text(root, "./proteinFdr", float(params.get("protein_fdr", 0.01)))
    _mq_set_text(root, "./minPeptideLength", int(params.get("min_peptide_length", 7)))
    _mq_set_text(root, "./matchBetweenRuns",
                 "True" if params.get("match_between_runs") else "False")
    if params.get("match_between_runs"):
        # The template was made with MBR off, so both windows are 0 there: MBR
        # switched on with them left at 0 matches nothing (no MULTI-MATCH in
        # evidence.txt). Apply MaxQuant's own MBR defaults unless set.
        for key, path, default in (("matching_time_window", "./matchingTimeWindow", 0.7),
                                   ("alignment_time_window", "./alignmentTimeWindow", 20.0)):
            if params.get(key) is None:
                _mq_set_text(root, path, default)

    # Root-level optional knobs: only written when set, so the template's
    # proven defaults survive for anyone who leaves them alone.
    for key, path, kind in (
        ("site_fdr", "./siteFdr", "float"),
        ("max_peptide_mass", "./maxPeptideMass", "float"),
        ("min_razor_peptides", "./minRazorPeptides", "int"),
        ("min_unique_peptides", "./minUniquePeptides", "int"),
        ("min_ratio_count", "./minRatioCount", "int"),
        ("matching_time_window", "./matchingTimeWindow", "float"),
        ("alignment_time_window", "./alignmentTimeWindow", "float"),
        ("andromeda_cache_size", "./andromedaCacheSize", "int"),
        ("decoy_mode", "./decoyMode", "str"),
        ("ibaq", "./ibaq", "bool"),
        ("ibaq_log_fit", "./ibaqLogFit", "bool"),
        ("top3", "./top3", "bool"),
        ("include_contaminants", "./includeContaminants", "bool"),
        ("second_peptide", "./secondPeptide", "bool"),
        ("use_delta_score", "./useDeltaScore", "bool"),
        ("dependent_peptides", "./dependentPeptides", "bool"),
        ("match_unidentified_features", "./matchUnidentifiedFeatures", "bool"),
        ("write_mztab", "./writeMzTab", "bool"),
        ("write_all_peptides_table", "./writeAllPeptidesTable", "bool"),
        ("separate_lfq", "./separateLfq", "bool"),
        ("advanced_ratios", "./advancedRatios", "bool"),
    ):
        value = params.get(key)
        if value is None:
            continue
        if kind == "bool":
            _mq_set_text(root, path, "True" if value else "False")
        elif kind == "int":
            _mq_set_text(root, path, int(value))
        elif kind == "float":
            _mq_set_text(root, path, float(value))
        else:
            _mq_set_text(root, path, str(value))

    exps = [Path(r).stem for r in raw_files]
    n = len(raw_files)
    _mq_repopulate(root, "./filePaths", "string", [str(r) for r in raw_files])
    _mq_repopulate(root, "./experiments", "string", exps)
    _mq_repopulate(root, "./fractions", "short", ["32767"] * n)
    _mq_repopulate(root, "./ptms", "boolean", ["False"] * n)
    _mq_repopulate(root, "./paramGroupIndices", "int", ["0"] * n)
    _mq_repopulate(root, "./referenceChannel", "string", [""] * n)

    # MaxLFQ needs >=2 samples (it builds a cross-sample normalization graph).
    # With a single raw, lfqMode=1 DEADLOCKS MaxQuant at graph setup (verified),
    # and LFQ is meaningless anyway -> force lfqMode=0 for single-sample runs.
    lfq_mode = "1" if (params.get("lfq") and len(raw_files) >= 2) else "0"
    run_type = str(params.get("lcms_run_type") or "Standard")
    plex = str(params.get("isobaric_labels") or "").strip()
    effective_instrument = _mq_effective_instrument(params)
    for pg in root.findall("./parameterGroups/parameterGroup"):
        # Mode first: MaxQuant's own --create writes a block of companion
        # defaults per run type (TIMS tolerances, reporter tolerances, DIA
        # batching). Apply them before user params so an explicit value wins.
        _mq_set_text(pg, "lcmsRunType", run_type)
        for field, value in _MQ_RUN_TYPE_DEFAULTS.get(run_type, {}).items():
            _mq_set_text(pg, field, value)
        # Instrument family next (more specific than the mode); its preset is
        # keyed on the instrument that will be written, explicit or inherited.
        for field, value in _MQ_INSTRUMENT_DEFAULTS.get(effective_instrument, {}).items():
            _mq_set_text(pg, field, value)

        _mq_set_text(pg, "maxMissedCleavages", int(params.get("max_missed_cleavages", 2)))
        _mq_set_text(pg, "lfqMode", lfq_mode)
        _mq_repopulate(pg, "enzymes", "string", [str(params.get("enzyme", "Trypsin/P"))])
        _mq_repopulate(pg, "fixedModifications", "string", _mq_split_mods(params.get("fixed_mods")))
        _mq_repopulate(pg, "variableModifications", "string",
                       _mq_split_mods(params.get("variable_mods")))

        # Isobaric (TMT/iTRAQ) channels. Expanded from the plex name so the
        # caller never hand-writes 18 label pairs; empty plex clears the block.
        labels = pg.find("isobaricLabels")
        if labels is not None and plex:
            for child in list(labels):
                labels.remove(child)
            corrections = _mq_correction_fields(plex)
            for internal, terminal in _mq_isobaric_channels(plex):
                info = ET.SubElement(labels, "IsobaricLabelInfo")
                ET.SubElement(info, "internalLabel").text = internal
                ET.SubElement(info, "terminalLabel").text = terminal
                for factor in corrections:
                    ET.SubElement(info, factor).text = "0"
                ET.SubElement(info, "tmtLike").text = "True"

        # SILAC / metabolic labels: one <string> per channel in light, medium,
        # heavy order (index 0..2), ';'-separated within a channel. The light
        # channel is normally an empty string. Written '|'-separated by us:
        # '|Arg6;Lys4|Arg10;Lys8' is a 3-plex with an unlabelled light channel.
        if params.get("label_mods") is not None:
            channels = [c.strip() for c in str(params["label_mods"]).split("|")]
            _mq_repopulate(pg, "labelMods", "string", channels)

        # MaxDIA needs one label index per quantification channel; a DIA run
        # left with an empty list matches nothing. --create writes <int>0</int>
        # for the single-channel (label-free) case.
        if run_type in _MQ_DIA_RUN_TYPES:
            n_channels = int(params.get("multiplicity") or 1)
            _mq_repopulate(pg, "diaLabelIndsForLibraryMatch", "int",
                           [str(i) for i in range(n_channels)])

        for key, field, kind in (
            ("main_search_tol_ppm", "mainSearchTol", "float"),
            ("first_search_tol_ppm", "firstSearchTol", "float"),
            ("isotope_match_tol", "isotopeMatchTol", "float"),
            ("max_charge", "maxCharge", "int"),
            ("max_var_mods", "maxNmods", "int"),
            ("enzyme_mode", "enzymeMode", "int"),
            ("multiplicity", "multiplicity", "int"),
            ("max_labeled_aa", "maxLabeledAa", "int"),
            ("ms_instrument", "msInstrument", "instrument"),
            ("reporter_mass_tolerance", "reporterMassTolerance", "float"),
            ("reporter_pif", "reporterPif", "float"),
            ("reporter_normalization", "reporterNormalization", "int"),
            ("filter_pif", "filterPif", "bool"),
            ("fast_lfq", "fastLfq", "bool"),
            ("lfq_min_ratio_count", "lfqMinRatioCount", "int"),
            ("lfq_norm_type", "lfqNormType", "int"),
            ("dia_library_type", "diaLibraryType", "int"),
            ("dia_initial_prec_mass_tol_ppm", "diaInitialPrecMassTolPpm", "float"),
            ("dia_initial_frag_mass_tol_ppm", "diaInitialFragMassTolPpm", "float"),
        ):
            value = params.get(key)
            if value is None:
                continue
            if kind == "instrument":
                _mq_set_text(pg, field, _MQ_INSTRUMENTS[str(value)])
            elif kind == "bool":
                _mq_set_text(pg, field, "True" if value else "False")
            elif kind == "int":
                _mq_set_text(pg, field, int(value))
            else:
                _mq_set_text(pg, field, float(value))

        for key, field in (("dia_library_paths", "diaLibraryPaths"),
                           ("dia_evidence_paths", "diaEvidencePaths"),
                           ("dia_msms_paths", "diaMsmsPaths")):
            value = params.get(key)
            if value:
                _mq_repopulate(pg, field, "string", [str(v) for v in value])

    # NOTE: fragment tolerance (msmsParamsArray/msmsParams/MatchTolerance) is
    # deliberately NOT overwritten. MaxQuant keeps one block per analyzer type
    # with unit-varying tolerances (ITMS = 0.5 Da, FTMS/TOF = ppm). Blanket-
    # setting every block to one ppm value put 20 Da on the ITMS block and hung
    # the search (combinatorial blowup). The template's proven per-analyzer
    # defaults are left untouched — reach them through `extra_mqpar` if needed.

    # Applied last so the hatch wins over everything rendered above.
    _apply_extra_mqpar(root, params.get("extra_mqpar"))

    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + body


_MQ_SPECTRA_EXTS = (".raw", ".d", ".mzml")


_MQ_STAGING_NOTES = "maxquant_staging_notes.json"


def _mq_record_staging(output_dir: Path, name: str, dropped: int) -> None:
    """Record (or clear) that `dropped` leading MS2 were left out of the staged copy of `name`."""
    from topdown_agent.service import beneath_io

    try:
        notes = json.loads(beneath_io.read_text(output_dir, _MQ_STAGING_NOTES))
    except (OSError, ValueError):
        notes = {}
    if dropped:
        notes[name] = dropped
        logger.warning("maxquant: dropped %d MS2 spectra before the first MS1 from the staged copy of %s",
                       dropped, name)
    elif notes.pop(name, None) is None:
        return
    if notes:
        beneath_io.write_text_atomic(
            output_dir, _MQ_STAGING_NOTES, json.dumps(notes, ensure_ascii=False), mkdir_parents=False,
        )
    else:
        with contextlib.suppress(FileNotFoundError):
            beneath_io.drop_entry(output_dir, _MQ_STAGING_NOTES)


def log_facts(log: Path, params: dict[str, Any]) -> dict[str, Any]:
    """Receipt fact for spectra the staging step left out (see _stage_maxquant_raw)."""
    del params
    try:
        notes = json.loads((Path(log).parent / _MQ_STAGING_NOTES).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not notes:
        return {}
    return {"maxquant_staging": {
        "dropped_leading_ms2": notes,
        "message": ("Dropped " + "; ".join(f"{n} MS2 spectra located before the first MS1 in {f}"
                                          for f, n in notes.items())
                    + " from the copy given to MaxQuant (MaxQuant fails on them); the original files "
                      "are unchanged. In MaxQuant's output the scan number of a later spectrum is "
                      "the original spectrum index minus the dropped count (native ids are unchanged)."),
    }}


def _place_raw_file(real_src: Path, dst: Path) -> str:
    """Place a real spectra file at ``dst`` via CoW clone, hardlink, or copy (D-340)."""
    if _staging.try_clone(real_src, dst):
        kind = "cow"
    else:
        try:
            os.link(real_src, dst)
            kind = "hardlink"
        except OSError:
            _staging.copy_path(real_src, dst)
            kind = "copy"
    _staging.register_created(real_src, dst, kind)
    return kind


def _stage_maxquant_raw(src: Path, output_dir: Path) -> Path:
    """Copy a spectra input into output_dir as a REAL file.

    Two hard constraints from MaxQuant 2.8.1.0:
      * no fixedCombinedFolder -> the `combined` output lands next to the raw,
        so raw must live inside output_dir;
      * SDRF instrument detection (Sdrf.GetInstrumentName) throws
        NullReferenceException on a *symlinked* .raw, so a symlink will not do —
        the file must be a real copy. (Verified: symlink crashes, copy runs.)
    """
    dst = output_dir / src.name
    real_src = src.resolve()  # follow symlink to the real file BEFORE any unlink
    if dst.exists() and not dst.is_symlink() and dst.samefile(real_src):
        return dst  # already the real file at the right place (e.g. re-render)
    # Anything else at dst (a symlink, or a stale/truncated leftover from a
    # prior run) must be removed and re-copied fresh — never silently reused.
    if dst.is_symlink() or dst.exists():
        _staging.remove_leftover(dst, real_src, root=output_dir)
    if real_src.is_dir():  # Bruker .d
        _staging.copy_path(real_src, dst)
        return dst
    # MaxQuant 2.8.1 cannot read zlib-compressed mzML on Linux (indexed: an
    # InvalidDataException in DecompressZlib at once; unindexed: no progress).
    # The same spectra uncompressed and indexed load — so stage that instead.
    # MaxQuant 2.8.1 also dies (index out of range in GetClosestMs1IndForMs2Ind)
    # on an MS2 that comes before the first MS1 — a file cut by retention time
    # often starts that way. Such files are staged as a rewrite without those
    # spectra; the original is untouched and the count is recorded as a note.
    if real_src.suffix.lower() == ".mzml":
        zlib_arrays = has_zlib_arrays(real_src)
        orphans = leading_orphan_count(real_src)
        _mq_record_staging(output_dir, src.name, orphans)
        if zlib_arrays or orphans:
            decompress_indexed_copy(real_src, dst, inflate=zlib_arrays, drop_leading=orphans)
            return dst
    # A hard link is a real directory entry, not a symlink, so it satisfies
    # both constraints without copying large spectra files. Cross-device or
    # link-refusing mounts fall back to a copy.
    _place_raw_file(real_src, dst)
    return dst


def build_command(params: dict, inputs: tuple[Path, ...], output_dir: Path) -> list[str]:
    """Not declarable: it stages each spectra file as a real copy and renders mqpar.xml from an XML template."""
    # fasta_path is required but build_command can be reached without a prior
    # validate_inputs (previews, direct callers) — surface the missing param
    # instead of a bare KeyError from the renderer.
    if not str(params.get("fasta_path") or "").strip():
        raise InputError(
            "MaxQuant requires fasta_path (a target-only protein FASTA — "
            "MaxQuant builds its reverse decoys internally)")
    spectra = [p for p in inputs if p.suffix.lower() in _MQ_SPECTRA_EXTS]
    # MaxQuant keys experiments/filePaths by filename; two inputs sharing a
    # basename would collapse to one staged file and silently drop a sample.
    seen: dict[str, Path] = {}
    for p in spectra:
        prior = seen.get(p.name)
        if prior is not None and prior.resolve() != p.resolve():
            raise InputError(
                f"MaxQuant: two inputs share basename {p.name!r} "
                f"({prior} vs {p}); rename one so experiments stay distinct")
        seen[p.name] = p
    if _previewing():
        raw_files = tuple(output_dir / p.name for p in spectra)
    else:
        from topdown_agent.service import beneath_io
        beneath_io.ensure_root_dir(output_dir)
        raw_files = tuple(_stage_maxquant_raw(p, output_dir) for p in spectra)
    mqpar_path = output_dir / "mqpar.xml"
    mqpar_text = _render_maxquant_mqpar(params, raw_files, output_dir)
    if not _previewing():
        from topdown_agent.service import beneath_io
        beneath_io.write_text_atomic(output_dir, "mqpar.xml", mqpar_text, mkdir_parents=False)

    binary = str(params["binary_path"])
    launcher = params.get("launcher_path")
    prefix = [str(launcher), binary] if launcher else [binary]
    return [*prefix, str(mqpar_path)]


def validate_inputs(inputs: tuple[Path, ...], params: dict) -> None:
    spectra = [p for p in inputs if p.suffix.lower() in _MQ_SPECTRA_EXTS]
    if not spectra:
        raise InputError("MaxQuant requires at least one .raw/.d/.mzML input")
    fasta = str(params.get("fasta_path", "")).strip()
    if not fasta or not Path(fasta).exists():
        raise InputError(f"MaxQuant fasta_path missing or not found: {fasta!r}")

    # Acquisition-mode coherence. MaxQuant accepts an unknown lcmsRunType and a
    # reporter run with zero channels WITHOUT complaining (verified: --dryrun
    # plans the identical 45 jobs either way) and only produces junk hours
    # later, so these have to be caught here.
    run_type = str(params.get("lcms_run_type") or "Standard")
    if run_type not in _MQ_RUN_TYPES:
        raise InputError(
            f"MaxQuant: unknown lcms_run_type {run_type!r}; "
            f"expected one of {', '.join(_MQ_RUN_TYPES)}")

    plex = str(params.get("isobaric_labels") or "").strip()
    if plex and plex not in _MQ_PLEX_CHAIN:
        raise InputError(
            f"MaxQuant: unknown isobaric_labels {plex!r}; "
            f"expected one of {', '.join(_MQ_PLEXES)}")
    if run_type in _MQ_REPORTER_RUN_TYPES and not plex:
        raise InputError(
            f"MaxQuant: lcms_run_type {run_type!r} is an isobaric-labelling mode "
            f"but isobaric_labels is empty — set the plex (e.g. TMT10plex), "
            f"otherwise MaxQuant runs with zero reporter channels and quantifies nothing")
    if plex and run_type not in _MQ_REPORTER_RUN_TYPES:
        raise InputError(
            f"MaxQuant: isobaric_labels={plex!r} needs a reporter run type "
            f"(one of {', '.join(sorted(_MQ_REPORTER_RUN_TYPES))}), got {run_type!r}")

    instrument = params.get("ms_instrument")
    if instrument is not None and str(instrument) not in _MQ_INSTRUMENTS:
        raise InputError(
            f"MaxQuant: unknown ms_instrument {instrument!r}; "
            f"expected one of {', '.join(_MQ_INSTRUMENTS)}")

    # Raw format vs instrument. Peak detection is tuned per instrument family,
    # so reading Bruker .d as a Thermo Orbitrap (the template default) does not
    # fail — it just detects features badly. Catch the contradiction up front.
    effective = _mq_effective_instrument(params)
    for path in spectra:
        allowed = _MQ_FORMAT_INSTRUMENTS.get(path.suffix.lower())
        if allowed and effective not in allowed:
            names = ", ".join(sorted(_MQ_INSTRUMENT_NAMES[i] for i in allowed))
            hint = (" (or pick a TIMS run type, which selects BrukerTIMS itself)"
                    if path.suffix.lower() == ".d" else "")
            raise InputError(
                f"MaxQuant: {path.name} is a {path.suffix.lower()} file but the run "
                f"resolves to ms_instrument={_MQ_INSTRUMENT_NAMES[effective]}; "
                f"set ms_instrument to one of {names}{hint}")

    # An external-library MaxDIA run with no library silently degrades; require
    # the paths that the chosen library type implies.
    if run_type in _MQ_DIA_RUN_TYPES and params.get("dia_library_type") in (1, 2):
        has_library = any(params.get(k) for k in
                          ("dia_library_paths", "dia_evidence_paths", "dia_msms_paths"))
        if not has_library:
            raise InputError(
                "MaxQuant: dia_library_type selects an external library but none of "
                "dia_library_paths / dia_evidence_paths / dia_msms_paths is set")

    multiplicity = params.get("multiplicity")
    label_mods = params.get("label_mods")
    if multiplicity in (2, 3) and not str(label_mods or "").strip():
        raise InputError(
            "MaxQuant: multiplicity>1 declares a SILAC experiment but label_mods is "
            "empty — the extra channels would carry no labels")
    if label_mods is not None and multiplicity is not None:
        # labelMods is positional: index 0/1/2 = light/medium/heavy. A list that
        # is shorter than multiplicity leaves a channel unlabelled.
        n_channels = len(str(label_mods).split("|"))
        if n_channels != int(multiplicity):
            raise InputError(
                f"MaxQuant: label_mods describes {n_channels} channel(s) but "
                f"multiplicity is {multiplicity}; they must agree "
                f"(light channel is usually empty, e.g. '|Arg6;Lys4' for multiplicity=2)")


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    """Coarse progress from MaxQuant stdout keywords (mirrors _parse_diann_progress)."""
    del params, status
    text = line.strip()
    markers = (
        ("Testing fasta", 5.0), ("Feature detect", 25.0), ("Calculating peak", 40.0),
        ("Andromeda", 55.0), ("Matching between runs", 75.0),
        ("Label-free", 85.0), ("Finish writing tables", 98.0),
    )
    for needle, pct in markers:
        if needle.lower() in text.lower():
            return ToolProgress(
                tool="maxquant",
                status="completed" if pct >= 98.0 else "running",
                message=text[:120],
                timestamp="",
                elapsed_seconds=elapsed,
                percent=pct,
                last_log_line=text[:200],
            )
    return None
