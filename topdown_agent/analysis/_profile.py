from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path


def detect_ptm_mode_from_params(toppic_params: dict) -> str:
    """Classify TopPIC search mode from its TSV parameter block.

    Returns one of "no_ptm", "ptm_light", "ptm_heavy".
    Defaults to "no_ptm" when inputs are missing or ambiguous.

    Rules (v1):
    - No mod file (absent or empty/whitespace) → always "no_ptm" regardless of num_shift.
    - Mod file present + num_shift <= 1        → "ptm_light".
    - Mod file present + num_shift >= 2        → "ptm_heavy".
    """
    mod_file = toppic_params.get("mod_file_name")
    if mod_file is None or not str(mod_file).strip():
        return "no_ptm"
    try:
        num_shift = int(toppic_params.get("num_shift") or 1)
    except (TypeError, ValueError):
        num_shift = 1
    return "ptm_heavy" if num_shift >= 2 else "ptm_light"


# CV term families that identify the vendor. These are parent terms in the
# PSI-MS CV; any child (specific instrument model) also counts.
_THERMO_CV_ACCESSIONS = {"MS:1000483"}
_BRUKER_CV_ACCESSIONS = {"MS:1000122"}

# A compact list of common instrument-model cvParams we classify directly,
# avoiding a full ontology lookup. Add entries as new instruments show up.
_ORBITRAP_MODEL_ACCESSIONS = {
    "MS:1002732",  # Orbitrap Fusion Lumos
    "MS:1000484",  # Orbitrap
    "MS:1001910",  # LTQ Orbitrap Elite
    "MS:1001911",  # Q Exactive
    "MS:1002523",  # Q Exactive HF
    "MS:1002416",  # Orbitrap Fusion
    "MS:1003028",  # Orbitrap Eclipse
    "MS:1002877",  # Orbitrap Exploris 480
}
_QTOF_MODEL_ACCESSIONS = {
    "MS:1001486",  # Bruker Daltonics maXis II
    "MS:1001485",  # Bruker Daltonics maXis
    "MS:1001547",  # impact II
}


def detect_instrument_class_from_mzml(path: str) -> str:
    """Return "orbitrap" / "qtof" / "unknown" based on mzML cvParam accessions.

    We only look inside <instrumentConfiguration>; first vendor hit wins.
    Missing file, malformed XML, or unknown accession all map to "unknown"
    — the "do not guess" design principle.
    """
    try:
        if not Path(path).exists():
            return "unknown"
        ns = "http://psi.hupo.org/ms/mzml"
        tag_ic_list_ns = f"{{{ns}}}instrumentConfigurationList"
        tag_cv_ns = f"{{{ns}}}cvParam"
        for _event, elem in ET.iterparse(path, events=("end",)):
            if elem.tag == tag_ic_list_ns:
                for cv in elem.iter(tag_cv_ns):
                    acc = cv.get("accession", "")
                    if acc in _ORBITRAP_MODEL_ACCESSIONS or acc in _THERMO_CV_ACCESSIONS:
                        return "orbitrap"
                    if acc in _QTOF_MODEL_ACCESSIONS or acc in _BRUKER_CV_ACCESSIONS:
                        return "qtof"
                elem.clear()
                return "unknown"
            # Accept namespaceless fixtures too (minimal test XML may drop ns on
            # some elements).
            if elem.tag.endswith("instrumentConfigurationList"):
                for cv in elem.iter():
                    if cv.tag.endswith("cvParam"):
                        acc = cv.get("accession", "")
                        if acc in _ORBITRAP_MODEL_ACCESSIONS or acc in _THERMO_CV_ACCESSIONS:
                            return "orbitrap"
                        if acc in _QTOF_MODEL_ACCESSIONS or acc in _BRUKER_CV_ACCESSIONS:
                            return "qtof"
                return "unknown"
    except (ET.ParseError, OSError):
        return "unknown"
    return "unknown"


# Suffix strippers that map a TopFD/TopPIC artefact filename back to the
# original mzML basename.
_TOPFD_SUFFIXES = ("_ms2.feature", "_ms1.feature", "_ms2.msalign", "_ms1.msalign")


def resolve_sibling_mzml_instrument(artefact_path: str) -> str:
    """Locate a sibling <base>.mzML next to a TopFD/TopPIC artefact and return
    its instrument_class. When no sibling is found, return "unknown"."""
    p = Path(artefact_path)
    stem = p.name
    for suf in _TOPFD_SUFFIXES:
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    else:
        stem = p.stem
    candidate = p.parent / f"{stem}.mzML"
    return detect_instrument_class_from_mzml(str(candidate))
