"""Tools 5-10: the arithmetic. pyOpenMS for masses and peaks, matchms for spectra.

This is the part of the surface nobody else publishes as MCP (§5.2): it is
computation over data the caller supplies or over a file already inside the
workspace, and it starts nothing.

**Both libraries are imported lazily, inside the call.** They are heavy
(pyOpenMS took 1.05 s to import on this machine, matchms pulls numba) and the
catalogue half of this server must stay usable on a deployment where only one
of them is installed. A missing library is reported as a missing library, with
the name of the package — never as an empty result.
"""
from __future__ import annotations

import locale
from typing import Any, Sequence

from .workspace import Workspace


class DependencyMissing(RuntimeError):
    """An optional scientific library this tool needs is not installed."""


def _pyopenms():
    """Import pyOpenMS and put ``LC_CTYPE`` back the way it was.

    Importing pyOpenMS runs OpenMS' C++ initialisation, which calls
    ``setlocale(LC_ALL, "C")``. Measured on this worktree with pyopenms 3.3.0::

        before import: UTF-8            ('C', 'UTF-8')
        after  import: ANSI_X3.4-1968   (None, None)

    From then on every ``open()`` / ``read_text()`` in the process that did not
    name an encoding decodes as ASCII — including
    ``templates/loader.py:274``, which is how this was found: calling
    ``ms_peak_pick`` and then ``list_workflow_templates`` in one session raised
    ``UnicodeDecodeError`` on the first template with an em dash in it.

    Only ``LC_CTYPE`` is restored. ``LC_NUMERIC`` is left at OpenMS' "C",
    because that one decides the decimal separator its own parsers use.
    """
    saved = locale.setlocale(locale.LC_CTYPE)
    try:
        import pyopenms
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise DependencyMissing(
            "pyopenms is not installed; install the [mcp] group from requirements.txt"
        ) from exc
    finally:
        if locale.setlocale(locale.LC_CTYPE) != saved:
            locale.setlocale(locale.LC_CTYPE, saved)
    return pyopenms


def _matchms():
    try:
        import matchms
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise DependencyMissing(
            "matchms is not installed; install the [mcp] group from requirements.txt"
        ) from exc
    return matchms


# ── 5. theoretical masses ───────────────────────────────────────────────────

def theoretical_masses(sequence: str, charges: Sequence[int] = (1, 2, 3)) -> dict[str, Any]:
    """Monoisotopic / average mass and m/z of a peptide or proteoform sequence.

    Modifications go **inline**, in OpenMS notation — ``PEPS(Phospho)IDER``,
    ``.(Acetyl)PEPTIDE``. The design sketch listed a separate ``mods``
    argument; ``AASequence`` has no such entry point, and inventing a second
    notation that has to be translated into the first is the kind of surface
    that goes wrong silently (§ reported as a deviation).
    """
    oms = _pyopenms()
    text = (sequence or "").strip()
    if not text:
        raise ValueError("sequence is empty")
    try:
        seq = oms.AASequence.fromString(text)
    except Exception as exc:
        raise ValueError(f"cannot parse sequence {text!r}: {exc}") from exc
    if seq.size() == 0:
        raise ValueError(f"cannot parse sequence {text!r}: no residues")
    zs = [int(z) for z in charges] or [1]
    if any(z < 1 for z in zs):
        raise ValueError("charges must be >= 1")
    return {
        "sequence": seq.toString(),
        "length": seq.size(),
        "formula": seq.getFormula().toString(),
        "monoisotopic_mass": seq.getMonoWeight(),
        "average_mass": seq.getAverageWeight(),
        "mz": [{"charge": z, "mz": seq.getMZ(z)} for z in zs],
    }


# ── 6. isotope pattern ──────────────────────────────────────────────────────

def isotope_pattern(formula: str, max_peaks: int = 5) -> dict[str, Any]:
    """Coarse (unit-mass-binned) isotope distribution of an empirical formula."""
    oms = _pyopenms()
    text = (formula or "").strip()
    if not text:
        raise ValueError("formula is empty")
    if max_peaks < 1 or max_peaks > 100:
        raise ValueError("max_peaks must be between 1 and 100")
    try:
        ef = oms.EmpiricalFormula(text)
    except Exception as exc:
        raise ValueError(f"cannot parse formula {text!r}: {exc}") from exc
    dist = oms.CoarseIsotopePatternGenerator(int(max_peaks)).run(ef)
    return {
        "formula": ef.toString(),
        "monoisotopic_mass": ef.getMonoWeight(),
        "average_mass": ef.getAverageWeight(),
        "peaks": [{"mz": p.getMZ(), "intensity": p.getIntensity()}
                  for p in dist.getContainer()],
    }


# ── 7. peak picking ─────────────────────────────────────────────────────────

def peak_pick(ws: Workspace, mzml_path: str, *, ms_level: int = 0,
              max_spectra: int = 20) -> dict[str, Any]:
    """Centroid the first *max_spectra* spectra of an mzML inside the workspace.

    A summary, not the peaks: this is a query surface, and handing an external
    client the full peak list of an arbitrary run is a data export.
    """
    oms = _pyopenms()
    path = ws.resolve_file(mzml_path)
    if max_spectra < 1 or max_spectra > 500:
        raise ValueError("max_spectra must be between 1 and 500")
    spectra, total = _read_spectra(oms, str(path), int(max_spectra), int(ms_level))
    picker = oms.PeakPickerHiRes()
    rows: list[dict[str, Any]] = []
    for index, spec in spectra:
        out = oms.MSSpectrum()
        picker.pick(spec, out)
        mzs = [out[i].getMZ() for i in range(out.size())]
        rows.append({
            "index": index,
            "ms_level": spec.getMSLevel(),
            "rt_seconds": spec.getRT(),
            "peaks_before": spec.size(),
            "peaks_after": out.size(),
            "mz_min": min(mzs) if mzs else None,
            "mz_max": max(mzs) if mzs else None,
        })
    return {
        "path": ws.relative(path),
        "spectra_in_file": total,
        "spectra_picked": len(rows),
        "peaks_after_total": sum(r["peaks_after"] for r in rows),
        "spectra": rows,
    }


def _read_spectra(oms, path: str, limit: int, ms_level: int) -> tuple[list, int]:
    """(``[(index, spectrum)]``, spectra in file), reading as little as possible.

    An indexed mzML is read spectrum by spectrum; a plain one has to be loaded
    whole, because there is no offset table to seek with. The fallback is not
    an optimisation detail — `openFile` returns False rather than raising for a
    non-indexed file, and treating that as "no spectra" would make every
    msconvert-without-index run look empty.
    """
    on_disc = oms.OnDiscMSExperiment()
    try:
        opened = on_disc.openFile(path)
    except RuntimeError:
        opened = False
    if opened:
        total = on_disc.getNrSpectra()
        picked = []
        for i in range(total):
            if len(picked) >= limit:
                break
            spec = on_disc.getSpectrum(i)
            if ms_level and spec.getMSLevel() != ms_level:
                continue
            picked.append((i, spec))
        return picked, total
    exp = oms.MSExperiment()
    oms.MzMLFile().load(path, exp)
    total = exp.getNrSpectra()
    picked = []
    for i in range(total):
        if len(picked) >= limit:
            break
        spec = exp.getSpectrum(i)
        if ms_level and spec.getMSLevel() != ms_level:
            continue
        picked.append((i, spec))
    return picked, total


# ── 8/9. spectral similarity ────────────────────────────────────────────────

def _spectrum(matchms, raw: Any, label: str):
    import numpy as np

    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be an object with 'mz' and 'intensities'")
    mz = [float(v) for v in (raw.get("mz") or ())]
    intensities = [float(v) for v in (raw.get("intensities") or ())]
    if not mz:
        raise ValueError(f"{label}.mz is empty")
    if len(mz) != len(intensities):
        raise ValueError(f"{label}: mz and intensities have different lengths")
    if any(b <= a for a, b in zip(mz, mz[1:])):
        raise ValueError(f"{label}.mz must be sorted ascending and distinct")
    metadata: dict[str, Any] = {}
    if raw.get("precursor_mz") is not None:
        metadata["precursor_mz"] = float(raw["precursor_mz"])
    # metadata_harmonization=False: harmonisation rewrites keys and would make
    # the score depend on matchms' metadata conventions rather than on the
    # numbers the caller sent.
    return matchms.Spectrum(mz=np.asarray(mz, dtype=float),
                            intensities=np.asarray(intensities, dtype=float),
                            metadata=metadata, metadata_harmonization=False)


def _similarity(kind: str, spec_a: Any, spec_b: Any, tolerance: float) -> dict[str, Any]:
    matchms = _matchms()
    from matchms.similarity import CosineGreedy, ModifiedCosine

    if tolerance <= 0:
        raise ValueError("tolerance must be > 0")
    a = _spectrum(matchms, spec_a, "spec_a")
    b = _spectrum(matchms, spec_b, "spec_b")
    if kind == "modified":
        if a.get("precursor_mz") is None or b.get("precursor_mz") is None:
            raise ValueError("modified cosine needs precursor_mz on both spectra")
        measure = ModifiedCosine(tolerance=float(tolerance))
    else:
        measure = CosineGreedy(tolerance=float(tolerance))
    score = measure.pair(a, b)
    return {"measure": kind, "tolerance": float(tolerance),
            "score": float(score["score"]), "matches": int(score["matches"])}


def cosine_similarity(spec_a: Any, spec_b: Any, tolerance: float = 0.1) -> dict[str, Any]:
    """matchms `CosineGreedy` between two spectra given inline."""
    return _similarity("cosine", spec_a, spec_b, tolerance)


def modified_cosine(spec_a: Any, spec_b: Any, tolerance: float = 0.1) -> dict[str, Any]:
    """matchms `ModifiedCosine` — also matches peaks shifted by the precursor difference."""
    return _similarity("modified", spec_a, spec_b, tolerance)


# ── 10. MGF ─────────────────────────────────────────────────────────────────

def load_mgf(ws: Workspace, path: str, limit: int = 20) -> dict[str, Any]:
    """Summarise the first *limit* spectra of an MGF inside the workspace."""
    _matchms()
    from matchms.importing import load_from_mgf

    target = ws.resolve_file(path)
    if limit < 1 or limit > 500:
        raise ValueError("limit must be between 1 and 500")
    rows: list[dict[str, Any]] = []
    truncated = False
    # Harmonisation **on** here, unlike the inline-spectrum path above. An MGF
    # writes the precursor as `PEPMASS`, and mapping that to `precursor_mz` is
    # exactly what harmonisation is for; without it every spectrum read from a
    # file comes back with `precursor_mz: null`, which reads as "this run has
    # no precursors". The inline path has no file-format keys to normalise and
    # leaves it off so the score depends only on the numbers the caller sent.
    for spectrum in load_from_mgf(str(target), metadata_harmonization=True):
        if len(rows) >= limit:
            truncated = True
            break
        mz = spectrum.peaks.mz
        rows.append({
            "index": len(rows),
            "title": spectrum.get("title") or spectrum.get("compound_name"),
            "precursor_mz": (float(spectrum.get("precursor_mz"))
                             if spectrum.get("precursor_mz") is not None else None),
            "charge": spectrum.get("charge"),
            "n_peaks": int(len(mz)),
            "mz_min": float(mz.min()) if len(mz) else None,
            "mz_max": float(mz.max()) if len(mz) else None,
        })
    return {"path": ws.relative(target), "count": len(rows),
            "truncated": truncated, "spectra": rows}
