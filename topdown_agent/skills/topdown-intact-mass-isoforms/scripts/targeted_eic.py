#!/usr/bin/env python3
"""Targeted extracted-ion-chromatogram (EIC) quantification of intact proteoforms.

    python targeted_eic.py --mzml a.mzML b.mzML --fasta db.fasta \
        --genes GENE_A,GENE_B [--forms forms.tsv] [--ppm 15] \
        [--charges 5] [--isotopes 3] [--rt-window LO HI] [--max-phospho 2] \
        [--nterm all|met-off-acetyl,met-off,acetyl,none] \
        --out forms.tsv --summary summary.tsv

The classic targeted top-down quantification:
for a specific protein isoform the most abundant 3-5 charge state ions are
extracted (EIC) and the area under the curve (AUC) of the EIC is its abundance.
Unlike whole-run feature detection followed by mass matching, the extraction
is driven by the target's theoretical mass, so low-abundance forms (a few % of
a co-eluting isoform) are still measured - and, when absent, are reported at
background instead of silently missing.

Targets usually come from this data's own MS/MS identifications, written as --forms rows
(below). A list of known proteoforms the user supplies can be read with --reference PATH
(comment lines '#', then a TSV with protein, mass_most_abundant (or mass), modifications,
and optional rt_min, gene, accession, target_id).
Each row is quantified from its mass alone - an averagine envelope positioned so its most
abundant peak sits at mass_most_abundant (NOT the monoisotopic or average mass) - with the
apex searched within rt_min +- --reference-rt-tol (default 3 min; the list's LC differs from
yours), the same chance-level controls, detection gating and shadowing as every other
target. The gene comes from `gene` when supplied, otherwise from trailing parentheses of `protein`
(a row such as "Protein X (mono-phosphorylated)" inherits the gene of the preceding row of the same name), so forms of
one gene get per-gene shares and Ptot; output rows carry source=reference and the row's
modifications. Provided target IDs and accessions are returned unchanged; without an accession
the output is empty, and without a target ID the row label is used and marked as generated.
Rows with a non-numeric mass are skipped with a warning.

Otherwise the targets are: every proteoform of the --genes FASTA entries (isoform entries
included; same enumeration as proteoform_match.py: initiator Met kept/removed,
N-acetyl or not, 0..--max-phospho phosphorylations, 0..--max-oxidation
oxidations) and/or the rows of --forms (tab separated, header required):
    label  accession  nterm  n_phospho  extra_mass  rt  rt_tol
where nterm is a comma list of -Met / N-acetyl or of the --nterm words met-off-acetyl / met-off /
acetyl / none (any other word is an error), extra_mass is a Da
offset added to the mass, and rt / rt_tol (min, default 1.0) confine the apex
search of that row to a known elution time, e.g. from a paper's table (all
optional). Without rt the apex is searched over the whole run - a low-abundance
form can then lose to a taller look-alike elsewhere.

Run time grows with files x ceil(targets / --block): each pass over a file extracts up to
--block targets (--max-mem-gb can make a block smaller), so a longer target list re-reads each
file once per block; larger files and larger --charges / --isotopes are slower too. Time a
single file first, then extrapolate. Rather than one
long serial command that a timeout can cut off, run several files in parallel in one foreground
bash command with `&` and `wait`, each with its own --out / --summary, e.g.
`python targeted_eic.py --mzml a.mzML --out a.tsv ... & python targeted_eic.py --mzml b.mzML --out b.tsv ... & wait`,
and merge the tables when it is done. A single process has a CPU time limit (it is killed by a signal past it), so run long
jobs in batches or in parallel (e.g. via --jobs N: each worker has its own single-process CPU limit and --max-mem-gb
slice, while the bash tool timeout_s applies to the whole command wall-clock duration: budget ceil(files / jobs) x per_file_time).
Give the call a large enough timeout_s (default 120 s; the tool has no upper limit), or split the work over several calls.

Method per target form x file
  1. theoretical monoisotopic and average mass; an averagine isotope pattern
     picks the --isotopes most abundant isotope peaks (for 15-40 kDa proteins
     the monoisotopic peak is negligible);
  2. every charge whose m/z lies in the observed range (500-2000, clipped to
     what the run actually contains) is extracted per scan, +-ppm, per isotope
     peak. The isotope peaks are combined into a *gated* trace - the limiting
     isotope scaled to the pattern total - so a huge unrelated ion in one
     isotope window contributes nothing; only a real cluster does;
  3. the apex is the maximum of the coincidence trace (the 3rd strongest charge
     at each scan) inside the elution zone (whole run by default; --zone-frac F limits it to
     the AUC-weighted span of the strong forms' apexes; or a fixed --rt-window) and
     (optionally, --anchor-window W > 0) within +- W of the most abundant detected
     form of the same FASTA entry. The best run of --charges adjacent charge states inside the
     peak is summed into one EIC and its AUC (intensity x min; local median
     baseline removed; peak ends where the trace falls to max(5 % of height,
     2 x local noise)) is integrated;
  4. detected = signal-to-noise >= --min-snr, AUC > --min-fold x the median
     shifted-mass control AUC, isotope shape matching averagine (cosine >=
     --min-pattern), a peak of >= --min-scans scans (no single-scan spikes) and >= 2
     charges with signal. A form whose extracted m/z windows
     coincide (>= --shadow-frac, 2 x ppm) with those of a stronger detected form
     eluting at the same time is *shadowed*: not detected, the stronger form is
     named in `interference`;
  5. the identical procedure at masses shifted by +-7.5/9.5/11.5/13.5 Da (off the
     isotope lattice, unlike proteoform_match's integer shifts, which would land
     on the target's own envelope) gives the chance-level (background) AUC.

`auc` is the isotope-consistent (gated) AUC; `auc_raw` the plain sum of the same
peaks. Data type matters: centroided runs give clean detections, dense profile runs
a much higher chance level - always compare `auc` with `bg_auc_*`.

Outputs
  --out           one row per file x form
  --summary       per file: form rows (detected, apex, share of the entry and of the gene), entry rows with
                  Ptot = sum(n_phospho x AUC) / sum(AUC) (mol Pi per mol protein,
                  detected forms only) and gene rows with the total AUC of detected
                  forms (auc), of all forms (auc_all) and the matching summed
                  median chance-level background (bg_auc) - isoform ratios such as
                  GENE_B/(GENE_A+GENE_B) are then a division away.
  --jobs N        shard multiple mzML files across up to MAX_JOBS (8) worker processes
                  (default 1; deterministic byte-identical results in input file order; shares wall-clock timeout_s).
  --export-traces DIR
                  optional directory receiving two pure data tables (no plotting):
                  - eic_traces.tsv (15 cols): file, target_id, label, gene, form, charge, rt_min,
                    intensity_gated, intensity_raw, in_peak, is_apex, apex_rt, rt_start, rt_end, detected.
                    `charge` contains integer charge states, summed selected charges ("sum"), or fallback ("all")
                    when no peak is formed; filter before summing to avoid double counting. `in_peak`, `is_apex`,
                    and `detected` are 0/1 flags.
                  - raw_spectra.tsv (11 cols): file, target_id, label, gene, form, ms1_scan_index,
                    spectrum_rt_min, candidate_charge, mz, intensity, in_target_ppm.
                    `ms1_scan_index` is the 0-based MS1 scan index (skipping MS2, not the native instrument scan);
                    emitted for candidate apex scans (including detected=0 targets) across all `candidate_charge`
                    windows (+-1.0 m/z), with `in_target_ppm` 0/1 flags.

Spectra are streamed (pyopenms consumer, else pyteomics), never all held in
memory. numpy is required; the file is deterministic.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
import re
import shutil
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

_SKILLS_ROOT = str(Path(__file__).resolve().parents[2])
if _SKILLS_ROOT not in sys.path:
    sys.path.insert(0, _SKILLS_ROOT)
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import proteoform_match as pm
from _isoform_helpers import (
    AccessionNotInFastaError,
    EicCallbacks,
    FormsCallbacks,
    FormsInvalidError,
    MzmlInvalidError,
    NoTargetsError,
    TargetIdDuplicateError,
    build_forms_targets,
    run_eic_execution,
    safe_read_lines,
)
from _scriptkit.envelope import emit_error, emit_ok

PROTON = 1.007276
ISO = pm.ISOTOPE
NTERM_TOKENS = {"met-off-acetyl": ("-Met", "N-acetyl"), "met-off": ("-Met",),
                "acetyl": ("N-acetyl",), "none": ()}
# averagine per 111.1254 Da
AVERAGINE = {"C": 4.9384, "H": 7.7583, "N": 1.3577, "O": 1.4773, "S": 0.0417}
AVG_UNIT = 111.1254
# extra-neutron probabilities per atom (polynomial coefficients for +0, +1, +2)
ISO_ABUND = {"C": (0.9893, 0.0107, 0.0), "H": (0.999885, 0.000115, 0.0),
             "N": (0.99636, 0.00364, 0.0), "O": (0.99757, 0.00038, 0.00205),
             "S": (0.9493, 0.0076, 0.0429)}
L = 48  # isotope pattern length
#: A spectrum whose median point spacing is below this (ppm of m/z) is profile data.
PROFILE_PPM = 6.0
#: Hard cap on worker processes for --jobs file sharding.
MAX_JOBS = 8

EIC_COLS = [
    "file", "target_id", "label", "gene", "form", "charge", "rt_min",
    "intensity_gated", "intensity_raw", "in_peak", "is_apex",
    "apex_rt", "rt_start", "rt_end", "detected",
]
RAW_COLS = [
    "file", "target_id", "label", "gene", "form",
    "ms1_scan_index", "spectrum_rt_min", "candidate_charge",
    "mz", "intensity", "in_target_ppm",
]


def control_shifts(t, ppm, k, per_side=4, min_m=7, eps=0.01):
    """Mass offsets of the chance-level controls of one target: half-integer multiples of the
    isotope spacing (+-7.5, 9.5, ... x 1.00335 Da) moved out until the target's OWN isotopes
    cannot fall into the control windows.

    A control window at M+s+j*ISO (j = an extracted isotope) captures the target's isotope k when
    |s + (j-k)*ISO| <= the window half-width; the offset is accepted when what it would capture is
    below ``eps`` of the extracted isotope's own abundance. At 20 kDa / 15 ppm the half-integer
    offsets are already clear; at 40 kDa the window (0.6 Da) is wider than half the isotope
    spacing, so the offsets move past the envelope instead.
    """
    p = isotope_pattern(t["avg"])
    J = top_isotopes(t["avg"], k)
    h = ppm * 1e-6 * t["mono"]
    kk = np.arange(len(p))

    def clear(shift):
        return all(p[np.abs(shift + (j - kk) * ISO) <= h].sum() <= eps * p[j] for j in J)

    out = []
    for sign in (-1, 1):
        got, m = 0, min_m
        while got < per_side and m < 90:
            if clear(sign * (m + 0.5) * ISO):
                out.append(sign * (m + 0.5) * ISO)
                got, m = got + 1, m + 2
            else:
                m += 1
    return out


# ---------------------------------------------------------------- targets
def _fasta_accessions(path: str, accs: set[str]):
    """(accession, gene, sequence) for the given accessions."""
    out, header, seq = [], None, []

    def flush():
        if header is None:
            return
        acc = header[1:].split()[0]
        short = acc.split("|")[1] if acc.count("|") >= 2 else acc
        if acc in accs or short in accs:
            m = re.search(r"\bGN=(\S+)", header)
            out.append((short if short in accs else acc, m.group(1).upper() if m else "", "".join(seq)))

    lines = safe_read_lines(
        path,
        exc_cls=NoTargetsError,
        next_step="Provide an existing readable FASTA file to --fasta.",
        field="fasta",
    )
    for line in lines:
        line = line.strip()
        if line.startswith(">"):
            flush()
            header, seq = line, []
        elif line:
            seq.append(line)
    flush()
    return out


def _both_kinds(acc, gene, seq, max_phospho, max_ox):
    mono = list(pm.proteoforms(acc, gene, seq, "mono", max_phospho, max_ox))
    avg = list(pm.proteoforms(acc, gene, seq, "average", max_phospho, max_ox))
    for m, a in zip(mono, avg):
        assert m["form"] == a["form"]
        yield {**m, "mono": m["mass"], "avg": a["mass"]}


def _nterm_ok(form: str, allowed) -> bool:
    parts = tuple(p for p in form.split(",") if p in ("-Met", "N-acetyl"))
    return parts in allowed


def _label(t):
    return f"{t['gene']}|{t['accession']}|{t['form']}"


def _envelope(top_mass):
    """(mono, average) of an averagine envelope whose most abundant peak is at ``top_mass``."""
    mono = top_mass
    for _ in range(4):
        mono = top_mass - int(np.argmax(isotope_pattern(mono))) * ISO
    pat = isotope_pattern(mono)
    return mono, mono + ISO * float((np.arange(len(pat)) * pat).sum())


_GENE = re.compile(r"\(([A-Z0-9][A-Za-z0-9\-]*)\)\s*$")


def read_reference(path, rt_tol):
    """Targets from a reference proteoform list (comment lines '#', then a TSV with rt_min,
    mass_most_abundant (or mass), protein, modifications and optional identity columns).
    Each row is defined by mass alone: an averagine
    envelope positioned so its most abundant peak is ``mass_most_abundant``."""
    try:
        with open(path, encoding="utf-8", newline="") as fh:
            lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    except OSError as exc:
        raise FormsInvalidError(
            f"--reference: cannot read {path}: {exc}",
            "Provide an existing readable TSV for --reference.",
            field="reference",
        ) from exc
    rows = list(csv.DictReader(lines, delimiter="\t"))
    out, genes = [], {}
    for n, r in enumerate(rows, 1):
        protein = (r.get("protein") or "").strip()
        mass = r.get("mass_most_abundant") or r.get("mass")
        try:
            top = float(mass)
        except (TypeError, ValueError, KeyError):
            print(f"--reference: row {n} ({protein or '?'}): non-numeric mass "
                  f"'{mass}', skipped", file=sys.stderr)
            continue
        base = protein.split("(")[0].strip()
        m = _GENE.search(protein)
        gene = r.get("gene") or ""
        gene_provided = bool(gene.strip())
        if not gene_provided:
            gene = m.group(1) if m else genes.get(base, base)
        genes[base] = gene
        accession = r.get("accession") or ""
        if not accession.strip():
            accession = ""
        label = f"{protein}#{n}"
        target_id = r.get("target_id") or ""
        provided = bool(target_id.strip())
        mods = (r.get("modifications") or "").strip()
        mono, avg = _envelope(top)
        t = {"label": label, "target_id": target_id if provided else label,
             "target_id_source": "provided" if provided else "generated",
             "gene_source": "provided" if gene_provided else "inferred",
             "gene": gene, "accession": accession, "form": mods or "unmodified",
             "phospho": len(re.findall("phosphorylation", mods, re.I)) or
             (1 if re.search(r"mono-phosphorylated", protein) else 0),
             "mono": mono, "avg": avg, "n_mods": 0, "source": "reference", "modifications": mods}
        try:
            rt = float(r["rt_min"])
            t["search"] = (rt - rt_tol, rt + rt_tol)
        except (TypeError, ValueError, KeyError):
            print(f"--reference: row {n} ({protein}): non-numeric rt, whole run searched", file=sys.stderr)
        out.append(t)
    return out


def _forms_nterm_mods(text, label) -> set:
    """N-terminal modifications of one --forms row: a comma/plus list of the words --nterm takes
    (met-off-acetyl, met-off, acetyl, none) or the modification names (-Met, N-acetyl). An
    unknown word is an error, never a silent 'unmodified'."""
    names = {"-met": "-Met", "n-acetyl": "N-acetyl"}
    mods = set()
    for word in (p.strip() for p in re.split(r"[,+]", text or "")):
        if not word:
            continue
        if word.lower() in NTERM_TOKENS:
            mods.update(NTERM_TOKENS[word.lower()])
        elif word.lower() in names:
            mods.add(names[word.lower()])
        else:
            accepted = ", ".join([*NTERM_TOKENS, *names.values()])
            raise FormsInvalidError(
                f"--forms: {label}: unknown nterm '{word}'; accepted values (comma-separated): {accepted}",
                "Replace the nterm value with a valid keyword or modification name.",
                field="nterm",
            )
    return mods


def build_targets(fasta, genes, forms_path, max_phospho, max_ox, nterm, no_isoforms=False,
                  reference=None, rt_tol=3.0):
    invalid_nterm = [k for k in nterm if k not in NTERM_TOKENS]
    if invalid_nterm:
        accepted = ", ".join(["all", *NTERM_TOKENS])
        raise FormsInvalidError(
            f"Unknown --nterm value(s): {', '.join(invalid_nterm)}; accepted: {accepted}",
            "Pass 'all' or valid comma-separated --nterm keywords.",
            field="nterm",
        )
    allowed = {NTERM_TOKENS[k] for k in nterm}
    targets = read_reference(reference, rt_tol) if reference else []
    if genes:
        for acc, gene, seq in pm.read_fasta(fasta, genes):
            if no_isoforms and re.search(r"\|[A-Z0-9]+-\d+\|", acc):
                continue
            for t in _both_kinds(acc, gene, seq, max_phospho, max_ox):
                if _nterm_ok(t["form"], allowed):
                    targets.append({**t, "label": _label(t), "source": "sequence"})
    if forms_path:
        cb = FormsCallbacks(
            fasta_accessions_fn=_fasta_accessions,
            nterm_mods_fn=_forms_nterm_mods,
            both_kinds_fn=_both_kinds,
            label_fn=_label,
        )
        targets.extend(build_forms_targets(fasta, forms_path, cb))
    # explicit --forms rows carry mass / RT overrides: on a label collision they replace the
    # enumerated target (never the other way round); two explicit rows with one label are an error
    by_label, explicit = {}, set()
    for t in targets:
        if t.get("explicit"):
            if t["label"] in explicit:
                raise FormsInvalidError(
                    f"--forms: label '{t['label']}' appears twice",
                    "Make every explicit label in --forms unique.",
                    field="label",
                )
            explicit.add(t["label"])
            by_label[t["label"]] = t
        elif t["label"] not in explicit:
            by_label.setdefault(t["label"], t)
    targets = sorted(by_label.values(), key=lambda t: t["label"])
    ids = set()
    for t in targets:
        target_id = t.get("target_id") or t["label"]
        if target_id in ids:
            raise TargetIdDuplicateError(
                f"target_id '{target_id}' appears twice",
                "Assign a distinct target_id to each row in --reference.",
                field="target_id",
            )
        ids.add(target_id)
    return targets


# ---------------------------------------------------------------- isotopes
_iso_cache: dict[int, np.ndarray] = {}


def _power(poly: np.ndarray, n: int) -> np.ndarray:
    res, base = np.array([1.0]), poly
    while n:
        if n & 1:
            res = np.convolve(res, base)[:L]
        n >>= 1
        if n:
            base = np.convolve(base, base)[:L]
    return res


def isotope_pattern(avg_mass: float) -> np.ndarray:
    """Relative abundance of mono+j (j=0..L-1) for an averagine-like protein."""
    key = int(round(avg_mass / 10.0))
    if key not in _iso_cache:
        m = key * 10.0
        dist = np.array([1.0])
        for el, per in AVERAGINE.items():
            n = int(round(per * m / AVG_UNIT))
            if n:
                dist = np.convolve(dist, _power(np.array(ISO_ABUND[el]), n))[:L]
        _iso_cache[key] = dist / dist.sum()
    return _iso_cache[key]


def top_isotopes(avg_mass: float, k: int) -> np.ndarray:
    return np.sort(np.argsort(-isotope_pattern(avg_mass), kind="stable")[:k])


# ---------------------------------------------------------------- spectra
class MzMLReadError(ValueError):
    """Unreadable or truncated mzML input carrying a read_report status."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


def _looks_truncated(msg: str) -> bool:
    low = msg.lower()
    return any(tok in low for tok in (
        "truncat", "unexpected end", "premature end", "unclosed", "eof", "end of file", "ended before",
    ))


def _validate_mzml_head_tail(path: str, head: bytes, tail: bytes, *, compressed: bool = False) -> None:
    """Verify mzML/indexedmzML root tags and ensure the matching closing tag exists at EOF."""
    if b"<indexedmzML" in head:
        closing = b"</indexedmzML>"
    elif b"<mzML" in head:
        closing = b"</mzML>"
    else:
        kind = "compressed mzML XML" if compressed else "mzML XML"
        raise MzMLReadError("unreadable", f"{path}: not a valid {kind} file")
    stripped_tail = tail.rstrip(b" \t\r\n\x00")
    pos = stripped_tail.rfind(closing)
    if pos < 0:
        label = closing.decode("ascii")
        prefix = "truncated compressed mzML XML" if compressed else "truncated mzML XML"
        raise MzMLReadError("truncated", f"{path}: {prefix} (missing closing {label} tag)")
    after = stripped_tail[pos + len(closing):].strip()
    if after and not (after.startswith(b"<!--") and after.endswith(b"-->")):
        raise MzMLReadError("truncated", f"{path}: unexpected trailing bytes after {closing.decode('ascii')}")


def _check_mzml_integrity(path: str) -> None:
    """Fail early and classify empty, non-XML, or truncated mzML / .mzML.gz files."""
    if not os.path.isfile(path):
        raise MzMLReadError("unreadable", f"{path}: file not found")
    size = os.path.getsize(path)
    if size == 0:
        raise MzMLReadError("unreadable", f"{path}: empty file (0 bytes)")
    try:
        with open(path, "rb") as fh:
            head = fh.read(min(size, 65536))
            if not head.startswith(b"\x1f\x8b"):
                fh.seek(max(0, size - 16384))
                tail = fh.read()
    except OSError as e:
        raise MzMLReadError("unreadable", f"{path}: cannot read file: {e}") from e
    if head.startswith(b"\x1f\x8b"):
        gz_head_parts: list[bytes] = []
        gz_head_len = 0
        gz_tail = b""
        try:
            with gzip.open(path, "rb") as gfh:
                while True:
                    chunk = gfh.read(262144)
                    if not chunk:
                        break
                    if gz_head_len < 65536:
                        need = 65536 - gz_head_len
                        part = chunk[:need]
                        gz_head_parts.append(part)
                        gz_head_len += len(part)
                    if len(chunk) >= 16384:
                        gz_tail = chunk[-16384:]
                    else:
                        gz_tail = (gz_tail + chunk)[-16384:]
        except EOFError as e:
            raise MzMLReadError("truncated", f"{path}: truncated gzip stream: {e}") from e
        except (gzip.BadGzipFile, zlib.error, OSError) as e:
            status = "truncated" if _looks_truncated(str(e)) else "unreadable"
            raise MzMLReadError(status, f"{path}: corrupt gzip stream: {e}") from e
        gz_head = b"".join(gz_head_parts)
        if not gz_head:
            raise MzMLReadError("unreadable", f"{path}: empty decompressed mzML stream")
        _validate_mzml_head_tail(path, gz_head, gz_tail, compressed=True)
        return
    _validate_mzml_head_tail(path, head, tail, compressed=False)


class _Restart(Exception):
    """The first pass over a file had to change reader; its partial data must be dropped."""


class SpectrumSource:
    """``source(cb)`` streams every MS1 spectrum as cb(rt_min, mz, intensity).

    One damaged spectrum (e.g. a failed zlib check in one binary array) must not discard the
    rest of the file. pyopenms streams fastest but a decode error aborts its whole pass, so
    when the first pass raises, this switches to pyteomics, which decodes spectrum by spectrum:
    a spectrum that fails is skipped and counted, the others are read. ``skipped`` /
    ``first_error`` describe the latest pass (the passes see the same spectra); a file where
    nothing could be read at all raises ``ValueError``.
    """

    def __init__(self, path: str):
        self.path = path
        try:
            import pyopenms  # noqa: F401
            self.backend = "pyopenms"
        except ImportError:
            self.backend = "pyteomics"
        self.passes = 0
        self.skipped = 0
        self.read = 0
        self.first_error = ""

    def __call__(self, cb):
        self.skipped, self.read, self.first_error = 0, 0, ""
        if getattr(self, "passes", 0) == 0:
            _check_mzml_integrity(self.path)
        if self.backend == "pyopenms":
            try:
                self._stream_openms(cb)
            except MzMLReadError:
                raise
            except Exception as e:  # noqa: BLE001 - any decode/parse failure of the C++ reader
                if self.passes:
                    status = "truncated" if _looks_truncated(str(e)) else "unreadable"
                    raise MzMLReadError(status, f"{self.path}: {type(e).__name__}: {e}") from e
                self.backend = "pyteomics"
                self._openms_error = f"{type(e).__name__}: {e}"
                raise _Restart() from e
        else:
            self._per_spectrum(cb)
            if self.read == 0 and self.skipped:
                raise MzMLReadError(
                    "unreadable",
                    f"{self.path}: no spectrum could be read "
                    f"({self.skipped} failed; first error: {self.first_error})",
                )
        self.passes += 1

    def _stream_openms(self, cb):
        import pyopenms as oms
        outer = self

        class Consumer:
            def setExpectedSize(self, a, b):
                pass

            def setExperimentalSettings(self, s):
                pass

            def consumeChromatogram(self, c):
                pass

            def consumeSpectrum(self, sp):
                outer.read += 1
                if sp.getMSLevel() == 1:
                    mz, it = sp.get_peaks()
                    cb(sp.getRT() / 60.0, mz, it)

        oms.MzMLFile().transform(self.path, Consumer())

    def _per_spectrum(self, cb):
        import contextlib
        import gzip
        from pyteomics import mzml
        try:
            with contextlib.ExitStack() as stack:
                with open(self.path, "rb") as probe:
                    is_gz = probe.read(2) == b"\x1f\x8b"
                src_arg = stack.enter_context(gzip.open(self.path, "rb")) if is_gz else self.path
                reader = stack.enter_context(mzml.MzML(src_arg))
                sids = list(reader.index["spectrum"])
                for sid in sids:
                    try:
                        s = reader.get_by_id(sid)
                        if s.get("ms level", 1) != 1:
                            self.read += 1
                            continue
                        t = s["scanList"]["scan"][0]["scan start time"]
                        unit = getattr(t, "unit_info", "minute")
                        rt = float(t) / (60.0 if unit == "second" else 1.0)
                        mz, it = s["m/z array"], s["intensity array"]
                    except Exception as e:  # noqa: BLE001 - one bad spectrum: count it, unless XML itself is truncated
                        if type(e).__name__ == "XMLSyntaxError" and _looks_truncated(str(e)):
                            raise MzMLReadError("truncated", f"{self.path}: {type(e).__name__}: {e}") from e
                        self.skipped += 1
                        if not self.first_error:
                            self.first_error = f"spectrum {sid}: {type(e).__name__}: {e}"
                        continue
                    self.read += 1
                    cb(rt, mz, it)
        except MzMLReadError:
            raise
        except Exception as e:  # noqa: BLE001 - corrupt container/XML or truncated gzip stream
            combined = f"{getattr(self, '_openms_error', '')} {e}"
            status = "truncated" if _looks_truncated(combined) else "unreadable"
            raise MzMLReadError(status, f"{self.path}: {type(e).__name__}: {e}") from e


def open_source(path: str):
    return SpectrumSource(path)


def scan_range(source):
    """(m/z min, m/z max, number of MS1 scans) over the run."""
    while True:
        lo, hi, n = [np.inf], [-np.inf], [0]

        def cb(rt, mz, it):
            n[0] += 1
            if len(mz):
                lo[0] = min(lo[0], float(mz.min()))
                hi[0] = max(hi[0], float(mz.max()))
        try:
            source(cb)
        except _Restart:   # the reader changed after a damaged spectrum; start the count over
            continue
        return lo[0], hi[0], n[0]


# ---------------------------------------------------------------- windows
def target_charges(t, mz_lo, mz_hi, k):
    """(charges, isotope idx) extracted for one target: charges whose most abundant peak is in range."""
    J = top_isotopes(t["avg"], k)
    top = float(J[np.argmax(isotope_pattern(t["avg"])[J])])
    return [z for z in range(1, 200) if mz_lo <= (t["mono"] + top * ISO + z * PROTON) / z <= mz_hi], J


def bytes_per_target(t, mz_lo, mz_hi, k, n_scans, controls=True):
    """float32 bytes the traces of one target need: real + measured-position windows and, per
    control, the summed and the gated trace of every charge."""
    z = len(target_charges(t, mz_lo, mz_hi, k)[0])
    n_ctrl = len(control_shifts(t, 15.0, k)) if controls else 0
    return 4 * n_scans * z * (2 * k + 2 * n_ctrl)


class Block:
    """Extraction windows of a group of targets, filled scan by scan into preallocated arrays.

    Peak memory is one float32 array set of n_scans x (real windows x 2 + control charges x 2);
    nothing is stacked or copied afterwards.
    """

    def __init__(self, targets, mz_lo, mz_hi, ppm, k, controls, n_scans):
        self.targets, self.k, self.n = targets, k, n_scans
        real, ctrl, wc = [], [], []
        self.meta = []  # per target: (charges, isotope idx, real slice, ctrl group slice, shifts)
        nr = ng = 0
        for t in targets:
            zs, J = target_charges(t, mz_lo, mz_hi, k)
            pj = isotope_pattern(t["avg"])[J]
            shifts = control_shifts(t, ppm, k) if controls else []
            r0, g0 = nr, ng
            for z in zs:
                for j in J:
                    real.append((t["mono"] + j * ISO + z * PROTON) / z)
                    nr += 1
            for s in shifts:
                for z in zs:
                    for j in J:
                        ctrl.append((t["mono"] + s + j * ISO + z * PROTON) / z)
                    wc.extend(pj)
                    ng += 1
            self.meta.append((zs, J, slice(r0, nr), slice(g0, ng), shifts))
        self.centers = np.array(real + ctrl, dtype=float)
        self.wc = np.array(wc, dtype=float).reshape(-1, k)
        self.wsum = self.wc.sum(1)
        self.nreal = nr
        # sorted queries make searchsorted several times faster
        self.perm = np.argsort(self.centers, kind="stable")
        self.inv = np.argsort(self.perm, kind="stable")
        self.lo = self.centers[self.perm] * (1 - ppm * 1e-6)
        self.hi = self.centers[self.perm] * (1 + ppm * 1e-6)
        self.rt = np.zeros(n_scans)
        self.real = np.zeros((n_scans, nr), np.float32)      # per isotope window: summed intensity
        self.mom = np.zeros((n_scans, nr), np.float32)       # ... and sum of intensity x m/z
        self.csum = np.zeros((n_scans, ng), np.float32)      # control: isotopes summed
        self.cgate = np.zeros((n_scans, ng), np.float32)     # control: gated
        self.i = 0
        self.n_profile = 0

    def add(self, rt, mz, inten):
        if len(self.centers) == 0:
            return
        if self.i >= self.n:
            raise RuntimeError("the source delivered more scans than counted")
        i, self.i = self.i, self.i + 1
        self.rt[i] = rt
        if len(mz) == 0:
            return
        if np.any(np.diff(mz) < 0):
            o = np.argsort(mz)
            mz, inten = mz[o], inten[o]
        if len(mz) > 8 and float(np.median(np.diff(mz)) / np.median(mz)) < PROFILE_PPM * 1e-6:
            # profile data: sample sums scale with the point spacing, so reduce each peak to its
            # apex sample (height) and treat the spectrum as a centroid list
            mid = np.flatnonzero((inten[1:-1] > inten[:-2]) & (inten[1:-1] >= inten[2:])) + 1
            mz, inten = mz[mid], inten[mid]
            self.n_profile += 1
            if len(mz) == 0:
                return
        cs = np.concatenate(([0.0], np.cumsum(inten, dtype=float)))
        cm = np.concatenate(([0.0], np.cumsum(inten * mz, dtype=float)))
        ihi = np.searchsorted(mz, self.hi, "right")[self.inv]
        ilo = np.searchsorted(mz, self.lo, "left")[self.inv]
        vals = cs[ihi] - cs[ilo]
        self.real[i] = vals[:self.nreal]
        self.mom[i] = (cm[ihi[:self.nreal]] - cm[ilo[:self.nreal]])
        v = vals[self.nreal:].reshape(-1, self.k)
        self.csum[i] = v.sum(1)
        self.cgate[i] = np.min(v / self.wc, axis=1) * self.wsum

    def mode(self):
        if self.i and self.n_profile == 0:
            return "centroid"
        if self.n_profile >= self.i:
            return "profile (peak heights)"
        return f"mixed ({100 * self.n_profile / self.i:.0f}% profile)"

    def traces(self, i):
        """(charges, isotope idx, real[Z,K,N], control sum[S,Z,N], control gate[S,Z,N],
        measured sum I x m/z [Z,K,N]) of target i."""
        zs, J, rs, gs, shifts = self.meta[i]
        n, Z, K, S = self.i, len(zs), self.k, len(shifts)
        if not Z:
            return (zs, J, np.zeros((0, K, n)), np.zeros((S, 0, n)), np.zeros((S, 0, n)),
                    np.zeros((0, K, n)))
        R = self.real[:n, rs].reshape(n, Z, K).transpose(1, 2, 0)
        M = self.mom[:n, rs].reshape(n, Z, K).transpose(1, 2, 0)
        C = self.csum[:n, gs].reshape(n, S, Z).transpose(1, 2, 0)
        G = self.cgate[:n, gs].reshape(n, S, Z).transpose(1, 2, 0)
        return zs, J, R, C, G, M


def gated(R, w):
    """Isotope-consistent trace [Z, N]: the limiting isotope, scaled to the pattern's total.

    A lone huge ion that happens to sit in one isotope window contributes ~0; a real cluster
    (all isotopes present in the averagine ratio) contributes its full intensity.
    """
    w = np.asarray(w, dtype=float)
    return (R / w[None, :, None]).min(1) * w.sum()


# ---------------------------------------------------------------- quantification
def _smooth(x, w):
    if w <= 1 or x.shape[-1] < w:
        return x
    return uniform_filter1d(x, w, axis=-1, mode="constant")


def _prominence(rt, x):
    """x in units of its local noise above its local median (+-LOCAL min).

    Ranking apex candidates by raw height lets a broad elevated background - which is taller
    than a genuine low-abundance peak elsewhere in the run - win the search; ranking by
    prominence does not. The noise is floored at 2 % of the trace maximum so that a quiet
    region (noise ~ 0) cannot turn a one-scan flicker into an infinite score.
    """
    n = max(int(2 * LOCAL / max(float(np.median(np.diff(rt))), 1e-6)) | 1, 3)
    med = median_filter(x, size=n, mode="nearest")
    mad = 1.4826 * median_filter(np.abs(x - med), size=n, mode="nearest")
    return (x - med) / np.maximum(mad, 0.02 * float(x.max()) + 1e-12)


def _walk(sm, rt, apex, step, thr, gap, half):
    i = last = apex
    miss = 0
    while 0 <= i + step < len(sm) and abs(rt[i + step] - rt[apex]) <= half:
        i += step
        if sm[i] > thr:
            last, miss = i, 0
        else:
            miss += 1
            if miss >= gap:
                break
    return last


LOCAL = 4.0  # min: half-width of the local region that defines baseline and noise


def _local(rt, sm, apex):
    """(baseline, noise) around an apex: median and 1.4826 x MAD of the +-LOCAL min region.

    A peak spans a small part of that region, so both follow the surrounding chemical
    background (elevated in the protein elution zone), which a run-wide median would not.
    """
    lo = int(np.searchsorted(rt, rt[apex] - LOCAL, "left"))
    hi = int(np.searchsorted(rt, rt[apex] + LOCAL, "right")) - 1
    seg = sm[lo:hi + 1]
    med = float(np.median(seg))
    return med, float(1.4826 * np.median(np.abs(seg - med)))


def quantify(rt, traces, n_charges, search=None, smooth=5, frac=0.05, half=5.0, fixed=None,
             contiguous=True, gate=None):
    """One EIC quantification from per-charge traces [Z, N]. Returns a dict."""
    empty = {"auc": 0.0, "auc_raw": 0.0, "apex": float("nan"), "start": float("nan"), "end": float("nan"),
             "charges": [], "snr": 0.0, "n_signal": 0, "height": 0.0, "n_scans": 0}
    Z, N = traces.shape
    if gate is None:
        gate = traces
    if Z == 0 or N < 3 or gate.sum() <= 0:
        return empty
    if fixed is not None:
        i_lo, i_hi = int(np.searchsorted(rt, fixed[0], "left")), int(np.searchsorted(rt, fixed[1], "right")) - 1
    elif search is not None:
        i_lo, i_hi = int(np.searchsorted(rt, search[0], "left")), int(np.searchsorted(rt, search[1], "right")) - 1
    else:
        i_lo, i_hi = 0, N - 1
    if i_hi < i_lo:
        return empty

    def peak(tr, lo, hi, kth=0):
        sm = _smooth(tr, smooth)
        # apex from the coincidence trace: the k-th largest charge at every scan, so a
        # spike in one charge state (chemical noise) cannot pose as an apex; ranked by
        # prominence over the local noise in both the first and the refining search
        find = np.sort(_smooth(gate, smooth), axis=0)[-kth] if kth else sm
        find = _prominence(rt, find)
        apex = lo + int(np.argmax(find[lo:hi + 1]))
        base, noise = _local(rt, sm, apex)
        if fixed is not None:
            s, e = lo, hi
        else:
            thr = base + max(frac * (sm[apex] - base), 2.0 * noise)
            # the peak never leaves the requested RT interval
            s = max(_walk(sm, rt, apex, -1, thr, 3, half), i_lo)
            e = min(_walk(sm, rt, apex, 1, thr, 3, half), i_hi)
        return sm, base, apex, s, e

    def area(tr, s, e, apex):
        y = np.clip(tr[s:e + 1] - _local(rt, _smooth(tr, smooth), apex)[0], 0, None)
        return float(np.sum((y[1:] + y[:-1]) * np.diff(rt[s:e + 1])) / 2.0) if e > s else 0.0

    # coincidence over the charges that carry signal in the search interval (>= 1, <= 3)
    active = int((_smooth(gate, smooth)[:, i_lo:i_hi + 1].max(axis=1) > 0).sum())
    sm, base, apex, s, e = peak(gate.sum(0), i_lo, i_hi, max(1, min(3, active)))
    per = gate[:, s:e + 1].sum(1)
    if contiguous and Z > n_charges:
        # a real charge-state envelope is contiguous; chance matches to unrelated abundant
        # ions are not, so the best run of adjacent charges beats a free top-N pick
        st = int(np.argmax(np.convolve(per, np.ones(n_charges), "valid")))
        order = np.arange(st, st + n_charges)
    else:
        order = np.argsort(-per, kind="stable")[:n_charges]
    order = order[per[order] > 0]
    if order.size == 0:
        return empty
    tot = gate[order].sum(0)
    sm, base, apex, s, e = peak(tot, s, e)
    base, noise = _local(rt, sm, apex)
    height = float(sm[apex] - base)
    snr = min(height / noise, 999.0) if noise > 0 else (999.0 if height > 0 else 0.0)
    seg = gate[order][:, s:e + 1].sum(1)
    return {"auc": area(tot, s, e, apex), "auc_raw": area(traces[order].sum(0), s, e, apex),
            "apex": float(rt[apex]), "start": float(rt[s]), "end": float(rt[e]),
            "charges": sorted(int(i) for i in order), "snr": snr,
            "n_signal": int((seg > 0).sum()), "height": height,
            "n_scans": int((sm[s:e + 1] > base + 2.0 * noise).sum()),
            "_order": order, "_span": (s, e), "_apex": int(apex)}


def pattern_score(real, order, span, weights):
    """Intensity-weighted cosine between the observed isotope peaks (per chosen charge, inside the
    peak) and the averagine pattern; 1 = identical shape. Chance matches to unrelated ions score low."""
    s, e = span
    if len(order) == 0:
        return 0.0
    seg = real[order][:, :, s:e + 1].sum(2)
    w = np.asarray(weights, dtype=float)
    num = seg @ w
    den = np.linalg.norm(seg, axis=1) * np.linalg.norm(w)
    cos = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    tot = seg.sum(1)
    return float((cos * tot).sum() / tot.sum()) if tot.sum() > 0 else 0.0


def _iso_matched(real, order, span):
    """(matched, total) isotope peaks inside the peak window over the chosen charges."""
    s, e = span
    if len(order) == 0:
        return 0, 0
    seg = real[order][:, :, s:e + 1].sum(2)
    return int((seg > 0).sum()), int(seg.size)


# ---------------------------------------------------------------- driver
def _entry_key(t):
    return ("accession", t["accession"]) if t["accession"] else ("gene", t["gene"])


def _blocks(targets, size, mz_range, k, n_scans, controls, budget):
    """Group by entry so an entry's forms share a pass; a block holds at most ``size`` targets and
    (by estimate) ``budget`` bytes of traces."""
    by = defaultdict(list)
    for t in targets:
        by[_entry_key(t)].append(t)
    block, used = [], 0
    for grp in by.values():
        need = sum(bytes_per_target(t, *mz_range, k, n_scans, controls) for t in grp)
        if block and (len(block) + len(grp) > size or used + need > budget):
            yield block
            block, used = [], 0
        block += grp
        used += need
    if block:
        yield block


def _write_eic_block_rows(eic_writer, res_idx, t, zs, R, q, wts, rt):
    n_rt = len(rt)
    if n_rt == 0:
        return
    tid = t.get("target_id") or t["label"]
    order = np.sort(q.get("_order", np.array([], int)))
    span = q.get("_span", (0, -1))
    apex_idx = q.get("_apex", None)
    r_sum = R.sum(1) if R.shape[0] else np.zeros((0, n_rt))
    g_mat = gated(R, wts) if R.shape[0] else np.zeros((0, n_rt))

    def emit(charge_label, g_arr, r_arr, in_win):
        apex_rt = _fmt(q["apex"]) if in_win else "nan"
        rt_s = _fmt(q["start"]) if in_win else "nan"
        rt_e = _fmt(q["end"]) if in_win else "nan"
        s_idx, e_idx = span
        for k in range(n_rt):
            in_pk = 1 if (in_win and s_idx <= k <= e_idx) else 0
            is_ap = 1 if (in_win and apex_idx is not None and k == apex_idx) else 0
            eic_writer.writerow([
                res_idx, tid, t["label"], t["gene"], t["form"], charge_label,
                _fmt(float(rt[k])), _fmt(float(g_arr[k])), _fmt(float(r_arr[k])),
                in_pk, is_ap, apex_rt, rt_s, rt_e,
            ])

    if len(order) > 0:
        for c in order:
            emit(str(zs[c]), g_mat[c], r_sum[c], True)
        emit("sum", g_mat[order].sum(0), r_sum[order].sum(0), True)
    else:
        g_tot = g_mat.sum(0) if R.shape[0] else np.zeros(n_rt)
        r_tot = r_sum.sum(0) if R.shape[0] else np.zeros(n_rt)
        emit("all", g_tot, r_tot, False)


def _pass(source, targets, a, mz_range, n_scans, zone, controls=True, eic_tmp_path=None):
    """One quantification of all targets (a streaming pass per block); ``zone`` limits the apex search."""
    fixed = tuple(a.rt_window) if a.rt_window else None
    contig = a.charge_select == "contiguous"
    out = []
    eic_fh = open(eic_tmp_path, "w", newline="", encoding="utf-8") if eic_tmp_path else None
    eic_writer = csv.writer(eic_fh, delimiter="\t") if eic_fh is not None else None
    try:
        for group in _blocks(targets, a.block, mz_range, a.isotopes, n_scans, controls, a.max_mem_gb * 2**30):
            blk = Block(group, mz_range[0], mz_range[1], a.ppm, a.isotopes, controls, n_scans)
            source(blk.add)
            rt = blk.rt[:blk.i]
            prepared = [blk.traces(i) for i in range(len(group))]
            mode = blk.mode()

            def run(i, search):
                zs, J, R, C, G, _ = prepared[i]
                search = group[i].get("search", search)
                w = isotope_pattern(group[i]["avg"])[J]
                real = quantify(rt, R.sum(1), a.charges, search, a.smooth, fixed=fixed, contiguous=contig,
                                gate=gated(R, w))
                bgs = ([quantify(rt, C[s], a.charges, search, a.smooth, fixed=fixed, contiguous=contig,
                                 gate=G[s])["auc"] for s in range(C.shape[0])] if controls else [])
                return zs, R, real, bgs

            final = [run(i, zone) for i in range(len(group))]
            # anchor: the strongest form of an entry (if detected on its own) pins the others
            if controls and fixed is None and a.anchor_window > 0:
                by_entry = defaultdict(list)
                for i, t in enumerate(group):
                    by_entry[_entry_key(t)].append(i)
                for idxs in by_entry.values():
                    best = max(idxs, key=lambda i: final[i][2]["auc"])
                    zs, R, q, bgs = final[best]
                    wts = isotope_pattern(group[best]["avg"])[prepared[best][1]]
                    if (q["snr"] >= a.min_snr and q["auc"] > a.min_fold * float(np.median(bgs))
                            and q["n_scans"] >= a.min_scans
                            and pattern_score(R, q["_order"], q["_span"], wts) >= a.min_pattern):
                        win = (q["apex"] - a.anchor_window, q["apex"] + a.anchor_window)
                        if zone is not None:
                            win = (max(win[0], zone[0]), min(win[1], zone[1]))
                        for i in idxs:
                            final[i] = run(i, win)
            for i, t in enumerate(group):
                zs, R, q, bgs = final[i]
                order = np.sort(q.get("_order", np.array([], int)))
                span = q.get("_span", (0, 0))
                m, tot = _iso_matched(R, order, span)
                wts = isotope_pattern(t["avg"])[prepared[i][1]]
                res_idx = len(out)
                if eic_writer is not None:
                    _write_eic_block_rows(eic_writer, res_idx, t, zs, R, q, wts, rt)
                out.append({"t": t, "q": q, "pattern": pattern_score(R, order, span, wts),
                            "zsel": [zs[c] for c in q["charges"]], "J": prepared[i][1], "iso": f"{m}/{tot}",
                            "meas": _measured(R, prepared[i][5], order, span),
                            "mode": mode,
                            "bg_med": float(np.median(bgs)) if bgs else 0.0,
                            "bg_max": float(max(bgs)) if bgs else 0.0})
            blk = prepared = final = None   # free this block before the next one is allocated
    finally:
        if eic_fh is not None:
            eic_fh.close()
    return out


def _measured(real, mom, order, span):
    """Intensity-weighted m/z actually observed in every extracted window of the chosen charges
    inside the peak (nan where nothing was seen), ordered charge-major like ``_windows``."""
    s, e = span
    if len(order) == 0:
        return np.array([])
    si = real[order][:, :, s:e + 1].sum(2)
    sm = mom[order][:, :, s:e + 1].sum(2)
    return np.where(si > 0, sm / np.where(si > 0, si, 1), np.nan).ravel()


def elution_zone(results, frac, pad, min_scans=0):
    """Where the target proteins elute: the AUC-weighted 5-95 % span of the form apexes (forms
    with AUC >= frac x the strongest), +- pad.

    Look-alike ions elsewhere in the run (a mass coincidence, the solvent front) would otherwise
    win the whole-run apex search of a form that is not in the sample.
    """
    rows = [(r["q"]["apex"], r["q"]["auc"]) for r in results
            if r["q"]["charges"] and r["q"]["n_scans"] >= min_scans]
    if not rows or frac <= 0:
        return None
    top = max(w for _, w in rows)
    rows = sorted((x, w) for x, w in rows if w >= frac * top)
    x = np.array([r[0] for r in rows])
    cum = np.cumsum([r[1] for r in rows])
    cum = cum / cum[-1]
    lo, hi = float(np.interp(0.05, cum, x)), float(np.interp(0.95, cum, x))
    return (lo - pad, hi + pad)


def process_file(name, source, targets, a, *, eic_tmp_path=None, _out_mz_range=None):
    lo, hi, n_scans = scan_range(source)
    if n_scans == 0 or not (math.isfinite(lo) and math.isfinite(hi)):
        raise MzMLReadError(
            "unreadable",
            f"{name}: no MS1 spectra found (0 MS1 scans; read={getattr(source, 'read', 0)}, "
            f"skipped={getattr(source, 'skipped', 0)})",
        )
    mz_range = (max(a.mz_min, lo), min(a.mz_max, hi))
    if _out_mz_range is not None:
        _out_mz_range.clear()
        _out_mz_range.extend(mz_range)
    zone = None
    if not a.rt_window and a.zone_frac > 0:
        zone = elution_zone(_pass(source, targets, a, mz_range, n_scans, None, controls=False),
                            a.zone_frac, a.zone_pad, a.min_scans)
        if zone:
            print(f"{name}: elution zone {zone[0]:.1f}-{zone[1]:.1f} min", file=sys.stderr)
    res = _pass(source, targets, a, mz_range, n_scans, zone, eic_tmp_path=eic_tmp_path)
    for r in res:
        r["file"] = name
    return res


def _finalize_eic_shard(name, eic_tmp_path, eic_shard_path, res):
    """Stream raw per-block EIC rows and attach finalized `detected` calls."""
    det_by_idx = {idx: str(int(r["detected"])) for idx, r in enumerate(res)}
    with (open(eic_tmp_path, "r", encoding="utf-8", newline="") as src_fh,
          open(eic_shard_path, "w", encoding="utf-8", newline="") as dst_fh):
        reader = csv.reader(src_fh, delimiter="\t")
        writer = csv.writer(dst_fh, delimiter="\t")
        for row in reader:
            if not row:
                continue
            res_idx = int(row[0])
            writer.writerow([name, *row[1:], det_by_idx.get(res_idx, "0")])


def _export_raw_spectra_shard(name, source, res, a, mz_range, raw_shard_path):
    """Stream representative raw MS1 spectra (at each target's apex scan) to a shard TSV."""
    by_scan = defaultdict(list)
    for r in res:
        apex_idx = r["q"].get("_apex")
        if apex_idx is None:
            continue
        zs, J = target_charges(r["t"], mz_range[0], mz_range[1], a.isotopes)
        if zs and len(J):
            by_scan[int(apex_idx)].append((r, zs, J))

    with open(raw_shard_path, "w", encoding="utf-8", newline="") as fh:
        if not by_scan:
            return
        w = csv.writer(fh, delimiter="\t")
        scan_counter = [0]

        def cb(rt, mz, it):
            k = scan_counter[0]
            scan_counter[0] += 1
            items = by_scan.get(k)
            if not items or len(mz) == 0:
                return
            mz_arr = np.asarray(mz, dtype=float)
            it_arr = np.asarray(it, dtype=float)
            if len(mz_arr) > 1 and np.any(np.diff(mz_arr) < 0):
                order = np.argsort(mz_arr)
                mz_arr, it_arr = mz_arr[order], it_arr[order]
            rt_str = _fmt(float(rt))
            for r, zs, J in items:
                t = r["t"]
                tid = t.get("target_id") or t["label"]
                picked = {}
                for z in zs:
                    mzs_j = np.array([(t["mono"] + j * ISO + z * PROTON) / z for j in J], dtype=float)
                    lo_z = float(mzs_j.min()) - 1.0
                    hi_z = float(mzs_j.max()) + 1.0
                    mid_z = float(mzs_j.mean())
                    i0 = int(np.searchsorted(mz_arr, lo_z, "left"))
                    i1 = int(np.searchsorted(mz_arr, hi_z, "right"))
                    for p in range(i0, i1):
                        dist = abs(float(mz_arr[p]) - mid_z)
                        prev = picked.get(p)
                        if prev is None or dist < prev[0]:
                            picked[p] = (dist, int(z))
                if not picked:
                    continue
                theo = np.array(
                    [(t["mono"] + j * ISO + cand_z * PROTON) / cand_z for cand_z in zs for j in J],
                    dtype=float,
                )
                ppm_tol = a.ppm * 1e-6 * theo
                for p in sorted(picked):
                    mz_val = float(mz_arr[p])
                    in_ppm = 1 if bool(np.any(np.abs(mz_val - theo) <= ppm_tol)) else 0
                    w.writerow([
                        name, tid, t["label"], t["gene"], t["form"],
                        k, rt_str, picked[p][1], f"{mz_val:.6f}", _fmt(float(it_arr[p])), in_ppm,
                    ])

        source(cb)


def _windows(r):
    """m/z of the extracted isotope peaks of the chosen charges of one result."""
    t = r["t"]
    return np.array([(t["mono"] + j * ISO + z * PROTON) / z for z in r["zsel"] for j in r["J"]])


def _unresolved_groups(results, ppm):
    """Groups of targets whose masses lie within the extraction tolerance of each other (chained):
    their windows are the same windows, so the data cannot tell them apart."""
    rs = sorted(results, key=lambda r: (r["t"]["mono"], r["t"]["label"]))
    groups, cur = [], []
    for r in rs:
        if cur and r["t"]["mono"] - cur[-1]["t"]["mono"] > ppm * 1e-6 * r["t"]["mono"]:
            groups.append(cur)
            cur = []
        cur.append(r)
    groups.append(cur)
    return groups


def flag(results, a):
    """detected, shadowed, interference and ambiguous_with, in place.

    * Targets within the extraction tolerance in mass form an *unresolved group*: they share one
      detection call and one AUC (split equally, `auc_share`), never all-to-one by list order;
      `ambiguous_with` names the others.
    * A form whose measured peaks are the very same ions as those of a stronger, co-eluting,
      detected form (another charge state of an abundant protein landing on the same m/z) is
      *shadowed*: not detected, the stronger form is named in `interference`. Only peaks that were
      actually measured at the same m/z count, not merely overlapping tolerance windows.
    """
    for r in results:
        q = r["q"]
        r["detected"] = bool(q["snr"] >= a.min_snr and q["auc"] > a.min_fold * r["bg_med"] and q["auc"] > 0
                             and q["n_signal"] >= 2
                             and r["pattern"] >= a.min_pattern and q["n_scans"] >= a.min_scans)
        r["interference"] = ""
        r["ambiguous_with"] = ""
        r["auc_share"] = q["auc"]
    entities = []
    for grp in _unresolved_groups(results, a.ppm):
        if len(grp) > 1:
            det = any(r["detected"] for r in grp)
            top = max(r["q"]["auc"] for r in grp)
            for r in grp:
                r["detected"] = det
                r["auc_share"] = top / len(grp)
                r["ambiguous_with"] = ";".join(sorted(o["t"]["label"] for o in grp if o is not r))
        entities.append(sorted(grp, key=lambda r: (-r["q"]["auc"], r["t"]["label"])))
    accepted = []
    for grp in sorted((g for g in entities if g[0]["detected"]),
                      key=lambda g: (-g[0]["q"]["auc"], g[0]["t"]["label"])):
        rep = grp[0]
        w = rep["meas"]
        hits = []
        for o in accepted:
            if not (rep["q"]["start"] - 1e-9 <= o["q"]["apex"] <= rep["q"]["end"] + 1e-9):
                continue
            wo = o["meas"][np.isfinite(o["meas"])]
            ok = np.isfinite(w)
            if not len(wo) or not ok.any():
                continue
            tol = a.ppm / 3 * 1e-6 * w
            shared = np.zeros(len(w), bool)
            shared[ok] = (np.abs(w[ok][:, None] - wo[None, :]) <= tol[ok][:, None]).any(1)
            if shared.mean() >= a.shadow_frac:
                hits.append(o["t"]["label"])
        for r in grp:
            r["interference"] = ";".join(hits)
            if hits:
                r["detected"] = False
        if not hits:
            accepted.append(rep)


def summarize(results):
    """Form / entry / gene rows for one file (list of dicts)."""
    rows = []
    ent = defaultdict(list)
    for r in results:
        ent[(r["t"]["gene"], r["t"]["accession"])].append(r)
    gene = defaultdict(lambda: [0.0, 0.0, 0.0])
    gtot = defaultdict(float)
    for r in results:
        if r["detected"]:
            gtot[r["t"]["gene"]] += r["auc_share"]
    for (g, acc), rs in sorted(ent.items()):
        det = [r for r in rs if r["detected"]]
        tot = sum(r["auc_share"] for r in det)
        all_ = sum(r["auc_share"] for r in rs)
        bg = sum(r["bg_med"] for r in rs)
        for r in sorted(rs, key=lambda r: r["t"]["label"]):
            rows.append({"file": r["file"], "level": "form", "gene": g, "accession": acc,
                         "target_id": r["t"].get("target_id") or r["t"]["label"],
                         "target_id_source": r["t"].get("target_id_source", "generated"),
                         "gene_source": r["t"].get("gene_source", "fasta"),
                         "form": r["t"]["form"], "n_phospho": r["t"]["phospho"],
                         "auc": r["q"]["auc"], "auc_all": r["auc_share"], "bg_auc": r["bg_med"],
                         "fraction": (r["auc_share"] / tot) if (tot and r["detected"]) else 0.0,
                         "share_of_gene": (r["auc_share"] / gtot[g]) if (gtot[g] and r["detected"]) else 0.0,
                         "detected": int(r["detected"]), "apex_rt": r["q"]["apex"],
                         "interference": r["interference"], "ambiguous_with": r["ambiguous_with"],
                         "ptot": ""})
        ptot = sum(r["t"]["phospho"] * r["auc_share"] for r in det) / tot if tot else float("nan")
        rows.append({"file": rs[0]["file"], "level": "entry", "gene": g, "accession": acc, "form": "",
                     "n_phospho": "", "auc": tot, "auc_all": all_, "bg_auc": bg, "fraction": "",
                     "ptot": ptot})
        acc_g = gene[g]
        acc_g[0] += tot
        acc_g[1] += all_
        acc_g[2] += bg
    for g, (tot, all_, bg) in sorted(gene.items()):
        rows.append({"file": results[0]["file"], "level": "gene", "gene": g, "accession": "", "form": "",
                     "n_phospho": "", "auc": tot, "auc_all": all_, "bg_auc": bg, "fraction": "", "ptot": ""})
    return rows


def _fmt(v):
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.6g}"
    return v


def write_outputs(all_results, all_rows, out, summary):
    cols = ["file", "label", "gene", "accession", "form", "n_phospho", "mono_mass", "avg_mass", "auc", "auc_raw",
            "apex_rt", "rt_start", "rt_end", "charges", "isotopes_matched", "snr", "pattern", "n_scans", "bg_auc_median",
            "bg_auc_max", "auc_over_bg_median", "detected", "interference", "ambiguous_with", "auc_share",
            "spectrum_mode", "source", "modifications", "target_id", "target_id_source", "gene_source"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(cols)
        for r in all_results:
            t, q = r["t"], r["q"]
            w.writerow([_fmt(v) for v in (
                r["file"], t["label"], t["gene"], t["accession"], t["form"], t["phospho"],
                f"{t['mono']:.4f}", f"{t['avg']:.4f}", q["auc"], q["auc_raw"], q["apex"], q["start"], q["end"],
                ",".join(map(str, r["zsel"])), r["iso"], q["snr"], r["pattern"], q["n_scans"], r["bg_med"], r["bg_max"],
                (q["auc"] / r["bg_med"]) if r["bg_med"] > 0 else "inf",
                int(r["detected"]), r["interference"], r["ambiguous_with"], r["auc_share"], r["mode"],
                t.get("source", "sequence"), t.get("modifications", ""),
                t.get("target_id") or t["label"], t.get("target_id_source", "generated"),
                t.get("gene_source", "fasta"))])
    with open(summary, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        scols = ["file", "level", "gene", "accession", "form", "n_phospho", "auc", "auc_all", "bg_auc",
                 "fraction", "share_of_gene", "detected", "apex_rt", "interference", "ambiguous_with", "ptot",
                 "target_id", "target_id_source", "gene_source"]
        w.writerow(scols)
        for row in all_rows:
            w.writerow([_fmt(row.get(c, "")) for c in scols])


def _process_file_task(args):
    """Worker-safe per-file quantification and optional shard export."""
    idx, path, targets, a, shard_dir_str = args
    import contextlib
    import io

    name = Path(path).name
    src = open_source(path)
    err_buf = io.StringIO()
    eic_tmp = eic_shard = raw_shard = None
    if shard_dir_str:
        sdir = Path(shard_dir_str)
        eic_tmp = str(sdir / f"{idx}.eic.tmp.tsv")
        eic_shard = str(sdir / f"{idx}.eic.tsv")
        raw_shard = str(sdir / f"{idx}.raw.tsv")
    mz_range_out = []
    try:
        with contextlib.redirect_stderr(err_buf):
            res = process_file(
                name, src, targets, a,
                eic_tmp_path=eic_tmp,
                _out_mz_range=mz_range_out,
            )
    except ValueError as e:
        if eic_tmp and os.path.exists(eic_tmp):
            os.unlink(eic_tmp)
        status = getattr(e, "status", None) or ("truncated" if _looks_truncated(str(e)) else "unreadable")
        err_text = err_buf.getvalue() + f"{name}: {status}, skipped ({e})\n"
        report_row = {
            "file": name,
            "spectra_read": getattr(src, "read", 0),
            "spectra_skipped": getattr(src, "skipped", 0),
            "first_error": getattr(src, "first_error", "") or str(e),
            "status": status,
        }
        return idx, report_row, None, None, None, None, err_text

    skipped = getattr(src, "skipped", 0)
    read_count = getattr(src, "read", 0)
    first_error = getattr(src, "first_error", "")
    report_row = {
        "file": name,
        "spectra_read": read_count,
        "spectra_skipped": skipped,
        "first_error": first_error,
        "status": "partial" if skipped else "ok",
    }
    err_lines = [err_buf.getvalue()] if err_buf.getvalue() else []
    if skipped:
        err_lines.append(
            f"{name}: {skipped} damaged spectra skipped, {read_count} read; first error: {first_error}\n"
        )
    flag(res, a)
    sum_rows = summarize(res)
    if shard_dir_str:
        _finalize_eic_shard(name, eic_tmp, eic_shard, res)
        if os.path.exists(eic_tmp):
            os.unlink(eic_tmp)
        _export_raw_spectra_shard(name, src, res, a, tuple(mz_range_out), raw_shard)
    n_det = sum(r["detected"] for r in res)
    bg = np.mean([r["bg_med"] for r in res])
    err_lines.append(f"{name}: {n_det}/{len(res)} forms detected; median chance-level AUC {bg:.3g}\n")
    return idx, report_row, res, sum_rows, eic_shard, raw_shard, "".join(err_lines)


def _merge_tsv_shards(dst_path: Path, header_cols: list[str], shard_paths: list[str]) -> None:
    """Concatenate shard TSVs (without headers) deterministically using streaming copies."""
    with open(dst_path, "w", newline="", encoding="utf-8") as out_fh:
        csv.writer(out_fh, delimiter="\t").writerow(header_cols)
        for sp in shard_paths:
            if sp and os.path.isfile(sp):
                with open(sp, "r", encoding="utf-8") as src_fh:
                    shutil.copyfileobj(src_fh, out_fh)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mzml", nargs="+", required=True)
    ap.add_argument("--fasta", help="UniProt FASTA (needed for --genes / --forms)")
    ap.add_argument("--reference", help="reference proteoform list (first choice when the lab has one): "
                    "'#' comment lines, then TSV protein, mass_most_abundant (or mass), modifications; "
                    "optional rt_min, gene, accession, target_id; "
                    "every row is quantified from its mass alone")
    ap.add_argument("--reference-rt-tol", type=float, default=3.0,
                    help="min; apex searched within rt_min +- this (RTs come from another LC)")
    ap.add_argument("--genes", default="", help="comma-separated gene names")
    ap.add_argument("--forms", help="TSV of explicit targets")
    ap.add_argument("--ppm", type=float, default=15.0)
    ap.add_argument("--charges", type=int, default=5,
                    help="most abundant charge states summed per form. Changes the apex search, the AUC and "
                         "the detection call, so AUCs from different values are not comparable. When comparing "
                         "abundances across sample groups, use the same value in all groups; the default is recommended")
    ap.add_argument("--isotopes", type=int, default=3,
                    help="most abundant isotope peaks per charge. Changes the gated AUC and the isotope-pattern "
                         "check, so AUCs from different values are not comparable. When comparing abundances across "
                         "sample groups, use the same value in all groups; the default is recommended")
    ap.add_argument("--rt-window", type=float, nargs=2, metavar=("LO", "HI"),
                    help="fixed retention window in min: the apex is searched only inside it and the whole window "
                         "is integrated (no automatic peak boundaries). Changes the AUC and the detection call. "
                         "Use it only for a known elution interval, not to declare the time span the file covers; "
                         "if the file covers only part of the gradient, leave it unset. When comparing abundances "
                         "across sample groups, use the same window in all groups; the default is recommended")
    ap.add_argument("--anchor-window", type=float, default=0.0,
                    help="min; restrict the apex of an entry's forms to +- this around its strongest "
                         "detected form (0 = off)")
    ap.add_argument("--zone-frac", type=float, default=0.0,
                    help="auto elution zone = apex span of forms with AUC >= this fraction of the "
                         "strongest form (+- --zone-pad); apexes are searched only there (0 = whole run)")
    ap.add_argument("--zone-pad", type=float, default=3.0, help="min")
    ap.add_argument("--charge-select", choices=("contiguous", "top"), default="contiguous",
                    help="keep the best run of --charges adjacent charge states, or the free top-N")
    ap.add_argument("--min-pattern", type=float, default=0.7,
                    help="detected needs the isotope shape over the chosen charges to match the "
                         "averagine pattern (cosine, 0-1)")
    ap.add_argument("--min-scans", type=int, default=6,
                    help="detected needs this many scans above baseline + 2 noise inside the peak "
                         "(rejects single-scan spikes)")
    ap.add_argument("--shadow-frac", type=float, default=0.3,
                    help="a form is shadowed (not detected) when this fraction of its extracted peaks "
                         "coincides with those of a stronger co-eluting detected form")
    ap.add_argument("--min-snr", type=float, default=3.0)
    ap.add_argument("--min-fold", type=float, default=3.0,
                    help="detected needs AUC > this x the median shifted-mass control AUC")
    ap.add_argument("--smooth", type=int, default=5, help="moving-average points for apex finding")
    ap.add_argument("--mz-min", type=float, default=500.0)
    ap.add_argument("--mz-max", type=float, default=2000.0)
    ap.add_argument("--max-phospho", type=int, default=3)
    ap.add_argument("--max-oxidation", type=int, default=1)
    ap.add_argument("--no-isoforms", action="store_true",
                    help="skip FASTA isoform entries (accession with -N suffix)")
    ap.add_argument("--nterm", default="all", help="all or a comma list of " + "/".join(NTERM_TOKENS))
    ap.add_argument("--block", type=int, default=100, help="most targets extracted per pass over a file")
    ap.add_argument("--max-mem-gb", type=float, default=1.5,
                    help="estimated trace memory per pass; blocks are cut to stay below it")
    ap.add_argument("--jobs", type=int, default=1,
                    help=f"worker processes sharded by mzML file (default 1, max {MAX_JOBS}; shares command timeout_s)")
    ap.add_argument("--export-traces", metavar="DIR",
                    help="optional directory receiving pure data tables eic_traces.tsv (15 cols) and raw_spectra.tsv (11 cols); see header Outputs for column meanings; eic_traces `charge` mixes integers with aggregates 'sum'/'all' -- drop those rows and cast to int before joining raw_spectra `candidate_charge` (int)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args(argv)

    if a.jobs < 1:
        ap.error("--jobs must be >= 1")
    cb = EicCallbacks(
        build_targets_fn=build_targets,
        process_file_task_fn=_process_file_task,
        merge_shards_fn=_merge_tsv_shards,
        write_outputs_fn=write_outputs,
        entry_key_fn=_entry_key,
        nterm_tokens=NTERM_TOKENS,
        eic_cols=EIC_COLS,
        raw_cols=RAW_COLS,
        max_jobs=MAX_JOBS,
    )
    try:
        receipt = run_eic_execution(a, cb)
    except FormsInvalidError as exc:
        return emit_error("FORMS_INVALID", exc.message, exc.next_step, field=exc.field)
    except AccessionNotInFastaError as exc:
        return emit_error("ACCESSION_NOT_IN_FASTA", exc.message, exc.next_step, field=exc.field)
    except TargetIdDuplicateError as exc:
        return emit_error("TARGET_ID_DUPLICATE", exc.message, exc.next_step, field=exc.field)
    except NoTargetsError as exc:
        return emit_error("NO_TARGETS", exc.message, exc.next_step, field=exc.field)
    except MzmlInvalidError as exc:
        return emit_error("MZML_INVALID", exc.message, exc.next_step, field=exc.field)
    return emit_ok(receipt, next=f"Inspect {receipt['summary']} and {receipt['out']}.")


if __name__ == "__main__":
    raise SystemExit(main())
