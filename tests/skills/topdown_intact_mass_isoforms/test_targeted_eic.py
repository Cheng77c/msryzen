"""Paper-style targeted EIC quantification shipped with the topdown-intact-mass-isoforms skill."""
from __future__ import annotations

import csv
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pytest

SCRIPT = (Path(__file__).resolve().parents[3] / "topdown_agent" / "skills"
          / "topdown-intact-mass-isoforms" / "scripts" / "targeted_eic.py")
spec = importlib.util.spec_from_file_location("targeted_eic", SCRIPT)
te = importlib.util.module_from_spec(spec)
spec.loader.exec_module(te)
pm = te.pm

_rng = random.Random(7)
SEQ = "M" + "".join(_rng.choice("ADEGKLSTVQRNIFP") for _ in range(179)) + "S"  # ~19 kDa, has S/T
SEQ2 = "M" + "".join(_rng.choice("ADEGKLSTVQRNIFP") for _ in range(230)) + "T"  # ~25 kDa
FASTA = (f">sp|P1|A_HUMAN A GN=GENA\n{SEQ}\n>sp|P2|B_HUMAN B GN=GENB\n{SEQ2}\n")
ACET = "-Met,N-acetyl"


def _form(seq, nph, kind="mono"):
    """Mass of Met-removed N-acetyl proteoform with nph phosphates."""
    table = pm.MONO if kind == "mono" else pm.AVG
    return (sum(table[c] for c in seq[1:]) + pm.WATER[kind] + pm.ACETYL[kind] + nph * pm.PHOSPHO[kind])


def _spectra(forms, n_scans=300, rt_max=30.0, seed=1, noise=20.0, npk=1500, cut=0.02):
    """forms: list of (mono, avg, apex, sigma, amplitude, charge range)."""
    rng = np.random.default_rng(seed)
    out = []
    for rt in np.linspace(0, rt_max, n_scans):
        mz = list(rng.uniform(500, 2000, npk))
        it = list(rng.exponential(noise, npk))
        for mono, avg, apex, sig, amp, zr in forms:
            g = np.exp(-0.5 * ((rt - apex) / sig) ** 2)
            if g < 1e-4:
                continue
            pat = te.isotope_pattern(avg)
            zs = np.arange(zr[0], zr[1] + 1)
            zc = zs.mean()
            for z in zs:
                zw = np.exp(-0.5 * ((z - zc) / 2.5) ** 2)  # charge-state envelope
                for j in range(len(pat)):
                    if pat[j] < cut:
                        continue
                    mz.append((mono + j * te.ISO + z * te.PROTON) / z)
                    it.append(amp * g * zw * pat[j])
        o = np.argsort(mz)
        out.append((float(rt), np.array(mz)[o], np.array(it)[o]))
    return out


def _run(tmp_path, monkeypatch, spectra, *extra, genes="GENA"):
    fasta = tmp_path / "db.fasta"
    fasta.write_text(FASTA)
    monkeypatch.setattr(te, "open_source", lambda path: (lambda cb: [cb(*s) for s in spectra]))
    out, summ = tmp_path / "o.tsv", tmp_path / "s.tsv"
    assert te.main(["--mzml", "run1.mzML", "--fasta", str(fasta), "--genes", genes,
                    "--out", str(out), "--summary", str(summ), *extra]) == 0
    rd = lambda p: list(csv.DictReader(open(p), delimiter="\t"))  # noqa: E731
    return {r["form"]: r for r in rd(out)}, rd(summ)


def _forms_for(nph_amp, apex=15.0, seq=SEQ):
    return [(_form(seq, n), _form(seq, n, "average"), apex, 0.4, amp, (12, 26))
            for n, amp in nph_amp]


def test_auc_ratio_and_low_abundance_form_detected(tmp_path, monkeypatch):
    # unphosphorylated N-acetyl form at 1.0, 1-phospho at 0.03
    spectra = _spectra(_forms_for([(0, 1e5), (1, 3e3)]))
    res, _ = _run(tmp_path, monkeypatch, spectra, "--nterm", "met-off-acetyl")
    major, minor = res[ACET], res["-Met,N-acetyl,1xPhospho"]
    assert major["detected"] == "1" and minor["detected"] == "1"
    ratio = float(minor["auc"]) / float(major["auc"])
    assert 0.024 < ratio < 0.037
    assert float(minor["snr"]) > 3


def test_most_abundant_charges_selected(tmp_path, monkeypatch):
    spectra = _spectra(_forms_for([(0, 1e5)]))
    res, _ = _run(tmp_path, monkeypatch, spectra, "--nterm", "met-off-acetyl", "--charges", "4")
    zs = [int(z) for z in res[ACET]["charges"].split(",")]
    assert len(zs) == 4
    centre = np.mean([12, 26])  # envelope centre = most abundant
    assert all(abs(z - centre) <= 3 for z in zs)
    # and the most extreme charges of the envelope are not chosen
    assert 12 not in zs and 26 not in zs


def test_ptot_for_0_1_2_phospho_series(tmp_path, monkeypatch):
    spectra = _spectra(_forms_for([(0, 6e4), (1, 3e4), (2, 1e4)]))
    res, summ = _run(tmp_path, monkeypatch, spectra, "--nterm", "met-off-acetyl")
    auc = [float(res[f]["auc"]) for f in ("-Met,N-acetyl", "-Met,N-acetyl,1xPhospho",
                                          "-Met,N-acetyl,2xPhospho")]
    expect = (auc[1] + 2 * auc[2]) / sum(auc)
    entry = [r for r in summ if r["level"] == "entry"][0]
    assert float(entry["ptot"]) == pytest.approx(expect, rel=1e-4)
    assert 0.35 < expect < 0.55  # true composition gives Ptot = 0.5
    fr = {r["form"]: float(r["fraction"]) for r in summ if r["level"] == "form"}
    assert fr["-Met,N-acetyl,1xPhospho"] == pytest.approx(auc[1] / sum(auc), rel=1e-4)


def test_shifted_mass_control_is_far_below_signal(tmp_path, monkeypatch):
    spectra = _spectra(_forms_for([(0, 1e5)]))
    res, _ = _run(tmp_path, monkeypatch, spectra, "--nterm", "met-off-acetyl")
    r = res[ACET]
    assert float(r["auc"]) > 20 * float(r["bg_auc_max"])
    # a form that is not in the sample (2 phospho) is not detected
    assert res["-Met,N-acetyl,2xPhospho"]["detected"] == "0"


def test_absent_form_is_at_background(tmp_path, monkeypatch):
    spectra = _spectra(_forms_for([(0, 1e5)], seq=SEQ2))  # only GENB present, GENA targeted
    res, _ = _run(tmp_path, monkeypatch, spectra, "--nterm", "met-off-acetyl")
    assert res[ACET]["detected"] == "0"


def test_fixed_rt_window_and_forms_tsv(tmp_path, monkeypatch):
    spectra = _spectra(_forms_for([(0, 1e5)]) + _forms_for([(0, 1e5)], apex=22.0, seq=SEQ2))
    forms = tmp_path / "forms.tsv"
    forms.write_text("label\taccession\tnterm\tn_phospho\textra_mass\n"
                     "gena_ac\tP1\t-Met,N-acetyl\t0\t0\n")
    (tmp_path / "db.fasta").write_text(FASTA)
    res, _ = _run(tmp_path, monkeypatch, spectra, "--forms", str(forms), "--rt-window", "10", "20",
                  genes="")
    r = list(res.values())[0]
    assert r["label"] == "gena_ac" and r["detected"] == "1"
    assert 10 <= float(r["rt_start"]) and float(r["rt_end"]) <= 20


def test_proteoform_match_still_importable():
    assert callable(pm.main) and callable(pm.proteoforms)


def test_lone_isotope_interference_is_not_a_detection(tmp_path, monkeypatch):
    """A huge unrelated ion sitting in ONE isotope window of every charge must not read as a form."""
    mono, avg = _form(SEQ, 0), _form(SEQ, 0, "average")
    pat = te.isotope_pattern(avg)
    j = int(np.argmax(pat))
    lone = []
    for rt, mz, it in _spectra([]):
        g = 5e5 * np.exp(-0.5 * ((rt - 15.0) / 0.4) ** 2)
        extra = [((mono + j * te.ISO + z * te.PROTON) / z, g) for z in range(12, 27)]
        mz = np.concatenate([mz, [m for m, _ in extra]])
        it = np.concatenate([it, [v for _, v in extra]])
        o = np.argsort(mz)
        lone.append((rt, mz[o], it[o]))
    res, _ = _run(tmp_path, monkeypatch, lone, "--nterm", "met-off-acetyl")
    assert res[ACET]["detected"] == "0"
    assert float(res[ACET]["pattern"]) < 0.7


def test_default_enumerates_every_nterm_variant(tmp_path, monkeypatch):
    """Nothing about N-terminal processing is hard-coded: the data decide which form is present."""
    # the sample holds the Met-removed, NON-acetylated form (as ssTnI in hPSC-CMs)
    mono, avg = _form(SEQ, 0) - pm.ACETYL["mono"], _form(SEQ, 0, "average") - pm.ACETYL["average"]
    spectra = _spectra([(mono, avg, 15.0, 0.4, 1e5, (12, 26))])
    res, _ = _run(tmp_path, monkeypatch, spectra)
    assert {"-Met", "-Met,N-acetyl", "N-acetyl", "unmodified"} <= set(res)
    assert res["-Met"]["detected"] == "1"
    assert res[ACET]["detected"] == "0"
    assert res["N-acetyl"]["detected"] == "0"


def test_entry_forms_eluting_apart_each_keep_their_own_apex(tmp_path, monkeypatch):
    """Regression: anchoring an entry's forms to its strongest one lost a species eluting elsewhere
    (real ssTnI: two mass-related forms of one entry at 21 and 33 min)."""
    forms = [(_form(SEQ, 0), _form(SEQ, 0, "average"), 8.0, 0.4, 1e5, (12, 26)),
             (_form(SEQ, 1), _form(SEQ, 1, "average"), 22.0, 0.4, 5e4, (12, 26))]
    spectra = _spectra(forms)
    res, _ = _run(tmp_path, monkeypatch, spectra, "--nterm", "met-off-acetyl")
    assert abs(float(res[ACET]["apex_rt"]) - 8.0) < 0.5
    minor = res["-Met,N-acetyl,1xPhospho"]
    assert minor["detected"] == "1" and abs(float(minor["apex_rt"]) - 22.0) < 0.5
    # the opt-in anchor documents the failure mode it can cause
    res2, _ = _run(tmp_path, monkeypatch, spectra, "--nterm", "met-off-acetyl", "--anchor-window", "1")
    assert res2["-Met,N-acetyl,1xPhospho"]["detected"] == "0"


def _res(label, mono, auc, zs, apex=15.0, meas_shift_ppm=0.0):
    J = np.array([10, 11])
    meas = np.array([(mono + j * te.ISO + z * te.PROTON) / z for z in zs for j in J])
    return {"t": {"label": label, "mono": mono, "avg": mono}, "J": J, "zsel": zs,
            "meas": meas * (1 + meas_shift_ppm * 1e-6),
            "pattern": 1.0, "bg_med": 1.0, "bg_max": 1.0,
            "q": {"snr": 50.0, "auc": auc, "n_signal": 3, "n_scans": 20, "start": apex - 1,
                  "end": apex + 1, "apex": apex}}


def _ns():
    from types import SimpleNamespace
    return SimpleNamespace(min_snr=3.0, min_fold=3.0, min_pattern=0.7, min_scans=6, ppm=15.0,
                           shadow_frac=0.3)


def _on_window_of(strong, z_strong, z_weak, label, auc, shift_ppm=0.0):
    """A form of different mass whose z_weak windows sit at the m/z of strong's z_strong windows."""
    c = (strong["t"]["mono"] + 10 * te.ISO + z_strong * te.PROTON) / z_strong
    mono = z_weak * c - 10 * te.ISO - z_weak * te.PROTON
    return _res(label, mono, auc, [z_weak], meas_shift_ppm=shift_ppm)


def test_form_sitting_on_a_stronger_forms_peaks_is_shadowed():
    """Another charge state of a stronger co-eluting form measured at the same m/z is shadowed."""
    strong = _res("strong", 20000.0, 1e6, [20])
    ghost = _on_window_of(strong, 20, 19, "ghost", 1e4)          # same measured peaks
    apart = _res("apart", 20500.0, 1e4, [20, 21, 22])            # different windows
    te.flag([ghost, strong, apart], _ns())
    assert strong["detected"] and not strong["interference"]
    assert not ghost["detected"] and ghost["interference"] == "strong"
    assert apart["detected"]


def test_weak_peak_found_despite_taller_broad_background_elsewhere(tmp_path, monkeypatch):
    """Regression: the whole-run apex search took the tallest coincidence (a broad elevated
    background at 34 min) over the real, narrow cTnI-like peak at 26 min."""
    mono, avg = _form(SEQ, 0), _form(SEQ, 0, "average")
    weak = (mono, avg, 10.0, 0.25, 4e3, (12, 26))
    # coherent broad background: the same pattern as the target, taller, but wide and ragged
    rng = np.random.default_rng(3)
    bump = [(mono, avg, 24.0, 2.5, 6e3, (12, 26))]
    spectra = _spectra([weak], seed=2)
    extra = _spectra(bump, seed=4)
    merged = []
    for (rt, mz, it), (_, mz2, it2) in zip(spectra, extra):
        keep = it2 > 60          # keep only the background's signal peaks, not its noise
        mz2, it2 = mz2[keep], it2[keep] * rng.uniform(0.6, 1.4, keep.sum())
        m = np.concatenate([mz, mz2])
        v = np.concatenate([it, it2])
        o = np.argsort(m)
        merged.append((rt, m[o], v[o]))
    res, _ = _run(tmp_path, monkeypatch, merged, "--nterm", "met-off-acetyl")
    assert abs(float(res[ACET]["apex_rt"]) - 10.0) < 0.6


def test_forms_rt_column_selects_the_weak_species_among_isobaric_peaks(tmp_path, monkeypatch):
    """A known elution time (e.g. from a paper's table) picks the right one of two peaks of the same
    mass; without it the taller look-alike wins."""
    mono, avg = _form(SEQ, 0), _form(SEQ, 0, "average")
    spectra = _spectra([(mono, avg, 10.0, 0.3, 4e3, (12, 26)), (mono, avg, 20.0, 0.3, 1e5, (12, 26))])
    (tmp_path / "db.fasta").write_text(FASTA)
    forms = tmp_path / "forms.tsv"
    forms.write_text("label\taccession\tnterm\tn_phospho\textra_mass\trt\trt_tol\n"
                     "known\tP1\t-Met,N-acetyl\t0\t0\t10\t1.5\n"
                     "blind\tP1\t-Met,N-acetyl\t0\t0\t\t\n")
    _run(tmp_path, monkeypatch, spectra, "--forms", str(forms), genes="")
    by = {r["label"]: r for r in csv.DictReader(open(tmp_path / "o.tsv"), delimiter="\t")}
    assert abs(float(by["known"]["apex_rt"]) - 10.0) < 0.5
    assert abs(float(by["blind"]["apex_rt"]) - 20.0) < 0.5


# ------------------------------------------------------------------ cx review regressions
def _write_fasta(tmp_path, entries):
    path = tmp_path / "db.fasta"
    path.write_text("".join(f">sp|{acc}|{g}_HUMAN {g} GN={g}\n{seq}\n" for acc, g, seq in entries))
    return str(path)


def _main(tmp_path, monkeypatch, spectra, fasta, *args):
    monkeypatch.setattr(te, "open_source", lambda path: (lambda cb: [cb(*x) for x in spectra]))
    out, summ = tmp_path / "o.tsv", tmp_path / "s.tsv"
    assert te.main(["--mzml", "r.mzML", "--fasta", fasta, "--out", str(out), "--summary", str(summ), *args]) == 0
    rd = lambda p: list(csv.DictReader(open(p), delimiter="\t"))  # noqa: E731
    return rd(out), rd(summ)


def _profile_spectra(forms, grid, n_scans=120, sigma=0.012):
    """Noise-free profile spectra on one m/z grid of spacing ``grid``: Gaussian isotope peaks summed."""
    out = []
    for rt in np.linspace(5, 25, n_scans):
        idx, val = [], []
        for mono, avg, apex, sig, amp, zr in forms:
            g = np.exp(-0.5 * ((rt - apex) / sig) ** 2)
            pat = te.isotope_pattern(avg)
            for z in range(zr[0], zr[1] + 1):
                zw = np.exp(-0.5 * ((z - np.mean(zr)) / 2.5) ** 2)
                for j in range(len(pat)):
                    if pat[j] < 0.02:
                        continue
                    c = (mono + j * te.ISO + z * te.PROTON) / z
                    k = np.arange(int((c - 5 * sigma) / grid), int((c + 5 * sigma) / grid) + 1)
                    idx.append(k)
                    val.append(amp * g * zw * pat[j] * np.exp(-0.5 * ((k * grid - c) / sigma) ** 2))
        idx, val = np.concatenate(idx), np.concatenate(val)
        u, inv = np.unique(idx, return_inverse=True)
        out.append((float(rt), u * grid, np.bincount(inv, weights=val)))
    return out


def test_profile_auc_does_not_depend_on_point_spacing(tmp_path, monkeypatch):
    """P1: the same peaks sampled twice as densely must give the same abundance (was 2x)."""
    forms = [(_form(SEQ, 0), _form(SEQ, 0, "average"), 15.0, 0.6, 1e5, (14, 24))]
    fa = _write_fasta(tmp_path, [("P1", "GENA", SEQ)])
    auc = {}
    for grid in (0.002, 0.001):
        rows, _ = _main(tmp_path, monkeypatch, _profile_spectra(forms, grid), fa, "--genes", "GENA",
                        "--nterm", "met-off-acetyl", "--max-phospho", "0", "--max-oxidation", "0",
                        "--isotopes", "3")
        r = [x for x in rows if x["form"] == ACET][0]
        auc[grid] = float(r["auc"])
        assert r["spectrum_mode"].startswith("profile")
    assert auc[0.001] == pytest.approx(auc[0.002], rel=0.05)


def test_apex_and_peak_stay_inside_the_requested_rt_interval():
    """P1: a search restricted to 14-14.5 min must not return the peak at 15 nor integrate outside."""
    rt = np.linspace(0, 30, 600)
    tr = np.stack([1e4 * np.exp(-0.5 * ((rt - 15) / 0.4) ** 2) * w for w in (1.0, 0.8, 0.6)])
    q = te.quantify(rt, tr, 3, search=(14.0, 14.5), gate=tr)
    if q["charges"]:
        assert 14.0 - 0.06 <= q["start"] <= q["apex"] <= q["end"] <= 14.5 + 0.06


def test_two_signal_bearing_charges_are_enough():
    """P2: with only two observed charge states the coincidence trace must not be identically zero."""
    rt = np.linspace(0, 30, 600)
    g = 1e4 * np.exp(-0.5 * ((rt - 15) / 0.4) ** 2)
    tr = np.zeros((6, len(rt)))
    tr[2], tr[3] = g, 0.7 * g            # 6 theoretical charges, 2 with signal
    q = te.quantify(rt, tr, 5, gate=tr)
    assert q["auc"] > 0 and abs(q["apex"] - 15) < 0.3 and len(q["charges"]) == 2


@pytest.mark.parametrize("order", ["as-is", "reversed"])
def test_indistinguishable_targets_are_grouped_and_order_independent(tmp_path, monkeypatch, order):
    """P1: two entries of identical mass share one call and one AUC; FASTA order changes nothing."""
    entries = [("P1", "GENA", SEQ), ("P3", "GENC", SEQ)]     # sequence isomers: identical windows
    if order == "reversed":
        entries.reverse()
    fa = _write_fasta(tmp_path, entries)
    spectra = _spectra(_forms_for([(0, 1e5)]))
    rows, summ = _main(tmp_path, monkeypatch, spectra, fa, "--genes", "GENA,GENC", "--nterm", "met-off-acetyl",
                       "--max-phospho", "0", "--max-oxidation", "0")
    by = {r["accession"]: r for r in rows}
    assert by["sp|P1|GENA_HUMAN"]["detected"] == by["sp|P3|GENC_HUMAN"]["detected"] == "1"
    assert "P3" in by["sp|P1|GENA_HUMAN"]["ambiguous_with"] and "P1" in by["sp|P3|GENC_HUMAN"]["ambiguous_with"]
    forms = [r for r in summ if r["level"] == "form"]
    shares = sorted(float(r["fraction"]) for r in forms)
    assert shares == pytest.approx([1.0, 1.0])            # each entry's own entry-level share
    tot = sum(float(r["auc"]) for r in summ if r["level"] == "entry")
    assert tot == pytest.approx(float(by["sp|P1|GENA_HUMAN"]["auc"]), rel=1e-4)   # counted once
    assert float(by["sp|P1|GENA_HUMAN"]["auc_share"]) == pytest.approx(float(by["sp|P3|GENC_HUMAN"]["auc_share"]))


_r40 = random.Random(11)
SEQ40 = "M" + "".join(_r40.choice("ADEGKLSTVQRNIFP") for _ in range(359)) + "S"   # ~39 kDa


@pytest.mark.parametrize("seq,zr", [(SEQ, (14, 26)), (SEQ40, (30, 52))])
def test_controls_do_not_capture_the_targets_own_isotopes(tmp_path, monkeypatch, seq, zr):
    """P2: a noise-free protein has no chance-level background - at 20 kDa and at 40 kDa."""
    forms = [(_form(seq, 0), _form(seq, 0, "average"), 15.0, 0.4, 1e5, zr)]
    fa = _write_fasta(tmp_path, [("P1", "GENA", seq)])
    spectra = _spectra(forms, noise=0.0, npk=0, cut=1e-5)
    rows, _ = _main(tmp_path, monkeypatch, spectra, fa, "--genes", "GENA", "--nterm", "met-off-acetyl",
                    "--max-phospho", "0", "--max-oxidation", "0", "--ppm", "15")
    r = rows[0]
    assert float(r["auc"]) > 0
    assert float(r["bg_auc_median"]) < 0.02 * float(r["auc"])


def test_resolved_neighbours_500_mda_apart_are_not_shadowed(tmp_path, monkeypatch):
    """P2: 20000 vs 20000.5 Da (25 ppm) are different ions even though the tolerance windows touch."""
    a_ = (_form(SEQ, 0), _form(SEQ, 0, "average"), 15.0, 0.4, 1e5, (14, 26))
    b_ = (a_[0] + 0.5, a_[1] + 0.5, 15.0, 0.4, 2e4, (14, 26))
    fa = _write_fasta(tmp_path, [("P1", "GENA", SEQ)])
    forms = tmp_path / "f.tsv"
    forms.write_text("label\taccession\tnterm\tn_phospho\textra_mass\n"
                     "A\tP1\t-Met,N-acetyl\t0\t0\nB\tP1\t-Met,N-acetyl\t0\t0.5\n")
    rows, _ = _main(tmp_path, monkeypatch, _spectra([a_, b_]), fa, "--forms", str(forms))
    by = {r["label"]: r for r in rows}
    assert by["A"]["detected"] == "1" and by["B"]["detected"] == "1"
    assert by["B"]["interference"] == "" and by["B"]["ambiguous_with"] == ""


def test_shared_measured_peaks_shadow_but_shifted_ones_do_not():
    strong = _res("strong", 20000.0, 1e6, [20])
    same = _on_window_of(strong, 20, 19, "same", 1e4)
    shifted = _on_window_of(strong, 20, 18, "shifted", 1e4, shift_ppm=25.0)   # own peaks 25 ppm away
    te.flag([strong, same, shifted], _ns())
    assert not same["detected"] and shifted["detected"]


def test_trace_memory_is_one_preallocated_set():
    """P2: filling a block costs the traces once - no per-scan lists, no stacked copy (was 2x)."""
    import tracemalloc
    spectra = _spectra(_forms_for([(0, 1e5)]), n_scans=400, npk=300)
    tg = [dict(mono=_form(SEQ, 0), avg=_form(SEQ, 0, "average"), label="x", accession="a", gene="g",
               form="f", phospho=0)]
    est = te.bytes_per_target(tg[0], 500.0, 2000.0, 3, len(spectra))
    tracemalloc.start()
    blk = te.Block(tg, 500.0, 2000.0, 15.0, 3, True, len(spectra))
    for sp in spectra:
        blk.add(*sp)
    blk.traces(0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    held = sum(x.nbytes for x in (blk.real, blk.mom, blk.csum, blk.cgate))
    assert held == est
    assert peak < 1.3 * est


def test_explicit_forms_row_wins_over_enumerated_target(tmp_path, monkeypatch):
    """P2: --genes and an unlabeled --forms row naming the same form: the explicit mass/RT apply."""
    fa = _write_fasta(tmp_path, [("P1", "GENA", SEQ)])
    forms = tmp_path / "f.tsv"
    forms.write_text("label\taccession\tnterm\tn_phospho\textra_mass\trt\trt_tol\n"
                     "\tP1\t-Met,N-acetyl\t0\t0.5\t9\t1\n")
    spectra = _spectra(_forms_for([(0, 1e5)], apex=15.0) + _forms_for([(0, 1e5)], apex=9.0))
    rows, _ = _main(tmp_path, monkeypatch, spectra, fa, "--genes", "GENA", "--forms", str(forms),
                    "--nterm", "met-off-acetyl", "--max-phospho", "0", "--max-oxidation", "0")
    r = [x for x in rows if x["form"] == ACET][0]
    assert float(r["mono_mass"]) == pytest.approx(_form(SEQ, 0) + 0.5, abs=1e-3)
    dup = tmp_path / "d.tsv"
    dup.write_text("label\taccession\tnterm\tn_phospho\textra_mass\nX\tP1\t-Met\t0\t0\nX\tP1\t-Met\t0\t1\n")
    with pytest.raises(te.FormsInvalidError) as exc:
        te.build_targets(fa, [], str(dup), 0, 0, list(te.NTERM_TOKENS))
    assert exc.value.field == "label"


# ------------------------------------------------------------------ --reference
def _top(seq, nph):
    """Most abundant isotopic mass of the Met-removed N-acetyl form (what a reference list holds)."""
    avg = _form(seq, nph, "average")
    return _form(seq, nph) + int(np.argmax(te.isotope_pattern(avg))) * te.ISO


def _ref(tmp_path, lines):
    p = tmp_path / "reference_proteoforms.tsv"
    p.write_text("# lab reference list\n# masses are most abundant isotopic masses\n"
                 "rt_min\tmass_most_abundant\tprotein\tmodifications\n" + "\n".join(lines) + "\n")
    return str(p)


def _refrun(tmp_path, monkeypatch, spectra, ref, *args):
    fa = _write_fasta(tmp_path, [("P1", "GENA", SEQ)])
    return _main(tmp_path, monkeypatch, spectra, fa, "--reference", ref, *args)


def test_reference_envelope_is_placed_by_its_most_abundant_mass(tmp_path, monkeypatch):
    forms = _forms_for([(0, 1e5)])
    ref = _ref(tmp_path, [f"15.5\t{_top(SEQ, 0):.2f}\tProtA (GENA)\tMet removal (N-term), Acetylation (Ala1)"])
    rows, _ = _refrun(tmp_path, monkeypatch, _spectra(forms), ref)
    r = rows[0]
    assert r["detected"] == "1" and r["source"] == "reference" and "Acetylation" in r["modifications"]
    assert abs(float(r["apex_rt"]) - 15.0) < 0.3
    assert float(r["mono_mass"]) == pytest.approx(_form(SEQ, 0), abs=0.05)   # recovered from the top mass
    seq_rows, _ = _main(tmp_path, monkeypatch, _spectra(forms), _write_fasta(tmp_path, [("P1", "GENA", SEQ)]),
                        "--genes", "GENA", "--nterm", "met-off-acetyl", "--max-phospho", "0",
                        "--max-oxidation", "0")
    assert float(r["auc"]) == pytest.approx(float(seq_rows[0]["auc"]), rel=0.1)


def test_reference_rt_tolerance_is_respected(tmp_path, monkeypatch):
    mono, avg = _form(SEQ, 0), _form(SEQ, 0, "average")
    spectra = _spectra([(mono, avg, 10.0, 0.3, 4e3, (12, 26)), (mono, avg, 20.0, 0.3, 1e5, (12, 26))])
    ref = _ref(tmp_path, [f"10\t{_top(SEQ, 0):.2f}\tProtA (GENA)\tMet removal (N-term)"])
    near, _ = _refrun(tmp_path, monkeypatch, spectra, ref)                       # default +-3 min
    wide, _ = _refrun(tmp_path, monkeypatch, spectra, ref, "--reference-rt-tol", "12")
    assert abs(float(near[0]["apex_rt"]) - 10.0) < 0.5
    assert abs(float(wide[0]["apex_rt"]) - 20.0) < 0.5


def test_reference_rows_get_unique_labels_and_bad_rows_are_skipped(tmp_path, monkeypatch, capsys):
    top = f"{_top(SEQ, 0):.2f}"
    ref = _ref(tmp_path, [f"15\t{top}\tProtA (GENA)\tx", f"15\t{top}\tProtA (GENA)\tx",
                          "15\tn/a\tBroken (GENB)\ty", "15\t\tEmpty (GENB)\ty"])
    rows, _ = _refrun(tmp_path, monkeypatch, _spectra(_forms_for([(0, 1e5)])), ref)
    labels = [r["label"] for r in rows]
    assert len(labels) == 2 and len(set(labels)) == 2
    assert not any("Broken" in x or "Empty" in x for x in labels)
    assert "non-numeric mass" in capsys.readouterr().err


def test_reference_forms_of_one_gene_share_and_phospho_fraction(tmp_path, monkeypatch):
    forms = _forms_for([(0, 6e4), (1, 2e4)])                      # 3 : 1
    ref = _ref(tmp_path, [f"15\t{_top(SEQ, 0):.2f}\tα-Tpm (GENA)\tAcetylation (Met1)",
                          f"15\t{_top(SEQ, 1):.2f}\tα-Tpm (mono-phosphorylated)\tAcetylation (Met1), "
                          "Phosphorylation (Ser283)"])
    rows, summ = _refrun(tmp_path, monkeypatch, _spectra(forms), ref)
    assert {r["gene"] for r in rows} == {"GENA"}                    # 2nd row inherits the gene
    assert all(r["detected"] == "1" for r in rows)
    form_rows = [r for r in summ if r["level"] == "form"]
    assert sum(float(r["share_of_gene"]) for r in form_rows) == pytest.approx(1.0)
    entry = [r for r in summ if r["level"] == "entry"][0]
    assert 0.18 < float(entry["ptot"]) < 0.32                       # true phospho fraction 0.25


def test_outputs_are_utf8_even_under_an_ascii_locale(tmp_path):
    """Regression: reference names (α-Tpm, Thymosin β-4) crashed the writer in a C-locale container."""
    import os
    import subprocess
    import sys
    code = (
        "import importlib.util,sys\n"
        f"spec=importlib.util.spec_from_file_location('te', {str(SCRIPT)!r})\n"
        "te=importlib.util.module_from_spec(spec); spec.loader.exec_module(te)\n"
        "t=dict(label='\\u03b1-Tpm#1',gene='TPM1',accession='TPM1',form='x',phospho=0,mono=1.0,avg=1.0,"
        "source='reference',modifications='Acetylation (Met1)')\n"
        "q=dict(auc=1.0,auc_raw=1.0,apex=1.0,start=0.0,end=2.0,snr=5.0,n_scans=9)\n"
        "r=dict(file='f',t=t,q=q,zsel=[1],iso='1/1',pattern=1.0,bg_med=0.0,bg_max=0.0,detected=True,"
        "interference='',ambiguous_with='',auc_share=1.0,mode='centroid')\n"
        f"te.write_outputs([r],[],{str(tmp_path / 'o.tsv')!r},{str(tmp_path / 's.tsv')!r})\n")
    env = {**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"}
    env.pop("PYTHONIOENCODING", None)
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-400:]
    assert "α-Tpm#1" in (tmp_path / "o.tsv").read_text(encoding="utf-8")


# --------------------------------------------------------------- damaged spectra
def _write_mzml(path, bad=(), n=6):
    """A small mzML whose spectra in ``bad`` carry an m/z array failing its zlib check."""
    import base64
    import zlib

    def arr(a, damaged=False):
        z = zlib.compress(np.asarray(a, dtype="<f8").tobytes())
        if damaged:
            z = z[:-4] + b"\x00\x01\x02\x03"
        return base64.b64encode(z).decode()

    def spec(i):
        mz, it = [600.0 + i, 700.5, 800.0], [10.0, 20.0, 30.0]
        return (
            f'<spectrum index="{i}" id="scan={i + 1}" defaultArrayLength="3">'
            '<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>'
            '<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum"/>'
            '<scanList count="1"><cvParam cvRef="MS" accession="MS:1000795" name="no combination"/>'
            '<scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" '
            f'value="{i * 0.1}" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>'
            '</scan></scanList><binaryDataArrayList count="2">'
            '<binaryDataArray encodedLength="0"><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>'
            '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/>'
            '<cvParam cvRef="MS" accession="MS:1000514" name="m/z array" unitCvRef="MS" '
            'unitAccession="MS:1000040" unitName="m/z"/>'
            f'<binary>{arr(mz, i in bad)}</binary></binaryDataArray>'
            '<binaryDataArray encodedLength="0"><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>'
            '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/>'
            '<cvParam cvRef="MS" accession="MS:1000515" name="intensity array" unitCvRef="MS" '
            'unitAccession="MS:1000131" unitName="number of detector counts"/>'
            f'<binary>{arr(it)}</binary></binaryDataArray></binaryDataArrayList></spectrum>')

    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<mzML xmlns="http://psi.ms.info/ms/mzML" version="1.1.0">'
        '<cvList count="2"><cv id="MS" fullName="MS" URI="x"/><cv id="UO" fullName="UO" URI="x"/></cvList>'
        '<instrumentConfigurationList count="1"><instrumentConfiguration id="ic"/></instrumentConfigurationList>'
        '<dataProcessingList count="1"><dataProcessing id="dp"/></dataProcessingList>'
        f'<run id="r" defaultInstrumentConfigurationRef="ic"><spectrumList count="{n}" '
        f'defaultDataProcessingRef="dp">{"".join(spec(i) for i in range(n))}</spectrumList></run></mzML>')
    return path


@pytest.mark.parametrize("backend", ["pyopenms", "pyteomics"])
def test_one_damaged_spectrum_is_skipped_not_fatal(tmp_path, monkeypatch, backend):
    f = _write_mzml(tmp_path / "damaged.mzML", bad=(2,))
    if backend == "pyteomics":
        monkeypatch.setattr(te.SpectrumSource, "__init__", _force_pyteomics)
    src = te.open_source(str(f))
    seen = []
    lo, hi, n = te.scan_range(src)
    assert n == 5 and (lo, hi) == (600.0, 800.0)
    assert src.skipped == 1 and src.read == 5
    assert "scan=3" in src.first_error and "incorrect data check" in src.first_error
    src(lambda rt, mz, it: seen.append(rt))
    assert len(seen) == 5      # a later pass sees the same spectra


def _force_pyteomics(self, path):
    self.path, self.backend = path, "pyteomics"
    self.passes = self.skipped = self.read = 0
    self.first_error = ""


def test_a_clean_file_reports_no_skips(tmp_path):
    src = te.open_source(str(_write_mzml(tmp_path / "ok.mzML")))
    assert te.scan_range(src)[2] == 6
    assert src.skipped == 0 and src.first_error == ""


def test_a_file_where_every_spectrum_fails_is_unreadable(tmp_path):
    src = te.open_source(str(_write_mzml(tmp_path / "all.mzML", bad=range(6))))
    with pytest.raises(ValueError, match="no spectrum could be read"):
        te.scan_range(src)


def test_main_reports_skips_per_file_and_keeps_going(tmp_path, capsys):
    good = _write_mzml(tmp_path / "good.mzML")
    part = _write_mzml(tmp_path / "part.mzML", bad=(1, 4))
    dead = _write_mzml(tmp_path / "dead.mzML", bad=range(6))
    fasta = tmp_path / "db.fasta"
    fasta.write_text(FASTA)
    out, summ = tmp_path / "forms.tsv", tmp_path / "summary.tsv"
    rc = te.main(["--mzml", str(dead), str(part), str(good), "--fasta", str(fasta),
                  "--genes", "GENA", "--out", str(out), "--summary", str(summ)])
    assert rc == 0
    err = capsys.readouterr().err
    assert "dead.mzML: unreadable" in err and "part.mzML: 2 damaged spectra skipped" in err
    rows = {r["file"]: r for r in csv.DictReader(
        open(str(out) + ".read_report.tsv"), delimiter="\t")}
    assert rows["dead.mzML"]["status"] == "unreadable"
    assert rows["part.mzML"]["spectra_skipped"] == "2" and rows["part.mzML"]["status"] == "partial"
    assert rows["good.mzML"]["spectra_skipped"] == "0" and rows["good.mzML"]["status"] == "ok"
    assert {r["file"] for r in csv.DictReader(open(out), delimiter="\t")} == {"part.mzML", "good.mzML"}


def test_skill_card_documents_the_skip_report():
    card = (SCRIPT.parents[1] / "SKILL.md").read_text()
    for token in ("spectra_skipped", "first_error", ".read_report.tsv", "unreadable"):
        assert token in card


def test_main_returns_1_when_no_file_can_be_read(tmp_path, monkeypatch, capsys):
    def unreadable(cb):
        raise ValueError("no readable spectra")

    fasta = tmp_path / "db.fasta"
    fasta.write_text(FASTA)
    monkeypatch.setattr(te, "open_source", lambda path: unreadable)
    out, summ = tmp_path / "o.tsv", tmp_path / "s.tsv"
    assert te.main(["--mzml", "bad.mzML", "--fasta", str(fasta), "--genes", "GENA",
                    "--out", str(out), "--summary", str(summ)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False and payload["error_code"] == "MZML_INVALID"
    report = list(csv.DictReader(open(str(out) + ".read_report.tsv"), delimiter="\t"))
    assert [r["status"] for r in report] == ["unreadable"]


def _identity_run(tmp_path, reference, samples=("sample.mzML",)):
    ref = tmp_path / "identity-reference.tsv"
    ref.write_text(reference, encoding="utf-8")
    mzmls = [str(_write_mzml(tmp_path / name)) for name in samples]
    out, summary = tmp_path / "identity.tsv", tmp_path / "identity-summary.tsv"
    assert te.main(["--mzml", *mzmls, "--reference", str(ref),
                    "--out", str(out), "--summary", str(summary)]) == 0
    with out.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    with summary.open(encoding="utf-8", newline="") as fh:
        summaries = list(csv.DictReader(fh, delimiter="\t"))
    return rows, summaries


def test_reference_target_ids_distinguish_same_gene_accessions(tmp_path):
    header = "protein\tmass_most_abundant\tmodifications\tgene\taccession\ttarget_id\n"
    a = "Protein A (GENEA)\t20000\tform1\tGeneA\tsp|P00001|A_HUMAN\ttarget-A\n"
    b = "Protein A (GENEA)\t20000\tform1\tGeneA\tsp|P00002|B_HUMAN\ttarget-B\n"
    samples = ("sample1.mzML", "sample2.mzML")
    expected = {("target-A", "sp|P00001|A_HUMAN"), ("target-B", "sp|P00002|B_HUMAN")}

    for reference in (header + a + b, header + b + a):
        rows, summary = _identity_run(tmp_path, reference, samples)
        assert len(rows) == 4
        assert {r["accession"] for r in rows} == {acc for _, acc in expected}
        assert {r["gene"] for r in rows} == {"GeneA"}
        assert {r["gene_source"] for r in rows} == {"provided"}
        assert {r["target_id_source"] for r in rows} == {"provided"}
        for sample in samples:
            assert {(r["target_id"], r["accession"]) for r in rows if r["file"] == sample} == expected
            forms = [r for r in summary if r["file"] == sample and r["level"] == "form"]
            assert {(r["target_id"], r["accession"]) for r in forms} == expected
            assert {r["gene_source"] for r in forms} == {"provided"}
            assert {r["accession"] for r in summary if r["file"] == sample and r["level"] == "entry"} == {
                acc for _, acc in expected}


def test_reference_legacy_fields_report_missing_accession_and_generated_id(tmp_path):
    rows, summary = _identity_run(
        tmp_path, "protein\tmass_most_abundant\tmodifications\n"
        "Protein A (GeneA)\t20000\tform1\n"
        "Protein B (GeneB)\t21000\tform2\n")
    assert {r["accession"] for r in rows} == {""}
    assert {r["gene"] for r in rows} == {"GeneA", "GeneB"}
    assert {r["gene_source"] for r in rows} == {"inferred"}
    assert {r["target_id"] for r in rows} == {"Protein A (GeneA)#1", "Protein B (GeneB)#2"}
    assert {r["target_id_source"] for r in rows} == {"generated"}
    assert {r["target_id"] for r in summary if r["level"] == "form"} == {
        r["target_id"] for r in rows}
    assert {r["gene_source"] for r in summary if r["level"] == "form"} == {"inferred"}
    assert all(r["target_id"] == "" for r in summary if r["level"] != "form")


def test_reference_three_column_mass_alias(tmp_path):
    rows, _ = _identity_run(tmp_path, "protein\tmass\tmodifications\n"
                            "Protein A (GENEA)\t20000\tform1\n")
    assert len(rows) == 1
    assert rows[0]["accession"] == "" and rows[0]["gene"] == "GENEA"
    assert rows[0]["target_id"] == "Protein A (GENEA)#1"
    assert rows[0]["target_id_source"] == "generated"


def test_reference_missing_accessions_keep_gene_anchors_separate(tmp_path, monkeypatch):
    ref = tmp_path / "legacy.tsv"
    ref.write_text("protein\tmass_most_abundant\tmodifications\n"
                   f"Protein A (GENA)\t{_top(SEQ, 0):.2f}\tform1\n"
                   f"Protein B (GENB)\t{_top(SEQ2, 0):.2f}\tform1\n", encoding="utf-8")
    spectra = _spectra(_forms_for([(0, 1e5)], apex=8) + _forms_for([(0, 2e4)], apex=22, seq=SEQ2))
    rows, _ = _refrun(tmp_path, monkeypatch, spectra, str(ref), "--anchor-window", "1")
    by_gene = {r["gene"]: r for r in rows}
    assert {r["accession"] for r in rows} == {""}
    assert abs(float(by_gene["GENA"]["apex_rt"]) - 8) < 0.5
    assert abs(float(by_gene["GENB"]["apex_rt"]) - 22) < 0.5


@pytest.mark.parametrize("first,second", [("same", "same"), ("", "Protein A (GENA)#1")])
def test_reference_duplicate_target_ids_are_rejected(tmp_path, first, second):
    ref = tmp_path / "duplicate.tsv"
    ref.write_text("protein\tmass_most_abundant\tmodifications\ttarget_id\n"
                   f"Protein A (GENA)\t20000\tform1\t{first}\n"
                   f"Protein B (GENB)\t21000\tform1\t{second}\n", encoding="utf-8")
    with pytest.raises(te.TargetIdDuplicateError, match="target_id"):
        te.build_targets(None, set(), None, 0, 0, ["none"], reference=str(ref))


def test_targeted_eic_cli_emits_json_envelope_and_failure_codes(tmp_path, capsys):
    fa = _write_fasta(tmp_path, [("P1", "GENA", SEQ)])
    mzml = _write_mzml(tmp_path / "ok.mzML")
    out, summ = tmp_path / "o.tsv", tmp_path / "s.tsv"

    assert te.main(["--mzml", str(mzml), "--fasta", fa, "--genes", "GENA",
                    "--out", str(out), "--summary", str(summ)]) == 0
    ok_env = json.loads(capsys.readouterr().out)
    assert ok_env["ok"] is True

    bad_acc = tmp_path / "bad_acc.tsv"
    bad_acc.write_text("label\taccession\tnterm\tn_phospho\nr\tMISSING\t-Met\t0\n", encoding="utf-8")
    assert te.main(["--mzml", str(mzml), "--fasta", fa, "--forms", str(bad_acc),
                    "--out", str(out), "--summary", str(summ)]) == 1
    assert json.loads(capsys.readouterr().out)["error_code"] == "ACCESSION_NOT_IN_FASTA"

    assert te.main(["--mzml", str(mzml), "--fasta", fa, "--genes", "UNKNOWN",
                    "--out", str(out), "--summary", str(summ)]) == 1
    assert json.loads(capsys.readouterr().out)["error_code"] == "NO_TARGETS"

    dup_ref = tmp_path / "dup_ref.tsv"
    dup_ref.write_text("protein\tmass_most_abundant\tmodifications\ttarget_id\nA\t20000\tf\tdup\nB\t21000\tf\tdup\n")
    assert te.main(["--mzml", str(mzml), "--reference", str(dup_ref),
                    "--out", str(out), "--summary", str(summ)]) == 1
    assert json.loads(capsys.readouterr().out)["error_code"] == "TARGET_ID_DUPLICATE"


def test_targeted_eic_forms_and_nterm_bad_inputs_emit_json(tmp_path, capsys):
    fa = _write_fasta(tmp_path, [("P1", "GENA", SEQ)])
    mzml = _write_mzml(tmp_path / "ok.mzML")
    out, summ = tmp_path / "o.tsv", tmp_path / "s.tsv"

    valid_forms = tmp_path / "valid_forms.tsv"
    valid_forms.write_text("label\taccession\tnterm\tn_phospho\nx\tP1\t-Met\t0\n", encoding="utf-8")
    assert te.main(["--mzml", str(mzml), "--fasta", str(tmp_path / "missing.fasta"),
                    "--forms", str(valid_forms), "--out", str(out), "--summary", str(summ)]) == 1
    assert json.loads(capsys.readouterr().out)["error_code"] == "NO_TARGETS"

    no_acc = tmp_path / "no_acc.tsv"
    no_acc.write_text("label\tnterm\tx\t-Met\n", encoding="utf-8")
    assert te.main(["--mzml", str(mzml), "--fasta", fa, "--forms", str(no_acc),
                    "--out", str(out), "--summary", str(summ)]) == 1
    assert json.loads(capsys.readouterr().out)["error_code"] == "FORMS_INVALID"

    bad_ph = tmp_path / "bad_ph.tsv"
    bad_ph.write_text("label\taccession\tnterm\tn_phospho\nx\tP1\t-Met\tabc\n", encoding="utf-8")
    assert te.main(["--mzml", str(mzml), "--fasta", fa, "--forms", str(bad_ph),
                    "--out", str(out), "--summary", str(summ)]) == 1
    ph_err = json.loads(capsys.readouterr().out)
    assert ph_err["error_code"] == "FORMS_INVALID" and ph_err["field"] == "n_phospho"

    assert te.main(["--mzml", str(mzml), "--fasta", fa, "--genes", "GENA", "--nterm", "bogus",
                    "--out", str(out), "--summary", str(summ)]) == 1
    nt_err = json.loads(capsys.readouterr().out)
    assert nt_err["error_code"] == "FORMS_INVALID" and nt_err["field"] == "nterm"


def test_skill_card_documents_not_applicable_and_no_mixing():
    card = (SCRIPT.parents[1] / "SKILL.md").read_text(encoding="utf-8")
    when_sec = card.split("## 何时使用", 1)[1].split("## ", 1)[0]
    assert "不适用" in when_sec
    assert "特征匹配与靶向 EIC 的结果不要混比" in card
