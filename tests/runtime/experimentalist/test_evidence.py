"""Model-free evidence: paired comparison, precursor error, isotope errors, number checks."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist import context as C, evidence as E
from tests.helpers.state import make_job_store, state_db_file, seed_thread

SWEEP_THREAD = "t-sweep"

_HEAD = (
    "# proteoform_cutoff_type\tFDR\n"
    "Data file name\tPrsm ID\tPrecursor mass\tAdjusted precursor mass\tProtein accession\t"
    "First residue\tLast residue\tProteoform mass\t# Unexpected modifications\t"
    "Unexpected modifications\t# Variable PTMs\tProteoform-level Q-value\n"
)


def _tsv(path: Path, rows: list[tuple]) -> Path:
    body = "".join(
        f"d\t{i}\t{prec}\t{adj}\t{acc}\t1\t{last}\t{adj}\t{nmod}\t{mods}\t0\t{q}\n"
        for i, (acc, last, prec, adj, nmod, mods, q) in enumerate(rows)
    )
    path.write_text(_HEAD + body)
    return path


def test_mcnemar_counts_what_each_side_found_alone():
    ref = frozenset({"a", "b", "c", "d"})
    new = frozenset({"a", "b", "c", "e", "f", "g"})
    r = E.mcnemar(ref, new)
    assert (r["gained"], r["lost"], r["delta"]) == (3, 1, 2) and r["z"] == 1.0


def test_identity_separates_modified_forms_of_one_span(tmp_path):
    """On a histone the gain from a second shift slot is new modified forms of a
    span already identified; a span-only identity would count them as nothing."""
    t = _tsv(tmp_path / "x.tsv", [
        ("H3", 50, 5000.0, 5000.0, 0, "", 0.001),
        ("H3", 50, 5042.0, 5042.01, 1, "+42.0106:[4]", 0.001),
        ("DECOY_H3", 50, 5000.0, 5000.0, 0, "", 0.001),
        ("H4", 60, 6000.0, 6000.0, 0, "", 0.5),            # fails the 1% FDR
    ])
    keys = E.passing_keys(t)
    assert len(keys) == 2
    assert E.mcnemar(keys[:1], keys)["gained"] == 1


def test_a_reinterpreted_span_is_the_same_identification():
    """Measured on PXD017382: a tolerance change moved the N-terminal reading of
    one precursor from residue 80 to 82 at the same mass (26523 Da), and of
    another by one dalton after rounding. Neither is a loss plus a gain."""
    ref = (("XBY6", 26523.4), ("B8X9", 38161.6), ("Y8R9", 24821.0))
    new = (("XBY6", 26523.5), ("B8X9", 38160.9), ("W0E3", 19717.2))
    r = E.mcnemar(ref, new)
    assert (r["gained"], r["lost"]) == (1, 1)


def test_mass_error_is_estimated_from_unmodified_ids_and_isotope_corrected(tmp_path):
    rows = [(f"P{i}", 40, 10000.0 * (1 + 5e-6) + (1.00235 if i % 3 == 0 else 0.0), 10000.0,
             0, "", 0.001) for i in range(12)]
    rows.append(("M", 40, 10000.5, 10000.0, 1, "+0.5:[3]", 0.001))     # shift absorbs error
    ev = E.mass_error_evidence(_tsv(tmp_path / "m.tsv", rows), tolerance_ppm=10)
    assert ev["n"] == 12 and ev["median_ppm"] == pytest.approx(5.0, abs=0.05)
    assert ev["suggested_tolerance_ppm"] == 5                   # ceil(|5.0| + 3·0)


def test_errors_crowding_the_tolerance_suggest_widening(tmp_path):
    rows = [(f"P{i}", 40, 10000.0 * (1 + (9.5e-6 if i % 2 else -9.5e-6)), 10000.0, 0, "", 0.001)
            for i in range(10)]
    ev = E.mass_error_evidence(_tsv(tmp_path / "w.tsv", rows), tolerance_ppm=10)
    assert ev["suggested_tolerance_ppm"] == 15 and "truncating" in ev["note"]


def test_isotope_shift_share(tmp_path):
    t = _tsv(tmp_path / "i.tsv", [
        ("A", 10, 1000, 1000, 1, "-1.0021:[3-4]", 0.001),
        ("B", 10, 1000, 1000, 1, "+260.2203:[15-16]", 0.001),    # the "-16" is a range
        ("C", 10, 1000, 1000, 0, "", 0.001),
        ("D", 10, 1000, 1000, 1, "+2.0050:[1]", 0.001),
    ])
    assert E.isotope_error_fraction(t) == 0.5


def test_spearman():
    assert E.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert E.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert E.spearman([1, 2, 3], [1, 2, 3]) is None


def test_notes_may_quote_only_numbers_the_evidence_showed():
    shown = "t-1: CONFIRMED_GAIN — PFM 30 → 38 (+9/−1, z=2.53); tolerance 5 ppm"
    allowed = C.allowed_numbers(shown)
    assert C.unverifiable_numbers("gained 9, z=2.53, now 38", allowed) == []
    assert C.unverifiable_numbers("a 27% lift", allowed) == ["27"]
    assert C.unverifiable_numbers("changing 2 knobs", allowed) == []     # small counts


# ── start_run validates before it spawns ────────────────────────────────────
async def test_start_run_rejects_an_invalid_config_without_spawning(tmp_path, monkeypatch):
    from topdown_agent.runtime.experimentalist import agent_bridge as ab
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    spawned = []
    async def _no_spawn(**kw):
        spawned.append(kw)
        return 1
    monkeypatch.setattr(ab, "_spawn_runner", _no_spawn)
    # This process opened the state, so it holds the state directory: it is the backend.
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    try:
        sm = ab.SweepManager(store=ExperimentalistStore(js), db_path=state_db_file(tmp_path),
                             outputs_root=tmp_path / "out")
        goal = {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 1}}
        with pytest.raises(ValueError, match="not comparable"):
            await sm.start_run(dataset_path="/x_ms2.msalign", mzml_path="/x.mzML", mode="joint",
                               fasta_path="/f.fa", goal=goal, max_cpu_hours=1,
                               max_wall_clock_hours=1)
        with pytest.raises(ValueError, match="dataset_path"):
            await sm.start_run(fasta_path="/f.fa", goal=goal, max_cpu_hours=1,
                               max_wall_clock_hours=1, mode="toppic")
        assert spawned == []
    finally:
        await js.close()


async def test_a_runner_that_dies_before_registering_is_an_error(tmp_path, monkeypatch):
    """The UI used to toast "started" for a runner that had already exited."""
    from topdown_agent.runtime.experimentalist import agent_bridge as ab
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    async def fake_spawn(*, outputs_dir, config_path, config_yaml, log_path, cmd, cwd):
        outputs_dir.mkdir(parents=True, exist_ok=True)
        log_path.write_text("Traceback ...\nValueError: boom\n")
        proc = subprocess.Popen(["true"])
        proc.wait()
        (outputs_dir / "runner.pid").write_text(str(proc.pid))
        return proc.pid

    monkeypatch.setattr(ab, "_spawn_runner", fake_spawn)
    monkeypatch.setattr(ab, "REGISTER_WAIT_SECONDS", 0.3)
    # This process opened the state, so it holds the state directory: it is the backend.
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    try:
        sm = ab.SweepManager(store=ExperimentalistStore(js), db_path=state_db_file(tmp_path),
                             outputs_root=tmp_path / "out")
        goal = {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 1}}
        with pytest.raises(RuntimeError, match="ValueError: boom"):
            await sm.start_run(mzml_path="/x.mzML", fasta_path="/f.fa", goal=goal,
                               max_cpu_hours=1, max_wall_clock_hours=1)
    finally:
        await js.close()

