"""Regression tests for the 2026-09-19 audit of engine 3.

Each test names the audit item it holds down. The audit's reproductions are
used where they fit in a unit test.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist import evidence as E, scheduler, trials as T
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.search_space import effective_config, validate_fixed
from topdown_agent.runtime.experimentalist.splits import group_map, split_msalign
from topdown_agent.runtime.experimentalist.stages import execute as X
from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage, ToppicRunResult

from .test_joint_pipeline import (
    FakeTopfd, ScoringToppic, _feature, _flag, _joint_stage, _msalign, _prop,
)
from tests.helpers.state import make_job_store, seed_thread

SWEEP_THREAD = "t-sweep"


# ── #1 precursor groups: a multiplexed window must not straddle the halves ──
def _multi_msalign() -> str:
    feats = ["1795:292", "292:1795", "292", "-1", "7", "7:8", "9"]
    blocks = "".join(
        f"BEGIN IONS\nSPECTRUM_ID={i}\nPRECURSOR_FEATURE_ID={f}\n100.0 5 1\nEND IONS\n"
        for i, f in enumerate(feats))
    return "#TopFD 1.8.1\n" + blocks


def test_spectra_sharing_any_feature_form_one_group(tmp_path):
    src = tmp_path / "x_ms2.msalign"
    src.write_text(_multi_msalign())
    g = group_map(src)
    assert g["0"] == g["1"] == g["2"]           # 1795:292, 292:1795, 292
    assert g["4"] == g["5"] and g["5"] != g["6"]  # 7 and 7:8 share 7; 9 is alone
    assert g["3"] not in {g["0"], g["4"], g["6"]}  # -1 links nothing


def test_split_keeps_every_scan_of_a_precursor_on_one_side(tmp_path):
    src = tmp_path / "x_ms2.msalign"
    src.write_text(_multi_msalign())
    groups = group_map(src)
    for salt in (f"s{i}" for i in range(40)):
        r = split_msalign(src, tmp_path / f"split-{salt}", salt, groups)
        side = {sid: h for h in "AB"
                for sid in re.findall(r"SPECTRUM_ID=(\d+)", r.paths[h].read_text())}
        assert side["0"] == side["1"] == side["2"] and side["4"] == side["5"]


# ── #12 a split is published whole ──────────────────────────────────────────
def test_unmarked_or_stale_split_is_rebuilt(tmp_path):
    src = tmp_path / "x_ms2.msalign"
    src.write_text(_msalign(30))
    (tmp_path / "x_ms2.feature").write_text(_feature(30))
    out = tmp_path / "split"
    first = split_msalign(src, out, "salt-1")
    (out / "B" / "x_ms2.feature").unlink()          # a crash before B's feature table
    (out / "SPLIT.json").unlink()                   # … and before the marker
    again = split_msalign(src, out, "salt-1")
    assert (out / "B" / "x_ms2.feature").exists()
    assert again.paths["A"].read_text() == first.paths["A"].read_text()
    other = split_msalign(src, out, "salt-2")       # same place, other salt → rebuilt
    assert json.loads((out / "SPLIT.json").read_text())["salt"] == "salt-2"
    assert other.counts["A"] + other.counts["B"] == 30
    assert not list(tmp_path.glob("split.tmp-*"))


def test_a_silently_truncated_write_is_an_error(tmp_path, monkeypatch):
    """A full NAS quota truncates writes to 0 bytes while reporting success."""
    from topdown_agent.runtime.experimentalist import splits
    from topdown_agent.service import beneath_io

    real_write = beneath_io.write_bytes_atomic
    calls = 0

    def _truncated_write(root, rel, _data, **kwargs):
        nonlocal calls
        calls += 1
        real_write(root, rel, b"", **kwargs)

    monkeypatch.setattr(beneath_io, "write_bytes_atomic", _truncated_write)
    with pytest.raises(OSError, match="empty file"):
        splits._write_checked(tmp_path / "x", "data")
    assert calls == 1


# ── #2 TopFD output is published only when it checks out ───────────────────
class BrokenTopfd(FakeTopfd):
    def __init__(self, how: str, n: int = 20):
        super().__init__(n)
        self.how = how

    def run(self, cmd, cwd, timeout):
        self.calls.append(list(cmd))
        stem = Path(cmd[-1]).stem
        cwd = Path(cwd)
        if self.how == "ms1_only":
            (cwd / f"{stem}_ms1.msalign").write_text(_msalign(self.n))
            return ToppicRunResult(returncode=0)
        (cwd / f"{stem}_ms2.msalign").write_text(
            _msalign(self.n).replace("#Number of MS/MS scans:\t%d" % self.n,
                                     "#Number of MS/MS scans:\t%d" % (self.n + 5))
            if self.how == "short" else _msalign(self.n))
        (cwd / f"{stem}_ms2.feature").write_text(_feature(self.n))
        return ToppicRunResult(returncode=1 if self.how == "crash" else 0)


@pytest.mark.parametrize("how", ["crash", "ms1_only", "short"])
async def test_unusable_topfd_output_fails_and_leaves_no_artifact(tmp_path, how):
    """No cache entry is published; what the run wrote stays in its scratch
    directory for diagnosis, and a retry does not read it as an artifact."""
    topfd = BrokenTopfd(how)
    stage = _joint_stage(tmp_path, ScoringToppic(lambda c, n, cwd: 5), topfd)
    st = RunState(run_id="r", cycle_id=1)
    with pytest.raises(RuntimeError, match="all toppic proposals failed"):
        await stage.run(st, StageOutput(proposals=[_prop("a", {})]))
    assert T.Ledger(st.trials).all()[0].status == "failed"
    art = tmp_path / "run" / "artifacts" / "topfd"
    assert not list(art.glob("*/DONE.json")) and len(list(art.glob("*.tmp-*"))) == 1
    with pytest.raises(RuntimeError, match="all toppic proposals failed"):
        await stage.run(RunState(run_id="r", cycle_id=2), StageOutput(proposals=[_prop("b", {})]))
    assert len(topfd.calls) == 2, "the kept scratch is not served as a cache hit"


async def test_a_replaced_mzml_is_not_served_from_cache(tmp_path):
    topfd = FakeTopfd()
    toppic = ScoringToppic(lambda c, n, cwd: 5)
    st = RunState(run_id="r", cycle_id=1)
    await _joint_stage(tmp_path, toppic, topfd).run(st, StageOutput(proposals=[_prop("a", {})]))
    resumed = _joint_stage(tmp_path, toppic, topfd)
    (tmp_path / "sample.mzML").write_text("<mzML>another acquisition</mzML>")
    await resumed.run(st, StageOutput(proposals=[_prop("b", {})]))
    assert len(topfd.calls) == 2


async def test_a_cached_artifact_that_no_longer_matches_its_marker_is_recomputed(tmp_path):
    topfd = FakeTopfd()
    toppic = ScoringToppic(lambda c, n, cwd: 5)
    st = RunState(run_id="r", cycle_id=1)
    await _joint_stage(tmp_path, toppic, topfd).run(st, StageOutput(proposals=[_prop("a", {})]))
    msalign = next((tmp_path / "run" / "artifacts" / "topfd").glob("*/sample_ms2.msalign"))
    msalign.write_text(_msalign(3))                 # a partial overwrite
    await _joint_stage(tmp_path, toppic, topfd).run(st, StageOutput(proposals=[_prop("b", {})]))
    assert len(topfd.calls) == 2


# ── #3 confirmation runs: the score and the pairing read the whole input ────
async def test_confirmation_runs_keep_the_whole_input_score_and_table(tmp_path):
    toppic = ScoringToppic(lambda cmd, n, cwd: n)    # count = spectra searched
    stage = _joint_stage(tmp_path, toppic, FakeTopfd(n=60), validation="holdout",
                         split_salt="s", confirmation_runs=3, confirmation_subsample=0.5)
    st = RunState(run_id="r", cycle_id=0)
    await stage.bootstrap(st)
    base = T.Ledger(st.trials).get(st.baseline_id)
    n_a = sum(1 for _ in re.finditer("BEGIN IONS", next(
        (tmp_path / "run" / "artifacts" / "topfd").glob("*/split/A/sample_ms2.msalign")).read_text()))
    assert base.pfm == n_a                           # not the mean of the subsamples
    assert base.result_tsv and Path(base.result_tsv).parent == Path(base.work_dir)
    reps = [cwd.name for _c, cwd in toppic.calls if cwd.name.startswith("rep_")]
    assert reps == ["rep_01", "rep_02"]              # the band's searches, subsamples only
    st.cycle_id = 1
    await stage.run(st, StageOutput(proposals=[_prop("p", {"toppic": {"num_shift": 2}})]))
    await stage.finalize(st)
    final = T.Ledger(st.trials).all()[-1]
    assert final.role in ("final",) and final.pfm == 60
    final_calls = [c for c, cwd in toppic.calls if "final" in cwd.parts]
    assert len(final_calls) == 1, "the full-data search runs once, whatever confirmation_runs is"


# ── #4 the ledger records what actually ran ─────────────────────────────────
def test_a_ptm_strategy_resolves_num_shift_before_it_is_recorded():
    eff = effective_config({"toppic": {"num_shift": 2, "ptm_strategy": "histone_var_only"}})
    assert eff["toppic"]["num_shift"] == 0
    with pytest.raises(ValueError, match="pins num_shift"):
        effective_config({"toppic": {"num_shift": 2, "ptm_strategy": "histone_var_only"}},
                         {"toppic": {"num_shift": 2}})
    with pytest.raises(ValueError, match="invalid PTM strategy"):
        effective_config({"toppic": {"ptm_strategy": "nonsense_var_only"}})


def test_fixed_params_are_validated_against_the_tool():
    assert validate_fixed({"toppic": {"num_shift": "2"}}, ("toppic",)) == {"toppic": {"num_shift": 2}}
    for bad in ({"toppic": {"bogus": 1}}, {"topfd": {"max_charge": 30}}, {"toppic": {"decoy": False}}):
        with pytest.raises(ValueError):
            validate_fixed(bad, ("toppic",))


async def test_trial_config_is_the_effective_one_and_conflicts_fail(tmp_path):
    toppic = ScoringToppic(lambda cmd, n, cwd: 10)
    stage = _joint_stage(tmp_path, toppic, FakeTopfd())
    st = RunState(run_id="r", cycle_id=1)
    await stage.run(st, StageOutput(proposals=[
        _prop("a", {"toppic": {"num_shift": 2, "ptm_strategy": "histone_var_only"}})]))
    t = T.Ledger(st.trials).all()[0]
    assert t.config["toppic"]["num_shift"] == 0
    assert _flag(toppic.calls[-1][0], "--num-shift", "?") == "0"

    (tmp_path / "p").mkdir()
    pinned = _joint_stage(tmp_path / "p", ScoringToppic(lambda c, n, cwd: 10), FakeTopfd(),
                          fixed_params={"toppic": {"num_shift": 2}})
    st2 = RunState(run_id="r2", cycle_id=1)
    with pytest.raises(RuntimeError):
        await pinned.run(st2, StageOutput(proposals=[
            _prop("b", {"toppic": {"ptm_strategy": "histone_var_only"}})]))
    assert "pins num_shift" in T.Ledger(st2.trials).all()[0].note


# ── #6/#14 selection: exact p, missing evidence, suspect gains ─────────────
def _tsv(path: Path, accs: list[str], iso_shift: int = 0) -> str:
    head = ("Data file name\tProtein accession\tProteoform\tProteoform mass\tE-value\t"
            "Spectrum-level Q-value\tProteoform-level Q-value\n")
    rows = "".join(f"d\t{a}\tPF\t{1000.0 + i * 10}\t0.001\t0.005\t0.005\n" for i, a in enumerate(accs))
    path.write_text(head + rows)
    return str(path)


def _state_with(tmp_path, inc_accs, new_accs, *, topfd_change=False, iso=(None, None)):
    st = RunState(run_id="r", cycle_id=1)
    led = T.Ledger(st.trials)
    inc = T.Trial(trial_id="inc", cycle_id=0, config={"toppic": {}}, split="A",
                  pfm=float(len(inc_accs)), result_tsv=_tsv(tmp_path / "inc.tsv", inc_accs))
    new = T.Trial(trial_id="new", cycle_id=1,
                  config={"toppic": {}, "topfd": {"ecscore_cutoff": 0.0}} if topfd_change
                  else {"toppic": {"num_shift": 2}},
                  split="A", pfm=float(len(new_accs)),
                  result_tsv=_tsv(tmp_path / "new.tsv", new_accs))
    if iso[0] is not None:
        inc.diagnostics["isotope_error_fraction"] = iso[0]
        new.diagnostics["isotope_error_fraction"] = iso[1]
    led.add(inc)
    st.incumbent_id = "inc"
    return st, new


def test_one_extra_identification_does_not_replace_the_incumbent(tmp_path):
    stage = ExecuteStage()
    common = [f"C{i}" for i in range(20)]
    st, new = _state_with(tmp_path, common, common + ["G1"])            # +1/−0, p = 0.5
    assert not stage._replaces_incumbent(st, new)
    st, new = _state_with(tmp_path, common, common + ["G1", "G2"])      # +2/−0, p = 0.25
    assert stage._replaces_incumbent(st, new)


def test_no_result_table_means_no_replacement(tmp_path):
    stage = ExecuteStage()
    st, new = _state_with(tmp_path, ["C"], ["C", "G1", "G2", "G3"])
    new.result_tsv = ""
    assert not stage._replaces_incumbent(st, new)


def test_a_suspect_topfd_gain_never_becomes_the_incumbent(tmp_path):
    stage = ExecuteStage()
    st, new = _state_with(tmp_path, ["C"], ["C"] + [f"G{i}" for i in range(9)],
                          topfd_change=True, iso=(0.0, 0.2))
    assert not stage._replaces_incumbent(st, new)
    assert "suspect" in new.note


# ── #7 the held-out gate is an exact test, not a positive count ────────────
async def test_an_unresolved_heldout_gain_keeps_the_defaults(tmp_path):
    def score(cmd, n, cwd):
        tol = _flag(cmd, "--mass-error-tolerance", "10")
        held_out = "verify" in cwd.parts or "final" in cwd.parts
        return 20 + ((1 if held_out else 6) if tol == "5" else 0)

    stage = _joint_stage(tmp_path, ScoringToppic(score), FakeTopfd(n=60),
                         validation="holdout", split_salt="s")
    st = RunState(run_id="r", cycle_id=0)
    await stage.bootstrap(st)
    st.cycle_id = 1
    await stage.run(st, StageOutput(proposals=[_prop("p", {"toppic": {"mass_error_tolerance": 5}})]))
    assert st.best_config["toppic"] == {"mass_error_tolerance": 5}
    d = await stage.finalize(st)
    assert d["incumbent_heldout"] == d["baseline_heldout"] + 1
    assert d["decision"] == "default" and "not resolved" in d["reason"]
    assert d["heldout_paired"]["p_gain"] == 0.5


# ── #9 untried axes are not capped before screening ────────────────────────
def test_every_untried_axis_reaches_screening():
    from topdown_agent.runtime.experimentalist.stages.acquire import classic_candidates
    from topdown_agent.runtime.experimentalist.stages.llm._ctx import SweepContext
    st = RunState(run_id="r", cycle_id=1)
    led = T.Ledger(st.trials)
    led.add(T.Trial(trial_id="b", cycle_id=0, config={"toppic": {"num_shift": 0}}, split="A", pfm=10))
    st.baseline_id = st.incumbent_id = "b"
    ctx = SweepContext(fixed_params={"toppic": {"num_shift": 0}})
    axes = [c for c in classic_candidates(st, ctx, "toppic", led.get("b")) if c.kind == "untried_axis"]
    assert len(axes) > 3
    assert any(c.knob == "toppic.fixed_mod" for c in axes)


# ── #10 an improvement restarts every other block's fruitless count ────────
def test_improvement_resets_the_fruitless_count_of_live_blocks():
    st = RunState(run_id="r", cycle_id=0)
    tools = ("topfd", "toppic")
    scheduler.current_block(st, tools)
    st.scheduler["fruitless"]["toppic"] = 1
    st.scheduler["block"] = "topfd"
    scheduler.record_cycle(st, tools, "topfd", improved=True)
    assert st.scheduler["fruitless"]["toppic"] == 0


# ── #11 a resumed run must be the same experiment ──────────────────────────
async def test_resume_with_another_fasta_is_refused(tmp_path):
    stage = _joint_stage(tmp_path, ScoringToppic(lambda c, n, cwd: 20), FakeTopfd(n=40),
                         validation="holdout", split_salt="s")
    st = RunState(run_id="r", cycle_id=0)
    await stage.bootstrap(st)
    again = _joint_stage(tmp_path, ScoringToppic(lambda c, n, cwd: 20), FakeTopfd(n=40),
                         validation="holdout", split_salt="s")
    await again.bootstrap(st)                        # same experiment: fine
    changed = _joint_stage(tmp_path, ScoringToppic(lambda c, n, cwd: 20), FakeTopfd(n=40),
                           validation="holdout", split_salt="s")
    (tmp_path / "db.fasta").write_text(">q\nMKKK\n")
    with pytest.raises(RuntimeError, match="resume refused: .*fasta"):
        await changed.bootstrap(st)


# ── #15 the API forwards every field and rejects unknown ones ──────────────
def test_start_body_forbids_unknown_fields_and_carries_the_new_ones():
    from pydantic import ValidationError
    from topdown_agent.api.sweeps import StartSweepBody
    body = StartSweepBody(fasta_path="/f.fa", goal_value=1, mzml_path="/x.mzML",
                          proposer="classic", split_salt="exp-1",
                          fixed_params={"toppic": {"num_shift": 2}})
    assert body.proposer == "classic" and body.split_salt == "exp-1"
    with pytest.raises(ValidationError):
        StartSweepBody(fasta_path="/f.fa", goal_value=1, propser="classic")


def test_bridge_yaml_carries_proposer_and_salt():
    import yaml
    from topdown_agent.runtime.experimentalist.agent_bridge import _build_config_yaml
    from topdown_agent.runtime.experimentalist.config import RunConfig
    text = _build_config_yaml(
        run_id="r", fasta_path="/f.fa", feature_path=None,
        goal={"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 1}},
        max_cpu_hours=1, max_wall_clock_hours=1, max_disk_gb=1, aggregate="median",
        mzml_path="/x.mzML", proposer="classic", split_salt="exp-1")
    cfg = RunConfig.from_dict(yaml.safe_load(text))
    assert cfg.proposer == "classic" and cfg.split_salt == "exp-1"


# ── #5 results.json reports the adopted configuration on all spectra ───────
async def test_results_headline_is_the_final_full_search(tmp_path):
    from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
    from topdown_agent.runtime.experimentalist.config import RunConfig
    from topdown_agent.runtime.experimentalist.controller import RunController, StubStage
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    from .test_joint_pipeline import _BASE
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    cfg = RunConfig.from_dict({"thread_id": SWEEP_THREAD, **_BASE, "run_id": "r-final", "mode": "joint",
                               "mzml_path": str(tmp_path / "sample.mzML")})
    stage = _joint_stage(tmp_path, ScoringToppic(lambda c, n, cwd: 5), FakeTopfd(n=40),
                         validation="holdout", depth_gate=10)
    stubs = [StubStage(name=n) for n in ("gap", "hypothesize", "design", "acquire")]
    ctl = RunController(cfg, ExperimentalistStore(js), CheckpointManager(tmp_path / "out"),
                        [*stubs, stage, StubStage(name="reflect")], output_dir=tmp_path / "out")
    await ctl.create()
    await ctl.start(max_cycles=1)
    results = json.loads((tmp_path / "out" / "results.json").read_text())
    assert results["final"]["split"] == "full" and results["final"]["pfm"] == 5
    assert results["final"]["decision"] == "default"
    await js.close()


async def test_operator_skip_html_is_not_passed_twice(tmp_path):
    """TOPPIC_EXTRA_ARGS=--skip-html-folder must not duplicate the executor's
    own flag (toppic rejects a repeated option), and it reaches the final run."""
    toppic = ScoringToppic(lambda c, n, cwd: 5)
    stage = _joint_stage(tmp_path, toppic, FakeTopfd(n=40), validation="holdout",
                         split_salt="s", extra_args=("--skip-html-folder", "--thread-number", "2"))
    st = RunState(run_id="r", cycle_id=0)
    await stage.bootstrap(st)
    await stage.finalize(st)
    for cmd, _cwd in toppic.calls:
        assert cmd.count("--skip-html-folder") == 1, cmd


def test_topfd_output_check_tolerates_one_dropped_scan(tmp_path):
    """Real TopFD 1.8.1 output of PXD002768 F36: 394 blocks, header 395 scans."""
    from topdown_agent.runtime.experimentalist.stages.execute import _topfd_output_problem
    m = tmp_path / "x_ms2.msalign"
    (tmp_path / "x_ms2.feature").write_text(_feature(394))
    m.write_text(_msalign(394).replace("scans:\t394", "scans:\t395"))
    assert _topfd_output_problem(0, m) == ""
    m.write_text(_msalign(300).replace("scans:\t300", "scans:\t395"))
    assert "header counts 395" in _topfd_output_problem(0, m)
    m.write_text(_msalign(396).replace("scans:\t396", "scans:\t395"))
    assert "header counts 395" in _topfd_output_problem(0, m)


@pytest.mark.skipif(not Path("/opt/toppic-suite/bin/topfd").exists(), reason="TopFD binary not installed")
def test_every_topfd_flag_is_accepted_by_the_binary(tmp_path):
    """Contract test against TopFD itself: every tunable knob's flag must parse.

    `--help` is not evidence — TopFD 1.8.1 lists `--disable-frag-num-filtering`
    there and rejects it on the command line. A missing input file fails after
    option parsing, so "unrecognised option" singles out a flag the parser lacks.
    """
    import os
    import subprocess
    from topdown_agent.runtime.experimentalist import knobs
    from topdown_agent.runtime.experimentalist.stages.execute import _build_topfd_args
    env = {**os.environ, "LD_LIBRARY_PATH": "/opt/toppic-suite/lib/toppic"}
    for k in knobs.tunable("topfd"):
        value = True if k.type == "bool" else k.ladder[-1]
        args = _build_topfd_args({k.param: value})
        out = subprocess.run(["/opt/toppic-suite/bin/topfd", *args, str(tmp_path / "none.mzML")],
                             capture_output=True, text=True, env=env, timeout=60)
        assert "unrecognised option" not in out.stdout + out.stderr, (k.param, args)


# ── balanced halves (campaign v1 defect: 269/31 on a multiplexed run) ───────
def test_halves_are_balanced_even_with_one_huge_precursor_group():
    """A run whose features chain into a few components must still split evenly.

    PXD060160 SW480_S1_F4_R1: 300 spectra, 51 groups, largest 131. Hashing each
    group on its own gave 269/31 and left nothing to verify on.
    """
    from topdown_agent.runtime.experimentalist.splits import assign_halves, half_of
    groups = {}
    for i in range(131):
        groups[f"s{i}"] = "G-big"
    sid = 131
    for g, n in enumerate([60, 40, 20, 15, 10, 8, 6, 5, 3, 2]):
        for _ in range(n):
            groups[f"s{sid}"] = f"G{g}"
            sid += 1
    for salt in (f"salt-{i}" for i in range(20)):
        halves = assign_halves(groups, salt)
        a = sum(1 for s, g in groups.items() if halves[g] == "A")
        b = len(groups) - a
        assert min(a, b) / max(a, b) >= 0.6, (salt, a, b)
        # no group is ever split across halves
        for g in set(groups.values()):
            assert len({halves[g]}) == 1
    # a single group still falls back to the hash, and both halves are reachable
    assert {half_of("G-big", f"s{i}") for i in range(40)} == {"A", "B"}


def test_balanced_split_writes_even_halves(tmp_path):
    src = tmp_path / "x_ms2.msalign"
    blocks = "".join(
        f"BEGIN IONS\nSPECTRUM_ID={i}\nPRECURSOR_FEATURE_ID={'7' if i < 60 else i}\n100.0 5 1\nEND IONS\n"
        for i in range(100))
    src.write_text("#TopFD 1.8.1\n" + blocks)
    r = split_msalign(src, tmp_path / "s", "salt", group_map(src))
    assert min(r.counts.values()) >= 35, r.counts      # 60 of 100 spectra share one feature
    assert sum(r.counts.values()) == 100


def test_a_rewritten_result_table_is_not_served_from_the_cache_when_its_mtime_is_unchanged(tmp_path):
    """The cache key was (path, mtime): two writes within one filesystem
    timestamp tick (coarse on overlay/NFS, hit when a test or a quick rerun
    rewrites the same path) returned the first content for the second."""
    import os
    from topdown_agent.runtime.experimentalist import evidence as E
    path = tmp_path / "r.tsv"
    _tsv(path, ["A", "B"])
    first = path.stat()
    assert len(E.passing_keys(path)) == 2
    _tsv(path, ["A", "B", "C"])
    os.utime(path, ns=(first.st_atime_ns, first.st_mtime_ns))   # the same tick
    assert len(E.passing_keys(path)) == 3
