"""Engine 3: sweep modes, the TopFD → TopPIC pipeline, the ledger and holdout.

The invariants held here are the ones the joint mode used to break: TopFD knobs
that could be proposed but never ran, a best configuration that lost its TopFD
half, a baseline nobody could start from an mzML alone, and a reported maximum
that was never checked on spectra the selection had not seen.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.experimentalist import knobs, scheduler
from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.search_space import SearchSpace
from topdown_agent.runtime.experimentalist.splits import split_msalign
from topdown_agent.runtime.experimentalist.stages.execute import (
    ExecuteStage,
    ToppicRunResult,
    _build_topfd_args,
    flat_params,
)

SWEEP_THREAD = "t-sweep"

_TSV_HEAD = (
    "# proteoform_cutoff_type\tFDR\n# proteoform_cutoff_value\t0.01\n"
    "Data file name\tProtein accession\tProteoform\tE-value\t"
    "Spectrum-level Q-value\tProteoform-level Q-value\n"
)


def _msalign(n: int, prefix: str = "") -> str:
    head = "#TopFD 1.8.1\n#Number of MS/MS scans:\t%d\n\n" % n
    blocks = "".join(
        f"BEGIN IONS\nSPECTRUM_ID={i}\nSCANS={i + 10}\nPRECURSOR_MASS=1000\n"
        f"100.{i} 5 1 0.9\n200.{i} 6 1 0.9\nEND IONS\n\n" for i in range(n)
    )
    return prefix + head + blocks


def _feature(n: int) -> str:
    head = "File_name\tFraction_ID\tSpectrum_ID\tScans\tFraction_feature_score\n"
    return head + "".join(f"x.mzML\t0\t{i}\t{i + 10}\t0.9\n" for i in range(n))


class FakeTopfd:
    """Writes a real-shaped msalign + feature; spectrum count depends on S/N."""

    def __init__(self, n: int = 40):
        self.calls: list[list[str]] = []
        self.n = n

    def run(self, cmd, cwd, timeout):
        self.calls.append(list(cmd))
        stem = Path(cmd[-1]).stem
        (Path(cwd) / f"{stem}_ms2.msalign").write_text(_msalign(self.n))
        (Path(cwd) / f"{stem}_ms2.feature").write_text(_feature(self.n))
        return ToppicRunResult(returncode=0)


class ScoringToppic:
    """Scores a configuration by a caller-supplied function of (argv, n_spectra, cwd)."""

    def __init__(self, score):
        self.calls: list[tuple[list[str], Path]] = []
        self.score = score

    def run(self, cmd, cwd, timeout):
        self.calls.append((list(cmd), Path(cwd)))
        msalign = Path(cwd) / cmd[-1]
        n_spec = msalign.read_text().count("BEGIN IONS") if msalign.exists() else 0
        n = int(self.score(cmd, n_spec, Path(cwd)))
        body = "".join(f"d\tACC{i}\tPF\t0.001\t0.005\t0.005\n" for i in range(n))
        (Path(cwd) / f"{msalign.stem}_toppic_proteoform.tsv").write_text(_TSV_HEAD + body)
        return ToppicRunResult(returncode=0)


def _flag(cmd: list[str], flag: str, default: str) -> str:
    return cmd[cmd.index(flag) + 1] if flag in cmd else default


# ── knobs ────────────────────────────────────────────────────────────────────
def test_topfd_defaults_are_the_binary_defaults():
    """`topfd --help` of TopFD 1.8.1. A default that differs from the binary's
    makes the baseline something the binary never ran."""
    expected = {
        "ms_one_sn_ratio": 3.0, "ms_two_sn_ratio": 1.0, "max_charge": 30,
        "max_mass": 50000.0, "mz_error": 0.02, "precursor_window": 3.0,
        "ecscore_cutoff": 0.1, "env_cnn_cutoff": 0.0, "min_scan_number": 1,
        "split_intensity_ratio": 2.5,
    }
    for param, value in expected.items():
        assert knobs.get("topfd", param).default == value, param


def test_every_tunable_topfd_knob_is_executable_and_has_a_heuristic():
    for k in knobs.tunable("topfd"):
        assert knobs.executable(k.param, "topfd"), k.param
        assert k.heuristic.strip(), k.param
        assert k.flag and k.flag.startswith("-"), k.param


def test_knob_names_are_scoped_by_tool():
    """Both tools have threads/activation; the toppic lookup is unchanged."""
    assert knobs.get("toppic", "threads").tool == "toppic"
    assert knobs.get("topfd", "threads").tool == "topfd"
    assert knobs.KNOB_BY_NAME["activation"].tool == "toppic"


def test_topfd_args_use_registry_flags():
    args = _build_topfd_args({"ms_one_sn_ratio": 1.5, "max_charge": 40.0,
                              "use_msdeconv": True, "bogus": 1})
    assert args == ["--ms-one-sn-ratio", "1.5", "--max-charge", "40", "--msdeconv"]


# ── search space ─────────────────────────────────────────────────────────────
def test_joint_space_offers_both_tools_and_hides_pinned_knobs():
    ss = SearchSpace(("topfd", "toppic"), fixed={"toppic": {"num_shift": 2}})
    keys = {k.key for k in ss.tunable_knobs()}
    assert "topfd.ms_one_sn_ratio" in keys and "toppic.mass_error_tolerance" in keys
    assert "toppic.num_shift" not in keys
    assert {k.tool for k in ss.tunable_knobs(("topfd",))} == {"topfd"}


def test_validate_changes_reports_every_drop():
    ss = SearchSpace(("topfd", "toppic"))
    out, dropped = ss.validate_changes({
        "topfd.ms_one_sn_ratio": 99,            # clamped to max
        "toppic.num_shift": 2,                  # outside the block below
        "toppic.decoy": False,                  # infra
        "topfd.min_scan_number": 7,             # not in choices after clamp? clamps to 3
        "toppic.proteoform_type": "COMPLETE,BOGUS",
        "nonsense": 1,
    }, tools=("topfd",))
    assert out == {"topfd": {"ms_one_sn_ratio": 10.0, "min_scan_number": 3}}
    joined = " ".join(dropped)
    for key in ("toppic.num_shift", "toppic.decoy", "nonsense"):
        assert key in joined
    out2, dropped2 = ss.validate_changes({"toppic.proteoform_type": "complete,prefix"})
    assert out2 == {"toppic": {"proteoform_type": "COMPLETE,PREFIX"}} and not dropped2


def test_bare_names_resolve_only_when_unambiguous():
    ss = SearchSpace(("topfd", "toppic"))
    assert ss.resolve("ecscore_cutoff") == ("topfd", "ecscore_cutoff")
    assert ss.resolve("num_shift") == ("toppic", "num_shift")
    assert SearchSpace(("toppic",)).resolve("ecscore_cutoff") is None


# ── ledger ───────────────────────────────────────────────────────────────────
def test_normalize_treats_defaults_as_unset():
    a = {"toppic": {"num_shift": 1, "mass_error_tolerance": 10.0, "ptm_strategy": "unknown_only"}}
    assert T.config_fingerprint(T.normalize(a)) == T.config_fingerprint(T.normalize({}))
    b = {"topfd": {"ms_one_sn_ratio": 3}, "toppic": {"mass_error_tolerance": 5}}
    assert T.diff(b, a) == [("toppic", "mass_error_tolerance", "10 (default)", 5)]


def _paired(ref, gained, lost):
    from topdown_agent.runtime.experimentalist import evidence as E
    a = {(f"P{i}", 1000.0 + i) for i in range(lost)} | {("C", 1.0)}
    b = {(f"Q{i}", 2000.0 + i) for i in range(gained)} | {("C", 1.0)}
    return {"ref": ref, **E.mcnemar(a, b)}


def test_paired_effects_attribute_only_single_knob_differences():
    rows: list[dict] = []
    led = T.Ledger(rows)
    def add(cfg, pfm, i, paired=None):
        led.add(T.Trial(trial_id=f"t{i}", cycle_id=i, config=cfg, split="A", pfm=pfm,
                        paired=paired or {}))
    add({"toppic": {}}, 20, 0)
    add({"toppic": {"num_shift": 2}}, 28, 1, _paired("t0", 8, 0))
    add({"toppic": {"mass_error_tolerance": 5}}, 25, 2, _paired("t0", 5, 0))
    add({"toppic": {"mass_error_tolerance": 5, "num_shift": 2}}, 17, 3, _paired("t2", 0, 8))
    add({"toppic": {"num_shift": 2, "approximate_spectra": True}, "topfd": {"ecscore_cutoff": 0}}, 99, 4)
    eff = {e["knob"]: e for e in T.paired_effects(led)}
    assert set(eff) == {"toppic.num_shift", "toppic.mass_error_tolerance"}
    deltas = sorted(o["delta"] for o in eff["toppic.num_shift"]["observations"])
    assert deltas == [-8, 8]
    # the same change 1 → 2, resolved up on one background and down on another
    assert eff["toppic.num_shift"]["interaction"] is True
    assert "interaction" in T.render_effects(list(eff.values()))


def test_non_monotone_curve_on_one_background_is_not_an_interaction():
    """Audit #13: tolerance 10→100, 5→110, 15→105 on one background is a curve."""
    led = T.Ledger([])
    led.add(T.Trial(trial_id="b", cycle_id=0, config={"toppic": {}}, split="A", pfm=100))
    for i, (tol, pfm, g, l) in enumerate([(5, 110, 10, 0), (15, 105, 5, 0)], 1):
        led.add(T.Trial(trial_id=f"t{i}", cycle_id=i, config={"toppic": {"mass_error_tolerance": tol}},
                        split="A", pfm=pfm, paired=_paired("b", g, l)))
    eff = {e["knob"]: e for e in T.paired_effects(led)}
    assert eff["toppic.mass_error_tolerance"]["interaction"] is False


def test_unresolved_opposite_signs_are_not_an_interaction():
    led = T.Ledger([])
    led.add(T.Trial(trial_id="t0", cycle_id=0, config={"toppic": {}}, split="A", pfm=20))
    led.add(T.Trial(trial_id="t1", cycle_id=1, config={"toppic": {"num_shift": 2}}, split="A",
                    pfm=21, paired=_paired("t0", 1, 0)))
    led.add(T.Trial(trial_id="t2", cycle_id=2, config={"toppic": {"mass_error_tolerance": 5}},
                    split="A", pfm=25, paired=_paired("t0", 5, 0)))
    led.add(T.Trial(trial_id="t3", cycle_id=3, config={"toppic": {"mass_error_tolerance": 5, "num_shift": 2}},
                    split="A", pfm=23, paired=_paired("t2", 0, 2)))
    eff = {e["knob"]: e for e in T.paired_effects(led)}
    assert eff["toppic.num_shift"]["interaction"] is False


def test_best_breaks_ties_toward_fewer_changes():
    led = T.Ledger([])
    led.add(T.Trial(trial_id="a", cycle_id=2, config={"toppic": {"num_shift": 2}}, split="A", pfm=30))
    led.add(T.Trial(trial_id="b", cycle_id=3, config={"toppic": {}}, split="A", pfm=30))
    assert led.best("A").trial_id == "b"


# ── splits ───────────────────────────────────────────────────────────────────
def test_split_is_deterministic_complementary_and_splits_features(tmp_path):
    src = tmp_path / "x_ms2.msalign"
    src.write_text(_msalign(60))
    (tmp_path / "x_ms2.feature").write_text(_feature(60))
    r1 = split_msalign(src, tmp_path / "s1", salt="run-1")
    r2 = split_msalign(src, tmp_path / "s2", salt="run-1")
    assert r1.paths["A"].read_text() == r2.paths["A"].read_text()
    ids = {h: set(re.findall(r"SPECTRUM_ID=(\d+)", r1.paths[h].read_text())) for h in "AB"}
    assert not ids["A"] & ids["B"] and len(ids["A"] | ids["B"]) == 60
    assert r1.paths["A"].read_text().startswith("#TopFD 1.8.1")
    for h in "AB":
        rows = (r1.paths[h].parent / "x_ms2.feature").read_text().splitlines()[1:]
        assert {r.split("\t")[2] for r in rows} == ids[h]


# ── scheduler ────────────────────────────────────────────────────────────────
def test_joint_schedule_starts_downstream_and_converges():
    st = RunState(run_id="r", cycle_id=0)
    tools = ("topfd", "toppic")
    assert scheduler.current_block(st, tools) == "toppic"
    seen = []
    for c in range(1, 30):
        st.cycle_id = c
        b = scheduler.current_block(st, tools)
        if b is None:
            break
        seen.append(b)
        scheduler.record_cycle(st, tools, b, improved=(c == 1))
    assert seen[:2] == ["toppic", "toppic"]
    assert "topfd" in seen
    assert scheduler.converged(st)


def test_improvement_revives_the_other_block():
    st = RunState(run_id="r", cycle_id=0)
    tools = ("topfd", "toppic")
    scheduler.current_block(st, tools)
    st.scheduler["exhausted"] = ["toppic"]
    st.scheduler["block"] = "topfd"
    scheduler.record_cycle(st, tools, "topfd", improved=True)
    assert "toppic" not in st.scheduler["exhausted"]


# ── config ───────────────────────────────────────────────────────────────────
_BASE = {"fasta_path": "/f.fa",
         "goal": {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 1}},
         "budget": {"max_cpu_hours": 1, "max_wall_clock_hours": 1, "max_disk_gb": 1}}


def test_mode_inference_keeps_legacy_configs_toppic():
    cfg = RunConfig.from_dict({"thread_id": SWEEP_THREAD, **_BASE, "dataset_path": "/x_ms2.msalign",
                               "mzml_path": "/x.mzML"})
    assert cfg.mode == "toppic" and cfg.tuned_tools == ("toppic",)
    assert RunConfig.from_dict({"thread_id": SWEEP_THREAD, **_BASE, "mzml_path": "/x.mzML"}).mode == "joint"


def test_mzml_only_joint_config_parses():
    """The UI promised 'mzML + FASTA only'; the parser used to demand dataset_path."""
    cfg = RunConfig.from_dict({"thread_id": SWEEP_THREAD, **_BASE, "mode": "joint", "mzml_path": "/x.mzML"})
    assert cfg.dataset_path is None and cfg.pipeline_tools == ("topfd", "toppic")
    assert cfg.validation == "holdout" and cfg.effective_depth_gate == 10


@pytest.mark.parametrize("extra, match", [
    ({"mode": "toppic"}, "dataset_path"),
    ({"mode": "topfd"}, "mzml_path"),
    ({"mode": "joint", "mzml_path": "/x.mzML", "dataset_path": "/x.msalign"}, "not comparable"),
    ({"mode": "topfd", "mzml_path": "/x.mzML", "fixed_params": {"flashdeconv": {}}}, "fixed_params"),
    ({"mode": "bogus", "dataset_path": "/x"}, "mode must be"),
])
def test_invalid_mode_combinations_are_rejected(extra, match):
    with pytest.raises(ValueError, match=match):
        RunConfig.from_dict({"thread_id": SWEEP_THREAD, **_BASE, **extra})


# ── execute: joint pipeline ─────────────────────────────────────────────────
def _joint_stage(tmp_path, toppic, topfd, **kw):
    mzml = tmp_path / "sample.mzML"
    mzml.write_text("<mzML/>")
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">p\nMEYP\n")
    return ExecuteStage(
        fasta_path=fasta, msalign_path=None, work_root=tmp_path / "run",
        mzml_path=mzml, runner=toppic, topfd_runner=topfd, mode="joint", **kw,
    )


def _prop(pid, config, block=None):
    return {"proposal_id": pid, "op_type": "submit_trial", "config": config, "block": block}


async def test_topfd_runs_once_per_distinct_deconvolution(tmp_path):
    topfd = FakeTopfd()
    toppic = ScoringToppic(lambda cmd, n, cwd: 10 + int(_flag(cmd, "--num-shift", "1")))
    stage = _joint_stage(tmp_path, toppic, topfd)
    st = RunState(run_id="r", cycle_id=1)
    await stage.run(st, StageOutput(proposals=[
        _prop("a", {"toppic": {"num_shift": 2}}),
        _prop("b", {"toppic": {"num_shift": 1}, "topfd": {"ms_one_sn_ratio": 3.0}}),  # = default
    ]))
    assert len(topfd.calls) == 1, "same normalized TopFD config must share one artifact"
    st.cycle_id = 2
    await stage.run(st, StageOutput(proposals=[
        _prop("c", {"topfd": {"ms_one_sn_ratio": 1.5}}),
    ]))
    assert len(topfd.calls) == 2
    assert "--ms-one-sn-ratio" in topfd.calls[1] and "--skip-html-folder" in topfd.calls[1]
    rows = T.Ledger(st.trials).all()
    assert [r.cached.get("topfd") for r in rows] in ([False, True, False], [True, False, False])
    # the incumbent carries its TopFD half
    assert st.best_config["toppic"] == {"num_shift": 2}
    assert flat_params({"topfd": {"x": 1}, "toppic": {"y": 2}}) == {"y": 2, "topfd.x": 1}


async def test_cached_artifact_survives_a_new_executor(tmp_path):
    """Resume: the on-disk artifact is found again, not recomputed."""
    topfd = FakeTopfd()
    toppic = ScoringToppic(lambda cmd, n, cwd: 5)
    st = RunState(run_id="r", cycle_id=1)
    await _joint_stage(tmp_path, toppic, topfd).run(st, StageOutput(proposals=[_prop("a", {})]))
    await _joint_stage(tmp_path, toppic, topfd).run(st, StageOutput(proposals=[_prop("b", {"toppic": {"num_shift": 2}})]))
    assert len(topfd.calls) == 1


async def test_empty_topfd_output_is_a_failed_trial_not_a_cache_entry(tmp_path):
    class EmptyTopfd(FakeTopfd):
        def run(self, cmd, cwd, timeout):
            self.calls.append(cmd)
            (Path(cwd) / "sample_ms2.msalign").write_text("#header only\n")
            return ToppicRunResult(returncode=0)
    topfd = EmptyTopfd()
    stage = _joint_stage(tmp_path, ScoringToppic(lambda c, n, cwd: 5), topfd)
    st = RunState(run_id="r", cycle_id=1)
    with pytest.raises(RuntimeError, match="all toppic proposals failed"):
        await stage.run(st, StageOutput(proposals=[_prop("a", {})]))
    assert T.Ledger(st.trials).all()[0].status == "failed"
    assert not list((tmp_path / "run" / "artifacts" / "topfd").glob("*/DONE.json"))


async def test_topfd_mode_tunes_only_topfd_with_toppic_pinned(tmp_path):
    toppic = ScoringToppic(lambda cmd, n, cwd: 7)
    stage = _joint_stage(tmp_path, toppic, FakeTopfd(), fixed_params={"toppic": {"num_shift": 2}})
    stage.mode = "topfd"
    cfg = stage.config_of({"config": {"toppic": {"num_shift": 0}, "topfd": {"ecscore_cutoff": 0.0}}})
    assert cfg == {"topfd": {"ecscore_cutoff": 0.0}, "toppic": {"num_shift": 2}}


# ── holdout: bootstrap → select on A → verify on B → final full run ─────────
async def test_holdout_selects_on_A_and_verifies_on_B(tmp_path):
    split_sizes: list[int] = []

    def score(cmd, n, cwd):
        split_sizes.append(n)
        tol = _flag(cmd, "--mass-error-tolerance", "10")
        return n // 2 + (6 if tol == "5" else 0)

    stage = _joint_stage(tmp_path, ScoringToppic(score), FakeTopfd(n=60),
                         validation="holdout", split_salt="s", depth_gate=3)
    st = RunState(run_id="r", cycle_id=0)
    info = await stage.bootstrap(st)
    assert info["split"] == "A" and not info["depth_gate_tripped"]
    assert 0 < split_sizes[0] < 60, "selection must see only half A"
    st.cycle_id = 1
    await stage.run(st, StageOutput(proposals=[_prop("p", {"toppic": {"mass_error_tolerance": 5}})]))
    decision = await stage.finalize(st)
    assert decision["decision"] == "tuned"
    assert decision["incumbent_heldout"] > decision["baseline_heldout"]
    assert decision["final_full_pfm"] == 60 // 2 + 6
    roles = [t.role for t in T.Ledger(st.trials).all()]
    assert roles.count("verify") == 2 and roles[-1] == "final"


async def test_holdout_rejects_a_win_that_does_not_replicate(tmp_path):
    def score(cmd, n, cwd):
        tol = _flag(cmd, "--mass-error-tolerance", "10")
        # the tuned tolerance wins only on the half it was chosen on
        held_out = "verify" in cwd.parts or "final" in cwd.parts
        return 20 + (5 if tol == "5" and not held_out else 0)

    stage = _joint_stage(tmp_path, ScoringToppic(score), FakeTopfd(n=60),
                         validation="holdout", split_salt="s")
    st = RunState(run_id="r", cycle_id=0)
    await stage.bootstrap(st)
    st.cycle_id = 1
    await stage.run(st, StageOutput(proposals=[_prop("p", {"toppic": {"mass_error_tolerance": 5}})]))
    assert st.best_config["toppic"] == {"mass_error_tolerance": 5}
    decision = await stage.finalize(st)
    assert decision["decision"] == "default" and "selection bias" in decision["reason"]
    assert st.adopted_config == T.Ledger(st.trials).get(st.baseline_id).config


async def test_depth_gate_trips_on_a_shallow_baseline(tmp_path):
    stage = _joint_stage(tmp_path, ScoringToppic(lambda c, n, cwd: 2), FakeTopfd(),
                         validation="holdout", depth_gate=10)
    st = RunState(run_id="r", cycle_id=0)
    info = await stage.bootstrap(st)
    assert info["depth_gate_tripped"] and st.depth_gate_tripped
    decision = await stage.finalize(st)
    assert decision["decision"] == "default" and "depth gate" in decision["reason"]


# ── controller: bootstrap + finalize around the loop ────────────────────────
async def test_controller_stops_at_depth_gate_without_reasoning(tmp_path):
    from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
    from topdown_agent.runtime.experimentalist.controller import CycleStop, RunController, StubStage
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    cfg = RunConfig.from_dict({"thread_id": SWEEP_THREAD, **_BASE, "run_id": "r-gate", "mode": "joint",
                               "mzml_path": str(tmp_path / "sample.mzML")})
    stage = _joint_stage(tmp_path, ScoringToppic(lambda c, n, cwd: 1), FakeTopfd(),
                         validation="holdout", depth_gate=10)
    stubs = [StubStage(name=n) for n in ("gap", "hypothesize", "design", "acquire")]
    ctl = RunController(cfg, store, CheckpointManager(tmp_path / "out"),
                        [*stubs, stage, StubStage(name="reflect")], output_dir=tmp_path / "out")
    await ctl.create()
    reason = await ctl.start(max_cycles=3)
    assert reason == CycleStop.DEPTH_GATE
    assert all(s.invocations == [] for s in stubs)
    results = json.loads((tmp_path / "out" / "results.json").read_text())
    assert results["verification"]["decision"] == "default"
    assert results["mode"] == "joint"
    row = await store.get_run("r-gate")
    assert row["state"] == "COMPLETED"
    await js.close()


def test_progress_redraws_are_throttled(tmp_path):
    """TopFD/TopPIC redraw progress with "\\r" (with decimals: "72.1%"); every
    redraw used to become a log line and bury the runner log's tail."""
    from topdown_agent.runtime.experimentalist.stages.execute import SubprocessToppicRunner

    script = ('for i in $(seq 0 100); do printf "filtering - processing %s.1%%.\\r" $i; done; '
              'echo; echo done')
    res = SubprocessToppicRunner(binary="/bin/bash").run(["bash", "-c", script], cwd=tmp_path,
                                                         timeout=30)
    lines = [l for l in res.stdout.splitlines() if l.strip()]
    assert lines[-1] == "done"
    assert len(lines) <= 13, lines


async def test_verification_reports_paired_evidence_and_never_reuses_a_result(tmp_path):
    """The held-out comparison carries its paired counts, and a second finalize
    with a different incumbent (a resumed run) scores the new one — it must not
    read the result table the first verification left behind."""
    def score(cmd, n, cwd):
        tol = _flag(cmd, "--mass-error-tolerance", "10")
        return n // 2 + {"10": 0, "5": 6, "7": 9}.get(tol, 0)

    stage = _joint_stage(tmp_path, ScoringToppic(score), FakeTopfd(n=60),
                         validation="holdout", split_salt="s")
    st = RunState(run_id="r", cycle_id=0)
    await stage.bootstrap(st)
    st.cycle_id = 1
    await stage.run(st, StageOutput(proposals=[_prop("p5", {"toppic": {"mass_error_tolerance": 5}})]))
    first = await stage.finalize(st)
    assert first["decision"] == "tuned"
    assert first["heldout_paired"]["gained"] == 6 and first["heldout_resolvable"] is True

    st.cycle_id = 2
    await stage.run(st, StageOutput(proposals=[_prop("p7", {"toppic": {"mass_error_tolerance": 7}})]))
    second = await stage.finalize(st)
    assert second["incumbent_config"]["toppic"] == {"mass_error_tolerance": 7}
    assert second["incumbent_heldout"] - second["baseline_heldout"] == 9
    verify_dirs = sorted(p.name for p in (tmp_path / "run" / "verify").iterdir())
    assert len(verify_dirs) == 3                       # baseline once, two incumbents
