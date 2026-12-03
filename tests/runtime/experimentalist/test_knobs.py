"""The knob registry is the contract between what may be proposed and what runs.

The invariant these tests hold is the one that was violated in production:
`min_shift`/`max_shift` were proposable but the executor had no flag for them,
so they were dropped on the way to toppic and the model was handed an unchanged
result for a search it believed had tested them.
"""
from __future__ import annotations

import pytest

from topdown_agent.runtime.experimentalist import knobs
from topdown_agent.runtime.experimentalist.knobs import KNOB_BY_NAME, ParamClass
from .test_wall_budget_fake_tools import store  # noqa: F401


def test_every_tunable_knob_is_executable():
    """A knob the model may propose must be one the executor can actually run."""
    unrunnable = [k.param for k in knobs.tunable() if not knobs.executable(k.param)]
    assert unrunnable == [], f"proposable but not executable: {unrunnable}"


def test_every_knob_carries_a_heuristic():
    missing = [k.param for k in knobs.KNOBS if not k.heuristic.strip()]
    assert missing == []


def test_toppic_flags_match_the_binary():
    """Flags are spelled as toppic 1.8.1 accepts them."""
    expected = {
        "num_shift": "--num-shift",
        "mass_error_tolerance": "--mass-error-tolerance",
        "proteoform_type": "--proteoform-type",
        "n_terminal_form": "--n-terminal-form",
        "min_shift": "--min-shift",
        "max_shift": "--max-shift",
        "variable_ptm_num": "--variable-ptm-num",
        "miscore_threshold": "--miscore-threshold",
        "approximate_spectra": "--approximate-spectra",
        "proteoform_error_tolerance": "--proteoform-error-tolerance",
    }
    for param, flag in expected.items():
        assert knobs.flag_of(param) == flag, param


def test_ptm_strategy_is_symbolic_but_runnable():
    """It has no flag of its own; it resolves to a variable-modification file."""
    k = KNOB_BY_NAME["ptm_strategy"]
    assert k.flag is None
    assert k.type == "symbolic"
    assert knobs.executable("ptm_strategy")


def test_num_shift_zero_is_representable_but_documented_as_losing():
    """0 stays in the domain — the heuristic, not the bounds, warns against it."""
    k = KNOB_BY_NAME["num_shift"]
    assert k.min == 0 and 0 in k.choices
    assert k.ladder == (1, 2), "the coarse ladder must not spend a search on 0"
    assert "0 胜" in k.heuristic


def test_metric_coupled_knob_is_not_tunable():
    """Clustering tolerance moves the proteoform count without new identifications."""
    k = KNOB_BY_NAME["proteoform_error_tolerance"]
    assert k.cls is ParamClass.LOW_LEVERAGE
    assert "报告口径" in k.heuristic


def test_protocol_knobs_are_locked():
    for param in ("spectrum_cutoff_type", "proteoform_cutoff_value", "decoy", "lookup_table"):
        assert knobs.class_of(param) is ParamClass.FIXED_INFRA, param


@pytest.mark.parametrize("param", ["min_shift", "max_shift", "variable_ptm_num", "miscore_threshold"])
def test_conditional_knobs_declare_their_confounds(param):
    """Knobs that only act under another knob must say so, or attribution breaks."""
    assert KNOB_BY_NAME[param].confounds, param


def test_executor_emits_a_flag_for_every_tunable_knob(tmp_path):
    """End-to-end: the invariant must hold through to the toppic command line.

    This is the regression for the production defect — `_build_args` kept its own
    flag map, so a knob added to the search space was not thereby runnable.
    """
    from topdown_agent.runtime.experimentalist.stages.execute import _build_args

    for k in knobs.tunable():
        if k.type == "symbolic":
            continue
        probe = k.ladder[-1] if k.ladder else (k.default if k.default is not None else 1)
        args = _build_args({k.param: probe}, work_dir=tmp_path)
        assert k.flag in args, f"{k.param} never reached the command line: {args}"


_TOPPIC_CAPS = {
    "--decoy", "--keep-decoy-ids", "--spectrum-cutoff-type", "--spectrum-cutoff-value",
    "--proteoform-cutoff-type", "--proteoform-cutoff-value", "--thread-number",
    "--skip-html-folder", "--no-topfd-feature", "--mass-error-tolerance", "--num-shift",
    "--local-ptm-file-name", "--miscore-threshold",
}
_TOPFD_CAPS = {"--skip-html-folder", "--thread-number", "--ms-one-sn-ratio"}


def test_program_help_capabilities_are_cached(monkeypatch):
    from types import SimpleNamespace
    from topdown_agent.runtime.experimentalist.stages import execute
    calls = []

    def help_only(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(stdout="Usage: --decoy --mass-error-tolerance", returncode=0)

    monkeypatch.setattr(execute.subprocess, "run", help_only)
    runner = execute.SubprocessToppicRunner(binary="/synthetic/program")
    assert runner.supported_options() == {"--decoy", "--mass-error-tolerance"}
    assert runner.supported_options() == {"--decoy", "--mass-error-tolerance"}
    assert len(calls) == 1 and calls[0][0] == ["/synthetic/program", "--help"]
    assert calls[0][1]["timeout"] > 0


def test_failed_help_is_unknown_instead_of_a_partial_capability_set(monkeypatch):
    from types import SimpleNamespace
    from topdown_agent.runtime.experimentalist.stages import execute
    monkeypatch.setattr(execute.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        stdout="unrecognized option --help", returncode=2))
    assert execute.SubprocessToppicRunner(binary="/synthetic/program").supported_options() is None


def _capability_stage(tmp_path, *, toppic_caps=None, topfd_caps=None):
    from .test_joint_pipeline import FakeTopfd, ScoringToppic, _joint_stage
    toppic = ScoringToppic(lambda cmd, n, cwd: 12)
    topfd = FakeTopfd()
    toppic.supported_options = _TOPPIC_CAPS if toppic_caps is None else toppic_caps
    topfd.supported_options = _TOPFD_CAPS if topfd_caps is None else topfd_caps
    return _joint_stage(tmp_path, toppic, topfd), toppic, topfd


async def test_supported_candidate_keeps_required_options(tmp_path):
    from topdown_agent.runtime.experimentalist.checkpoint import RunState
    from topdown_agent.runtime.experimentalist.controller import StageOutput
    from .test_joint_pipeline import _prop
    stage, toppic, topfd = _capability_stage(tmp_path)
    state = RunState(run_id="r", cycle_id=1)
    await stage.run(state, StageOutput(proposals=[
        _prop("supported", {"topfd": {"ms_one_sn_ratio": 1.5}})]))
    assert state.trials[-1]["status"] == "ok"
    assert "--ms-one-sn-ratio" in topfd.calls[0]
    cmd = toppic.calls[0][0]
    assert {"--decoy", "--keep-decoy-ids", "--spectrum-cutoff-type",
            "--spectrum-cutoff-value", "--proteoform-cutoff-type",
            "--proteoform-cutoff-value"}.issubset(cmd)


async def test_unsupported_candidate_is_skipped_with_its_config_and_reason(tmp_path):
    from topdown_agent.runtime.experimentalist.checkpoint import RunState
    from topdown_agent.runtime.experimentalist.controller import StageOutput
    from .test_joint_pipeline import _prop
    stage, toppic, topfd = _capability_stage(tmp_path)
    state = RunState(run_id="r", cycle_id=1)
    out = await stage.run(state, StageOutput(proposals=[
        _prop("supported", {"topfd": {"ms_one_sn_ratio": 1.5}}),
        _prop("unsupported", {"topfd": {"ms_two_sn_ratio": 2}}),
    ]))
    skipped = [t for t in state.trials if t["status"] == "skipped"]
    assert len(skipped) == 1 and skipped[0]["config"]["topfd"]["ms_two_sn_ratio"] == 2
    assert "--ms-two-sn-ratio" in skipped[0]["note"]
    assert "--ms-two-sn-ratio" in str(out.metadata)
    assert all("--ms-two-sn-ratio" not in cmd for cmd in topfd.calls)
    assert len(toppic.calls) == 1


async def test_repeated_unsupported_candidates_do_not_degrade_cycles(tmp_path):
    from topdown_agent.runtime.experimentalist.checkpoint import RunState
    from topdown_agent.runtime.experimentalist.controller import StageOutput
    from .test_joint_pipeline import _prop
    stage, toppic, topfd = _capability_stage(tmp_path)
    state = RunState(run_id="r", cycle_id=0)
    for cycle in range(1, 4):
        state.cycle_id = cycle
        out = await stage.run(state, StageOutput(proposals=[
            _prop(f"p{cycle}", {"topfd": {"ms_two_sn_ratio": 2}}, block="topfd")]))
        assert "--ms-two-sn-ratio" in str(out.metadata)
    assert len(state.trials) == 3 and all(t["status"] == "skipped" for t in state.trials)
    assert not topfd.calls and not toppic.calls


async def test_unsupported_option_does_not_cause_three_degraded_cycles(tmp_path, store, monkeypatch):
    from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
    from topdown_agent.runtime.experimentalist.controller import RunController, StageOutput
    from topdown_agent.runtime.experimentalist.stages.execute import ToppicRunResult
    from .test_joint_pipeline import _prop
    from .test_wall_budget_fake_tools import Clock, _setup

    class Repeat:
        name = "acquire"

        async def run(self, state, prior):
            return StageOutput(proposals=[_prop("unsupported", {"topfd": {"ms_two_sn_ratio": 2}})])

    clock = Clock()
    cfg, stages, out = _setup(tmp_path, clock, toppic_h=0.01, max_wall=20)
    stages[3] = Repeat()
    stage = stages[4]._inner
    stage.runner.supported_options = _TOPPIC_CAPS
    stage.topfd_runner.supported_options = _TOPFD_CAPS
    topfd = stage.topfd_runner
    original = topfd.run

    def reject_unknown(cmd, cwd, timeout):
        if "--ms-two-sn-ratio" in cmd:
            topfd.calls.append(list(cmd))
            return ToppicRunResult(returncode=2, stdout="unsupported option --ms-two-sn-ratio")
        return original(cmd, cwd, timeout)

    monkeypatch.setattr(topfd, "run", reject_unknown)
    ctl = RunController(cfg, store, CheckpointManager(out), stages, output_dir=out, clock=clock)
    await ctl.create()
    assert await ctl.start(max_cycles=3) == "cycle_cap_hit"
    cycles = await store.get_cycles(cfg.run_id)
    assert [cycle["status"] for cycle in cycles] == ["ok", "ok", "ok"]
    assert all("--ms-two-sn-ratio" not in cmd for cmd in topfd.calls)
    assert sum(t["status"] == "skipped" for t in ctl.run_state.trials) == 3


async def test_missing_required_option_fails_before_execution(tmp_path):
    from topdown_agent.runtime.experimentalist.checkpoint import RunState
    stage, toppic, topfd = _capability_stage(tmp_path, toppic_caps=_TOPPIC_CAPS - {"--decoy"})
    state = RunState(run_id="r", cycle_id=0)
    with pytest.raises(RuntimeError, match=r"required.*--decoy"):
        await stage.bootstrap(state)
    assert not topfd.calls and not toppic.calls
    assert state.trials[-1]["status"] == "failed"


async def test_unknown_capabilities_preserve_execution_failure(tmp_path):
    from topdown_agent.runtime.experimentalist.checkpoint import RunState
    from topdown_agent.runtime.experimentalist.controller import StageOutput
    from topdown_agent.runtime.experimentalist.stages.execute import ToppicRunResult
    from .test_joint_pipeline import _prop
    stage, toppic, topfd = _capability_stage(tmp_path)
    toppic.supported_options = None

    def fail(cmd, cwd, timeout):
        toppic.calls.append((cmd, cwd))
        return ToppicRunResult(returncode=2, stderr="option unavailable in this program")

    toppic.run = fail
    state = RunState(run_id="r", cycle_id=1)
    with pytest.raises(RuntimeError, match="option unavailable"):
        await stage.run(state, StageOutput(proposals=[_prop("p", {"toppic": {"mass_error_tolerance": 5}})]))
    assert state.trials[-1]["status"] == "failed"
    assert "option unavailable" in state.trials[-1]["note"]


class TestHeuristicsReachTheModel:
    """Knob mechanism must be in the prompt, not just its numeric range.

    The stages previously saw `- toppic.num_shift [0..2] default=1` and nothing
    else, so the model had to guess what each knob does and why it would help.
    """

    def _gap_prompt(self):
        from topdown_agent.runtime.experimentalist.stages.llm.prompts import render_gap_system
        return render_gap_system()

    def test_every_tunable_knob_contributes_its_heuristic(self):
        text = self._gap_prompt()
        for k in knobs.tunable():
            head = k.heuristic.strip()[:24]
            assert head in text, f"{k.param} heuristic missing from the gap prompt"

    def test_losing_setting_is_called_out(self):
        assert "0 胜" in self._gap_prompt()

    def test_search_space_shape_knob_is_explained(self):
        text = self._gap_prompt()
        assert "INTERNAL" in text

    def test_confounds_are_stated(self):
        """A knob that only acts under another must say so where plans are made."""
        text = self._gap_prompt()
        assert "num_shift" in text
        assert "仅在 num_shift" in text

    def test_coarse_ladder_is_offered(self):
        assert "1, 2" in self._gap_prompt() or "(1, 2)" in self._gap_prompt()


def test_miscore_texts_describe_generated_local_ptm_file():
    """-B binds to a generated local_ptm_mod.txt, never the -b variable-PTM ptm_mod.txt."""
    from topdown_agent.runtime.experimentalist import search_space

    heuristic = knobs.KNOB_BY_NAME["miscore_threshold"].heuristic
    label = search_space.CONDITIONS[("toppic", "miscore_threshold")][0]
    for text in (heuristic, label):
        assert "local_ptm_mod.txt" in text
        assert "复用 `ptm_mod.txt`" not in text and "via ptm_mod.txt" not in text
