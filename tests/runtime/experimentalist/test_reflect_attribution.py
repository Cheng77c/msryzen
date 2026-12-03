"""Reflect must be told which parameters actually ran, not an opaque proposal id.

Two live runs both credited a gain to a TopFD knob the run never touched: reflect
received `this_params="p-9b21af00"`, so the only knob name available to it came
from the hypothesis, and it wrote that down as the cause. The verdict rows are
now computed from the ledger — the configuration each trial ran with, diffed
against the configuration it came from.
"""
from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.fdr import FORCED_TOPPIC_FLAGS
from topdown_agent.runtime.experimentalist.stages.execute import ToppicResult
from topdown_agent.runtime.experimentalist.stages.llm.prompts import render_reflect_user
from topdown_agent.runtime.experimentalist.stages.llm.reflect import compute_verdicts


class TestResultCarriesParams:
    def test_to_dict_exposes_the_params_that_ran(self):
        res = ToppicResult(
            proposal_id="p-1", cycle_id=1, returncode=0, stderr="",
            proteoform_pass_count=63, work_dir=Path("/tmp"),
            params={"mass_error_tolerance": 5.0, "num_shift": 1},
            config={"toppic": {"mass_error_tolerance": 5.0, "num_shift": 1}}, trial_id="t-1",
        )
        d = res.to_dict()
        assert d["params"] == {"mass_error_tolerance": 5.0, "num_shift": 1}
        assert d["config"]["toppic"]["mass_error_tolerance"] == 5.0 and d["trial_id"] == "t-1"


def _rows(parent_cfg, child_cfg):
    st = RunState(run_id="r", cycle_id=2)
    led = T.Ledger(st.trials)
    led.add(T.Trial(trial_id="t-prev", cycle_id=1, config=parent_cfg, split="A", pfm=63))
    led.add(T.Trial(trial_id="t-this", cycle_id=2, config=child_cfg, split="A", pfm=66,
                    parent_id="t-prev", paired={"gained": 4, "lost": 1, "delta": 3, "z": 1.34}))
    return compute_verdicts(st, ["t-this"])


class TestReflectSeesRealParams:
    def test_prompt_names_the_actual_knob_and_value(self):
        rows = _rows({"toppic": {"mass_error_tolerance": 10.0, "num_shift": 1}},
                     {"toppic": {"mass_error_tolerance": 5.0, "num_shift": 1}})
        u = render_reflect_user(cycle_id=2, hypothesis={"knob": "toppic.num_shift"}, rows=rows)
        assert "mass_error_tolerance" in u and "10 (default) → 5" in u

    def test_only_the_changed_knob_is_named_as_the_change(self):
        """The hypothesis knob (num_shift) did not move; it must not appear as a change."""
        rows = _rows({"toppic": {"mass_error_tolerance": 10.0, "num_shift": 1}},
                     {"toppic": {"mass_error_tolerance": 5.0, "num_shift": 1}})
        assert [c["knob"] for c in rows[0]["changed"]] == ["toppic.mass_error_tolerance"]
        assert rows[0]["knob"] == "toppic.mass_error_tolerance"


class TestInfraParamsExcluded:
    def test_forced_fdr_flags_never_appear_as_a_change(self):
        """The FDR/decoy policy is forced identically on every run.

        Reporting it as a per-cycle change made the model credit gains to a
        "protocol change" that never actually varied. Protocol flags are not
        knobs of the configuration, so they cannot appear in its diff.
        """
        rows = _rows({"toppic": {"mass_error_tolerance": 10.0}},
                     {"toppic": {"mass_error_tolerance": 5.0}})
        u = render_reflect_user(cycle_id=2, hypothesis={"knob": "toppic.mass_error_tolerance"},
                                rows=rows)
        for locked in FORCED_TOPPIC_FLAGS:
            assert locked not in u, f"{locked} is forced policy, not a tunable change"
        assert "mass_error_tolerance" in u
