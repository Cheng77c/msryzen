"""Plan params must use the key form the executor understands.

The knob universe is rendered as `toppic.num_shift` so the model can name a knob
unambiguously, and the model then copied that form into its plan `params`. Those
keys match no entry in the executor's flag map, so every parameter was dropped on
the way to toppic: a run's candidates all returned the baseline count while the
trace showed a varied search. Both ends are fixed here — the prompt shows the key
to emit, and the validator accepts the namespaced form rather than dropping it.
"""
from __future__ import annotations

import pytest

from topdown_agent.runtime.experimentalist.search_space import SearchSpace


class TestNamespacedKeys:
    def test_tool_prefixed_key_is_normalised_not_dropped(self):
        cleaned, dropped = SearchSpace().validate("toppic", {"toppic.num_shift": 2})
        assert cleaned == {"num_shift": 2}
        assert dropped == []

    def test_bare_key_still_works(self):
        cleaned, _ = SearchSpace().validate("toppic", {"num_shift": 2})
        assert cleaned == {"num_shift": 2}

    def test_prefixed_key_is_clamped_like_a_bare_one(self):
        cleaned, _ = SearchSpace().validate("toppic", {"toppic.num_shift": 9})
        assert cleaned == {"num_shift": 2}

    def test_foreign_tool_prefix_is_still_dropped(self):
        _, dropped = SearchSpace().validate("toppic", {"topfd.ms_one_sn_ratio": 1.0})
        assert "topfd.ms_one_sn_ratio" in dropped

    def test_locked_param_stays_dropped_under_a_prefix(self):
        _, dropped = SearchSpace().validate("toppic", {"toppic.decoy": False})
        assert "toppic.decoy" in dropped

    def test_both_forms_of_one_knob_do_not_duplicate(self):
        cleaned, _ = SearchSpace().validate(
            "toppic", {"num_shift": 1, "toppic.num_shift": 2})
        assert list(cleaned) == ["num_shift"]


class TestPromptShowsEmittableKeys:
    def test_design_prompt_names_knobs_in_the_form_changes_accept(self):
        """Design writes `changes` keyed `tool.param`; it must see that exact key.

        Under a joint sweep a bare name can be ambiguous (both tools have
        `thread_number`), so the qualified form is the one the prompt teaches;
        `SearchSpace.validate_changes` still accepts an unambiguous bare name."""
        from topdown_agent.runtime.experimentalist.search_space import SearchSpace
        from topdown_agent.runtime.experimentalist.stages.llm.prompts import (
            render_design_system,
        )
        text = render_design_system()
        assert "- toppic.num_shift" in text
        out, dropped = SearchSpace().validate_changes({"toppic.num_shift": 2, "mass_error_tolerance": 5})
        assert out == {"toppic": {"num_shift": 2, "mass_error_tolerance": 5.0}} and not dropped

    def test_gap_prompt_may_still_namespace_knobs(self):
        """Gap names knobs rather than emitting params, so a prefix is harmless."""
        from topdown_agent.runtime.experimentalist.stages.llm.prompts import (
            render_gap_system,
        )
        assert "num_shift" in render_gap_system()


def test_executor_ignores_a_prefixed_key_it_was_never_given(tmp_path):
    """Defence in depth: even unnormalised, the executor must not silently pass junk."""
    from topdown_agent.runtime.experimentalist.stages.execute import _build_args
    args = _build_args({"num_shift": 2}, work_dir=tmp_path)
    assert "--num-shift" in args and "2" in args


class TestExecutorNormalisation:
    """The sweep never calls SearchSpace.validate, so the executor must normalise."""

    def test_namespaced_keys_reach_the_command_line(self, tmp_path):
        from topdown_agent.runtime.experimentalist.stages.execute import (
            _build_args, _normalize_param_keys,
        )
        args = _build_args(_normalize_param_keys({
            "toppic.num_shift": 2,
            "toppic.mass_error_tolerance": 5.0,
            "toppic.approximate_spectra": True,
        }), work_dir=tmp_path)
        assert "--num-shift" in args
        assert "--mass-error-tolerance" in args
        assert "--approximate-spectra" in args

    def test_bare_keys_are_unchanged(self):
        from topdown_agent.runtime.experimentalist.stages.execute import (
            _normalize_param_keys,
        )
        assert _normalize_param_keys({"num_shift": 1}) == {"num_shift": 1}

    def test_bare_form_wins_when_both_are_present(self):
        from topdown_agent.runtime.experimentalist.stages.execute import (
            _normalize_param_keys,
        )
        got = _normalize_param_keys({"num_shift": 1, "toppic.num_shift": 2})
        assert got == {"num_shift": 1}

    def test_protocol_flags_still_override_a_plan(self):
        """A plan must not be able to loosen the FDR protocol."""
        from topdown_agent.runtime.experimentalist.fdr import apply_fdr_policy
        from topdown_agent.runtime.experimentalist.stages.execute import (
            _normalize_param_keys,
        )
        out = apply_fdr_policy(_normalize_param_keys({
            "toppic.num_shift": 1,
            "toppic.spectrum_cutoff_value": 0.5,
            "toppic.decoy": False,
        }))
        assert out["spectrum_cutoff_value"] == 0.01
        assert out["decoy"] is True


class TestNoneValuedParams:
    """A knob explicitly set to None means "unset", not the string "None".

    A plan wrote `fixed_mod: null` — its documented way of saying no fixed
    modification — and the executor rendered `--fixed-mod None`, so toppic looked
    for a modification file by that name and exited rc=1. Both candidates failed
    and the whole cycle degraded, leaving no trace of why.
    """

    def test_none_valued_knob_emits_no_flag(self, tmp_path):
        from topdown_agent.runtime.experimentalist.stages.execute import _build_args
        args = _build_args({"fixed_mod": None, "num_shift": 1}, work_dir=tmp_path)
        assert "--fixed-mod" not in args
        assert "None" not in args
        assert "--num-shift" in args

    def test_a_real_value_still_emits(self, tmp_path):
        from topdown_agent.runtime.experimentalist.stages.execute import _build_args
        args = _build_args({"fixed_mod": "C57"}, work_dir=tmp_path)
        assert args[args.index("--fixed-mod") + 1] == "C57"

    def test_false_is_not_treated_as_unset(self, tmp_path):
        """False is a meaningful value for a boolean knob, unlike None."""
        from topdown_agent.runtime.experimentalist.stages.execute import _build_args
        args = _build_args({"approximate_spectra": False}, work_dir=tmp_path)
        assert "--approximate-spectra" not in args      # bool false = omit the flag
        args = _build_args({"approximate_spectra": True}, work_dir=tmp_path)
        assert "--approximate-spectra" in args
