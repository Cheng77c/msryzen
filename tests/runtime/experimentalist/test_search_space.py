"""Curated search space: knob universe + validate stripping (FR-10 / FR-2)."""
from __future__ import annotations

from topdown_agent.runtime.experimentalist.search_space import ParamClass, SearchSpace


class TestTunableKnobs:
    def test_universe_includes_high_leverage_excludes_infra(self):
        names = {(k.tool, k.param) for k in SearchSpace().tunable_knobs()}
        assert ("toppic", "num_shift") in names
        assert ("toppic", "ptm_strategy") in names
        assert ("toppic", "min_shift") in names
        # search-space shape knobs, previously executable but never offered
        assert ("toppic", "proteoform_type") in names
        assert ("toppic", "n_terminal_form") in names
        assert ("toppic", "approximate_spectra") in names
        # infra / low-leverage / fixed-dataset excluded
        assert ("toppic", "decoy") not in names
        assert ("toppic", "proteoform_cutoff_value") not in names
        assert ("toppic", "activation") not in names              # FIXED_DATASET
        assert ("toppic", "proteoform_error_tolerance") not in names  # metric-coupled

    def test_topfd_knobs_are_out_of_scope(self):
        """TopFD is not part of the search space.

        Deconvolution knobs were carried in the universe but had no effect on the
        metric: across 101 controlled comparisons that differed only in TopFD
        parameters, 100 returned an identical proteoform count, because these runs
        search a pre-deconvoluted msalign and never re-run TopFD. Offering them
        spent 41% of all searches varying something inert, and reflect attributed
        gains to knobs that could not have caused them.
        """
        tools = {k.tool for k in SearchSpace().tunable_knobs()}
        assert tools == {"toppic"}

    def test_mass_tolerance_is_tunable(self):
        """Reclassified from LOW_LEVERAGE after benchmarking on full proteome databases.

        The original classification cited an industry rule of thumb of <2% effect.
        Measured on PXD002768/PXD017382/PXD060160 against the full proteome the data
        package itself used, the tolerance axis carried most of the per-sample gain:
        7 of 9 samples whose tuning survived held-out validation chose 1-5 ppm, and a
        single sample's yield spanned 56 down to 42 across the axis. The rule of thumb
        does not hold for top-down searches against a full database.
        """
        names = {(k.tool, k.param) for k in SearchSpace().tunable_knobs()}
        assert ("toppic", "mass_error_tolerance") in names
        knob = next(k for k in SearchSpace().tunable_knobs()
                    if (k.tool, k.param) == ("toppic", "mass_error_tolerance"))
        assert knob.min == 1.0 and knob.max == 50.0

    def test_numeric_knob_carries_bounds(self):
        ns = next(k for k in SearchSpace().tunable_knobs()
                  if (k.tool, k.param) == ("toppic", "num_shift"))
        assert ns.min == 0 and ns.max == 2
        # symbolic knob has no bounds
        ps = next(k for k in SearchSpace().tunable_knobs()
                  if k.param == "ptm_strategy")
        assert ps.min is None and ps.max is None


class TestValidate:
    def test_strips_infra_and_keeps_tunable(self):
        cleaned, dropped = SearchSpace().validate("toppic", {
            "num_shift": 1,
            "ptm_strategy": "phospho_hybrid",
            "decoy": False,                 # FIXED_INFRA → stripped (FR-2)
            "proteoform_cutoff_value": 0.5, # FIXED_INFRA → stripped
            "mass_error_tolerance": 5,      # TUNABLE → kept
        })
        assert cleaned == {"num_shift": 1, "ptm_strategy": "phospho_hybrid",
                           "mass_error_tolerance": 5}
        assert set(dropped) == {"decoy", "proteoform_cutoff_value"}

    def test_clamps_out_of_bounds(self):
        cleaned, _ = SearchSpace().validate("toppic", {"num_shift": 5})
        assert cleaned["num_shift"] == 2   # clamped to PARAM_CATALOG max

    def test_classification_lookup(self):
        ss = SearchSpace()
        assert ss._class_of("toppic", "decoy") is ParamClass.FIXED_INFRA
        assert ss._class_of("toppic", "num_shift") is ParamClass.TUNABLE
