"""Core (primary) vs advanced parameter split — see specs.CORE_PARAMS.

Why the split exists: after the 2026-07-24 parameter audit each tool declares
its full option surface (MSFragger: 85 params), so a full spec costs ~5k tokens
per `describe_tool` call. CORE_PARAMS names the small set a normal run actually
touches. It is what `describe_tool` returns by default (~0.5-1.5k tokens),
what the params-form shows outside its "advanced" fold, and what the
UNKNOWN_PARAM error names back to the caller.

These tests pin the contract:
  * the table is complete, typo-free and covers every required param;
  * ParamDef.primary is derived from it (no hand-set flag can drift);
  * the split stays a real minority of each tool's surface, so the default
    `describe_tool` payload stays small.
"""
from __future__ import annotations

import pytest

from topdown_agent.service.specs import TOOL_SPECS

CORE_PARAMS = {n: tuple(k for k, p in s.param_defs.items() if p.primary) for n, s in TOOL_SPECS.items()}

# A "core set" that is most of the tool is not a core set.
CORE_MAX_PARAMS = 25


class TestCoreParamsTable:
    def test_every_registered_tool_has_a_core_set(self) -> None:
        missing = sorted(set(TOOL_SPECS) - set(CORE_PARAMS))
        assert not missing, f"tools without a CORE_PARAMS entry: {missing}"

    def test_no_entry_for_an_unregistered_tool(self) -> None:
        extra = sorted(set(CORE_PARAMS) - set(TOOL_SPECS))
        assert not extra, f"CORE_PARAMS names unregistered tools: {extra}"

    @pytest.mark.parametrize("tool", sorted(CORE_PARAMS))
    def test_core_names_exist_and_are_unique(self, tool: str) -> None:
        core = CORE_PARAMS[tool]
        assert len(core) == len(set(core)), f"{tool} lists a param twice"
        unknown = [n for n in core if n not in TOOL_SPECS[tool].param_defs]  # type: ignore[index]
        assert not unknown, f"{tool} core lists unknown params: {unknown}"

    @pytest.mark.parametrize("tool", sorted(CORE_PARAMS))
    def test_core_is_non_empty_and_bounded(self, tool: str) -> None:
        core = CORE_PARAMS[tool]
        assert core, f"{tool} has an empty core set"
        assert len(core) <= CORE_MAX_PARAMS, (
            f"{tool} core set has {len(core)} params — a default describe_tool "
            f"payload that big defeats the split (cap {CORE_MAX_PARAMS})"
        )

    @pytest.mark.parametrize("tool", sorted(TOOL_SPECS))
    def test_required_params_are_always_core(self, tool: str) -> None:
        """A required param the agent can't see would make every run fail."""
        spec = TOOL_SPECS[tool]  # type: ignore[index]
        required = {n for n, p in spec.param_defs.items() if p.required}
        assert required <= set(CORE_PARAMS.get(tool, ())), (
            f"{tool}: required params missing from core: "
            f"{sorted(required - set(CORE_PARAMS.get(tool, ())))}"
        )

    @pytest.mark.parametrize("tool", sorted(TOOL_SPECS))
    def test_primary_flag_is_derived_from_the_table(self, tool: str) -> None:
        """`_apply_core_params` rewrites every ParamDef, so an inline
        `primary=True` left over in a spec must not survive."""
        spec = TOOL_SPECS[tool]  # type: ignore[index]
        flagged = {n for n, p in spec.param_defs.items() if p.primary}
        assert flagged == set(CORE_PARAMS.get(tool, ())), (
            f"{tool}: primary flags {sorted(flagged)} != core set "
            f"{sorted(CORE_PARAMS.get(tool, ()))}"
        )

    def test_escape_hatches_are_never_core(self) -> None:
        """The hatches are a last resort, not part of the everyday surface."""
        hatches = {"extra_cmdline", "extra_params", "extra_mqpar",
                   "extra_convert_cmdline", "extra_library_cmdline"}
        for tool, core in CORE_PARAMS.items():
            assert not (set(core) & hatches), f"{tool} advertises an escape hatch as core"

    def test_core_is_a_minority_for_the_big_tools(self) -> None:
        for tool in ("msfragger-closed", "ptmshepherd", "diann", "ionquant",
                     "diaumpire", "msbooster", "percolator"):
            total = len(TOOL_SPECS[tool].param_defs)  # type: ignore[index]
            core = len(CORE_PARAMS[tool])
            assert core < total / 2, (
                f"{tool}: {core}/{total} core — the default payload is no longer a subset"
            )

    def test_audit_capability_switches_are_core(self) -> None:
        """Switches that select a whole workflow class must be in the DEFAULT
        describe_tool payload — needing scope='advanced' to discover that a
        tool can even do DIA / ETD / SILAC is how the P1 gaps stayed hidden."""
        expected = {
            "msfragger-closed": ("data_type", "fragment_ion_series", "labile_search_mode"),
            "diann": ("fasta_search", "gen_spec_lib"),
            "diaumpire": ("WindowType", "WindowSize"),
            "ionquant": ("perform_isoquant", "ionmobility", "mbr"),
            "ptmshepherd": ("glyco_mode", "n_glyco"),
            "peptideprophet": ("phospho", "glyc"),
        }
        for tool, names in expected.items():
            missing = [n for n in names if n not in CORE_PARAMS[tool]]
            assert not missing, f"{tool}: capability switches not core: {missing}"


class TestGeneratedSchemasAgreeWithTheTable:
    """The UI form reads the generated JSON schema, not ParamDef — its
    primary/advanced split must match the same table."""

    @pytest.mark.parametrize("tool", sorted(CORE_PARAMS))
    def test_schema_primary_matches_core(self, tool: str) -> None:
        import json
        from pathlib import Path

        path = (Path(__file__).resolve().parents[2] / "topdown_agent" / "schemas"
                / "tool-params" / f"{tool}.json")
        if not path.is_file():
            pytest.skip(f"no committed schema for {tool}")
        props = json.loads(path.read_text(encoding="utf-8"))["properties"]
        flagged = {n for n, v in props.items() if v.get("primary")}
        assert flagged == set(CORE_PARAMS[tool]), (
            f"{tool}: regenerate schemas — scripts/generate_tool_param_schemas.py"
        )
