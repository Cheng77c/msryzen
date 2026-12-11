"""Declarative input rules, graph rules, and L4 key_parameters contract for msfragger-closed."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.agent.test_capfix_review_parameters import _node
from topdown_agent.agent.tools._shared import key_run_parameters
from topdown_agent.service import checks, graph_rules, input_rules_checks
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.packs.graph import Binding, GraphView, StepView
from topdown_agent.service.result_checks.l4 import apply_l4_key_parameters, run_l4_checks
from topdown_agent.service.result_checks.models import CheckStatus, L4Input
from topdown_agent.service.specs import TOOL_SPECS

SPEC = TOOL_SPECS["msfragger-closed"]
FASTA_DECOY = ">sp|P00001|T1\nMKWVTFISLLLLFSSAYSR\n>rev_sp|P00001|T1\nRSYASSFLLLLSIFTVWKM\n"
FASTA_TARGET_ONLY = ">sp|P00001|T1\nMKWVTFISLLLLFSSAYSR\n"


def _defaults(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    base = {n: p.default for n, p in SPEC.param_defs.items() if p.default is not None}
    if overrides:
        base.update(overrides)
    return base


def _seed_valid(tmp_path: Path) -> tuple[Path, Path]:
    mz = tmp_path / "a.mzML"
    mz.write_text("<mzML/>\n", encoding="utf-8")
    db = tmp_path / "target_decoy.fasta"
    db.write_text(FASTA_DECOY, encoding="utf-8")
    return mz, db


class TestDeclarativeInputValidation:
    """Every former validate_inputs refusal is expressed via input_rules/param_rules with verbatim bodies."""

    def test_validate_inputs_is_declarative_and_required_groups_preserved(self) -> None:
        meta = SPEC.pack.meta
        assert "input_rules" in meta
        assert "param_rules" in meta
        assert "required_groups" not in meta
        assert "hooks" not in meta
        assert not (SPEC.pack.tool_dir / "hooks.py").exists()
        assert meta["run"]["form"] == "wrapper"
        db_slot = next(s for s in SPEC.inputs if s.role == "database")
        assert db_slot.place == "real" and db_slot.as_ == "param:database_path"
        assert input_rules_checks.declared_required_groups(SPEC) == ("spectra",)

    def test_no_inputs_exact_message(self, tmp_path: Path) -> None:
        _, db = _seed_valid(tmp_path)
        with pytest.raises(InputError) as ei:
            checks.validate_inputs(SPEC, (), _defaults({"database_path": str(db)}))
        assert str(ei.value) == (
            "step 'msfragger-closed' [inputs.count]: "
            "msfragger-closed requires at least one spectra input (mzML)"
        )

    def test_wrong_extension_exact_message(self, tmp_path: Path) -> None:
        _, db = _seed_valid(tmp_path)
        raw = tmp_path / "a.raw"
        raw.write_bytes(b"RAW")
        with pytest.raises(InputError) as ei:
            checks.validate_inputs(SPEC, (raw,), _defaults({"database_path": str(db)}))
        assert str(ei.value) == (
            "step 'msfragger-closed' [inputs.reject_unmatched]: "
            "msfragger-closed input must be mzML/mzXML, got a.raw"
        )

    def test_second_input_wrong_extension_exact_message(self, tmp_path: Path) -> None:
        mz, db = _seed_valid(tmp_path)
        bad = tmp_path / "b.txt"
        bad.write_text("x", encoding="utf-8")
        with pytest.raises(InputError) as ei:
            checks.validate_inputs(SPEC, (mz, bad), _defaults({"database_path": str(db)}))
        assert str(ei.value) == (
            "step 'msfragger-closed' [inputs.reject_unmatched]: "
            "msfragger-closed input must be mzML/mzXML, got b.txt"
        )

    def test_spectra_missing_exact_message(self, tmp_path: Path) -> None:
        _, db = _seed_valid(tmp_path)
        missing = tmp_path / "missing.mzML"
        with pytest.raises(InputError) as ei:
            checks.validate_inputs(SPEC, (missing,), _defaults({"database_path": str(db)}))
        assert str(ei.value) == (
            f"step 'msfragger-closed' [inputs.spectra.exists]: spectra input does not exist: {missing}"
        )

    def test_no_database_param_exact_message(self, tmp_path: Path) -> None:
        mz, _ = _seed_valid(tmp_path)
        with pytest.raises(ParamError) as ei:
            checks.validate_inputs(SPEC, (mz,), _defaults({"database_path": ""}))
        assert str(ei.value) == (
            "step 'msfragger-closed' [DATABASE_MISSING]: "
            "database_path is required (Philosopher decoy FASTA)"
        )

    def test_database_missing_exact_message(self, tmp_path: Path) -> None:
        mz, _ = _seed_valid(tmp_path)
        missing_db = tmp_path / "missing_db.fasta"
        with pytest.raises(ParamError) as ei:
            checks.validate_inputs(SPEC, (mz,), _defaults({"database_path": str(missing_db)}))
        assert str(ei.value) == (
            f"step 'msfragger-closed' [path_params.database_path]: "
            f"database_path does not exist: {missing_db}"
        )

    @pytest.mark.parametrize(
        ("fasta_text", "decoy_prefix"),
        [
            (FASTA_TARGET_ONLY, "rev_"),
            (FASTA_DECOY, "DECOY_"),
        ],
    )
    def test_no_decoy_sequences_exact_message(
        self, tmp_path: Path, fasta_text: str, decoy_prefix: str,
    ) -> None:
        mz, _ = _seed_valid(tmp_path)
        db = tmp_path / "target_decoy.fasta"
        db.write_text(fasta_text, encoding="utf-8")
        with pytest.raises(ParamError) as ei:
            checks.validate_inputs(
                SPEC, (mz,), _defaults({"database_path": str(db), "decoy_prefix": decoy_prefix}),
            )
        assert str(ei.value) == (
            "step 'msfragger-closed' [fasta.has_decoys]: "
            "database_path 'target_decoy.fasta' has no decoy sequences: MSFragger "
            "closed search needs a target+decoy database or the downstream FDR is "
            "meaningless (0 decoys → PeptideProphet/Percolator emit garbage "
            "q-values). Add a step that builds a decoy database to the workflow and "
            "connect it to this search step, or supply a pre-built target+decoy FASTA."
        )


class TestDeclarativeGraphRequires:
    """preflight hook is replaced by declarative graph_requires."""

    def test_preflight_hook_removed_and_graph_requires_enforced(self) -> None:
        assert "hooks" not in SPEC.pack.meta
        assert not hasattr(SPEC, "preflight")
        decoy_step = StepView("decoy", {}, {}, ("decoy_database_producer",), (), False)
        search_bad = StepView(
            "search", {}, {}, ("psm_search",), (Binding("database", "decoy.fasta", "decoy"),), False,
        )
        graph_bad = GraphView({"decoy": decoy_step, "search": search_bad}, (("decoy", "search"),))
        issues = graph_rules.evaluate_step(SPEC, search_bad, graph_bad)
        assert len(issues) == 1
        assert issues[0].code == "DATABASE_EDGE_REQUIRES_TYPED_SPECTRA"
        assert issues[0].field == "steps.search.inputs"
        assert issues[0].message == (
            "step 'search' [require_typed_spectra]: "
            "an explicit database → MSFragger dependency requires a typed spectra binding "
            "(for example workflow.raw or convert.mzML): add bind_input(step_id='search', "
            "role='spectra', source='workflow.raw') on the search step itself; the decoy step "
            "takes only the FASTA"
        )

        search_ok = StepView(
            "search", {}, {}, ("psm_search",),
            (Binding("database", "decoy.fasta", "decoy"), Binding("spectra", "workflow.raw", None)),
            False,
        )
        graph_ok = GraphView({"decoy": decoy_step, "search": search_ok}, (("decoy", "search"),))
        assert graph_rules.evaluate_step(SPEC, search_ok, graph_ok) == []


class TestL4KeyParameters:
    """key_parameters hook is replaced by advisory L4 script + checks[].key_parameters."""

    def test_key_parameters_hook_removed(self) -> None:
        assert "hooks" not in SPEC.pack.meta
        assert not hasattr(SPEC, "key_parameters")

    @pytest.mark.parametrize(
        ("overrides", "expected_facts", "expected_key", "expected_val", "omitted"),
        [
            (
                {"precursor_mass_lower_da": -100.0, "precursor_mass_upper_da": 500.0},
                {"precursor_window": {"lower": -100.0, "upper": 500.0, "unit": "Da"}},
                "precursor_window",
                {"lower": -100.0, "upper": 500.0, "unit": "Da"},
                "precursor_tolerance_ppm",
            ),
            (
                {"extra_params": "precursor_mass_lower = -50\nprecursor_mass_upper = 100"},
                {"precursor_window": {"lower": -50.0, "upper": 100.0, "unit": "ppm"}},
                "precursor_window",
                {"lower": -50.0, "upper": 100.0, "unit": "ppm"},
                "precursor_tolerance_ppm",
            ),
            (
                {"extra_params": "fragment_mass_tolerance = 0.5\nfragment_mass_units = 0"},
                {"fragment_tolerance": {"value": 0.5, "unit": "Da"}},
                "fragment_tolerance",
                {"value": 0.5, "unit": "Da"},
                "fragment_tolerance_ppm",
            ),
            (
                {"extra_params": "precursor_mass_units = 99"},
                {"precursor_window": "已由扩展参数覆盖，见运行参数"},
                "precursor_window",
                "已由扩展参数覆盖，见运行参数",
                "precursor_tolerance_ppm",
            ),
            (
                {"extra_params": "fragment_mass_units = bad"},
                {"fragment_tolerance": "已由扩展参数覆盖，见运行参数"},
                "fragment_tolerance",
                "已由扩展参数覆盖，见运行参数",
                "fragment_tolerance_ppm",
            ),
        ],
    )
    async def test_l4_check_computes_effective_windows_and_overlays_receipt(
        self,
        tmp_path: Path,
        overrides: dict[str, Any],
        expected_facts: dict[str, Any],
        expected_key: str,
        expected_val: Any,
        omitted: str,
    ) -> None:
        node, used = _node(overrides)
        out = run_l4_checks(L4Input(spec=SPEC, output_root=tmp_path, output_files=(), params=used))
        assert out.results and out.results[0].status is CheckStatus.PASSED
        assert out.facts == expected_facts
        node.metadata["execution"]["facts"] = out.facts
        [row] = await key_run_parameters([node], None)
        assert row["parameters"][expected_key] == expected_val
        assert omitted not in row["parameters"]

    def test_standard_closed_search_emits_no_override_facts(self, tmp_path: Path) -> None:
        _, used = _node({})
        out = run_l4_checks(L4Input(spec=SPEC, output_root=tmp_path, output_files=(), params=used))
        assert out.results and out.results[0].status is CheckStatus.PASSED
        assert out.facts == {}
        base_params = {"precursor_tolerance_ppm": 20.0, "fragment_tolerance_ppm": 20.0}
        assert apply_l4_key_parameters(SPEC, base_params, out.facts) == base_params
