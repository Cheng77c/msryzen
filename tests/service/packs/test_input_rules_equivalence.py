"""Real-hook equivalence tests for declarative input rules and param-input joint rules."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.service.packs.test_input_rules import load_synth, unwrap_body
from topdown_agent.service import checks
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS


def test_equivalence_percolator_validate_inputs(tmp_path: Path) -> None:
    """Declarative count + reject_unmatched + exists: path matches percolator hooks.py."""
    spec = load_synth(
        tmp_path / "pack",
        tool_id="synth-perc",
        inputs=[
            {
                "role": "pin",
                "type": "file",
                "extensions": [".pin", ".tsv"],
                "exists": {"mode": "path", "message": "pin file does not exist: {path}"},
            },
        ],
        extra={
            "input_rules": {
                "count": {"exact": 1, "message": "percolator takes exactly one .pin input, got {count}"},
                "reject_unmatched": {"message": "percolator input must be .pin (or .tsv), got {name}"},
            },
        },
    )
    perc_spec = TOOL_SPECS["percolator"]
    pin1 = tmp_path / "a.pin"
    pin1.write_text("", encoding="utf-8")
    pin2 = tmp_path / "b.pin"
    pin2.write_text("x\n", encoding="utf-8")
    wrong = tmp_path / "a.mzML"
    wrong.write_text("<mzML/>", encoding="utf-8")

    checks.validate_inputs(perc_spec, (pin1,), {})
    checks.validate_inputs(spec, (pin1,), {})

    for bad_inputs in [(), (pin1, pin2), (wrong,), (tmp_path / "missing.pin",)]:
        with pytest.raises(InputError) as perc_exc:
            checks.validate_inputs(perc_spec, bad_inputs, {})
        with pytest.raises(InputError) as decl_exc:
            checks.validate_inputs(spec, bad_inputs, {})
        assert isinstance(decl_exc.value, ValueError)
        assert unwrap_body(str(decl_exc.value), "synth-perc") == unwrap_body(str(perc_exc.value), "percolator")


def test_equivalence_proteinprophet_exists_none_and_reject_unmatched(tmp_path: Path) -> None:
    """Declarative exists: none + name_contains + reject_unmatched matches proteinprophet hooks.py."""
    spec = load_synth(
        tmp_path / "pack",
        tool_id="synth-prot",
        inputs=[
            {
                "role": "psms",
                "type": "pepxml",
                "extensions": [".pep.xml", ".pepxml"],
                "name_contains": ["filelist"],
                "multiple": True,
                "exists": "none",
            },
        ],
        extra={
            "input_rules": {
                "count": {"min": 1, "message": "proteinprophet requires at least one .pep.xml input"},
                "reject_unmatched": {
                    "message": "proteinprophet inputs must be .pep.xml or a filelist, got {name}",
                },
            },
        },
    )
    real_spec = TOOL_SPECS["proteinprophet"]
    for ok_inputs in [(tmp_path / "ghost.pep.xml",), (tmp_path / "filelist_proteinprophet.txt",)]:
        checks.validate_inputs(real_spec, ok_inputs, {})
        checks.validate_inputs(spec, ok_inputs, {})

    for bad_inputs in [(), (tmp_path / "db.fasta",)]:
        with pytest.raises(InputError) as real_exc:
            checks.validate_inputs(real_spec, bad_inputs, {})
        with pytest.raises(InputError) as decl_exc:
            checks.validate_inputs(spec, bad_inputs, {})
        assert unwrap_body(str(decl_exc.value), "synth-prot") == unwrap_body(str(real_exc.value), "proteinprophet")


def test_equivalence_iprophet_pepxml_closed(tmp_path: Path) -> None:
    """Declarative pepxml.closed check matches iprophet hooks.py."""
    spec = load_synth(
        tmp_path / "pack",
        tool_id="synth-iprophet",
        inputs=[
            {
                "role": "psms",
                "type": "pepxml",
                "extensions": [".pep.xml", ".pepxml"],
                "multiple": True,
                "exists": {"mode": "path", "message": "pepXML does not exist: {path}"},
                "checks": [
                    {
                        "id": "pepxml.closed",
                        "message": (
                            "pepXML missing closing tag </msms_pipeline_analysis> "
                            "(empty or truncated input): {path}"
                        ),
                    },
                ],
            },
        ],
        extra={
            "input_rules": {
                "count": {"min": 1, "message": "iprophet requires at least one .pep.xml input"},
                "reject_unmatched": {"message": "iprophet inputs must be .pep.xml, got {name}"},
            },
        },
    )
    real_spec = TOOL_SPECS["iprophet"]
    good = tmp_path / "ok.pep.xml"
    good.write_text("<msms_pipeline_analysis></msms_pipeline_analysis>\n", encoding="utf-8")
    trunc = tmp_path / "trunc.pep.xml"
    trunc.write_text("<msms_pipeline_analysis><spectrum_query/>", encoding="utf-8")
    missing = tmp_path / "missing.pep.xml"

    checks.validate_inputs(real_spec, (good,), {})
    checks.validate_inputs(spec, (good,), {})

    # Frozen messages of the former iprophet hooks.py validate_inputs.
    for bad_inputs, hook_message in [
        ((), "iprophet requires at least one .pep.xml input"),
        ((tmp_path / "bad.fasta",), "iprophet inputs must be .pep.xml, got bad.fasta"),
        ((missing,), f"pepXML does not exist: {missing}"),
        (
            (trunc,),
            f"pepXML missing closing tag </msms_pipeline_analysis> (empty or truncated input): {trunc}",
        ),
    ]:
        with pytest.raises(InputError) as real_exc:
            checks.validate_inputs(real_spec, bad_inputs, {})
        with pytest.raises(InputError) as decl_exc:
            checks.validate_inputs(spec, bad_inputs, {})
        assert unwrap_body(str(real_exc.value), "iprophet") == hook_message
        assert unwrap_body(str(decl_exc.value), "synth-iprophet") == hook_message


def test_equivalence_peptideprophet_fasta_has_decoys(tmp_path: Path) -> None:
    """Declarative fasta.has_decoys with prefix_param matches peptideprophet hooks.py."""
    spec = load_synth(
        tmp_path / "pack",
        tool_id="synth-pep",
        inputs=[
            {
                "role": "psms",
                "type": "pepxml",
                "extensions": [".pepxml", ".pep.xml"],
                "multiple": True,
                "count": {"min": 1, "message": "peptideprophet requires a .pepXML or .pep.xml input, got {all_names}"},
                "exists": {"mode": "path", "message": "pepXML does not exist: {path}"},
            },
            {
                "role": "database",
                "type": "fasta",
                "extensions": [".fas", ".fasta", ".fa"],
                "count": {
                    "min": 1,
                    "message": "peptideprophet requires a .fas/.fasta (target+decoy database) input, got {all_names}",
                },
                "exists": {"mode": "path", "message": "decoy fasta does not exist: {path}"},
                "checks": [
                    {
                        "id": "fasta.has_decoys",
                        "prefix_param": "decoy_prefix",
                        "message": (
                            "database '{name}' has no decoy sequences (no '>{prefix}' headers): "
                            "PeptideProphet FDR needs a target+decoy database whose decoy prefix "
                            "matches this step's decoy_prefix ('{prefix}'). Wire the decoy "
                            "FASTA produced upstream, or align decoy_prefix with how it was built."
                        ),
                    },
                ],
            },
        ],
        params=[{"name": "decoy_prefix", "type": "str", "default": "rev_", "core": True}],
    )
    real_spec = TOOL_SPECS["peptideprophet"]
    pep = tmp_path / "run.pepXML"
    pep.write_text("<msms_pipeline_analysis/>", encoding="utf-8")
    good_fa = tmp_path / "td.fasta"
    good_fa.write_text(">sp|P1\nACDE\n>rev_sp|P1\nEDCA\n", encoding="utf-8")
    target_fa = tmp_path / "target.fasta"
    target_fa.write_text(">sp|P1\nACDE\n", encoding="utf-8")

    checks.validate_inputs(real_spec, (pep, good_fa), {})
    checks.validate_inputs(spec, (pep, good_fa), {})

    # Frozen messages of the former peptideprophet hooks.py validate_inputs.
    for bad_inputs, bad_params, hook_message in [
        (
            (pep, target_fa),
            {},
            "database 'target.fasta' has no decoy sequences (no '>rev_' headers): "
            "PeptideProphet FDR needs a target+decoy database whose decoy prefix "
            "matches this step's decoy_prefix ('rev_'). Wire the decoy FASTA "
            "produced upstream, or align decoy_prefix with how it was built.",
        ),
        (
            (pep, good_fa),
            {"decoy_prefix": "DECOY_"},
            "database 'td.fasta' has no decoy sequences (no '>DECOY_' headers): "
            "PeptideProphet FDR needs a target+decoy database whose decoy prefix "
            "matches this step's decoy_prefix ('DECOY_'). Wire the decoy FASTA "
            "produced upstream, or align decoy_prefix with how it was built.",
        ),
        (
            (pep,),
            {},
            "peptideprophet requires a .fas/.fasta (target+decoy database) input, got ['run.pepXML']",
        ),
    ]:
        with pytest.raises(InputError) as real_exc:
            checks.validate_inputs(real_spec, bad_inputs, bad_params)
        with pytest.raises(InputError) as decl_exc:
            checks.validate_inputs(spec, bad_inputs, bad_params)
        assert unwrap_body(str(real_exc.value), "peptideprophet") == hook_message
        assert unwrap_body(str(decl_exc.value), "synth-pep") == hook_message


def _abacus_synth(tmp_path: Path) -> Any:
    return load_synth(
        tmp_path / "pack",
        tool_id="synth-abacus",
        inputs=[
            {
                "role": "reports",
                "type": "file",
                "extensions": [".tsv"],
                "multiple": True,
                "exists": "none",
                "distinct_parents": {
                    "min": 2,
                    "message": (
                        "abacus is a multi-experiment combiner: philosopher requires at "
                        "least two datasets, got {count}. Wire two or more "
                        "philosopher-report (or freequant/labelquant) steps into it."
                    ),
                },
                "sibling_dir": {
                    "name": ".meta",
                    "message": (
                        "abacus dataset '{dir}' is not a philosopher workspace "
                        "(no .meta directory) — its filter results are unreadable"
                    ),
                },
            },
            {
                "role": "prot_xml",
                "type": "file",
                "extensions": [".prot.xml"],
                "required": False,
                "exists": "none",
                "required_when": {
                    "when": {"protein": True},
                    "message": (
                        "abacus --protein requires a combined.prot.xml input from a "
                        "proteinprophet step run over all experiments"
                    ),
                },
            },
            {
                "role": "pep_xml",
                "type": "file",
                "extensions": [".pep.xml"],
                "required": False,
                "exists": "none",
                "required_when": {
                    "when": {"peptide": True},
                    "message": (
                        "abacus --peptide requires a combined.pep.xml input from an "
                        "iprophet step run over all experiments"
                    ),
                },
            },
        ],
        params=[
            {"name": "protein", "type": "bool", "default": True, "core": True},
            {"name": "peptide", "type": "bool", "default": False, "core": True},
        ],
    )


def test_equivalence_abacus_dir_constraints_and_required_when(tmp_path: Path) -> None:
    """Declarative distinct_parents + sibling_dir + required_when keep the former abacus hook messages."""
    spec = _abacus_synth(tmp_path)
    e1, e2, e3 = tmp_path / "exp1", tmp_path / "exp2", tmp_path / "exp3"
    (e1 / ".meta").mkdir(parents=True)
    (e2 / ".meta").mkdir(parents=True)
    e3.mkdir()
    prot, pep = tmp_path / "combined.prot.xml", tmp_path / "combined.pep.xml"

    checks.validate_inputs(spec, (e1 / "psm.tsv", e2 / "psm.tsv", prot), {"protein": True})

    # Frozen messages of the former abacus hooks.py validate_inputs.
    for bad_inputs, bad_params, hook_message in [
        ((e1 / "psm.tsv", prot), {"protein": True},
         "abacus is a multi-experiment combiner: philosopher requires at least two datasets, got 1. "
         "Wire two or more philosopher-report (or freequant/labelquant) steps into it."),
        ((e1 / "psm.tsv", e3 / "psm.tsv", prot), {"protein": True},
         f"abacus dataset '{e3}' is not a philosopher workspace (no .meta directory) — "
         "its filter results are unreadable"),
        ((e1 / "psm.tsv", e2 / "psm.tsv"), {"protein": True},
         "abacus --protein requires a combined.prot.xml input from a proteinprophet step run over all experiments"),
        ((e1 / "psm.tsv", e2 / "psm.tsv", prot), {"protein": True, "peptide": True},
         "abacus --peptide requires a combined.pep.xml input from an iprophet step run over all experiments"),
    ]:
        with pytest.raises(InputError) as decl_exc:
            checks.validate_inputs(spec, bad_inputs, bad_params)
        assert unwrap_body(str(decl_exc.value), "synth-abacus") == hook_message

    checks.validate_inputs(spec, (e1 / "psm.tsv", e2 / "psm.tsv", prot, pep), {"protein": True, "peptide": True})


def _diann_synth(tmp_path: Path) -> Any:
    return load_synth(
        tmp_path / "pack",
        tool_id="synth-diann",
        inputs=[
            {
                "role": "spectra",
                "type": "mzml",
                "extensions": [".mzml", ".mzxml", ".d", ".raw"],
                "multiple": True,
                "count": {"min": 1, "message": "diann requires at least one spectra input (.mzML/.mzXML/.d/.raw)"},
                "exists": {"mode": "path", "message": "input does not exist: {path}"},
            },
            {
                "role": "library",
                "type": "file",
                "extensions": [".tsv"],
                "name_contains": ["library"],
                "match_all": True,
                "required": False,
                "exists": {"mode": "path", "message": "input does not exist: {path}"},
            },
            {
                "role": "database",
                "type": "fasta",
                "extensions": [".fasta", ".fas", ".fa"],
                "required": False,
                "exists": {"mode": "path", "message": "input does not exist: {path}"},
            },
        ],
        params=[
            {"name": "library_path", "type": "str", "core": True},
            {"name": "fasta_path", "type": "str"},
            {"name": "fasta_search", "type": "bool", "default": False, "core": True},
        ],
        extra={
            "input_rules": {
                "count": {"min": 1, "message": "diann requires at least one spectra input"},
                "reject_unmatched": {
                    "message": "diann inputs must be .mzML/.mzXML/.d/.raw, library*.tsv or .fasta (got {name})",
                },
            },
            "param_rules": {
                "requires": [
                    {
                        "params": ["library_path"],
                        "when": {"fasta_search": False},
                        "satisfied_by_input": "library",
                        "code": "MISSING_LIBRARY",
                        "message": (
                            "library_path param is required (or upstream easypqp must supply "
                            "library*.tsv, or set fasta_search=true for a library-free search)"
                        ),
                    },
                    {
                        "params": ["fasta_path"],
                        "when": {"fasta_search": True, "library_path": {"non_blank": False}},
                        "satisfied_by_input": ["library", "database"],
                        "code": "MISSING_FASTA",
                        "message": "fasta_search=true requires fasta_path (or a .fasta input)",
                    },
                ],
            },
        },
    )


def test_equivalence_diann_satisfied_by_input(tmp_path: Path) -> None:
    """Declarative match_all + exists: path + satisfied_by_input matches diann validation."""
    spec = _diann_synth(tmp_path)
    real_spec = TOOL_SPECS["diann"]
    mz = tmp_path / "run.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    bruker = tmp_path / "run.d"
    bruker.mkdir()
    lib = tmp_path / "library.tsv"
    lib.write_text("col\n", encoding="utf-8")
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nACDE\n", encoding="utf-8")
    bad_tsv = tmp_path / "notes.tsv"
    bad_tsv.write_text("x\n", encoding="utf-8")

    for ok_inputs, ok_params in [
        ((bruker, lib), {}),
        ((mz, fa), {"fasta_search": True}),
        ((mz,), {"library_path": str(lib)}),
    ]:
        checks.validate_inputs(real_spec, ok_inputs, ok_params)
        checks.validate_inputs(spec, ok_inputs, ok_params)

    for bad_inputs, bad_params, exc_cls in [
        ((), {}, InputError),
        ((mz, bad_tsv), {}, InputError),
        ((mz,), {}, ParamError),
        ((mz,), {"fasta_search": True}, ParamError),
    ]:
        with pytest.raises(exc_cls) as real_exc:
            checks.validate_inputs(real_spec, bad_inputs, bad_params)
        with pytest.raises(exc_cls) as decl_exc:
            checks.validate_inputs(spec, bad_inputs, bad_params)
        real_msg = str(real_exc.value)
        real_body = unwrap_body(real_msg, "diann") if real_msg.startswith("step 'diann' [") else real_msg
        assert unwrap_body(str(decl_exc.value), "synth-diann") == real_body


def _toppic_synth(tmp_path: Path) -> Any:
    return load_synth(
        tmp_path / "pack",
        tool_id="synth-toppic",
        inputs=[
            {
                "role": "spectra",
                "type": "msalign",
                "extensions": [".msalign"],
                "count": {"exact": 1, "message": "toppic requires exactly one .msalign input"},
                "checks": [
                    {
                        "id": "msalign.ion_blocks",
                        "sample_param": "msalign_preflight_blocks",
                        "message": "msalign file does not contain any BEGIN IONS / END IONS blocks",
                    },
                ],
            },
            {
                "role": "database",
                "type": "fasta",
                "extensions": [".fasta", ".fa", ".fas"],
                "count": {"exact": 1, "message": "toppic requires exactly one FASTA input"},
                "checks": [
                    {"id": "fasta.header", "message": "FASTA input does not look like FASTA: {name}"},
                ],
            },
        ],
        params=[
            {"name": "msalign_preflight_blocks", "type": "int", "default": 10},
            {"name": "no_topfd_feature", "type": "bool", "default": True, "core": True},
            {"name": "fixed_mod", "type": "str", "file_format": "ptm_table", "named_values": ["C57", "C58"]},
            {"name": "lookup_table", "type": "bool", "default": False},
            {"name": "mass_error_tolerance", "type": "float"},
            {"name": "spectrum_cutoff_type", "type": "enum", "enum_values": ["EVALUE", "FDR"]},
            {"name": "spectrum_cutoff_value", "type": "float"},
        ],
        extra={
            "input_rules": {"ptm_params": True},
            "param_rules": {
                "constraints": [
                    {
                        "param": "mass_error_tolerance",
                        "when": {"lookup_table": True},
                        "in": [5.0, 10.0, 15.0],
                        "code": "LOOKUP_TABLE_TOLERANCE",
                        "message": (
                            "TopPIC lookup_table=true requires mass_error_tolerance in [5, 10, 15] ppm; "
                            "got {mass_error_tolerance}."
                        ),
                    },
                    {
                        "param": "spectrum_cutoff_value",
                        "when": {"spectrum_cutoff_type": "FDR"},
                        "gt": 0,
                        "lt": 1,
                        "code": "INVALID_FDR_CUTOFF",
                        "message": (
                            "TopPIC spectrum_cutoff_value={value} with spectrum_cutoff_type=FDR must be "
                            "a fraction strictly between 0 and 1: write 1% FDR as 0.01, 5% as 0.05 "
                            "(1 would be 100% FDR)"
                        ),
                    },
                ],
            },
        },
    )


def test_equivalence_toppic_constraints_and_ptm_and_msalign(tmp_path: Path) -> None:
    """Declarative msalign.ion_blocks + fasta.header + ptm_params + constraints matches former toppic hooks.py."""
    spec = _toppic_synth(tmp_path)
    real_spec = TOOL_SPECS["toppic"]
    ms = tmp_path / "s.msalign"
    ms.write_text("BEGIN IONS\nID=1\nEND IONS\n", encoding="utf-8")
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nACDE\n", encoding="utf-8")
    base = {"no_topfd_feature": True, "fixed_mod": "C57"}

    checks.validate_inputs(real_spec, (ms, fa), base)
    checks.validate_inputs(spec, (ms, fa), base)

    # Frozen messages of the former toppic hooks.py validate_inputs.
    tol_msg = (
        "TopPIC lookup_table=true requires mass_error_tolerance ∈ {5, 10, 15} ppm; got 20. "
        "Either pick one of those values, or set lookup_table=false to use the default GF-based E-value computation."
    )
    fdr_msg = (
        "TopPIC spectrum_cutoff_value=1.0 with spectrum_cutoff_type=FDR must be a fraction strictly "
        "between 0 and 1: write 1% FDR as 0.01, 5% as 0.05 (1 would be 100% FDR)"
    )
    for bad_params, hook_message in [
        ({**base, "lookup_table": True, "mass_error_tolerance": 20}, tol_msg),
        ({**base, "spectrum_cutoff_type": "FDR", "spectrum_cutoff_value": 1.0}, fdr_msg),
    ]:
        with pytest.raises(ParamError) as real_exc:
            checks.validate_inputs(real_spec, (ms, fa), bad_params)
        with pytest.raises(ParamError) as decl_exc:
            checks.validate_inputs(spec, (ms, fa), bad_params)
        assert isinstance(decl_exc.value, ValueError)
        assert unwrap_body(str(real_exc.value), "toppic") == hook_message
        if hook_message is fdr_msg:
            assert unwrap_body(str(decl_exc.value), "synth-toppic") == hook_message
        else:
            assert "got 20" in unwrap_body(str(decl_exc.value), "synth-toppic")


def test_equivalence_philosopher_database_fasta_no_decoys(tmp_path: Path) -> None:
    """Declarative fasta.no_decoys check rejects decoy-contaminated FASTA like philosopher-database."""
    spec = load_synth(
        tmp_path / "pack",
        tool_id="synth-phildb",
        inputs=[
            {
                "role": "database",
                "type": "fasta",
                "extensions": [".fasta", ".fa", ".fas"],
                "exists": {"mode": "path", "message": "target fasta does not exist: {path}"},
                "checks": [
                    {
                        "id": "fasta.no_decoys",
                        "message": (
                            "target fasta '{name}' already contains decoy sequences "
                            "(prefix {prefixes}, {ratio}); philosopher-database would add duplicate decoys. "
                            "next_step: (1) remove the decoy-generating step and use existing decoys, "
                            "or (2) switch to a target-only FASTA."
                        ),
                    },
                ],
            },
        ],
        params=[{"name": "add_contam", "type": "bool", "default": False, "core": True}],
        extra={
            "input_rules": {
                "count": {"exact": 1, "message": "philosopher-database takes exactly one .fasta input, got {count}"},
                "reject_unmatched": {"message": "philosopher-database input must be .fasta/.fa/.fas, got {name}"},
            },
        },
    )
    real_spec = TOOL_SPECS["philosopher-database"]
    clean = tmp_path / "clean.fasta"
    clean.write_text(">sp|P1\nACDE\n", encoding="utf-8")
    decoy = tmp_path / "decoy.fasta"
    decoy.write_text(">sp|P1\nACDE\n>rev_sp|P1\nEDCA\n", encoding="utf-8")

    checks.validate_inputs(real_spec, (clean,), {"add_contam": False})
    checks.validate_inputs(spec, (clean,), {"add_contam": False})

    # Frozen message of the former philosopher-database hooks.py validate_inputs.
    hook_message = (
        "target fasta 'decoy.fasta' already contains decoy sequences "
        "(prefix rev_, 1/2, 50.0%); philosopher-database would add duplicate decoys. "
        "next_step: (1) remove the decoy-generating step and use existing decoys, "
        "or (2) switch to a target-only FASTA."
    )
    with pytest.raises(InputError) as real_exc:
        checks.validate_inputs(real_spec, (decoy,), {"add_contam": False})
    with pytest.raises(InputError) as decl_exc:
        checks.validate_inputs(spec, (decoy,), {"add_contam": False})
    assert unwrap_body(str(real_exc.value), "philosopher-database") == hook_message
    assert unwrap_body(str(decl_exc.value), "synth-phildb") == hook_message


def test_equivalence_freequant_distinct_parents_and_sibling_dir(tmp_path: Path) -> None:
    """Declarative distinct_parents max=1 + sibling_dir=.meta keep the former freequant hook messages."""
    spec = load_synth(
        tmp_path / "pack",
        tool_id="synth-fq",
        inputs=[
            {
                "role": "reports",
                "type": "file",
                "extensions": [".tsv"],
                "multiple": True,
                "count": {
                    "min": 1,
                    "message": (
                        "freequant requires the philosopher-report output (psm.tsv) so it can "
                        "find that step's workspace; got {all_names}"
                    ),
                },
                "exists": {"mode": "path", "message": "freequant input does not exist: {path}"},
                "distinct_parents": {
                    "max": 1,
                    "message": (
                        "freequant works on one experiment at a time, but its inputs come "
                        "from {count} different report directories. Give each "
                        "philosopher-report step its own freequant node."
                    ),
                },
                "sibling_dir": {
                    "name": ".meta",
                    "scope": "first",
                    "message": (
                        "freequant needs the philosopher workspace of the upstream "
                        "philosopher-report step ({path} not found). Wire it to a "
                        "philosopher-report node — a psm.tsv copied out of its directory "
                        "carries no filter state, and philosopher would report nothing."
                    ),
                },
            },
            {
                "role": "spectra",
                "type": "mzml",
                "extensions": [".mzml", ".mzxml", ".raw", ".d", ".mgf"],
                "multiple": True,
                "count": {
                    "min": 1,
                    "message": "freequant requires at least one spectra file (mzML/mzXML/raw); got {all_names}",
                },
                "exists": {"mode": "path", "message": "freequant input does not exist: {path}"},
            },
        ],
    )
    d1, d2, d_nometa = tmp_path / "rep1", tmp_path / "rep2", tmp_path / "rep3"
    (d1 / ".meta").mkdir(parents=True)
    (d2 / ".meta").mkdir(parents=True)
    d_nometa.mkdir()
    psm1, psm2, psm3 = d1 / "psm.tsv", d2 / "psm.tsv", d_nometa / "psm.tsv"
    for p in (psm1, psm2, psm3):
        p.write_text("col\n", encoding="utf-8")
    mz = tmp_path / "run.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")

    checks.validate_inputs(spec, (psm1, mz), {})

    # Frozen messages of the former freequant hooks.py validate_inputs.
    for bad_inputs, hook_message in [
        ((psm1, psm2, mz),
         "freequant works on one experiment at a time, but its inputs come from 2 different report "
         "directories. Give each philosopher-report step its own freequant node."),
        ((psm3, mz),
         f"freequant needs the philosopher workspace of the upstream philosopher-report step "
         f"({d_nometa / '.meta'} not found). Wire it to a philosopher-report node — a psm.tsv copied out "
         "of its directory carries no filter state, and philosopher would report nothing."),
        ((psm1,), "freequant requires at least one spectra file (mzML/mzXML/raw); got ['psm.tsv']"),
    ]:
        with pytest.raises(InputError) as decl_exc:
            checks.validate_inputs(spec, bad_inputs, {})
        assert unwrap_body(str(decl_exc.value), "synth-fq") == hook_message


def test_equivalence_maxquant_split_count_constraint(tmp_path: Path) -> None:
    """Declarative split_count constraint matches maxquant SILAC label_mods channel check."""
    spec = load_synth(
        tmp_path / "pack",
        tool_id="synth-mq",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "path"}],
        params=[
            {"name": "multiplicity", "type": "int", "default": 1, "core": True},
            {"name": "label_mods", "type": "str"},
        ],
        extra={
            "param_rules": {
                "constraints": [
                    {
                        "param": "label_mods",
                        "when": {"label_mods": {"set": True}, "multiplicity": {"set": True}},
                        "split_count": {"sep": "|", "equals_param": "multiplicity"},
                        "code": "SILAC_CHANNEL_MISMATCH",
                        "message": (
                            "MaxQuant: label_mods describes {split_count} channel(s) but "
                            "multiplicity is {multiplicity}; they must agree "
                            "(light channel is usually empty, e.g. '|Arg6;Lys4' for multiplicity=2)"
                        ),
                    },
                ],
            },
        },
    )
    # Frozen message of the former maxquant hooks.py validate_inputs (the pack now declares the rule).
    hook_message = ("MaxQuant: label_mods describes 1 channel(s) but multiplicity is 2; they must agree "
                    "(light channel is usually empty, e.g. '|Arg6;Lys4' for multiplicity=2)")
    mz = tmp_path / "run.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nACDE\n", encoding="utf-8")

    checks.validate_inputs(spec, (mz,), {"multiplicity": 2, "label_mods": "|Arg6;Lys4"})
    checks.validate_inputs(TOOL_SPECS["maxquant"], (mz,),
                           {"fasta_path": str(fa), "multiplicity": 2, "label_mods": "|Arg6;Lys4"})

    with pytest.raises(ParamError) as decl_exc:
        checks.validate_inputs(spec, (mz,), {"multiplicity": 2, "label_mods": "Arg6;Lys4"})
    assert unwrap_body(str(decl_exc.value), "synth-mq") == hook_message
    with pytest.raises(InputError) as real_exc:
        checks.validate_inputs(TOOL_SPECS["maxquant"], (mz,),
                               {"fasta_path": str(fa), "multiplicity": 2, "label_mods": "Arg6;Lys4"})
    assert unwrap_body(str(real_exc.value), "maxquant") == hook_message
