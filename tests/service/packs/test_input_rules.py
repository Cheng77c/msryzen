"""Tests for declarative input validation rules, content precheckers, and param-input joint rules."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import checks, input_rules, packs
from topdown_agent.service.models import InputError, ParamError, ToolError, ValidationError
from topdown_agent.service.toolpacks import ToolpackError


def suite_doc(suite_id: str = "input-rules-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }


def load_synth(
    tmp_path: Path,
    *,
    tool_id: str = "demo-validate",
    inputs: list[dict[str, Any]],
    supported_exts: list[str] | None = None,
    params: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> Any:
    suite = suite_doc()
    suite_dir = tmp_path / suite["id"] / suite["version"]
    tdir = suite_dir / "tools" / tool_id
    tdir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    exts = supported_exts or sorted({
        ext for slot in inputs for ext in (slot.get("extensions") or [])
    }) or [".mzML"]
    meta: dict[str, Any] = {
        "id": tool_id,
        "label": "Demo Validate Tool",
        "summary": "Synthetic pack for input_rules tests",
        "family": ["top-down", "convert"],
        "binary": {"program": "demo-validate-bin"},
        "supported_input_extensions": exts,
        "inputs": inputs,
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": params or [{"name": "threads", "type": "int", "default": 1, "core": True}],
        "run": {
            "form": "command",
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": inputs[0]["role"], "extensions": inputs[0].get("extensions", [".mzML"])}],
                "output": {"name": "out.tsv"},
            },
        },
    }
    if extra:
        meta.update(extra)
    (tdir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return packs.load_builtin(tmp_path, platform="linux-64")[tool_id]


def unwrap_body(message: str, step: str) -> str:
    prefix = f"step '{step}' ["
    assert message.startswith(prefix), f"Missing §5.2.1 prefix: {message!r}"
    _, sep, body = message.partition("]: ")
    assert sep == "]: ", f"Malformed §5.2.1 prefix: {message!r}"
    return body


# ── Error hierarchy ──────────────────────────────────────────────────────────


def test_input_and_param_errors_are_value_and_validation_error_subclasses() -> None:
    """Declarative InputError and ParamError inherit from both ValidationError and ValueError."""
    assert issubclass(InputError, ValueError)
    assert issubclass(ParamError, ValueError)
    assert issubclass(InputError, ValidationError)
    assert issubclass(ParamError, ValidationError)
    assert issubclass(InputError, ToolError)
    assert issubclass(ParamError, ToolError)

    ie = InputError("bad input")
    pe = ParamError("bad param")
    assert isinstance(ie, ValueError) and str(ie) == "bad input"
    assert isinstance(pe, ValueError) and str(pe) == "bad param"
    assert type(ie).__name__ == "InputError"
    assert type(pe).__name__ == "ParamError"


# ── Cardinality, reject_unmatched, exists, allow_empty ───────────────────────


def test_count_reject_unmatched_exists_and_allow_empty(tmp_path: Path) -> None:
    """Slot count (exact/min/max), reject_unmatched, exists modes, and allow_empty work as declared."""
    spec = load_synth(
        tmp_path / "pack1",
        tool_id="demo-card",
        inputs=[
            {
                "role": "spectra",
                "type": "mzml",
                "extensions": [".mzML", ".d"],
                "count": {"min": 1, "max": 2, "message": "need 1-2 spectra, got {count}"},
                "exists": "path",
            },
            {
                "role": "optional_note",
                "type": "file",
                "extensions": [".txt"],
                "required": False,
                "exists": "file",
                "allow_empty": True,
            },
        ],
        extra={"input_rules": {"reject_unmatched": {"message": "unexpected file: {name}"}}},
    )
    mz = tmp_path / "a.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    bruker = tmp_path / "run.d"
    bruker.mkdir()
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("", encoding="utf-8")

    checks.validate_inputs(spec, (mz, bruker, empty_txt), {})

    mz2 = tmp_path / "b.mzML"
    mz2.write_text("<mzML/>", encoding="utf-8")
    with pytest.raises(InputError) as exc_max:
        checks.validate_inputs(spec, (mz, mz2, bruker), {})
    assert unwrap_body(str(exc_max.value), "demo-card") == "need 1-2 spectra, got 3"

    csv = tmp_path / "extra.csv"
    csv.write_text("a,b\n", encoding="utf-8")
    with pytest.raises(InputError) as exc_unmatched:
        checks.validate_inputs(spec, (mz, csv), {})
    assert unwrap_body(str(exc_unmatched.value), "demo-card") == "unexpected file: extra.csv"


def test_exists_none_and_dir_modes(tmp_path: Path) -> None:
    """exists: none skips filesystem stat; exists: dir enforces non-empty directory."""
    spec_none = load_synth(
        tmp_path / "pack-none",
        tool_id="demo-none",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
    )
    checks.validate_inputs(spec_none, (tmp_path / "ghost.mzML",), {})

    spec_dir = load_synth(
        tmp_path / "pack-dir",
        tool_id="demo-dir",
        inputs=[{"role": "raw", "type": "bruker_d", "extensions": [".d"], "exists": "dir"}],
    )
    empty_d = tmp_path / "empty.d"
    empty_d.mkdir()
    with pytest.raises(InputError, match="step 'demo-dir'"):
        checks.validate_inputs(spec_dir, (empty_d,), {})

    (empty_d / "analysis.tdf").write_bytes(b"data")
    checks.validate_inputs(spec_dir, (empty_d,), {})

    not_a_dir = tmp_path / "file.d"
    not_a_dir.write_text("not dir", encoding="utf-8")
    with pytest.raises(InputError, match="not a directory"):
        checks.validate_inputs(spec_dir, (not_a_dir,), {})


# ── Content precheckers ──────────────────────────────────────────────────────


def test_content_precheckers_fasta_pepxml_msalign_xml(tmp_path: Path) -> None:
    """Registry precheckers validate FASTA headers/decoys, pepXML closure, msalign ions, and XML headers."""
    expected_ids = {
        "fasta.header",
        "fasta.has_decoys",
        "fasta.no_decoys",
        "pepxml.closed",
        "msalign.ion_blocks",
        "xml.header",
        "ptm.table",
    }
    assert expected_ids.issubset(set(input_rules.CONTENT_CHECKS))

    spec = load_synth(
        tmp_path / "pack-checks",
        tool_id="demo-content",
        inputs=[
            {"role": "msalign", "type": "msalign", "extensions": [".msalign"], "checks": ["msalign.ion_blocks"]},
            {"role": "xml", "type": "mzml", "extensions": [".mzML"], "checks": ["xml.header"]},
            {"role": "pep", "type": "pepxml", "extensions": [".pep.xml"], "checks": ["pepxml.closed"]},
            {
                "role": "fasta",
                "type": "fasta",
                "extensions": [".fasta"],
                "checks": [
                    "fasta.header",
                    {"id": "fasta.has_decoys", "prefix_param": "decoy_prefix"},
                ],
            },
        ],
        params=[{"name": "decoy_prefix", "type": "str", "default": "rev_", "core": True}],
    )
    good_ms = tmp_path / "a.msalign"
    good_ms.write_text("BEGIN IONS\nID=1\nEND IONS\n", encoding="utf-8")
    good_xml = tmp_path / "a.mzML"
    good_xml.write_text('<?xml version="1.0"?><mzML/>', encoding="utf-8")
    good_pep = tmp_path / "a.pep.xml"
    good_pep.write_text("<msms_pipeline_analysis></msms_pipeline_analysis>\n", encoding="utf-8")
    good_fa = tmp_path / "db.fasta"
    good_fa.write_text(">sp|P1\nACDE\n>rev_sp|P1\nEDCA\n", encoding="utf-8")

    checks.validate_inputs(spec, (good_ms, good_xml, good_pep, good_fa), {})

    bad_ms = tmp_path / "bad.msalign"
    bad_ms.write_text("# header only\n", encoding="utf-8")
    with pytest.raises(InputError, match="BEGIN IONS"):
        checks.validate_inputs(spec, (bad_ms, good_xml, good_pep, good_fa), {})

    bad_xml = tmp_path / "bad.mzML"
    bad_xml.write_text("not xml at all", encoding="utf-8")
    with pytest.raises(InputError, match="XML header"):
        checks.validate_inputs(spec, (good_ms, bad_xml, good_pep, good_fa), {})

    bad_pep = tmp_path / "bad.pep.xml"
    bad_pep.write_text("<msms_pipeline_analysis><spectrum_query/>", encoding="utf-8")
    with pytest.raises(InputError, match="msms_pipeline_analysis"):
        checks.validate_inputs(spec, (good_ms, good_xml, bad_pep, good_fa), {})

    target_only = tmp_path / "target.fasta"
    target_only.write_text(">sp|P1\nACDE\n", encoding="utf-8")
    with pytest.raises(InputError, match="decoy"):
        checks.validate_inputs(spec, (good_ms, good_xml, good_pep, target_only), {})

    with pytest.raises(InputError, match="DECOY_"):
        checks.validate_inputs(spec, (good_ms, good_xml, good_pep, good_fa), {"decoy_prefix": "DECOY_"})


def test_ptm_table_prechecker_respects_named_values(tmp_path: Path) -> None:
    """ptm.table check validates 5-column PTM tables and exempts declared named_values."""
    spec = load_synth(
        tmp_path / "pack-ptm",
        tool_id="demo-ptm",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
            {
                "role": "fixed_mod",
                "type": "file",
                "required": False,
                "as_param": "param:fixed_mod",
                "checks": ["ptm.table"],
            },
            {
                "role": "var_ptm",
                "type": "file",
                "required": False,
                "as_param": "param:var_ptm",
                "checks": ["ptm.table"],
            },
        ],
        params=[
            {
                "name": "fixed_mod",
                "type": "str",
                "core": True,
                "file_format": "ptm_table",
                "named_values": ["C57", "C58"],
            },
            {"name": "var_ptm", "type": "str", "file_format": "ptm_table"},
        ],
    )
    mz = tmp_path / "s.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")

    checks.validate_inputs(spec, (mz,), {"fixed_mod": "C57"})
    checks.validate_inputs(spec, (mz,), {"fixed_mod": "C58"})

    good_ptm = tmp_path / "good.txt"
    good_ptm.write_text("Oxidation,15.994915,M,any,35\n", encoding="utf-8")
    checks.validate_inputs(spec, (mz,), {"fixed_mod": str(good_ptm), "var_ptm": str(good_ptm)})

    with pytest.raises(InputError, match="step 'demo-ptm'"):
        checks.validate_inputs(spec, (mz,), {"fixed_mod": "0"})

    bad_ptm = tmp_path / "bad.txt"
    bad_ptm.write_text("Oxidation,15.994915,M\n", encoding="utf-8")
    with pytest.raises(InputError, match="5 列"):
        checks.validate_inputs(spec, (mz,), {"var_ptm": str(bad_ptm)})


# ── Directory constraints ────────────────────────────────────────────────────


def test_directory_constraints_distinct_parents_sibling_dir_unique_basenames(tmp_path: Path) -> None:
    """distinct_parents, sibling_dir, and unique_basenames enforce layout constraints."""
    spec = load_synth(
        tmp_path / "pack-dirs",
        tool_id="demo-dirs",
        inputs=[
            {
                "role": "reports",
                "type": "file",
                "extensions": [".tsv"],
                "multiple": True,
                "exists": "path",
                "distinct_parents": {"min": 2, "message": "need >=2 experiment dirs, got {count}"},
                "sibling_dir": {"name": ".meta", "message": "missing .meta in {dir}"},
            },
        ],
        extra={"input_rules": {"unique_basenames": {"allow_same_path": False, "message": "dup: {name}"}}},
    )
    d1, d2 = tmp_path / "exp1", tmp_path / "exp2"
    (d1 / ".meta").mkdir(parents=True)
    (d2 / ".meta").mkdir(parents=True)
    p1, p2 = d1 / "a.tsv", d2 / "b.tsv"
    p1.write_text("x\n", encoding="utf-8")
    p2.write_text("y\n", encoding="utf-8")

    checks.validate_inputs(spec, (p1, p2), {})

    p1b = d1 / "c.tsv"
    p1b.write_text("z\n", encoding="utf-8")
    with pytest.raises(InputError) as exc_dp:
        checks.validate_inputs(spec, (p1, p1b), {})
    assert unwrap_body(str(exc_dp.value), "demo-dirs") == "need >=2 experiment dirs, got 1"

    d3 = tmp_path / "exp3"
    d3.mkdir()
    p3 = d3 / "d.tsv"
    p3.write_text("w\n", encoding="utf-8")
    with pytest.raises(InputError) as exc_sib:
        checks.validate_inputs(spec, (p1, p3), {})
    assert unwrap_body(str(exc_sib.value), "demo-dirs") == f"missing .meta in {d3}"

    dup = d2 / "a.tsv"
    dup.write_text("dup\n", encoding="utf-8")
    with pytest.raises(InputError) as exc_dup:
        checks.validate_inputs(spec, (p1, dup), {})
    assert unwrap_body(str(exc_dup.value), "demo-dirs") == "dup: a.tsv"


# ── Param x Input joint rules ────────────────────────────────────────────────


def _joint_rule_spec(tmp_path: Path) -> Any:
    return load_synth(
        tmp_path / "pack-joint",
        tool_id="demo-joint",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "path"},
            {
                "role": "library",
                "type": "file",
                "extensions": [".tsv"],
                "name_contains": ["library"],
                "match_all": True,
                "required": False,
                "exists": "path",
            },
            {
                "role": "prot_xml",
                "type": "file",
                "extensions": [".prot.xml"],
                "required": False,
                "exists": "none",
                "required_when": {"when": {"protein": True}, "message": "protein=true requires .prot.xml"},
            },
        ],
        params=[
            {"name": "library_path", "type": "str", "core": True},
            {"name": "protein", "type": "bool", "default": False, "core": True},
            {"name": "cutoff_type", "type": "enum", "enum_values": ["EVALUE", "FDR"], "default": "EVALUE"},
            {"name": "cutoff_value", "type": "float"},
            {"name": "lookup_table", "type": "bool", "default": False},
            {"name": "tol", "type": "float"},
            {"name": "multiplicity", "type": "int", "default": 1},
            {"name": "label_mods", "type": "str"},
        ],
        extra={
            "param_rules": {
                "requires": [
                    {
                        "params": ["library_path"],
                        "satisfied_by_input": "library",
                        "code": "MISSING_LIBRARY",
                        "message": "library_path or library*.tsv is required",
                    },
                    {
                        "params": ["label_mods"],
                        "when": {"multiplicity": {"gt": 1}},
                        "code": "MISSING_LABEL_MODS",
                        "message": "multiplicity>1 requires label_mods",
                    },
                ],
                "constraints": [
                    {
                        "param": "tol",
                        "when": {"lookup_table": True},
                        "in": [5.0, 10.0, 15.0],
                        "code": "BAD_LOOKUP_TOL",
                        "message": "tol must be in 5/10/15, got {tol}",
                    },
                    {
                        "param": "cutoff_value",
                        "when": {"cutoff_type": "FDR"},
                        "gt": 0,
                        "lt": 1,
                        "code": "BAD_FDR",
                        "message": "FDR cutoff_value={cutoff_value} must be in (0, 1)",
                    },
                    {
                        "param": "label_mods",
                        "when": {"label_mods": {"set": True}, "multiplicity": {"set": True}},
                        "split_count": {"sep": "|", "equals_param": "multiplicity"},
                        "code": "CHANNEL_MISMATCH",
                        "message": "label_mods has {split_count} channels, expected {multiplicity}",
                    },
                ],
            },
        },
    )


def test_param_input_joint_rules_and_extended_predicates(tmp_path: Path) -> None:
    """satisfied_by_input, required_when, in/gt/lt, and split_count enforce cross rules."""
    spec = _joint_rule_spec(tmp_path)
    mz = tmp_path / "run.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    lib = tmp_path / "my_library.tsv"
    lib.write_text("col\n", encoding="utf-8")

    with pytest.raises(ParamError, match="library_path or library"):
        checks.validate_inputs(spec, (mz,), {})
    checks.validate_inputs(spec, (mz, lib), {})

    with pytest.raises(InputError) as exc_req:
        checks.validate_inputs(spec, (mz, lib), {"protein": True})
    assert unwrap_body(str(exc_req.value), "demo-joint") == "protein=true requires .prot.xml"
    checks.validate_inputs(spec, (mz, lib, tmp_path / "combined.prot.xml"), {"protein": True})

    with pytest.raises(ParamError, match="tol must be in 5/10/15, got 20"):
        checks.validate_inputs(spec, (mz, lib), {"lookup_table": True, "tol": 20})
    checks.validate_inputs(spec, (mz, lib), {"lookup_table": True, "tol": 10})

    with pytest.raises(ParamError, match="must be in \\(0, 1\\)"):
        checks.validate_inputs(spec, (mz, lib), {"cutoff_type": "FDR", "cutoff_value": 1.0})
    checks.validate_inputs(spec, (mz, lib), {"cutoff_type": "FDR", "cutoff_value": 0.01})

    with pytest.raises(ParamError, match="multiplicity>1 requires label_mods"):
        checks.validate_inputs(spec, (mz, lib), {"multiplicity": 2})
    with pytest.raises(ParamError, match="label_mods has 3 channels, expected 2"):
        checks.validate_inputs(spec, (mz, lib), {"multiplicity": 2, "label_mods": "|Arg6|Arg10"})
    checks.validate_inputs(spec, (mz, lib), {"multiplicity": 2, "label_mods": "|Arg6;Lys4"})


# ── Load-time rejection of unknown keys and invalid references ───────────────


@pytest.mark.parametrize(
    ("inputs_override", "extra_override", "match"),
    [
        (
            [{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "unknown_slot_key": True}],
            {},
            "unknown_slot_key",
        ),
        (
            [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            {"input_rules": {"bogus_rule": True}},
            "bogus_rule",
        ),
        (
            [{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "checks": ["no.such.check"]}],
            {},
            "no.such.check",
        ),
        (
            [{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "count": {"min": 3, "max": 1}}],
            {},
            "min",
        ),
        (
            [{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "count": {"exact": 1, "min": 1}}],
            {},
            "exact",
        ),
        (
            [{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "sibling_dir": "../escape"}],
            {},
            "sibling_dir",
        ),
        (
            [
                {
                    "role": "spectra",
                    "type": "mzml",
                    "extensions": [".mzML"],
                    "required_when": {"when": {"ghost_param": True}},
                },
            ],
            {},
            "ghost_param",
        ),
        (
            [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            {
                "param_rules": {
                    "requires": [
                        {
                            "params": ["threads"],
                            "satisfied_by_input": "no_such_role",
                            "code": "BAD_ROLE",
                            "message": "missing",
                        },
                    ],
                },
            },
            "no_such_role",
        ),
        (
            [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            {
                "param_rules": {
                    "constraints": [
                        {
                            "param": "threads",
                            "split_count": {"sep": "|", "equals_param": "ghost_count"},
                            "code": "BAD_SPLIT",
                            "message": "mismatch",
                        },
                    ],
                },
            },
            "ghost_count",
        ),
    ],
)
def test_unknown_keys_and_invalid_input_rules_rejected_at_load_time(
    tmp_path: Path,
    inputs_override: list[dict[str, Any]],
    extra_override: dict[str, Any],
    match: str,
) -> None:
    """Unknown keys and invalid semantic references fail closed at pack load time."""
    with pytest.raises(ToolpackError, match=match):
        load_synth(tmp_path, inputs=inputs_override, extra=extra_override)
