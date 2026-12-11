"""Registry-backed tool parameter schemas and validation contracts.

Every registered tool builds a valid Draft 2020-12 JSON Schema directly from
``specs.build_json_schema`` (no committed ``schemas/tool-params/*.json`` copies
or generator script). Backend draft validation enforces types, enums, ranges,
unknown parameters, user packs, and protected escape-hatch options.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.runtime.draft_manager import ParamValidationError, _validate_params
from topdown_agent.service.models import ParamDef
from topdown_agent.service.specs import TOOL_SPECS, build_json_schema

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCHEMAS_DIR = REPO_ROOT / "topdown_agent" / "schemas" / "tool-params"
GENERATOR_SCRIPT = REPO_ROOT / "scripts" / "generate_tool_param_schemas.py"


def test_static_schema_copies_and_generator_are_removed() -> None:
    assert not SCHEMAS_DIR.exists(), f"{SCHEMAS_DIR} should be deleted"
    assert not GENERATOR_SCRIPT.exists(), f"{GENERATOR_SCRIPT} should be deleted"


@pytest.mark.parametrize("tool_name", sorted(TOOL_SPECS))
def test_schema_is_valid_draft_2020_12(tool_name: str) -> None:
    schema = build_json_schema(TOOL_SPECS[tool_name].param_defs)
    Draft202012Validator.check_schema(schema)
    assert schema.get("type") == "object"
    assert "properties" in schema
    assert schema.get("additionalProperties") is False


_DEFAULT_PLACEHOLDERS = {
    "msfragger-closed": {"database_path": "placeholder.fas"},
    "maxquant": {"fasta_path": "placeholder.fasta"},
}


@pytest.mark.parametrize("tool_name", sorted(TOOL_SPECS))
def test_defaults_validate_against_schema(tool_name: str) -> None:
    """Every declared default must satisfy the live schema from build_json_schema."""
    schema = build_json_schema(TOOL_SPECS[tool_name].param_defs)
    defaults_raw = {
        name: p.default
        for name, p in TOOL_SPECS[tool_name].param_defs.items()
        if p.default is not None
    }
    defaults_raw.update(_DEFAULT_PLACEHOLDERS.get(tool_name, {}))
    defaults = json.loads(json.dumps(defaults_raw))
    errors = sorted(
        Draft202012Validator(schema).iter_errors(defaults),
        key=lambda e: list(e.absolute_path),
    )
    if errors:
        detail = "\n".join(
            f"  {'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
            for e in errors
        )
        pytest.fail(f"defaults for {tool_name!r} violate schema:\n{detail}")


def test_primary_annotation_preserved() -> None:
    """``primary`` marks core parameters shown by default in the frontend form."""
    for spec in TOOL_SPECS.values():
        schema = build_json_schema(spec.param_defs)
        for prop in schema.get("properties", {}).values():
            if prop.get("primary") is True:
                return
    pytest.fail("no property has `primary: true` across any tool")


def test_declared_ranges_reach_the_schema() -> None:
    """Range constraints (minimum, maximum, exclusiveMinimum) reach the JSON schema."""
    props = build_json_schema({
        "count": ParamDef("count", "int", 3, min_value=1, max_value=10),
        "fdr": ParamDef("fdr", "float", 0.01, min_value=0.0, max_value=1.0, exclusive_min=True),
        "floor": ParamDef("floor", "float", 0.5, min_value=0.0),
        "snr": ParamDef("snr", "str_list", ("1.0",), min_value=0.1),
        "free": ParamDef("free", "int", 1),
    })["properties"]
    assert (props["count"]["minimum"], props["count"]["maximum"]) == (1, 10)
    assert (props["fdr"]["exclusiveMinimum"], props["fdr"]["maximum"]) == (0.0, 1.0)
    assert "minimum" not in props["fdr"]
    assert props["floor"]["minimum"] == 0.0 and "maximum" not in props["floor"]
    assert not {"minimum", "maximum", "exclusiveMinimum"} & (props["snr"].keys() | props["snr"]["items"].keys())
    assert not {"minimum", "maximum", "exclusiveMinimum"} & props["free"].keys()


def test_unknown_param_is_refused_by_draft_validation() -> None:
    with pytest.raises(ParamValidationError) as exc:
        _validate_params("toppic", {"not_a_real_param": 1})
    assert any("not_a_real_param" in err["message"] for err in exc.value.field_errors)


def test_min_max_and_exclusive_min_boundaries_are_enforced() -> None:
    spec_bounded = type("_Spec", (), {
        "name": "bounded-demo",
        "origin": "user",
        "escape_hatches": (),
        "param_defs": {
            "count": ParamDef("count", "int", 5, min_value=1, max_value=10, primary=True),
            "fdr": ParamDef("fdr", "float", 0.01, min_value=0.0, max_value=1.0, exclusive_min=True),
        },
    })()

    _validate_params("bounded-demo", {"count": 1, "fdr": 0.0001}, spec=spec_bounded)
    _validate_params("bounded-demo", {"count": 10, "fdr": 1.0}, spec=spec_bounded)

    with pytest.raises(ParamValidationError) as below_min:
        _validate_params("bounded-demo", {"count": 0}, spec=spec_bounded)
    assert below_min.value.field_errors[0]["field"] == "count"

    with pytest.raises(ParamValidationError) as above_max:
        _validate_params("bounded-demo", {"count": 11}, spec=spec_bounded)
    assert above_max.value.field_errors[0]["field"] == "count"

    with pytest.raises(ParamValidationError) as at_exclusive_min:
        _validate_params("bounded-demo", {"fdr": 0.0}, spec=spec_bounded)
    assert at_exclusive_min.value.field_errors[0]["field"] == "fdr"


def test_an_out_of_range_draft_value_is_refused() -> None:
    spec = next(
        s for s in TOOL_SPECS.values()
        if any(p.type == "int" and p.max_value is not None for p in s.param_defs.values())
    )
    name, pdef = next(
        (n, p) for n, p in spec.param_defs.items() if p.type == "int" and p.max_value is not None
    )
    base = dict(_DEFAULT_PLACEHOLDERS.get(spec.name, {}))
    _validate_params(spec.name, {**base, name: int(pdef.max_value)})
    with pytest.raises(ParamValidationError) as exc:
        _validate_params(spec.name, {**base, name: int(pdef.max_value) + 1})
    assert any(err["field"] == name for err in exc.value.field_errors)


def test_user_pack_validates_directly_from_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User packs validate via _validate_params without passing spec explicitly."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    write_pack_from_legacy(tmp_path / ".msryzen/state/registry/toolpacks", {
        "schema_version": 1,
        "name": "user-demo",
        "version": "1.0.0",
        "default_binary": "true",
        "supported_input_extensions": [".mzML"],
        "expected_output_patterns": ["*.tsv"],
        "params": [
            {"name": "threads", "type": "int", "default": 2, "min": 1, "max": 8,
             "primary": True, "description": "worker threads"},
        ],
        "adapter": {
            "kind": "steps",
            "inputs": {"spectra": {"suffixes": [".mzml"]}},
            "steps": [{"args": ["binary", "input:spectra"]}],
        },
    })

    _validate_params("user-demo", {"threads": 4})
    with pytest.raises(ParamValidationError) as exc:
        _validate_params("user-demo", {"threads": 16})
    assert exc.value.field_errors[0]["field"] == "threads"


def test_protected_passthrough_option_is_rejected_with_reason() -> None:
    """Escape-hatch options that collide with declared/protected params fail validation."""
    _validate_params("percolator", {"extra_cmdline": "--Cpos 1.0"})
    with pytest.raises(ParamValidationError) as exc:
        _validate_params("percolator", {"extra_cmdline": "--testFDR 0.05"})
    assert exc.value.field_errors[0]["field"] == "extra_cmdline"
    assert "--testFDR" in exc.value.field_errors[0]["message"]
