"""F-3 acceptance: every ToolName has a committed JSON Schema file, the
committed bytes match the live output of build_json_schema, each schema is
itself valid JSON Schema Draft 2020-12, and every tool's declared param
defaults validate against its own schema.

If this test fails after editing a ParamDef, regenerate via:
    python scripts/generate_tool_param_schemas.py
"""
from __future__ import annotations


import json
from pathlib import Path

import jsonschema
import pytest
from jsonschema import Draft202012Validator

from topdown_agent.service.specs import TOOL_SPECS

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCHEMAS_DIR = REPO_ROOT / "topdown_agent" / "schemas" / "tool-params"


def _load_schema(tool_name: str) -> dict:
    path = SCHEMAS_DIR / f"{tool_name}.json"
    assert path.is_file(), f"missing schema file for tool {tool_name!r}: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_schemas_dir_exists() -> None:
    assert SCHEMAS_DIR.is_dir(), (
        f"{SCHEMAS_DIR} is missing — run scripts/generate_tool_param_schemas.py"
    )


@pytest.mark.parametrize("tool_name", sorted(TOOL_SPECS))
def test_every_tool_has_schema_file(tool_name: str) -> None:
    path = SCHEMAS_DIR / f"{tool_name}.json"
    assert path.is_file(), f"run scripts/generate_tool_param_schemas.py — missing {path}"


@pytest.mark.parametrize("tool_name", sorted(TOOL_SPECS))
def test_schema_is_valid_draft_2020_12(tool_name: str) -> None:
    schema = _load_schema(tool_name)
    # Draft202012Validator.check_schema raises jsonschema.exceptions.SchemaError
    # if the schema itself is malformed. This catches structural problems that
    # a simple JSON-decode would miss (e.g. `type: "string"` with an enum of
    # mixed types).
    Draft202012Validator.check_schema(schema)


@pytest.mark.parametrize("tool_name", sorted(TOOL_SPECS))
def test_schema_top_level_metadata(tool_name: str) -> None:
    schema = _load_schema(tool_name)
    assert schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema"
    assert schema.get("$id", "").endswith(f"/{tool_name}.json")
    assert schema.get("type") == "object"
    assert "properties" in schema


@pytest.mark.parametrize("tool_name", sorted(TOOL_SPECS))
def test_committed_schema_matches_live(tool_name: str) -> None:
    """Drift detector: committed file must match what the generator would
    produce right now. If you edited a ParamDef and this fails, regenerate."""
    from scripts.generate_tool_param_schemas import schema_for

    committed = _load_schema(tool_name)
    live = schema_for(tool_name)
    assert committed == live, (
        f"schema drift in {tool_name}.json — "
        "run `python scripts/generate_tool_param_schemas.py` to resync"
    )


# Tools whose schema declares runtime-required path params without defaults.
# Supply harmless placeholders so the test still validates every other default
# on those high-traffic tools.
_DEFAULT_PLACEHOLDERS = {
    "msfragger-closed": {"database_path": "placeholder.fas"},
    "maxquant": {"fasta_path": "placeholder.fasta"},
}


@pytest.mark.parametrize(
    "tool_name",
    sorted(TOOL_SPECS),
)
def test_defaults_validate_against_schema(tool_name: str) -> None:
    """Regression guard: the defaults declared in each ParamDef must satisfy
    the schema. Catches, e.g., an enum default that was removed from allowed
    values, or a required field with no default."""
    schema = _load_schema(tool_name)
    # Round-trip through JSON so tuple defaults on str_list params become
    # lists — the validator receives the exact shape a JSON client would see.
    defaults_raw = {
        name: p.default
        for name, p in TOOL_SPECS[tool_name].param_defs.items()  # type: ignore[index]
        if p.default is not None
    }
    defaults_raw.update(_DEFAULT_PLACEHOLDERS.get(tool_name, {}))
    defaults = json.loads(json.dumps(defaults_raw))
    # Use validator (not jsonschema.validate) so we surface all errors at once
    # instead of stopping at the first one — easier to diagnose.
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


def test_schemas_cover_exactly_the_tool_registry() -> None:
    """No extra files, no missing files — frontend can rely on this directory
    being authoritative."""
    on_disk = {
        p.stem for p in SCHEMAS_DIR.glob("*.json") if not p.name.startswith(".")
    }
    expected = set(TOOL_SPECS.keys())  # type: ignore[arg-type]
    assert on_disk == expected, {
        "missing_from_disk": expected - on_disk,
        "extra_on_disk": on_disk - expected,
    }


def test_primary_annotation_preserved() -> None:
    """`primary` is a custom keyword used by the frontend to mark the small
    subset of params shown above the fold. Ensure the generator preserves it
    in at least one tool (sanity check — easy to regress if build_json_schema
    is refactored)."""
    for tool_name in TOOL_SPECS:
        schema = _load_schema(tool_name)
        for prop in schema.get("properties", {}).values():
            if prop.get("primary") is True:
                return
    pytest.fail("no property has `primary: true` across any tool — regression?")
