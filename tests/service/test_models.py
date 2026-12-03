from __future__ import annotations

from dataclasses import fields

from topdown_agent.service.models import ParamDef


def test_paramdef_fields_are_minimal() -> None:
    names = [f.name for f in fields(ParamDef)]
    assert names == [
        "name",
        "type",
        "default",
        "required",
        "description",
        "enum_values",
        "primary",
        "min_value",
        "max_value",
        "exclusive_min",
        "effect",
    ]
