"""Regression: the experimentalist structured-call schema must not carry
JSON-Schema ``$ref``/``$defs`` references.

The aux pool's Gemini fallback reaches the model through an OpenAI-compatible
endpoint that forwards the tool-parameter schema verbatim; Gemini rejects
``$defs``/``$ref`` with "Invalid JSON payload ... Unknown name". Pydantic emits
those for any nested model, so _client must inline them before binding.
"""
from __future__ import annotations

import json

from pydantic import BaseModel

from topdown_agent.runtime.experimentalist.stages.llm._client import _inline_refs
from topdown_agent.runtime.experimentalist.stages.llm import schemas


class _Inner(BaseModel):
    name: str
    score: int


class _Outer(BaseModel):
    items: list[_Inner]
    note: str


def test_inline_refs_removes_all_references() -> None:
    raw = _Outer.model_json_schema()
    assert "$defs" in json.dumps(raw), "precondition: pydantic emits $defs here"

    flat = _inline_refs(raw)
    blob = json.dumps(flat)
    assert "$defs" not in blob
    assert "$ref" not in blob

    # Structure is preserved: items is an array of objects whose props inlined.
    items = flat["properties"]["items"]
    assert items["type"] == "array"
    props = items["items"]["properties"]
    assert props["name"]["type"] == "string"
    assert props["score"]["type"] == "integer"


def test_real_stage_schemas_have_no_refs_after_inline() -> None:
    # The nested stage outputs (Design/Hypothesis/Reflect) are exactly the ones
    # that broke autosearch on the Gemini fallback.
    for cls_name in (
        "DesignOutput",
        "HypothesisOutput",
        "ReflectOutput",
    ):
        cls = getattr(schemas, cls_name)
        flat = _inline_refs(cls.model_json_schema())
        blob = json.dumps(flat)
        assert "$ref" not in blob, f"{cls_name} still has $ref after inline"
        assert "$defs" not in blob, f"{cls_name} still has $defs after inline"


def test_inline_refs_is_noop_on_flat_schema() -> None:
    flat_schema = schemas.GapOutput.model_json_schema()
    assert "$ref" not in json.dumps(flat_schema)  # precondition
    out = _inline_refs(flat_schema)
    # Already flat → unchanged structure (top-level keys preserved).
    assert out.get("type") == flat_schema.get("type")
    assert set(out.get("properties", {})) == set(flat_schema.get("properties", {}))
