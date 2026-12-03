"""Pydantic schema validation tests for the param-suggester subagent."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from topdown_agent.runtime.param_suggester.schema import (
    FieldSuggestion,
    Suggestion,
)


def test_empty_fields_list_is_valid() -> None:
    s = Suggestion(fields=[], overall_note=None)
    assert s.fields == []
    assert s.overall_note is None


def test_field_suggestion_requires_name_and_reason() -> None:
    with pytest.raises(ValidationError):
        FieldSuggestion(value=42, reason="x")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        FieldSuggestion(name="x", value=42)  # type: ignore[call-arg]


def test_field_value_accepts_arbitrary_types() -> None:
    # `value: Any` so str / int / list / dict all flow through.
    fs = FieldSuggestion(name="opts", value={"k": [1, 2]}, reason="r")
    assert fs.value == {"k": [1, 2]}


def test_serializes_to_dict_for_api_response() -> None:
    s = Suggestion(
        fields=[FieldSuggestion(name="a", value=1, reason="r")],
        overall_note="note",
    )
    d = s.model_dump()
    assert d == {
        "fields": [{"name": "a", "value": 1, "reason": "r"}],
        "overall_note": "note",
    }


def test_sanitize_coerces_nullish_overall_note_to_none() -> None:
    """The LLM occasionally returns the string 'null' instead of JSON null.
    Pydantic accepts it as a valid str; the sanitizer scrubs it so the
    UI doesn't render the literal text."""
    from topdown_agent.runtime.param_suggester.subagent import _sanitize

    for junk in ["null", "Null", "NONE", "  ", "", "n/a", "—"]:
        s = Suggestion(fields=[], overall_note=junk)
        out = _sanitize(s)
        assert out.overall_note is None, f"failed to scrub {junk!r}"

    # A real note survives untouched.
    s = Suggestion(fields=[], overall_note="two fields must change together")
    assert _sanitize(s).overall_note == "two fields must change together"
