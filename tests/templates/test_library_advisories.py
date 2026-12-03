"""Optional format hints keep malformed command arguments in the normal report."""
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


def test_unbalanced_extra_argument_returns_a_preflight_report():
    template = validate({"id": "neutral-command", "label": "neutral-command", "description": "Command check",
        "steps": [{"step_id": "search", "tool": "diann", "params": {"extra_cmdline": '--lib "unfinished'}}], "edges": []}, origin="user")
    report = preflight_template(template)
    assert any(error.code == "INVALID_PARAM_VALUE" and error.field.endswith(".extra_cmdline") for error in report.errors)
