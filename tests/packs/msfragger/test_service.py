"""Per-suite tests split from tests/service/test_service.py."""
from __future__ import annotations

from topdown_agent.service.service import ToolService


def test_unknown_param_error_lists_core_keys_not_all_85(repo_tool_service: ToolService) -> None:
    """After the audit MSFragger declares 85 params; dumping every key made the
    error unreadable. Name the core set + point at describe_tool for the tail."""
    from topdown_agent.service.specs import TOOL_SPECS
    CORE_PARAMS = {n: tuple(k for k, p in s.param_defs.items() if p.primary) for n, s in TOOL_SPECS.items()}

    spec = TOOL_SPECS["msfragger-closed"]
    _, errors = repo_tool_service._normalize_params(spec, {"bogus_key": 1})
    msg = errors[0].message
    core = set(CORE_PARAMS["msfragger-closed"])
    advanced = [n for n in spec.param_defs if n not in core]
    assert "precursor_tolerance_ppm" in msg          # a core key is named
    assert not any(f" {n}," in msg or msg.endswith(n) for n in advanced), \
        "advanced keys must not be dumped into the error"
    assert f"+{len(advanced)} advanced" in msg
    assert "find_tools(op='describe', tool='msfragger-closed')" in msg
    assert len(msg) < 900, f"error message is {len(msg)} chars — too long to read"

def test_str_enum_params_are_validated_without_rejecting_published_formats(repo_tool_service: ToolService) -> None:
    from topdown_agent.service.specs import TOOL_SPECS

    spec = TOOL_SPECS["msfragger-closed"]
    ok, errors = repo_tool_service._normalize_params(spec, {"output_format": "tsv_pepXML"})
    assert not errors
    assert ok["output_format"] == "tsv_pepXML"

    _, errors = repo_tool_service._normalize_params(spec, {"output_format": "mzML"})
    assert [e.code for e in errors] == ["INVALID_PARAM"]
