"""Tests for tool enum schemas, casefold normalization, strict budget, and input examples."""
from __future__ import annotations

import inspect
import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from topdown_agent.agent.tools import _schema_validation, build_agent_tools
from topdown_agent.agent.tools import find_tools as find_tools_mod
from topdown_agent.agent.tools.edit_workflow import OPS, EditWorkflowSchema

CFG = {"configurable": {"thread_id": "schema-enums-test"}}

ENUM_DOMAINS: tuple[tuple[str, str, tuple[str, ...], dict[str, Any]], ...] = (
    ("python_kernel", "action", ("exec", "reset"), {"code": "1"}),
    ("terminal", "action", ("open", "write", "read", "close"), {}),
    ("start_autosearch", "mode", ("toppic", "topfd", "joint"), {"fasta_path": "/tmp/a.fasta"}),
    (
        "start_autosearch",
        "objective",
        ("balanced", "depth", "annotation", "sav_disambiguation"),
        {"fasta_path": "/tmp/a.fasta"},
    ),
    ("inspect_autosearch", "view", ("status", "report", "list", "scratch", "trace"), {}),
    (
        "inspect_autosearch",
        "kind",
        ("cycles", "cycle", "hypothesis", "log", "evidence", "world_state"),
        {"view": "trace"},
    ),
    ("control_autosearch", "action", ("pause", "resume", "abort", "steer", "finish"), {"run_id": "r1"}),
    ("manage_autosearch", "action", ("delete",), {"run_id": "r1"}),
    ("ptm_lookup", "op", ("by_mass", "protocol"), {}),
    ("ptm_lookup", "tier", ("narrow", "full"), {"op": "protocol", "scenario": "histone"}),
    (
        "run_workflow",
        "action",
        ("start", "cancel", "retry_failed", "exclude_and_continue", "accept_and_continue", "resume"),
        {},
    ),
    ("run_workflow", "scope", ("all", "from", "single", "to_target"), {"action": "start"}),
    ("run_workflow", "target", ("node", "job_group"), {"action": "cancel"}),
    ("visualize", "action", ("prepare", "adapt", "status", "reply", "list", "open"), {}),
    (
        "visualize",
        "import_type",
        (
            "MZML_ONLY",
            "TD_MZML",
            "RAW_ONLY",
            "TD_RAW",
            "DDA_RAW",
            "TD_TOPPIC_HTML",
            "TD_TOPPIC_NATIVE",
            "TD_PRSM_BUNDLE",
            "BU_DIA_CLIP",
        ),
        {"action": "prepare"},
    ),
    (
        "create_artifact",
        "kind",
        ("code", "html", "image", "markdown", "svg", "table", "text"),
        {"path": "report.md", "title": "Report"},
    ),
)


class _DummyStore:
    async def get_graph_doc(self, _thread_id: str) -> None:
        return None


class _DummyAdapter:
    def __init__(self, workspace_root: str = "/tmp") -> None:
        self._workspace_root = workspace_root
        self._jm = SimpleNamespace(_store=_DummyStore())
        self._run_wake = None

    def window_hint(self, _thread_id: str) -> None:
        return None

    async def get_workspace_for_thread(self, _thread_id: str) -> str:
        return self._workspace_root


def _tools_by_name(workspace: str = "/tmp") -> dict[str, Any]:
    return {t.name: t for t in build_agent_tools(_DummyAdapter(workspace))}


def _param_props(tool: Any) -> dict[str, Any]:
    return convert_to_openai_tool(tool)["function"]["parameters"]["properties"]


def _enum_from_prop(prop: dict[str, Any]) -> list[Any] | None:
    if isinstance(prop.get("enum"), list):
        return prop["enum"]
    for option in prop.get("anyOf") or ():
        if isinstance(option, dict) and isinstance(option.get("enum"), list):
            return option["enum"]
    return None


def _walk_enums(node: Any, path: str = "$") -> list[tuple[str, list[Any]]]:
    found: list[tuple[str, list[Any]]] = []
    if isinstance(node, dict):
        if isinstance(node.get("enum"), list):
            found.append((path, node["enum"]))
        for k, v in node.items():
            found.extend(_walk_enums(v, f"{path}.{k}"))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            found.extend(_walk_enums(item, f"{path}[{idx}]"))
    return found


def _walk_null_defaults(node: Any, path: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(node, dict):
        if node.get("default", ...) is None:
            found.append(path)
        for k, v in node.items():
            found.extend(_walk_null_defaults(v, f"{path}.{k}"))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            found.extend(_walk_null_defaults(item, f"{path}[{idx}]"))
    return found


@pytest.mark.parametrize(
    ("tool_name", "field_name", "expected_values", "_base"),
    ENUM_DOMAINS,
    ids=[f"{t}.{f}" for t, f, _, _ in ENUM_DOMAINS],
)
def test_fourteen_enum_fields_expose_authoritative_json_schema_enum(
    tool_name: str,
    field_name: str,
    expected_values: tuple[str, ...],
    _base: dict[str, Any],
) -> None:
    tool = _tools_by_name()[tool_name]
    prop = _param_props(tool)[field_name]
    assert _enum_from_prop(prop) == list(expected_values), prop


@pytest.mark.parametrize(
    ("tool_name", "field_name", "expected_values", "base_args"),
    ENUM_DOMAINS,
    ids=[f"{t}.{f}" for t, f, _, _ in ENUM_DOMAINS],
)
def test_enum_fields_accept_all_valid_values_and_normalize_case(
    tool_name: str,
    field_name: str,
    expected_values: tuple[str, ...],
    base_args: dict[str, Any],
) -> None:
    tool = _tools_by_name()[tool_name]
    schema = tool.args_schema
    for canonical in expected_values:
        for variant in (canonical, canonical.lower(), canonical.upper(), canonical.swapcase()):
            parsed = schema.model_validate({**base_args, field_name: variant})
            assert getattr(parsed, field_name) == canonical


@pytest.mark.parametrize(
    ("tool_name", "field_name", "_expected", "base_args"),
    ENUM_DOMAINS,
    ids=[f"{t}.{f}" for t, f, _, _ in ENUM_DOMAINS],
)
@pytest.mark.asyncio
async def test_invalid_enum_values_are_rejected_by_schema_on_ainvoke(
    tool_name: str,
    field_name: str,
    _expected: tuple[str, ...],
    base_args: dict[str, Any],
) -> None:
    tool = _tools_by_name()[tool_name]
    with pytest.raises(ValidationError):
        await tool.ainvoke({**base_args, field_name: "__invalid_enum_value__"}, CFG)


@pytest.mark.parametrize(
    ("tool_name", "field_name", "base_args"),
    [
        ("start_autosearch", "mode", {"fasta_path": "/tmp/a.fasta"}),
        ("inspect_autosearch", "kind", {"view": "status", "run_id": "r1"}),
        ("run_workflow", "target", {"action": "cancel"}),
        ("visualize", "import_type", {"action": "prepare"}),
        ("ptm_lookup", "tier", {"op": "protocol", "scenario": "histone"}),
        ("create_artifact", "kind", {"path": "report.md", "title": "Report"}),
        ("convert_library", "rt_unit", {"output_path": "lib.tsv"}),
    ],
)
def test_optional_literal_fields_normalize_empty_string_to_none(
    tool_name: str,
    field_name: str,
    base_args: dict[str, Any],
) -> None:
    tool = _tools_by_name()[tool_name]
    parsed = tool.args_schema.model_validate({**base_args, field_name: ""})
    assert getattr(parsed, field_name) is None


@pytest.mark.parametrize(
    ("tool_name", "field_name", "base_args"),
    [
        ("run_workflow", "action", {}),
        ("run_workflow", "scope", {"action": "start"}),
        ("inspect_autosearch", "view", {}),
        ("ptm_lookup", "op", {}),
    ],
)
def test_required_or_non_nullable_literal_fields_still_reject_empty_string(
    tool_name: str,
    field_name: str,
    base_args: dict[str, Any],
) -> None:
    tool = _tools_by_name()[tool_name]
    with pytest.raises(ValidationError):
        tool.args_schema.model_validate({**base_args, field_name: ""})


def test_visualize_view_is_open_string_accepting_raw_and_alias_ids() -> None:
    tool = _tools_by_name()["visualize"]
    view_prop = _param_props(tool)["view"]
    assert _enum_from_prop(view_prop) is None, view_prop
    for raw_id in ("td.prsms", "td.proteoforms", "bu.peptides", "fragment_annotation", "custom.view"):
        parsed = tool.args_schema.model_validate({"action": "open", "slug": "s", "view": raw_id})
        assert parsed.view == raw_id
    assert tool.args_schema.model_validate({"action": "open", "slug": "s", "view": "PRSMS"}).view == "prsms"
    assert tool.args_schema.model_validate({"action": "open", "slug": "s", "view": "TD.PRSMS"}).view == "td.prsms"
    assert tool.args_schema.model_validate({"action": "open", "slug": "s", "view": ""}).view is None


@pytest.mark.asyncio
async def test_bu_dia_nn_is_excluded_from_visualize_import_type() -> None:
    tool = _tools_by_name()["visualize"]
    import_enum = _param_props(tool)["import_type"].get("enum") or []
    assert "BU_DIA_NN" not in import_enum
    with pytest.raises(ValidationError):
        await tool.ainvoke({"action": "prepare", "path": "run1", "import_type": "BU_DIA_NN"}, CFG)


def test_no_enum_across_tools_has_case_ambiguous_duplicates() -> None:
    for tool in _tools_by_name().values():
        params = convert_to_openai_tool(tool)["function"]["parameters"]
        for path, values in _walk_enums(params):
            folded = [str(v).casefold() for v in values]
            assert len(folded) == len(set(folded)), (tool.name, path, values)


def test_find_tools_op_defaults_to_search_and_keeps_describe_inference() -> None:
    tool = _tools_by_name()["find_tools"]
    op_prop = _param_props(tool)["op"]
    assert op_prop.get("default") == "search"
    assert op_prop.get("enum") == ["search", "describe", "templates", "mcp"]
    assert "可省略 op" not in op_prop.get("description", "")
    assert tool.args_schema.model_validate({}).op == "search"
    assert tool.args_schema.model_validate({"query": "sage"}).op == "search"
    assert tool.args_schema.model_validate({"tool": "sage", "query": "search"}).op == "search"
    assert tool.args_schema.model_validate({"tool": "sage"}).op == "describe"
    assert tool.args_schema.model_validate({"op": "DESCRIBE", "tool": "sage"}).op == "describe"
    with pytest.raises(ValidationError):
        tool.args_schema.model_validate({"op": "invalid"})


def test_find_tools_has_no_dead_op_is_none_branch() -> None:
    src = inspect.getsource(find_tools_mod)
    assert "op is None" not in src


def test_edit_workflow_ops_level1_enforces_op_enum_and_required_op() -> None:
    tool = _tools_by_name()["edit_workflow"]
    item_schema = _param_props(tool)["ops"]["items"]
    assert "op" in item_schema.get("required", [])
    assert item_schema["properties"]["op"].get("enum") == list(OPS)
    parsed = tool.args_schema.model_validate({"ops": [{"op": "ADD_STEP", "tool": "msconvert"}]})
    dumped = parsed.ops[0].model_dump(exclude_unset=True)
    assert dumped["op"] == "add_step"
    with pytest.raises(ValidationError):
        tool.args_schema.model_validate({"ops": [{}]})
    with pytest.raises(ValidationError):
        tool.args_schema.model_validate({"ops": [{"op": "confirm_samples"}]})


def test_run_workflow_dataset_context_accepts_arbitrary_dict_until_l10_3() -> None:
    tool = _tools_by_name()["run_workflow"]
    dc_prop = _param_props(tool)["dataset_context"]
    assert dc_prop.get("type") == "object"
    assert dc_prop.get("additionalProperties") is not False
    assert tool.args_schema.model_validate({"action": "start"}).dataset_context == {}
    valid = tool.args_schema.model_validate(
        {"action": "start", "dataset_context": {"labeling": "TMT10", "instrument": "Exploris"}},
    )
    assert valid.dataset_context == {"labeling": "TMT10", "instrument": "Exploris"}


def test_tool_descriptions_restore_contracts_without_circular_schema_ref() -> None:
    tools = _tools_by_name()
    for name in ("run_workflow", "edit_workflow", "visualize", "find_tools"):
        rendered = json.dumps(convert_to_openai_tool(tools[name]), ensure_ascii=False)
        assert "见 schema" not in rendered, name

    rw_text = json.dumps(convert_to_openai_tool(tools["run_workflow"]), ensure_ascii=False)
    assert "复用上游" in rw_text
    assert "祖先" in rw_text
    assert "必须包含全部失败样本" in rw_text

    ew_text = json.dumps(convert_to_openai_tool(tools["edit_workflow"]), ensure_ascii=False)
    assert "作用在新 tab" in ew_text
    assert "一次提交" in ew_text
    assert "取自清单，不是路径" in ew_text
    assert "对清单每个启用样本各跑一次" in ew_text


def test_tool_schemas_have_no_null_defaults() -> None:
    for tool in _tools_by_name().values():
        params = convert_to_openai_tool(tool)["function"]["parameters"]
        assert _walk_null_defaults(params) == [], tool.name


@pytest.mark.asyncio
async def test_server_coroutines_still_intercept_invalid_values_and_combos() -> None:
    tools = _tools_by_name()
    cases: list[tuple[str, dict[str, Any], str, str | None]] = [
        ("python_kernel", {"action": "sudo", "code": "1", "config": CFG}, "INVALID_ARGUMENT", "action"),
        ("terminal", {"action": "sudo", "config": CFG}, "INVALID_ARGUMENT", "action"),
        ("ptm_lookup", {"op": "bogus", "config": CFG}, "INVALID_ARGUMENT", "op"),
        ("ptm_lookup", {"op": "protocol", "scenario": "histone", "tier": "huge", "config": CFG},
         "INVALID_TIER", "tier"),
        ("visualize", {"action": "render", "config": CFG}, "INVALID_ARGUMENT", "action"),
        ("run_workflow", {"action": "pause", "config": CFG}, "INVALID_ARGUMENT", "action"),
        (
            "run_workflow",
            {"action": "cancel", "target": "everything", "id": "x", "config": CFG},
            "INVALID_ARGUMENT",
            "target",
        ),
        (
            "run_workflow",
            {"action": "start", "tab_id": "a", "tab_ids": ["a", "b"], "config": CFG},
            "INVALID_ARGUMENT",
            None,
        ),
        (
            "run_workflow",
            {"action": "start", "scope": "sideways", "step_id": "s1", "config": CFG},
            "INVALID_ARGUMENT",
            "scope",
        ),
        ("control_autosearch", {"run_id": "r1", "action": "bogus"}, "INVALID_ARGUMENT", "action"),
        ("control_autosearch", {"run_id": "r1", "action": "steer"}, "INVALID_ARGUMENT", "directive"),
        ("manage_autosearch", {"run_id": "r1", "action": "bogus"}, "INVALID_ARGUMENT", "action"),
        ("inspect_autosearch", {"view": "bogus"}, "INVALID_ARGUMENT", "view"),
    ]
    for name, kwargs, expected_code, expected_field in cases:
        payload = json.loads(await tools[name].coroutine(**kwargs))
        assert payload["ok"] is False, (name, kwargs, payload)
        assert payload["error_code"] == expected_code, (name, kwargs, payload)
        assert payload.get("field") == expected_field, (name, kwargs, payload)


def test_strict_candidate_table_and_budget_self_check() -> None:
    tools = build_agent_tools(_DummyAdapter())
    assert _schema_validation.STRICT_CANDIDATES == ("find_tools",)
    assert not hasattr(_schema_validation, "select_strict_candidates")
    assert not hasattr(_schema_validation, "STRICT_PRIORITY_ORDER")
    assert "Greedy" not in inspect.getsource(_schema_validation)
    report = _schema_validation.check_strict_budget(tools, _schema_validation.STRICT_CANDIDATES)
    assert report["tool_count"] <= _schema_validation.STRICT_LIMITS["max_tools"] == 20
    assert report["optional_params"] <= _schema_validation.STRICT_LIMITS["max_optional_params"] == 22
    assert report["union_params"] <= _schema_validation.STRICT_LIMITS["max_union_params"] == 14
    assert report["open_dicts"] == []


def test_build_agent_tools_calls_check_strict_budget_and_logs_error_on_overflow(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[int] = []
    real_check = _schema_validation.check_strict_budget

    def _spy(tools: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(len(list(tools)))
        return real_check(tools, *args, **kwargs)

    monkeypatch.setattr(_schema_validation, "check_strict_budget", _spy)
    built = build_agent_tools(_DummyAdapter())
    assert len(calls) == 1 and calls[0] == len(built)

    monkeypatch.setattr(_schema_validation, "check_strict_budget", real_check)
    monkeypatch.setattr(
        _schema_validation,
        "STRICT_LIMITS",
        {"max_tools": 20, "max_optional_params": 1, "max_union_params": 14},
    )
    with caplog.at_level(logging.ERROR):
        built_overflow = build_agent_tools(_DummyAdapter())
    assert built_overflow
    error_logs = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert error_logs, caplog.records
    assert any("find_tools" in msg and "7" in msg for msg in error_logs), error_logs


def test_strict_budget_check_rejects_overflow_and_open_dict() -> None:
    class _ManyOpts(BaseModel):
        model_config = ConfigDict(extra="forbid")
        p01: str = ""
        p02: str = ""
        p03: str = ""
        p04: str = ""
        p05: str = ""
        p06: str = ""
        p07: str = ""
        p08: str = ""
        p09: str = ""
        p10: str = ""
        p11: str = ""
        p12: str = ""
        p13: str = ""
        p14: str = ""
        p15: str = ""
        p16: str = ""
        p17: str = ""
        p18: str = ""
        p19: str = ""
        p20: str = ""
        p21: str = ""
        p22: str = ""
        p23: str = ""

    class _OpenDict(BaseModel):
        payload: dict[str, Any] = Field(default_factory=dict)

    class _OpenWithProps(BaseModel):
        model_config = ConfigDict(extra="allow")
        op: str = "x"

    overflow_tool = SimpleNamespace(name="overflow", description="x", args_schema=_ManyOpts)
    open_dict_tool = SimpleNamespace(name="open_dict", description="x", args_schema=_OpenDict)
    open_props_tool = SimpleNamespace(name="open_props", description="x", args_schema=_OpenWithProps)
    edit_tool = SimpleNamespace(name="edit_workflow", description="x", args_schema=EditWorkflowSchema)

    with pytest.raises(ValueError, match="optional"):
        _schema_validation.check_strict_budget([overflow_tool], ("overflow",))
    with pytest.raises(ValueError, match="open dict"):
        _schema_validation.check_strict_budget([open_dict_tool], ("open_dict",))
    with pytest.raises(ValueError, match="open dict"):
        _schema_validation.check_strict_budget([open_props_tool], ("open_props",))
    with pytest.raises(ValueError, match="open dict"):
        _schema_validation.check_strict_budget([edit_tool], ("edit_workflow",))


def test_input_examples_exist_and_validate_against_tool_schemas() -> None:
    tools = _tools_by_name()
    for name in ("edit_workflow", "start_autosearch", "visualize"):
        examples = _schema_validation.TOOL_INPUT_EXAMPLES[name]
        assert len(examples) >= 2
        assert tools[name].metadata.get("input_examples") == examples
        for ex in examples:
            tools[name].args_schema.model_validate(ex)
