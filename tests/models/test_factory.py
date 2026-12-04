"""Factory snapshot: public parameters of the official class per protocol and role, and the binding order."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableBinding
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from tests.models.conftest import (
    ANTHROPIC_RECORD,
    DEEPSEEK_RECORD,
    ENV,
    FAKE_KEY,
    GEMINI_RECORD,
    OPENAI_RECORD,
    record_dict,
)
from topdown_agent.agent.tools._schema_validation import TOOL_INPUT_EXAMPLES
from topdown_agent.agent.tools._shared import StableStructuredTool
from topdown_agent.agent.tools.edit_workflow import EditWorkflowSchema
from topdown_agent.agent.tools.find_tools import FindToolsSchema
from topdown_agent.models import factory
from topdown_agent.models.config import Capabilities, ModelRecord
from topdown_agent.models.errors import ModelCallError
from topdown_agent.models.secrets import write_secret

Activate = Callable[[dict[str, ModelRecord]], None]
TOOL = {"name": "lookup", "description": "Look something up.", "input_schema": {"type": "object", "properties": {}}}
BETA = "thinking-binding-controls-2026-08-01"
DROP_BLOCK = {"prefix_mismatch_behavior": "drop_block"}


@tool
def search(query: str) -> str:
    """Search for something."""
    return query


def records(base: dict[str, Any], **per_role: dict[str, Any]) -> dict[str, ModelRecord]:
    out = {}
    for role in ("main", "aux", "vision"):
        out[role] = ModelRecord.model_validate(record_dict(base, **per_role.get(role, {})))
    return out


ANTHROPIC_ROLES = records(ANTHROPIC_RECORD, aux={
    "reasoning": {"effort": "low", "display": "omitted"},
    "capabilities": {**ANTHROPIC_RECORD["capabilities"], "max_output_tokens": 8192},
})
OPENAI_ROLES = records(OPENAI_RECORD, aux={"reasoning": {"effort": "low", "display": None}})
DEEPSEEK_ROLES = records(DEEPSEEK_RECORD)
GEMINI_ROLES = records(
    GEMINI_RECORD,
    main={
        "model": "gemini-3.1-pro-preview",
        "capabilities": {**GEMINI_RECORD["capabilities"], "max_output_tokens": 32000, "reasoning": "effort"},
        "reasoning": {"effort": "high", "display": None},
    },
    aux={"capabilities": {**GEMINI_RECORD["capabilities"], "max_output_tokens": 4096}},
)


def anthropic_snapshot(effort: str, max_tokens: int) -> dict[str, Any]:
    return {
        "class": ChatAnthropic, "betas": [BETA], "effort": effort, "max_retries": 2, "max_tokens": max_tokens,
        "streaming": True, "fallback_timeout": 240.0,
        "thinking": {"type": "adaptive", "display": "omitted", "block_binding": DROP_BLOCK},
        "bound_timeout": httpx.Timeout(connect=10, read=240, write=30, pool=10),
    }


def openai_snapshot(cls: type, effort: str | None, model_name: str = "gpt-test",
                    api_base: str = "https://api.openai.example/v1") -> dict[str, Any]:
    return {
        "class": cls, "model_name": model_name, "api_base": api_base, "reasoning_effort": effort,
        "max_retries": 2, "max_tokens": 8192, "streaming": True, "stream_usage": True,
        "timeout": httpx.Timeout(connect=10, read=120, write=30, pool=10), "stream_chunk_timeout": 120.0,
        "bound_timeout": None, "follow_redirects": False, "trust_env": True,
    }


def gemini_snapshot(model_name: str, max_output_tokens: int, thinking_level: str | None,
                    include_thoughts: bool | None) -> dict[str, Any]:
    return {
        "class": ChatGoogleGenerativeAI, "model": model_name, "base_url": "https://generativelanguage.googleapis.com",
        "max_output_tokens": max_output_tokens, "max_retries": 3, "timeout": 120.0, "streaming": True,
        "thinking_level": thinking_level, "reasoning_effort": thinking_level, "thinking_budget": None,
        "include_thoughts": include_thoughts, "bound_timeout": None,
    }


def snapshot(binding: Runnable) -> dict[str, Any]:
    assert isinstance(binding, RunnableBinding)
    model = binding.bound
    common = {"class": type(model), "max_retries": model.max_retries, "streaming": model.streaming,
              "bound_timeout": binding.kwargs.get("timeout")}
    if isinstance(model, ChatAnthropic):
        return {**common, "max_tokens": model.max_tokens, "betas": model.betas, "thinking": model.thinking,
                "effort": model.effort, "fallback_timeout": model.default_request_timeout}
    if isinstance(model, ChatGoogleGenerativeAI):
        return {**common, "model": model.model, "base_url": model.base_url,
                "max_output_tokens": model.max_output_tokens, "thinking_level": model.thinking_level,
                "reasoning_effort": model.reasoning_effort, "thinking_budget": model.thinking_budget,
                "include_thoughts": model.include_thoughts, "timeout": model.timeout}
    assert isinstance(model, (ChatOpenAI, ChatDeepSeek))
    api_base = model.api_base if isinstance(model, ChatDeepSeek) else model.openai_api_base
    return {**common, "model_name": model.model_name, "api_base": api_base, "max_tokens": model.max_tokens,
            "reasoning_effort": model.reasoning_effort, "stream_usage": model.stream_usage,
            "timeout": model.request_timeout, "stream_chunk_timeout": model.stream_chunk_timeout,
            "follow_redirects": model.http_async_client.follow_redirects,
            "trust_env": model.http_async_client._trust_env}


SNAPSHOTS = [
    ("anthropic", ANTHROPIC_ROLES, "main", anthropic_snapshot("medium", 32000)),
    ("anthropic", ANTHROPIC_ROLES, "aux", anthropic_snapshot("low", 8192)),
    ("anthropic", ANTHROPIC_ROLES, "vision", anthropic_snapshot("medium", 32000)),
    ("openai", OPENAI_ROLES, "main", openai_snapshot(ChatOpenAI, "high")),
    ("openai", OPENAI_ROLES, "aux", openai_snapshot(ChatOpenAI, "low")),
    ("openai", OPENAI_ROLES, "vision", openai_snapshot(ChatOpenAI, "high")),
    ("deepseek", DEEPSEEK_ROLES, "main", openai_snapshot(
        ChatDeepSeek, None, "deepseek-reasoner", "https://api.deepseek.example")),
    ("deepseek", DEEPSEEK_ROLES, "aux", openai_snapshot(
        ChatDeepSeek, None, "deepseek-reasoner", "https://api.deepseek.example")),
    ("deepseek", DEEPSEEK_ROLES, "vision", openai_snapshot(
        ChatDeepSeek, None, "deepseek-reasoner", "https://api.deepseek.example")),
    ("gemini", GEMINI_ROLES, "main", gemini_snapshot("gemini-3.1-pro-preview", 32000, "high", False)),
    ("gemini", GEMINI_ROLES, "aux", gemini_snapshot("gemini-3-flash-preview", 4096, None, None)),
    ("gemini", GEMINI_ROLES, "vision", gemini_snapshot("gemini-3-flash-preview", 8192, None, None)),
]


@pytest.mark.parametrize(("roles", "role", "expected"), [s[1:] for s in SNAPSHOTS],
                         ids=[f"{s[0]}-{s[2]}" for s in SNAPSHOTS])
def test_factory_snapshot_matches_record(activate_records: Activate, roles: dict[str, ModelRecord], role: str,
                                         expected: dict[str, Any]) -> None:
    activate_records(roles)
    assert snapshot(factory.get_model(role)) == expected  # type: ignore[arg-type]  # parametrized role literal


def test_thinking_off_disables_thinking_and_drops_beta(activate_records: Activate) -> None:
    activate_records(ANTHROPIC_ROLES)
    model = factory.get_model("main", thinking_off=True).bound
    assert (model.thinking, model.betas, model.effort) == ({"type": "disabled"}, None, "medium")


@pytest.mark.parametrize("effort", ["xhigh", "max"])
def test_thinking_off_above_high_uses_low_effort_adaptive(activate_records: Activate, effort: str) -> None:
    activate_records(records(ANTHROPIC_RECORD, main={"reasoning": {"effort": effort, "display": "omitted"}}))
    model = factory.get_model("main", thinking_off=True).bound
    assert (model.thinking["type"], model.effort, model.betas) == ("adaptive", "low", [BETA])


def test_keys_resolve_from_secret_env_and_none(activate_records: Activate) -> None:
    local = ModelRecord.model_validate(record_dict(OPENAI_RECORD, api_key="none", base_url="http://127.0.0.1:9/v1"))
    activate_records({"main": ANTHROPIC_ROLES["main"], "aux": OPENAI_ROLES["aux"], "vision": local})
    assert factory.get_model("main").bound.anthropic_api_key.get_secret_value() == FAKE_KEY
    assert factory.get_model("aux").bound.openai_api_key.get_secret_value() == ENV["TEST_MODEL_KEY"]
    assert factory.get_model("vision").bound.openai_api_key.get_secret_value() == "none"


def _make_find_tools() -> StableStructuredTool:
    return StableStructuredTool.from_function(
        func=lambda **_kw: "{}",
        name="find_tools",
        description="Search tools.",
        args_schema=FindToolsSchema,
    )


def _make_edit_workflow() -> StableStructuredTool:
    return StableStructuredTool.from_function(
        func=lambda **_kw: "{}",
        name="edit_workflow",
        description="Edit workflow.",
        args_schema=EditWorkflowSchema,
        metadata={"input_examples": TOOL_INPUT_EXAMPLES["edit_workflow"]},
    )


def _make_deferred_lookup() -> StableStructuredTool:
    return StableStructuredTool.from_function(
        func=lambda **_kw: "{}",
        name="deferred_lookup",
        description="Deferred lookup.",
        args_schema=FindToolsSchema,
        metadata={"defer_loading": True},
    )


def test_tool_options_follow_capabilities(activate_records: Activate) -> None:
    activate_records({"main": ANTHROPIC_ROLES["main"], "aux": OPENAI_ROLES["aux"]})
    find_tools_tool = _make_find_tools()
    ant_tools = {t["name"]: t for t in factory.get_model("main", tools=[find_tools_tool, search]).kwargs["tools"]}
    assert ant_tools["find_tools"]["strict"] is True
    assert "required" not in ant_tools["find_tools"]["input_schema"]
    assert "strict" not in ant_tools["search"]

    no_strict = factory.get_model("main", tools=[find_tools_tool, search], strict=False).kwargs["tools"]
    assert all("strict" not in item for item in no_strict)

    openai_kwargs = factory.get_model("aux", tools=[find_tools_tool, search]).kwargs
    assert openai_kwargs["parallel_tool_calls"] is False
    assert all("strict" not in item and "strict" not in item["function"] for item in openai_kwargs["tools"])


def test_instances_are_reused_until_the_revision_changes(activate_records: Activate) -> None:
    activate_records(ANTHROPIC_ROLES)
    revision = factory.config_revision()
    first = factory.get_model("main").bound
    assert factory.get_model("main", tools=[TOOL]).bound is first
    assert factory.get_model("main", thinking_off=True).bound is not first
    activate_records(ANTHROPIC_ROLES)
    assert factory.config_revision() == revision + 1
    assert factory.get_model("main").bound is not first


def test_unconfigured_role_raises_not_configured(activate_records: Activate) -> None:
    activate_records({"main": ANTHROPIC_ROLES["main"], "aux": ANTHROPIC_ROLES["aux"]})
    with pytest.raises(ModelCallError) as info:
        factory.get_model("vision")
    assert info.value.kind == "not_configured"
    assert factory.model_record("main") == ANTHROPIC_ROLES["main"]


def test_nothing_active_raises_not_configured(activate_records: Activate, tmp_path: Any) -> None:
    factory.activate(None, state_dir=tmp_path, env_getter=lambda _n: None)
    with pytest.raises(ModelCallError) as info:
        factory.get_model("main")
    assert info.value.kind == "not_configured"


def test_gemini_public_parameters_thinking_off_and_tool_binding(
    activate_records: Activate, state_dir: Any,
) -> None:
    write_secret(state_dir, "gemini-main", FAKE_KEY)
    main = ModelRecord.model_validate({**GEMINI_ROLES["main"].model_dump(), "api_key": "secret:gemini-main"})
    local = ModelRecord.model_validate(record_dict(
        GEMINI_RECORD, api_key="none", base_url="http://127.0.0.1:18400/v1beta",
    ))
    activate_records({"main": main, "aux": GEMINI_ROLES["aux"], "vision": local})

    assert factory.get_model("main").bound.google_api_key.get_secret_value() == FAKE_KEY
    assert factory.get_model("aux").bound.google_api_key.get_secret_value() == ENV["TEST_MODEL_KEY"]
    assert factory.get_model("vision").bound.google_api_key.get_secret_value() == "none"

    effort_off = factory.get_model("main", thinking_off=True).bound
    assert (effort_off.thinking_level, effort_off.thinking_budget, effort_off.include_thoughts) == ("low", None, False)
    none_off = factory.get_model("aux", thinking_off=True).bound
    assert (none_off.thinking_level, none_off.thinking_budget, none_off.include_thoughts) == (None, 0, False)

    bound = factory.get_model("main", tools=[_make_find_tools(), search])
    assert "parallel_tool_calls" not in bound.kwargs
    req = bound.bound._prepare_request([HumanMessage("hi")], **bound.kwargs)
    assert req["config"].http_options.timeout == 120000
    assert req["config"].http_options.retry_options.attempts == 3
    assert req["config"].thinking_config.thinking_level.value == "HIGH"
    assert req["config"].thinking_config.include_thoughts is False
    assert factory.model_limits(bound, "main") == (32000, "high")
    assert factory.model_limits(factory.get_model("aux"), "aux") == (4096, None)


def test_deepseek_public_parameters_and_effort_mapping(activate_records: Activate) -> None:
    effort_rec = ModelRecord.model_validate(record_dict(
        DEEPSEEK_RECORD,
        reasoning={"effort": "medium", "display": None},
        capabilities={**DEEPSEEK_RECORD["capabilities"], "reasoning": "effort", "reasoning_field": None},
    ))
    activate_records({"main": DEEPSEEK_ROLES["main"], "aux": effort_rec})
    ds_field = factory.get_model("main").bound
    ds_effort = factory.get_model("aux").bound
    assert ds_field.api_key.get_secret_value() == ENV["TEST_MODEL_KEY"]
    assert ds_field.root_async_client.max_retries == 2
    assert ds_field.root_async_client.timeout == httpx.Timeout(connect=10, read=120, write=30, pool=10)
    assert ds_field.reasoning_effort is None
    assert ds_effort.reasoning_effort == "medium"
    assert factory.model_limits(factory.get_model("aux"), "aux") == (8192, "medium")


@pytest.mark.parametrize(
    ("details", "expected"),
    [({"cache_read": 0}, True), ({"cache_creation": 5}, True), ({}, False), (None, False)],
)
def test_cache_supported_checks_cache_keys(details: dict[str, int] | None, expected: bool) -> None:
    usage = None if details is None else {
        "input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "input_token_details": details}
    assert factory.cache_supported(AIMessage(content="x", usage_metadata=usage)) is expected


# ---- binding order (L10 F15): tools first, then the per-request timeout ----

SSE_OK = b"".join(
    f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()
    for name, data in [
        ("message_start", {"type": "message_start", "message": {
            "id": "m", "type": "message", "role": "assistant", "model": "fake", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": "ok"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                           "usage": {"output_tokens": 1}}),
        ("message_stop", {"type": "message_stop"}),
    ]
)


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Route every httpx.AsyncClient through a MockTransport that records timeout and body."""
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({
            "timeout": request.extensions.get("timeout"),
            "body": json.loads(request.content),
            "betas": request.headers.get_list("anthropic-beta", split_commas=True),
        })
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=SSE_OK)

    original = httpx.AsyncClient.__init__

    def init(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> None:
        kwargs["transport"] = httpx.MockTransport(handler)
        original(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    return seen


async def assert_tools_and_timeout(model: Runnable, seen: list[dict[str, Any]]) -> None:
    assert isinstance(model, RunnableBinding)
    assert {"tools", "timeout"} <= set(model.kwargs)
    await model.ainvoke([HumanMessage("hi")])
    assert seen[-1]["timeout"] == {"connect": 10, "read": 240, "write": 30, "pool": 10}
    assert seen[-1]["body"]["tools"][0]["name"] == "lookup"
    assert "timeout" not in seen[-1]["body"]


def unique_anthropic_roles() -> dict[str, ModelRecord]:
    # langchain-anthropic caches its httpx client per base_url; a fresh host gets the mock transport.
    url = f"https://bind-order-{uuid.uuid4().hex}.example"
    return {"main": ModelRecord.model_validate(record_dict(ANTHROPIC_RECORD, base_url=url))}


async def test_factory_binds_tools_before_timeout(activate_records: Activate, captured: list[dict[str, Any]]) -> None:
    activate_records(unique_anthropic_roles())
    await assert_tools_and_timeout(factory.get_model("main", tools=[TOOL]), captured)


async def test_reverse_binding_order_loses_timeout(activate_records: Activate, captured: list[dict[str, Any]]) -> None:
    activate_records(unique_anthropic_roles())
    instance = factory.get_model("main").bound
    reversed_order = instance.bind(timeout=factory.http_timeout(factory.model_record("main"))).bind_tools([TOOL])
    with pytest.raises(AssertionError):
        await assert_tools_and_timeout(reversed_order, captured)
    await reversed_order.ainvoke([HumanMessage("hi")])
    assert captured[-1]["timeout"] == {"connect": 240, "read": 240, "write": 240, "pool": 240}


async def test_anthropic_metadata_passthrough_and_beta_without_mutating_tools(
    activate_records: Activate, captured: list[dict[str, Any]],
) -> None:
    activate_records(unique_anthropic_roles())
    find_tools_tool = _make_find_tools()
    edit_tool = _make_edit_workflow()
    deferred_tool = _make_deferred_lookup()
    orig_desc = edit_tool.description
    orig_meta = copy.deepcopy(edit_tool.metadata)

    model = factory.get_model("main", tools=[find_tools_tool, edit_tool, deferred_tool])
    await model.ainvoke([HumanMessage("hi")])

    req = captured[-1]
    by_name = {t["name"]: t for t in req["body"]["tools"]}
    assert by_name["find_tools"]["strict"] is True
    assert "required" not in by_name["find_tools"]["input_schema"]
    assert by_name["edit_workflow"]["input_examples"] == TOOL_INPUT_EXAMPLES["edit_workflow"]
    assert "strict" not in by_name["edit_workflow"]
    assert by_name["deferred_lookup"]["defer_loading"] is True
    assert "advanced-tool-use-2025-11-20" in req["betas"]
    assert edit_tool.description == orig_desc
    assert edit_tool.metadata == orig_meta


def test_input_examples_and_defer_loading_respect_capabilities(activate_records: Activate) -> None:
    base_ant = ANTHROPIC_ROLES["main"]
    no_extras_caps = Capabilities.model_validate({
        **base_ant.capabilities.model_dump(), "input_examples": False, "defer_loading": False,
    })
    ant_limited = base_ant.model_copy(update={"capabilities": no_extras_caps})
    activate_records({"main": ant_limited, "aux": OPENAI_ROLES["aux"]})

    edit_tool = _make_edit_workflow()
    deferred_tool = _make_deferred_lookup()
    orig_desc = edit_tool.description
    first_json = json.dumps(TOOL_INPUT_EXAMPLES["edit_workflow"][0], ensure_ascii=False)

    ant_tools = {t["name"]: t for t in factory.get_model("main", tools=[edit_tool, deferred_tool]).kwargs["tools"]}
    assert "input_examples" not in ant_tools["edit_workflow"]
    assert ant_tools["edit_workflow"]["description"].endswith(first_json)
    assert "defer_loading" not in ant_tools["deferred_lookup"]
    assert edit_tool.description == orig_desc

    oai_tools = {
        t["function"]["name"]: t for t in factory.get_model("aux", tools=[edit_tool, deferred_tool]).kwargs["tools"]
    }
    assert "input_examples" not in oai_tools["edit_workflow"]
    assert "input_examples" not in oai_tools["edit_workflow"]["function"]
    assert oai_tools["edit_workflow"]["function"]["description"].endswith(first_json)
    assert "defer_loading" not in oai_tools["deferred_lookup"]
    assert "defer_loading" not in oai_tools["deferred_lookup"]["function"]
    assert edit_tool.description == orig_desc


def test_anthropic_rejects_all_deferred_toolset(activate_records: Activate) -> None:
    activate_records(ANTHROPIC_ROLES)
    deferred_tool = _make_deferred_lookup()
    with pytest.raises(ValueError, match="non-deferred"):
        factory.get_model("main", tools=[deferred_tool])
    assert factory.get_model("main", tools=[]).kwargs["tools"] == []
    mixed = factory.get_model("main", tools=[search, deferred_tool]).kwargs["tools"]
    assert {t["name"]: t.get("defer_loading") for t in mixed} == {"search": None, "deferred_lookup": True}


async def test_tool_reference_passthrough_and_thread_tools_byte_identical(
    activate_records: Activate, captured: list[dict[str, Any]],
) -> None:
    activate_records(unique_anthropic_roles())
    tools = [_make_find_tools(), _make_edit_workflow(), _make_deferred_lookup()]

    m1 = factory.get_model("main", tools=tools)
    await m1.ainvoke([HumanMessage("find deferred")])
    m2 = factory.get_model("main", tools=tools)
    await m2.ainvoke([
        HumanMessage("find deferred"),
        AIMessage(content="", tool_calls=[{"name": "find_tools", "args": {"query": "deferred_lookup"}, "id": "tu_1"}]),
        ToolMessage(content=[{"type": "tool_reference", "tool_name": "deferred_lookup"}], tool_call_id="tu_1"),
    ])

    raw1 = json.dumps(captured[-2]["body"]["tools"], sort_keys=True, ensure_ascii=False)
    raw2 = json.dumps(captured[-1]["body"]["tools"], sort_keys=True, ensure_ascii=False)
    assert raw1 == raw2
    tool_result = captured[-1]["body"]["messages"][-1]["content"][0]
    assert tool_result["content"] == [{"type": "tool_reference", "tool_name": "deferred_lookup"}]


async def test_non_anthropic_protocols_strip_strict_examples_and_defer_from_dicts(
    activate_records: Activate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    oai_bodies: list[dict[str, Any]] = []
    oai_sse = (
        b'data: {"id":"c1","object":"chat.completion.chunk","created":0,"model":"m",'
        b'"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n"
    )
    orig_init = httpx.AsyncClient.__init__

    def init(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> None:
        kwargs["transport"] = httpx.MockTransport(
            lambda req: (oai_bodies.append(json.loads(req.content)),
                         httpx.Response(200, headers={"content-type": "text/event-stream"}, content=oai_sse))[1],
        )
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    oai_rec = ModelRecord.model_validate(record_dict(OPENAI_RECORD, api_key="none", base_url="http://127.0.0.1:9/v1"))
    gemini_rec = ModelRecord.model_validate(record_dict(
        OPENAI_RECORD, protocol="gemini", provider="google", model="gemini-2.5-pro",
        reasoning={"effort": None, "display": None},
        capabilities={**OPENAI_RECORD["capabilities"], "reasoning": "none", "reasoning_field": None},
    ))
    activate_records({"main": ANTHROPIC_ROLES["main"], "aux": oai_rec})

    dict_tools: list[dict[str, Any]] = [
        {"name": "ant_shape", "description": "Ant.", "input_schema": {"type": "object", "properties": {}},
         "strict": True, "input_examples": [{"a": 1}], "defer_loading": True},
        {"name": "flat_oai", "description": "Flat.", "parameters": {"type": "object", "properties": {}},
         "strict": True, "input_examples": [{"b": 2}], "defer_loading": False},
        {"type": "function", "strict": True, "input_examples": [{"c": 3}], "defer_loading": True,
         "function": {"name": "wrapped_oai", "description": "Wrapped.",
                      "parameters": {"type": "object", "properties": {}},
                      "strict": True, "input_examples": [{"c": 3}], "defer_loading": True}},
        {"type": "function",
         "function": {"name": "inner_only", "description": "Inner.",
                      "parameters": {"type": "object", "properties": {}},
                      "strict": True, "input_examples": [{"d": 4}], "defer_loading": True}},
    ]
    originals = copy.deepcopy(dict_tools)

    model = factory.get_model("aux", tools=dict_tools)
    await model.ainvoke([HumanMessage("hi")])
    gemini_tools = factory._prepare_tools(gemini_rec, dict_tools)

    for sent_tools in (model.kwargs["tools"], oai_bodies[-1]["tools"], gemini_tools):
        by_name = {item["function"]["name"]: item for item in sent_tools}
        for name, item in by_name.items():
            for forbidden in ("strict", "input_examples", "defer_loading"):
                assert forbidden not in item, (name, forbidden)
                assert forbidden not in item["function"], (name, forbidden)
        assert by_name["ant_shape"]["function"]["description"].endswith('Example: {"a": 1}')
        assert by_name["flat_oai"]["function"]["description"].endswith('Example: {"b": 2}')
        assert by_name["wrapped_oai"]["function"]["description"].endswith('Example: {"c": 3}')
        assert by_name["inner_only"]["function"]["description"].endswith('Example: {"d": 4}')
    assert dict_tools == originals


def test_importing_models_does_not_load_the_gemini_sdk() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys, topdown_agent.models; print('langchain_google_genai' in sys.modules)"],
        capture_output=True, text=True, timeout=120, check=True,
    )
    assert proc.stdout.strip() == "False"
