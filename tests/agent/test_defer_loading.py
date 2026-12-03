"""Contract tests for defer_loading off-mode defaults and the Anthropic L5 guard."""
from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import yaml
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from tests.models.conftest import ANTHROPIC_RECORD, ENV, FAKE_KEY, OPENAI_RECORD, record_dict
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.agent.tools._shared import StableStructuredTool
from topdown_agent.agent.tools.find_tools import FindToolsSchema, build_find_tools
from topdown_agent.models import factory
from topdown_agent.models.config import ModelRecord, ModelsConfig, parse_models_config
from topdown_agent.models.secrets import write_secret

REPO_ROOT = Path(__file__).resolve().parents[2]
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")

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


def _make_adapter(tmp_path: Path) -> AgentAdapter:
    svc = Mock()
    svc.list_tools.return_value = []
    svc.locate.return_value = ("/bin/true", None)
    adapter = AgentAdapter(Mock(), svc, tmp_path / "ws")
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    return adapter


def _make_tool(name: str, *, defer: bool | None = None) -> StableStructuredTool:
    metadata = None if defer is None else {"defer_loading": defer}
    return StableStructuredTool.from_function(
        func=lambda **_kw: "{}",
        name=name,
        description=f"Test tool {name}.",
        args_schema=FindToolsSchema,
        metadata=metadata,
    )


def _anthropic_record(*, defer_loading: bool) -> ModelRecord:
    url = f"https://defer-test-{uuid.uuid4().hex}.example"
    return ModelRecord.model_validate(record_dict(
        ANTHROPIC_RECORD,
        base_url=url,
        capabilities={**ANTHROPIC_RECORD["capabilities"], "defer_loading": defer_loading},
    ))


@pytest.fixture
def active_state(tmp_path: Path) -> Iterator[Path]:
    state_dir = tmp_path / "state"
    write_secret(state_dir, "anthropic-main", FAKE_KEY)
    yield state_dir
    factory.activate(None, state_dir=state_dir, env_getter=ENV.get)


@pytest.fixture
def captured_anthropic(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    for var in PROXY_VARS:
        monkeypatch.delenv(var, raising=False)
        monkeypatch.delenv(var.lower(), raising=False)
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"body": json.loads(request.content)})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=SSE_OK)

    original = httpx.AsyncClient.__init__

    def init(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> None:
        kwargs["transport"] = httpx.MockTransport(handler)
        original(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    return seen


def test_example_models_config_disables_defer_loading(active_state: Path) -> None:
    text = (REPO_ROOT / "models.example.yaml").read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    assert raw["models"]["main"]["capabilities"]["defer_loading"] is False
    assert raw["models"]["aux"]["capabilities"]["defer_loading"] is False

    cfg = parse_models_config(text, state_dir=active_state, env_getter=ENV.get)
    assert {"main", "aux"} <= set(cfg.models)
    for role, record in cfg.models.items():
        assert record.capabilities.defer_loading is False, role


@pytest.mark.asyncio
async def test_off_mode_build_agent_tools_and_get_model_omit_defer_loading(
    tmp_path: Path, active_state: Path, captured_anthropic: list[dict[str, Any]],
) -> None:
    tools = build_agent_tools(_make_adapter(tmp_path))
    assert tools
    for tool_obj in tools:
        meta = tool_obj.metadata if isinstance(tool_obj.metadata, dict) else {}
        assert "defer_loading" not in meta, tool_obj.name

    rec_off = _anthropic_record(defer_loading=False)
    rec_on = _anthropic_record(defer_loading=True)
    factory.activate(
        ModelsConfig.model_construct(version=1, models={"main": rec_off, "aux": rec_on}),
        state_dir=active_state,
        env_getter=ENV.get,
    )

    bound_off = factory.get_model("main", tools=tools)
    assert all("defer_loading" not in item for item in bound_off.kwargs["tools"])
    await bound_off.ainvoke([HumanMessage("hi")])
    assert all("defer_loading" not in item for item in captured_anthropic[-1]["body"]["tools"])

    bound_on = factory.get_model("aux", tools=tools)
    assert all("defer_loading" not in item for item in bound_on.kwargs["tools"])


@pytest.mark.parametrize("protocol", ["openai_compat", "gemini"])
def test_non_anthropic_protocols_reject_and_strip_defer_loading(active_state: Path, protocol: str) -> None:
    base = record_dict(OPENAI_RECORD)
    if protocol == "gemini":
        base.update(
            protocol="gemini",
            provider="google",
            model="gemini-2.5-pro",
            reasoning={"effort": None, "display": None},
            capabilities={**OPENAI_RECORD["capabilities"], "reasoning": "none", "reasoning_field": None},
        )
    invalid = record_dict(base, capabilities={**base["capabilities"], "defer_loading": True})
    with pytest.raises(ValidationError, match="defer_loading"):
        ModelRecord.model_validate(invalid)

    valid_rec = ModelRecord.model_validate(base)
    raw_tools: list[Any] = [
        _make_tool("deferred_tool", defer=True),
        {
            "name": "deferred_dict",
            "description": "Deferred dict.",
            "input_schema": {"type": "object", "properties": {}},
            "defer_loading": True,
        },
    ]
    prepared = factory._prepare_tools(valid_rec, raw_tools)
    for item in prepared:
        assert "defer_loading" not in item
        assert "defer_loading" not in item["function"]

    if protocol == "openai_compat":
        factory.activate(
            ModelsConfig.model_construct(version=1, models={"main": valid_rec, "aux": valid_rec}),
            state_dir=active_state,
            env_getter=ENV.get,
        )
        bound = factory.get_model("main", tools=raw_tools)
        for item in bound.kwargs["tools"]:
            assert "defer_loading" not in item
            assert "defer_loading" not in item["function"]


@pytest.mark.asyncio
async def test_l3_off_mode_find_tools_returns_plain_json_without_tool_reference(tmp_path: Path) -> None:
    """L3 (off mode): find_tools returns plain JSON text with no tool_reference blocks."""
    adapter = SimpleNamespace(
        _workspace_root=tmp_path / "ws",
        _svc=SimpleNamespace(locate=lambda spec: ("/bin/true", None)),
        get_workspace_for_thread=AsyncMock(return_value=None),
        list_workflow_templates=lambda **_kw: [],
    )
    (find_tool,) = build_find_tools(adapter)
    raw = await find_tool.coroutine(config={"configurable": {"thread_id": "t-l3"}}, op="search", query="sage")
    assert isinstance(raw, str)
    assert "tool_reference" not in raw
    parsed = json.loads(raw)
    assert parsed["ok"] is True


@pytest.mark.asyncio
async def test_l4_off_mode_all_tools_bound_directly_without_defer_loading(
    tmp_path: Path, active_state: Path, captured_anthropic: list[dict[str, Any]],
) -> None:
    """L4 (off mode): tools referenced by skill cards are sent directly with no defer_loading key."""
    tools = build_agent_tools(_make_adapter(tmp_path))
    rec = _anthropic_record(defer_loading=False)
    factory.activate(
        ModelsConfig.model_construct(version=1, models={"main": rec, "aux": rec}),
        state_dir=active_state,
        env_getter=ENV.get,
    )
    bound = factory.get_model("main", tools=tools)
    await bound.ainvoke([HumanMessage("run analysis")])

    sent = {item["name"]: item for item in captured_anthropic[-1]["body"]["tools"]}
    expected_non_resident = {
        "write_file", "edit_file", "python_kernel", "visualize", "uniprot_fetch", "ptm_lookup", "run_history", "task",
    }
    assert expected_non_resident <= set(sent)
    for name in expected_non_resident:
        assert "defer_loading" not in sent[name]


@pytest.mark.parametrize(
    "all_deferred",
    [
        [_make_tool("only_deferred", defer=True)],
        [_make_tool("first_deferred", defer=True), _make_tool("second_deferred", defer=True)],
        [{"name": "dict_deferred", "description": "Deferred.", "input_schema": {"type": "object", "properties": {}},
          "defer_loading": True}],
    ],
    ids=["single-tool", "multiple-tools", "dict-tool"],
)
def test_l5_all_deferred_toolset_is_rejected_on_anthropic(
    active_state: Path, all_deferred: list[Any],
) -> None:
    """L5: a non-empty Anthropic toolset with every tool deferred must fail closed."""
    rec = _anthropic_record(defer_loading=True)
    factory.activate(
        ModelsConfig.model_construct(version=1, models={"main": rec, "aux": rec}),
        state_dir=active_state,
        env_getter=ENV.get,
    )
    with pytest.raises(ValueError, match="non-deferred"):
        factory.get_model("main", tools=all_deferred)
    with pytest.raises(ValueError, match="non-deferred"):
        factory._prepare_tools(rec, all_deferred)


def test_l5_guard_allows_empty_mixed_and_disabled_toolsets(active_state: Path) -> None:
    rec_on = _anthropic_record(defer_loading=True)
    rec_off = _anthropic_record(defer_loading=False)
    factory.activate(
        ModelsConfig.model_construct(version=1, models={"main": rec_on, "aux": rec_off}),
        state_dir=active_state,
        env_getter=ENV.get,
    )

    assert factory._prepare_tools(rec_on, []) == []
    mixed = factory.get_model("main", tools=[_make_tool("resident"), _make_tool("lazy", defer=True)]).kwargs["tools"]
    by_name = {item["name"]: item for item in mixed}
    assert "defer_loading" not in by_name["resident"]
    assert by_name["lazy"]["defer_loading"] is True

    explicit_false = factory.get_model(
        "main", tools=[_make_tool("resident", defer=False), _make_tool("lazy", defer=True)],
    ).kwargs["tools"]
    by_name_false = {item["name"]: item for item in explicit_false}
    assert by_name_false["resident"]["defer_loading"] is False
    assert by_name_false["lazy"]["defer_loading"] is True

    disabled = factory.get_model("aux", tools=[_make_tool("lazy", defer=True)]).kwargs["tools"]
    assert "defer_loading" not in disabled[0]
