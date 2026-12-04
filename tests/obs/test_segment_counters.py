"""Metadata recorded by the graph, using an in-memory scripted model."""

import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_chat_no_review import ScriptedModel
from tests.helpers.state import state_env
from tests.models.conftest import ANTHROPIC_RECORD, DEEPSEEK_RECORD, record_dict
from topdown_agent.agent import hooks, reason_steps, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.agent.tools import StableStructuredTool
from topdown_agent.agent.tools._shared import error_envelope
from topdown_agent.db.bootstrap import open_state
from topdown_agent.models.config import ModelRecord
from topdown_agent.repos import agent_segments

_CONFIG = {"configurable": {"thread_id": "counts", "ui_lang": "en"}}


class _ModelWithFailures(ScriptedModel):
    async def ainvoke(self, messages, config=None, **kwargs):
        reply = await super().ainvoke(messages, config, **kwargs)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
async def segment_graph(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda thread_id: False)
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    for name in ("build_tree_context_cached", "build_recent_user_ops_block", "build_canvas_summary",
                 "build_unresolved_failures_block", "build_active_sweeps_block"):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)

    async with await open_state(tmp_path / "state") as db:
        def compile_graph(model, tools=()):
            builder = build_agent_graph(model, list(tools), adapter)
            return compile_agent_graph(builder, checkpointer=MemorySaver(), database=db)

        yield compile_graph, db


async def _recorded_segment(db):
    async with db.read() as conn:
        (row,) = await agent_segments.for_request(conn, "req-request")
    return row


def _active_rec(model: str = "configured-model", protocol: str = "anthropic") -> ModelRecord:
    base = DEEPSEEK_RECORD if protocol == "openai_compat" else ANTHROPIC_RECORD
    raw = record_dict(base, model=model, protocol=protocol)
    return ModelRecord.model_validate(raw)


@pytest.mark.parametrize(
    ("protocol", "expected_provider", "response_model"),
    [
        ("anthropic", "anthropic", "resolved-model"),
        ("anthropic", "anthropic", None),
        ("openai_compat", "deepseek", "deepseek-chat"),
    ],
    ids=["anthropic-raw", "anthropic-missing-raw", "provider-from-model-record"],
)
async def test_active_model_records_configured_and_response_models(
    segment_graph, tmp_path, monkeypatch, protocol, expected_provider, response_model,
):
    meta = {"model_provider": "openai" if protocol == "openai_compat" else "anthropic"}
    if response_model is not None:
        meta["model_name"] = response_model
    model = ScriptedModel([AIMessage(content="Hello.", response_metadata=meta)])
    rec = _active_rec("configured-model", protocol)
    monkeypatch.setattr(reason_steps, "get_model", lambda *_a, **_k: model)
    monkeypatch.setattr(reason_steps, "model_record", lambda _role: rec)

    compile_graph, db = segment_graph
    await compile_graph(None).ainvoke(
        {"messages": [HumanMessage(content="Say hello.", id="request")]},
        _CONFIG,
    )

    row = await _recorded_segment(db)
    assert row["request_model"] == "configured-model"
    assert row["provider"] == expected_provider
    assert json.loads(row["response_models_json"]) == ([response_model] if response_model else [])


async def test_segment_counts_a_retried_model_call(segment_graph):
    model = _ModelWithFailures([httpx.ReadTimeout("stream closed"), AIMessage(content="Hello.")])
    compile_graph, db = segment_graph
    await compile_graph(model).ainvoke({"messages": [HumanMessage(content="Say hello.", id="request")]}, _CONFIG)

    row = await _recorded_segment(db)
    assert row["exit"] == "reply_done"
    assert row["llm_calls"] == len(model.calls) == 2


async def test_segment_counts_a_model_call_that_raises(segment_graph):
    model = _ModelWithFailures([ValueError("synthetic model error")])
    compile_graph, db = segment_graph
    with pytest.raises(ValueError, match="synthetic model error"):
        await compile_graph(model).ainvoke({"messages": [HumanMessage(content="Say hello.", id="request")]}, _CONFIG)

    row = await _recorded_segment(db)
    assert row["exit"] == "error"
    assert row["llm_calls"] == len(model.calls) == 1
    assert json.loads(row["response_models_json"]) == []
    assert row["cache_write_tokens"] == 0
    assert row["cache_supported"] is None


async def test_segment_records_one_approval_request_before_interrupt(segment_graph):
    async def update_record() -> str:
        """Update a record after approval."""
        pytest.fail("Tool ran before approval")

    tool = StableStructuredTool.from_function(coroutine=update_record)
    model = ScriptedModel([AIMessage(content="", tool_calls=[{"name": tool.name, "args": {}, "id": "update"}])])
    compile_graph, db = segment_graph
    graph = compile_graph(model, [tool])
    await graph.ainvoke(
        {"messages": [HumanMessage(content="Update the record.", id="request")], "approval_mode": "interactive"},
        _CONFIG,
    )

    assert (await graph.aget_state(_CONFIG)).next == ("await_approval",)
    row = await _recorded_segment(db)
    assert row["exit"] == "waiting_approval"
    assert row["approvals_requested"] == 1


async def test_graph_records_model_calls_and_tool_batch(tmp_path, segment_graph):
    async def list_directory(dir_path: str) -> str:
        """Read a directory."""
        return json.dumps(error_envelope("FILE_NOT_FOUND", "Private failure detail", "Use a known directory."))

    tool = StableStructuredTool.from_function(coroutine=list_directory)
    model = ScriptedModel([
        AIMessage(
            content="",
            tool_calls=[
                {"name": "list_directory", "args": {"dir_path": path}, "id": f"call-{i}"}
                for i, path in enumerate(("./missing", str(tmp_path / "missing")), 1)
            ],
            response_metadata={"model_name": "claude-haiku-4-5", "model_provider": "anthropic"},
            usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
                            "input_token_details": {"cache_read": 20, "cache_creation": 3}},
        ),
        AIMessage(
            content="Done.",
            response_metadata={"model_name": "claude-haiku-4-5-20251001", "model_provider": "anthropic"},
            usage_metadata={"input_tokens": 40, "output_tokens": 3, "total_tokens": 43,
                            "input_token_details": {"cache_read": 5}},
        ),
    ])
    compile_graph, db = segment_graph
    await compile_graph(model, [tool]).ainvoke(
        {"messages": [HumanMessage(content="Check these directories.", id="request")], "approval_mode": "auto"},
        _CONFIG,
    )
    row = await _recorded_segment(db)

    assert (row["llm_calls"], row["input_tokens"], row["output_tokens"], row["cache_read_tokens"]) == (2, 73, 5, 25)
    assert (row["cache_write_tokens"], row["cache_supported"]) == (3, 1)
    assert (row["request_model"], row["provider"]) == ("claude-haiku-4-5", "anthropic")
    assert row["response_models_json"] == '["claude-haiku-4-5", "claude-haiku-4-5-20251001"]'
    assert (row["tool_calls"], row["tool_errors"], row["max_repeat_call"]) == (2, 2, 2)
    assert row["tool_calls_by_name_json"] == '{"list_directory": 2}'
    assert row["error_kinds_json"] == '{"FILE_NOT_FOUND": 2}'
    assert len(row["repeat_fingerprint"]) == 64


async def test_segment_records_one_cache_supported_when_any_call_supports_cache(tmp_path, segment_graph):
    async def list_directory(dir_path: str) -> str:
        """Read a directory."""
        return json.dumps({"ok": True, "path": dir_path})

    tool = StableStructuredTool.from_function(coroutine=list_directory)
    model = ScriptedModel([
        AIMessage(
            content="",
            tool_calls=[{"name": "list_directory", "args": {"dir_path": str(tmp_path)}, "id": "call-1"}],
            response_metadata={"model_name": "claude-haiku-4-5", "model_provider": "anthropic"},
            usage_metadata={
                "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
                "input_token_details": {"cache_read": 5, "cache_creation": 4},
            },
        ),
        AIMessage(
            content="Done.",
            response_metadata={"model_name": "gpt-test", "model_provider": "openai"},
            usage_metadata={"input_tokens": 20, "output_tokens": 3, "total_tokens": 23, "input_token_details": {}},
        ),
    ])
    compile_graph, db = segment_graph
    await compile_graph(model, [tool]).ainvoke(
        {"messages": [HumanMessage(content="Check.", id="request")], "approval_mode": "auto"},
        _CONFIG,
    )
    row = await _recorded_segment(db)
    assert (row["cache_write_tokens"], row["cache_supported"]) == (4, 1)


async def test_segment_records_zero_cache_supported_when_all_calls_lack_cache(segment_graph):
    model = ScriptedModel([
        AIMessage(
            content="Done.",
            response_metadata={"model_name": "gpt-test", "model_provider": "openai"},
            usage_metadata={"input_tokens": 20, "output_tokens": 3, "total_tokens": 23, "input_token_details": {}},
        ),
    ])
    compile_graph, db = segment_graph
    await compile_graph(model).ainvoke(
        {"messages": [HumanMessage(content="Check.", id="request")], "approval_mode": "auto"},
        _CONFIG,
    )
    row = await _recorded_segment(db)
    assert row["cache_supported"] == 0
