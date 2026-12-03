from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_openai import StreamChunkTimeoutError

from topdown_agent.agent.graph import GRAPH_RETRY, _llm_ainvoke_with_retry
from topdown_agent.models.errors import classify


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("stream stalled"),
        httpx.RemoteProtocolError("peer closed"),
        StreamChunkTimeoutError(10.0),
        ValueError("No generations found in stream."),
    ],
)
async def test_graph_owned_failures_recover_within_bound(error):
    model = Mock(ainvoke=AsyncMock(side_effect=[error, AIMessage(content="Recovered.")]))
    stats = {}
    result = await _llm_ainvoke_with_retry(model, [], {}, stats=stats)
    assert result.content == "Recovered." and stats["retries"] == 1


async def test_empty_reply_is_retried_once_in_graph_layer():
    bad = AIMessage(content="", response_metadata={"stop_reason": "end_turn"})
    model = Mock(ainvoke=AsyncMock(side_effect=[bad, AIMessage(content="Recovered.")]))
    result = await _llm_ainvoke_with_retry(model, [], {})
    assert result.content == "Recovered."
    assert model.ainvoke.await_count == 2


def test_classify_identifies_error_envelope_as_graph_retried():
    failure = classify(ValueError({"type": "rate_limit_error", "code": 429}), stream_started=False)
    assert failure.kind == "error_envelope" and failure.retry_owner == "graph"


async def test_graph_retry_never_replays_beyond_one_retry():
    err = httpx.ReadTimeout("stream stalled")
    model = Mock(ainvoke=AsyncMock(side_effect=err))
    with pytest.raises(httpx.ReadTimeout):
        await _llm_ainvoke_with_retry(model, [], {})
    assert GRAPH_RETRY == 1
    assert model.ainvoke.await_count == 2
