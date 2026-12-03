"""Observe chat stream timing and keep the current attempt's partial reply."""

import logging
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk

from topdown_agent.obs.segment_row import SegmentCounters

logger = logging.getLogger(__name__)


class StreamWatch(AsyncCallbackHandler):
    """Collect model events visible to the graph over one logical model call."""

    run_inline = True  # noqa: V107 - LangChain dispatches these callbacks in stream order.

    def __init__(self) -> None:
        self._run_id: UUID | None = None
        self._started_at = 0.0
        self._last_event_at: float | None = None
        self._text: list[str] = []
        self.first_event_s: float | None = None
        self.max_gap_s: float | None = None

    @property
    def stream_started(self) -> bool:
        """Whether the current attempt has delivered any stream event."""
        return self._last_event_at is not None

    async def on_chat_model_start(
        self, _serialized: dict[str, Any], _messages: list[list[BaseMessage]], *, run_id: UUID, **kwargs: Any,
    ) -> None:
        # Starting another attempt supersedes its predecessor's partial reply.
        self._run_id = run_id
        self._started_at = time.perf_counter()
        self._last_event_at = None
        self._text.clear()

    async def on_llm_new_token(
        self, token: str | list[str | dict[str, Any]], *, run_id: UUID,
        chunk: ChatGenerationChunk | None = None, **kwargs: Any,
    ) -> None:
        if run_id != self._run_id:
            return
        message = chunk.message if isinstance(chunk, ChatGenerationChunk) else None
        if isinstance(message, AIMessageChunk) and message.chunk_position == "last" and not (
            message.content or message.tool_call_chunks or message.response_metadata or message.usage_metadata
        ):
            return  # LangChain's empty end marker does not come from the provider.
        now = time.perf_counter()
        if self._last_event_at is not None:
            self.max_gap_s = max(self.max_gap_s or 0.0, round(now - self._last_event_at, 3))
        elif self.first_event_s is None:
            self.first_event_s = round(now - self._started_at, 3)
        self._last_event_at = now
        text = message.text if message is not None else token
        if isinstance(text, str) and text:
            self._text.append(text)

    def record(self, counters: SegmentCounters) -> dict[str, float | None]:
        """Publish the first observed latency and longest gap, keeping segment maxima."""
        self._run_id = None  # The transport can still emit while cancellation settles.
        if self.first_event_s is not None:
            counters.first_event_s = max(counters.first_event_s or 0.0, self.first_event_s)
        if self.max_gap_s is not None:
            counters.max_gap_s = max(counters.max_gap_s or 0.0, self.max_gap_s)
        timing = {"first_event_s": self.first_event_s, "max_gap_s": self.max_gap_s}
        if self.first_event_s is not None:
            logger.info("Model stream timing", extra=timing)
        return timing

    def stopped_message(self) -> AIMessage | None:
        """Build a text-only message if stopping interrupted a visible reply."""
        text = "".join(self._text).strip()
        return AIMessage(content=text, response_metadata={"stopped_partial": True}) if text else None
