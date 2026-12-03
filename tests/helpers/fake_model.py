"""Scripted chat model for tests that exercise LangChain's callback path."""

from collections.abc import AsyncIterator, Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field, SkipValidation


class FakeModel(BaseChatModel):
    """Return scripted replies or emit chunks without contacting a provider."""

    replies: list[SkipValidation[AIMessage | Exception]] = Field(default_factory=list)
    emit: Callable[[], AsyncIterator[AIMessageChunk]] | None = None
    streaming: bool = False
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    tools_bound: list[bool] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> Any:
        return self.bind(tools=tools, **kwargs)

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("This fake only supports async calls")

    async def _agenerate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        self.tools_bound.append(bool(kwargs.get("tools")))
        self.calls.append(messages)
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply.model_copy(deep=True))])

    async def _astream(self, messages: list[BaseMessage], **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        self.tools_bound.append(bool(kwargs.get("tools")))
        self.calls.append(messages)
        assert self.emit is not None
        async for chunk in self.emit():
            yield ChatGenerationChunk(message=chunk)
