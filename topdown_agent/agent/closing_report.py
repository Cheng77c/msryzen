"""Register an unregistered report when a budget or brake forces the closing reply.

A closing reply has no tools, so a report the run already wrote would otherwise stay
unregistered and the user would get nothing to open. The platform registers it first."""
from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from topdown_agent.agent.turn_block import is_platform_context

_log = logging.getLogger(__name__)

AUTO_REGISTER_LABEL = "auto-registered at budget end"
REGISTER_NOW = (
    " If a report file already exists, register it with create_artifact now and say in its title that it is "
    "incomplete; do this before anything else."
)
AUTO_REGISTERED_NOTE = (
    "A report file already written in this run and not yet registered is registered for you, "
    f'labelled "{AUTO_REGISTER_LABEL}"; say that it may be incomplete.'
)
_REPORT_SUFFIXES = (".html", ".htm", ".md")
_WRITE_TOOLS = frozenset({"write_file", "edit_file"})
_PATH_KEYS = ("file_path", "path")


def _is_report_name(path: str) -> bool:
    name = path.rsplit("/", 1)[-1].lower()
    return name.endswith(_REPORT_SUFFIXES) and "report" in name


def _args_paths(call: Mapping[str, Any]) -> list[str]:
    args = call.get("args") or {}
    if not isinstance(args, Mapping):
        return []
    if call.get("name") in _WRITE_TOOLS or call.get("name") == "create_artifact":
        return [str(args[k]) for k in _PATH_KEYS if isinstance(args.get(k), str)]
    return []


def _this_run(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Messages after the last real user message."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, HumanMessage) and not is_platform_context(m):
            return list(messages[i + 1:])
    return list(messages)


def _touches(messages: Sequence[BaseMessage]) -> tuple[dict[str, int], dict[str, int]]:
    """Order of the last write and of the last registration, per path, among this run's tool calls."""
    written: dict[str, int] = {}
    registered: dict[str, int] = {}
    calls = [c for m in _this_run(messages) if isinstance(m, AIMessage) for c in m.tool_calls or ()]
    for order, call in enumerate(calls):
        target = registered if call.get("name") == "create_artifact" else written
        for path in _args_paths(call):
            if target is registered or _is_report_name(path):
                target[path] = order
    return written, registered


def unregistered_report(messages: Sequence[BaseMessage]) -> str | None:
    """The path of the latest report this run wrote or touched and has not registered since."""
    written, registered = _touches(messages)
    pending = [p for p, at in written.items() if registered.get(p, -1) < at]
    return max(pending, key=written.__getitem__) if pending else None


def _registered_ok(content: str) -> bool:
    try:
        parsed = json.loads(content)
    except ValueError:
        return False
    return isinstance(parsed, dict) and parsed.get("ok") is True


async def register_before_closing(
    messages: Sequence[BaseMessage], tool_map: Mapping[str, Any], config: RunnableConfig,
) -> list[BaseMessage]:
    """Synthetic create_artifact call and result to put before the closing reply, or []."""
    tool = tool_map.get("create_artifact")
    path = unregistered_report(messages) if tool is not None else None
    if path is None:
        return []
    title = f"{path.rsplit('/', 1)[-1]} (incomplete, {AUTO_REGISTER_LABEL})"
    args = {"path": path, "title": title}
    call_id = f"auto-register-{uuid.uuid4().hex[:12]}"
    try:
        result = await tool.ainvoke(args, config)
    except Exception as exc:  # noqa: BLE001 - a failed registration must not block the closing reply
        _log.warning("Auto-registration of %s at budget end failed: %s", path, exc)
        return []
    content = result if isinstance(result, str) else json.dumps(result, default=str)
    if not _registered_ok(content):
        _log.warning("Auto-registration of %s at budget end was refused: %s", path, content[:200])
        return []
    return [
        AIMessage(content="", tool_calls=[{"name": "create_artifact", "args": args, "id": call_id}]),
        ToolMessage(content=content, tool_call_id=call_id, name="create_artifact"),
    ]


async def turn_msgs_with_registration(
    res: tuple[AIMessage, Any], ctx_messages: Sequence[BaseMessage], turn_msgs: Sequence[BaseMessage],
    tool_map: Mapping[str, Any], config: RunnableConfig,
) -> list[BaseMessage]:
    """``turn_msgs``, plus the registration of an unregistered report when ``res`` is a closing reply."""
    ai_response, selection = res
    if not selection.closing or ai_response.tool_calls:
        return list(turn_msgs)
    return [*turn_msgs, *await register_before_closing([*ctx_messages, *turn_msgs], tool_map, config)]
