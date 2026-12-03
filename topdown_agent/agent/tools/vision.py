"""``view_image`` reads a workspace image and queries the active vision-capable model role."""
from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
from typing import Annotated, Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.prebuilt import InjectedState

from topdown_agent.agent.tools._shared import (
    Field,
    SkipJsonSchema,
    StableStructuredTool,
    ToolArgsSchema,
    exception_to_error,
    tool_error,
)
from topdown_agent.agent.tools.file_ops import _path_refused, _resolve_context
from topdown_agent.models.config import Role
from topdown_agent.models.errors import ModelCallError, classify
from topdown_agent.models.factory import get_model, model_record
from topdown_agent.workspace import WorkspaceError
from topdown_agent.workspace.paths import display_host, resolve_user_path

_log = logging.getLogger(__name__)

MEDIA_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

MAX_IMAGE_BYTES = 6 * 1024 * 1024

DEFAULT_QUESTION = (
    "请描述这张图里能看到什么：图表类型、坐标轴与量纲、主要趋势或异常。"
    "只说图上看得见的，不要推测数据来源。"
)

_NO_VISION = (
    "当前模型角色不支持看图：请在设置中配置 vision 角色，或在 main 中启用 capabilities.vision。"
)
_NEXT_NO_VISION = (
    "This image cannot be viewed with the current model setup. Continue from the data files or a "
    "text description of the image instead; do not retry view_image."
)
_NEXT_MISSING = "Check the path with list_directory or file_search, then call view_image again."
_NEXT_FORMAT = "Pass an image file with one of the listed extensions, or convert the image first."
_NEXT_TOO_LARGE = "Shrink or crop the image (for example with python) and call view_image on the smaller file."
_NEXT_PROVIDER = "Do not resend the same image; describe it from other evidence or tell the user it cannot be viewed."
_NEXT_BUSY = "The provider timed out or is rate limited; call view_image again a little later."


def _missing(file_path: str) -> str:
    return tool_error("FILE_NOT_FOUND", f"{file_path} 不存在，或者不是文件。", _NEXT_MISSING, field="file_path")


def vision_role() -> Role | None:
    """Return ``vision`` when configured and vision-capable, else ``main`` if it supports vision."""
    for candidate in ("vision", "main"):
        try:
            rec = model_record(candidate)
        except ModelCallError:
            continue
        if rec.capabilities.vision:
            return candidate
    return None


async def _invoke_vision(role: Role, messages: list[HumanMessage]) -> AIMessage:
    return await get_model(role).ainvoke(messages)


def _reply_text(response: Any) -> str:
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts).strip()
    return ""


def _read_image_bytes(resolved: Path) -> bytes | None:
    if not resolved.is_file():
        return None
    size = resolved.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise ValueError(size)
    return resolved.read_bytes()


async def _load_image_url(resolved: Path, file_path: str, media_type: str, question: str) -> str | tuple[None, str]:
    try:
        raw = await asyncio.to_thread(_read_image_bytes, resolved)
    except ValueError as exc:
        return tool_error(
            "TOO_LARGE",
            f"{file_path} 有 {int(str(exc)) / 2**20:.1f} MB，超过 {MAX_IMAGE_BYTES // 2**20} MB 上限。",
            _NEXT_TOO_LARGE,
            field="file_path",
        )
    except OSError as exc:
        return exception_to_error(exc, "view_image", {"file_path": file_path, "question": question})
    if raw is None:
        return _missing(file_path)
    return None, f"data:{media_type};base64,{base64.b64encode(raw).decode('ascii')}"


async def _query_vision(role: Role, question: str, data_url: str, display: str) -> str:
    prompt = [HumanMessage(content=[
        {"type": "text", "text": question.strip() or DEFAULT_QUESTION},
        {"type": "image_url", "image_url": {"url": data_url}},
    ])]
    try:
        response = await _invoke_vision(role, prompt)
    except Exception as exc:  # noqa: BLE001 - keep endpoint errors in logs, not tool receipts
        _log.warning("view_image via %s failed: %s: %s", role, type(exc).__name__, exc)
        failure = exc if isinstance(exc, ModelCallError) else classify(exc, stream_started=False)
        busy = failure.retry_owner != "none"
        return tool_error(
            "VISION_REQUEST_FAILED",
            f"看图请求失败（{role}）：{type(exc).__name__}。",
            _NEXT_BUSY if busy else _NEXT_PROVIDER,
            retryable=busy,
        )
    answer = _reply_text(response)
    if not answer:
        return f"[view_image {display}] 模型没有给出任何描述——这一次的回答是空的。"
    return f"[view_image {display}]\n{answer}"


class ViewImageSchema(ToolArgsSchema):
    file_path: str = Field(description="图片路径，工作区内的相对路径或绝对路径。")
    question: str = Field(
        default="", description="想从图里知道什么；留空则给出通用描述。")


def build_vision_tools(adapter) -> list[BaseTool]:
    """Build the `view_image` tool."""

    async def view_image(
        file_path: str,
        question: str = "",
        elevated_paths: Annotated[SkipJsonSchema[list[str]],
                                  InjectedState("elevated_paths")] = [],
        config: RunnableConfig = None,
    ) -> str:
        role = await asyncio.to_thread(vision_role)
        if role is None:
            return tool_error("VISION_UNAVAILABLE", _NO_VISION, _NEXT_NO_VISION, retryable=False)
        try:
            ws = await _resolve_context(adapter, config)
            resolved = (await resolve_user_path(file_path, ws, purpose="read")).host
        except WorkspaceError as exc:
            return _path_refused(exc, field="file_path")
        media_type = MEDIA_TYPES.get(resolved.suffix.lower())
        if media_type is None:
            return tool_error(
                "UNSUPPORTED_FORMAT",
                f"{file_path} 不是支持的图片格式。支持 {'、'.join(sorted(MEDIA_TYPES))}。",
                _NEXT_FORMAT,
                field="file_path",
            )
        loaded = await _load_image_url(resolved, file_path, media_type, question)
        if isinstance(loaded, str):
            return loaded
        return await _query_vision(role, question, loaded[1], display_host(resolved, ws))

    return [
        StableStructuredTool.from_function(
            coroutine=view_image,
            name="view_image",
            description=(
                "Look at an image file — a plot you just produced, a screenshot, "
                "a figure from a paper — and get a description back in words. "
                "Ask a specific question when you have one. Works only where the "
                "deployment declares a vision-capable model; otherwise it says so."
            ),
            args_schema=ViewImageSchema,
        )
    ]
