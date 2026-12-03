"""``view_image`` checks configured model vision capability and invokes via L10 ``get_model``."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from tests.models.conftest import ANTHROPIC_RECORD, record_dict
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import vision as vision_tools
from topdown_agent.models.config import ModelRecord
from topdown_agent.models.errors import ModelCallError

# 1x1 PNG
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def _rec(*, vision: bool, model: str = "sees") -> ModelRecord:
    raw = record_dict(ANTHROPIC_RECORD, model=model)
    raw["capabilities"]["vision"] = vision
    return ModelRecord.model_validate(raw)


def _mock_roles(monkeypatch, mapping: dict[str, ModelRecord]) -> None:
    def fake_record(role: str) -> ModelRecord:
        if role not in mapping:
            raise ModelCallError("not_configured")
        return mapping[role]

    monkeypatch.setattr(vision_tools, "model_record", fake_record)


def _adapter(workspace_root: Path) -> AgentAdapter:
    workspace_root.mkdir(parents=True, exist_ok=True)
    return AgentAdapter(job_manager=Mock(), tool_service=Mock(),
                        workspace_root=workspace_root, resolver=None)


async def _tool(workspace_root: Path, file_workspace):
    adapter = _adapter(workspace_root)
    config = await file_workspace(adapter)
    return vision_tools.build_vision_tools(adapter)[0].with_config(config)


@pytest.fixture
def sent(monkeypatch):
    """Capture what would have gone to the model; answer with a fixed sentence."""
    calls: list[dict] = []

    async def fake(role: str, messages: list[HumanMessage]) -> AIMessage:
        calls.append({"role": role, "messages": messages})
        return AIMessage(content="一张一像素的图。")

    monkeypatch.setattr(vision_tools, "_invoke_vision", fake)
    return calls


def _image(ws: Path, name: str = "plot.png", data: bytes = _PNG) -> Path:
    ws.mkdir(parents=True, exist_ok=True)
    path = ws / name
    path.write_bytes(data)
    return path


class TestPickingTheRole:
    def test_no_role_declares_vision(self, monkeypatch):
        _mock_roles(monkeypatch, {"main": _rec(vision=False, model="m"), "aux": _rec(vision=False, model="a")})
        assert vision_tools.vision_role() is None

    def test_dedicated_vision_role_wins_over_main(self, monkeypatch):
        _mock_roles(monkeypatch, {
            "main": _rec(vision=True, model="main-v"),
            "vision": _rec(vision=True, model="dedicated-v"),
        })
        assert vision_tools.vision_role() == "vision"

    def test_falls_back_to_main_when_vision_role_not_configured(self, monkeypatch):
        _mock_roles(monkeypatch, {"main": _rec(vision=True, model="main-v")})
        assert vision_tools.vision_role() == "main"

    def test_unconfigured_reads_as_no_vision(self, monkeypatch):
        _mock_roles(monkeypatch, {})
        assert vision_tools.vision_role() is None


@pytest.mark.asyncio
class TestTheTool:
    async def test_a_deployment_that_cannot_see_says_so_instead_of_trying(
            self, tmp_path, monkeypatch, sent, file_workspace):
        _mock_roles(monkeypatch, {"main": _rec(vision=False, model="blind")})
        ws = tmp_path / "ws"
        _image(ws)
        env = json.loads(await (await _tool(ws, file_workspace)).ainvoke({"file_path": "plot.png"}))
        assert env["ok"] is False and env["error_code"] == "VISION_UNAVAILABLE"
        assert "不支持看图" in env["message"]
        assert "vision" in env["message"]
        assert "needs_human" not in env
        assert env.get("retryable") is not True
        assert "data files" in env["next_step"] or "text description" in env["next_step"]
        assert not sent

    async def test_a_picture_goes_out_as_a_data_url_beside_the_question(
            self, tmp_path, monkeypatch, sent, file_workspace):
        _mock_roles(monkeypatch, {"main": _rec(vision=True, model="sees")})
        ws = tmp_path / "ws"
        _image(ws)
        out = await (await _tool(ws, file_workspace)).ainvoke(
            {"file_path": "plot.png", "question": "这张谱图的基线正常吗？"})

        assert "一张一像素的图。" in out
        (call,) = sent
        assert call["role"] == "main"
        (message,) = call["messages"]
        assert isinstance(message, HumanMessage)
        text, image = message.content
        assert text["type"] == "text"
        assert "这张谱图的基线正常吗？" in text["text"]
        assert image["type"] == "image_url"
        assert image["image_url"]["url"].startswith("data:image/png;base64,")
        assert base64.b64decode(
            image["image_url"]["url"].split(",", 1)[1]) == _PNG

    async def test_without_a_question_it_still_asks_something_useful(
            self, tmp_path, monkeypatch, sent, file_workspace):
        _mock_roles(monkeypatch, {"main": _rec(vision=True, model="sees")})
        ws = tmp_path / "ws"
        _image(ws)
        await (await _tool(ws, file_workspace)).ainvoke({"file_path": "plot.png"})
        text = sent[0]["messages"][0].content[0]["text"]
        assert text.strip()

    async def test_a_missing_file_is_reported_as_such(self, tmp_path, monkeypatch, sent, file_workspace):
        _mock_roles(monkeypatch, {"main": _rec(vision=True, model="sees")})
        env = json.loads(await (await _tool(tmp_path / "ws", file_workspace)).ainvoke({"file_path": "nope.png"}))
        assert env["error_code"] == "FILE_NOT_FOUND" and "nope.png" in env["message"]
        assert env["next_step"]
        assert not sent

    async def test_a_file_that_is_not_an_image_names_the_formats_that_are(
            self, tmp_path, monkeypatch, sent, file_workspace):
        _mock_roles(monkeypatch, {"main": _rec(vision=True, model="sees")})
        ws = tmp_path / "ws"
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "report.txt").write_text("not an image", encoding="utf-8")
        env = json.loads(await (await _tool(ws, file_workspace)).ainvoke({"file_path": "report.txt"}))
        assert env["error_code"] == "UNSUPPORTED_FORMAT" and "png" in env["message"]
        assert env["field"] == "file_path"
        assert not sent

    async def test_an_oversized_image_is_refused_before_it_is_encoded(
            self, tmp_path, monkeypatch, sent, file_workspace):
        _mock_roles(monkeypatch, {"main": _rec(vision=True, model="sees")})
        ws = tmp_path / "ws"
        _image(ws, "huge.png", b"\x89PNG\r\n\x1a\n" + b"0" * (vision_tools.MAX_IMAGE_BYTES + 1))
        env = json.loads(await (await _tool(ws, file_workspace)).ainvoke({"file_path": "huge.png"}))
        assert env["error_code"] == "TOO_LARGE" and "MB" in env["message"]
        assert "retryable" not in env
        assert not sent

    async def test_a_provider_error_comes_back_readable_rather_than_raised(
            self, tmp_path, monkeypatch, file_workspace):
        _mock_roles(monkeypatch, {"main": _rec(vision=True, model="sees")})

        async def boom(_role, _messages):
            raise RuntimeError("400 image input is not supported")

        monkeypatch.setattr(vision_tools, "_invoke_vision", boom)
        ws = tmp_path / "ws"
        _image(ws)
        env = json.loads(await (await _tool(ws, file_workspace)).ainvoke({"file_path": "plot.png"}))
        assert env["ok"] is False and env["error_code"] == "VISION_REQUEST_FAILED"
        assert "RuntimeError" in env["message"] and "image input is not supported" not in env["message"]
        assert "retryable" not in env

    async def test_a_provider_timeout_is_marked_retryable(self, tmp_path, monkeypatch, file_workspace):
        _mock_roles(monkeypatch, {"main": _rec(vision=True, model="sees")})

        async def slow(_role, _messages):
            raise httpx.ReadTimeout("request timed out")

        monkeypatch.setattr(vision_tools, "_invoke_vision", slow)
        ws = tmp_path / "ws"
        _image(ws)
        env = json.loads(await (await _tool(ws, file_workspace)).ainvoke({"file_path": "plot.png"}))
        assert env["error_code"] == "VISION_REQUEST_FAILED" and env["retryable"] is True

    async def test_an_empty_answer_is_reported_rather_than_returned_as_blank(
            self, tmp_path, monkeypatch, file_workspace):
        _mock_roles(monkeypatch, {"main": _rec(vision=True, model="sees")})

        async def empty(_role, _messages):
            return AIMessage(content="")

        monkeypatch.setattr(vision_tools, "_invoke_vision", empty)
        ws = tmp_path / "ws"
        _image(ws)
        out = await (await _tool(ws, file_workspace)).ainvoke({"file_path": "plot.png"})
        assert "没有" in out

    @pytest.mark.parametrize("name,mime", [
        ("a.png", "image/png"), ("a.jpg", "image/jpeg"), ("a.jpeg", "image/jpeg"),
        ("a.webp", "image/webp"), ("a.gif", "image/gif"),
        ("A.PNG", "image/png"),
    ])
    async def test_the_media_type_follows_the_extension(
            self, tmp_path, monkeypatch, sent, name, mime, file_workspace):
        _mock_roles(monkeypatch, {"main": _rec(vision=True, model="sees")})
        ws = tmp_path / "ws"
        _image(ws, name)
        await (await _tool(ws, file_workspace)).ainvoke({"file_path": name})
        assert sent[0]["messages"][0].content[1]["image_url"]["url"].startswith(
            f"data:{mime};base64,")


# ── 权限：只读，但仍然会问 ────────────────────────────────────────────────────

def test_a_picture_outside_the_workspace_asks_for_elevation_first():
    """`_checked_read` no longer refuses reads outside the workspace (m8-a §7.4),
    so the boundary is the permission layer's to hold — and it matters more here
    than for read_file: this tool hands the file's content to a model provider."""
    from topdown_agent.agent import permissions

    decision = permissions.decide(
        "view_image", {"file_path": "/etc/ssl/logo.png"},
        {"approval_mode": "auto"}, workspace_root="/ws")
    assert decision.behavior == "ask"
    # 读授权与写授权分开记（2026-10）：批准看这张图不放开往那里写。
    assert decision.category.startswith("read:")
    assert decision.code == "outside_workspace_read"


def test_a_picture_inside_the_workspace_needs_no_elevation():
    from topdown_agent.agent import permissions

    decision = permissions.decide(
        "view_image", {"file_path": "plot.png"},
        {"approval_mode": "auto"}, workspace_root="/ws")
    assert decision.behavior == "allow"


def test_interactive_mode_asks_once_before_a_picture_leaves_the_machine():
    from topdown_agent.agent import permissions

    decision = permissions.decide(
        "view_image", {"file_path": "plot.png"},
        {"approval_mode": "interactive"}, workspace_root="/ws")
    assert decision.behavior == "ask"
    assert decision.category == "tool:view_image"


def test_web_search_is_low_enough_to_go_without_asking_in_either_mode():
    from topdown_agent.agent import permissions

    for mode in ("auto", "interactive"):
        decision = permissions.decide(
            "web_search", {"query": "x"}, {"approval_mode": mode},
            workspace_root="/ws")
        assert decision.behavior == "allow", mode


def test_web_fetch_asks_once_in_interactive_mode():
    from topdown_agent.agent import permissions

    assert permissions.decide(
        "web_fetch", {"url": "https://example.com/"}, {"approval_mode": "auto"},
        workspace_root="/ws").behavior == "allow"
    assert permissions.decide(
        "web_fetch", {"url": "https://example.com/"},
        {"approval_mode": "interactive"}, workspace_root="/ws").behavior == "ask"
