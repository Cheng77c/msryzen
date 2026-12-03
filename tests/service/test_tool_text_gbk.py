"""A .NET tool on zh-CN Windows prints its error in GBK (OEM 936); the runner must
hand back the tool's own words, not U+FFFD (WIN-FIX-A)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from topdown_agent.service import tool_text
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec

SAMPLE = "Unhandled exception. System.IO.FileNotFoundException: 未能找到文件“C:\\数据\\a.raw”。"


def _gbk_spec(payload: bytes) -> ToolSpec:
    code = f"import sys; sys.stdout.buffer.write({payload!r} + b'\\n'); sys.stdout.flush(); sys.exit(1)"
    return ToolSpec(
        name="gbktool", default_binary="/usr/bin/python3", version="0",
        supported_input_extensions=(), param_defs={}, expected_output_patterns=(),
        build_command=lambda params, inputs, out: [sys.executable, "-c", code],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None})


def test_gbk_line_decodes_through_the_console_code_page(monkeypatch):
    monkeypatch.setattr(tool_text, "windows_codepages", lambda: ("cp936", "cp936"))
    assert tool_text.decode_line(SAMPLE.encode("gbk"), "utf-8", "replace") == SAMPLE


def test_utf8_line_is_untouched_by_the_fallback(monkeypatch):
    monkeypatch.setattr(tool_text, "windows_codepages", lambda: ("cp936", "cp936"))
    assert tool_text.decode_line(SAMPLE.encode("utf-8"), "utf-8", "replace") == SAMPLE


def test_without_a_windows_code_page_bad_bytes_still_replace(monkeypatch):
    monkeypatch.setattr(tool_text, "windows_codepages", lambda: ())
    assert "\ufffd" in tool_text.decode_line(SAMPLE.encode("gbk"), "utf-8", "replace")


@pytest.mark.asyncio
async def test_runner_error_message_carries_readable_gbk_text(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(tool_text, "windows_codepages", lambda: ("cp936", "cp936"))
    result = await run_tool_process(_gbk_spec(SAMPLE.encode("gbk")), (), tmp_path,
                                    {"binary_path": sys.executable}, ToolServiceConfig())
    assert result.status == "failed"
    assert "未能找到文件" in (result.error_message or "")
    assert "\ufffd" not in (result.error_message or "")


def test_code_pages_are_read_once_and_deduplicated(monkeypatch):
    import types
    calls = []
    k32 = types.SimpleNamespace(GetOEMCP=lambda: calls.append("oem") or 936,
                                GetACP=lambda: calls.append("acp") or 936)
    monkeypatch.setattr(tool_text.sys, "platform", "win32")
    monkeypatch.setattr("ctypes.windll", types.SimpleNamespace(kernel32=k32), raising=False)
    tool_text.windows_codepages.cache_clear()
    try:
        assert tool_text.windows_codepages() == ("cp936",)
        tool_text.windows_codepages()
        assert calls == ["oem", "acp"]
    finally:
        tool_text.windows_codepages.cache_clear()


def test_tool_error_file_in_gbk_is_read_as_the_tool_wrote_it(tmp_path, monkeypatch):
    from topdown_agent.service import failure_words
    monkeypatch.setattr(tool_text, "windows_codepages", lambda: ("cp936",))
    (tmp_path / "run.error.txt").write_bytes(("error\t" + SAMPLE).encode("gbk"))
    [found] = failure_words.from_sources(["*.error.txt"], tmp_path)
    assert "未能找到文件" in found and "\ufffd" not in found


def test_prepare_step_stderr_in_gbk_is_readable(monkeypatch):
    from topdown_agent.service import hookkit, stepplan
    from topdown_agent.platform_layer import proc
    monkeypatch.setattr(tool_text, "windows_codepages", lambda: ("cp936",))
    outcome = type("O", (), {"reason": proc.EXITED, "exit_code": 1})()
    monkeypatch.setattr(proc, "run_sync", lambda *a, **k: (outcome, b"", SAMPLE.encode("gbk")))
    with pytest.raises(RuntimeError) as ei:
        hookkit.run_step_now(stepplan.run([sys.executable, "-c", "pass"]))
    assert "未能找到文件" in str(ei.value) and "\ufffd" not in str(ei.value)


def test_error_file_cut_inside_a_utf8_character_stays_utf8(tmp_path, monkeypatch):
    from topdown_agent.service import failure_words
    monkeypatch.setattr(tool_text, "windows_codepages", lambda: ("cp936",))
    monkeypatch.setattr(failure_words, "_SOURCE_READ_BYTES", len("error\t".encode()) + 3 * 2 + 2)
    (tmp_path / "run.error.txt").write_bytes("error\t你好吗".encode("utf-8"))   # cut after 2 bytes of 吗
    [found] = failure_words.from_sources(["*.error.txt"], tmp_path)
    assert "你好" in found and "浣犲" not in found


def test_whole_short_gbk_error_file_keeps_its_last_bytes(tmp_path, monkeypatch):
    from topdown_agent.service import failure_words
    monkeypatch.setattr(tool_text, "windows_codepages", lambda: ("cp936",))
    (tmp_path / "run.error.txt").write_bytes(b"error\t\xe4\xb8")      # a whole file, ends like a cut UTF-8 char
    [found] = failure_words.from_sources(["*.error.txt"], tmp_path)
    assert found.endswith("涓")
