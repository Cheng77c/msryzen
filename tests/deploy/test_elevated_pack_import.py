"""Unit tests for fail-closed refusal of elevated Windows offline/fetch pack imports."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from topdown_agent import platform_layer
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import toolpack_acquire
from topdown_agent.launcher import offline_packs
from topdown_agent.runtime.tool_tasks import AcquireError
from topdown_agent.service.service import ToolService


def _write_minimal_offline_dir(tmp_path: Path) -> Path:
    offline_dir = tmp_path / "offline-src"
    offline_dir.mkdir()
    arc = offline_dir / "demo@1.0.0-win-64.tar.zst"
    arc.write_bytes(b"placeholder")
    sha = hashlib.sha256(arc.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "platform": "win-64",
        "packages": [{"id": "demo", "version": "1.0.0", "status": "packaged", "filename": arc.name, "sha256": sha}],
    }
    manifest_path = offline_dir / "manifest-win-64.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    m_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    sums_text = f"{sha}  {arc.name}\n{m_sha}  {manifest_path.name}\n"
    (offline_dir / "sha256SUMS-win-64").write_text(sums_text, encoding="utf-8")
    return offline_dir


def test_is_elevated_windows_process_false_on_non_windows_and_uses_probe_on_windows() -> None:
    assert platform_layer.is_elevated_windows_process(is_windows=False, probe=lambda: True) is False
    assert platform_layer.is_elevated_windows_process(is_windows=True, probe=lambda: True) is True
    assert platform_layer.is_elevated_windows_process(is_windows=True, probe=lambda: False) is False
    if not platform_layer.IS_WINDOWS:
        assert platform_layer.is_elevated_windows_process() is False


def test_import_offline_packs_refuses_elevated_windows_process_without_touching_tools_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    offline_dir = _write_minimal_offline_dir(tmp_path)
    state_dir = tmp_path / "state"
    tools_root = tmp_path / "tools"
    monkeypatch.setattr(platform_layer, "is_elevated_windows_process", lambda: True)

    with pytest.raises(offline_packs.OfflineImportError) as exc_info:
        offline_packs.import_offline_packs(offline_dir, state_dir=state_dir, tools_root=tools_root, platform="win-64")

    assert exc_info.value.error_code == "ELEVATED_IMPORT_FORBIDDEN"
    assert exc_info.value.next_step
    assert "non-elevated" in exc_info.value.next_step.lower() or "normal" in exc_info.value.next_step.lower()
    assert not tools_root.exists()


def test_import_offline_pack_single_refuses_elevated_windows_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arc = tmp_path / "demo@1.0.0-win-64.tar.zst"
    arc.write_bytes(b"placeholder")
    tools_root = tmp_path / "tools"
    monkeypatch.setattr(platform_layer, "is_elevated_windows_process", lambda: True)

    with pytest.raises(offline_packs.OfflineImportError) as exc_info:
        offline_packs.import_offline_pack(arc, tools_root=tools_root)

    assert exc_info.value.error_code == "ELEVATED_IMPORT_FORBIDDEN"
    assert exc_info.value.next_step
    assert not tools_root.exists()


def test_tool_supply_cli_import_offline_refuses_elevated_windows_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    offline_dir = _write_minimal_offline_dir(tmp_path)
    state_dir = tmp_path / "state"
    tools_root = tmp_path / "tools"
    monkeypatch.setattr(platform_layer, "is_elevated_windows_process", lambda: True)

    rc = offline_packs.main_tool_supply_cli([
        "import-offline",
        str(offline_dir),
        "--state-dir",
        str(state_dir),
        "--tools-root",
        str(tools_root),
        "--platform",
        "win-64",
    ])
    captured = capsys.readouterr()

    assert rc == 1
    assert "ERROR:" in captured.err
    assert "ELEVATED_IMPORT_FORBIDDEN" in captured.err
    assert "NEXT STEP:" in captured.err
    assert not tools_root.exists()


@pytest.mark.parametrize("source", ["offline_pack", "fetch"])
def test_toolpack_acquire_worker_refuses_elevated_windows_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    tools_root = tmp_path / "tools"
    monkeypatch.setattr(platform_layer, "is_elevated_windows_process", lambda: True)

    def _forbid_download(_url: str) -> Any:
        raise AssertionError("network download must not start when process is elevated")

    monkeypatch.setattr(toolpack_acquire, "_open_download_stream", _forbid_download)
    work = toolpack_acquire.AcquireWork(
        suite_id="demo",
        version="1.0.0",
        source=source,
        tools_root=tools_root,
        sha256="a" * 64,
        url="https://example.invalid/demo.zip" if source == "fetch" else None,
        file_name="demo.zip" if source == "fetch" else None,
        archive_path=str(tmp_path / "demo@1.0.0-win-64.tar.zst") if source == "offline_pack" else None,
    )
    ctx = Mock()
    ctx.check_cancelled = Mock()

    with pytest.raises(AcquireError) as exc_info:
        toolpack_acquire.run_acquire_worker(work, ctx)

    assert exc_info.value.error_code == "ELEVATED_IMPORT_FORBIDDEN"
    assert exc_info.value.next_step
    assert not tools_root.exists()


@pytest.mark.asyncio
async def test_toolpack_prepare_acquire_refuses_elevated_windows_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(platform_layer, "is_elevated_windows_process", lambda: True)
    svc = Mock(spec=ToolService)
    adapter = AgentAdapter(Mock(), svc, ws)
    args = Mock(suite="demo", tool=None, version=None, archive_path=None, task_id=None)

    res = await toolpack_acquire.prepare_acquire(adapter, {"configurable": {"thread_id": "t1"}}, args)

    assert isinstance(res, dict)
    assert res.get("ok") is False
    assert res.get("error_code") == "ELEVATED_IMPORT_FORBIDDEN"
    assert res.get("next_step")


def _make_fake_win_api(
    *,
    open_ok: int = 1,
    info_ok: int = 1,
    elevated_val: int = 0,
    ret_len_val: int = 4,
    last_error: int = 5,
    raise_on: str | None = None,
) -> tuple[Any, list[int]]:
    import ctypes
    from types import SimpleNamespace

    closed: list[int] = []

    def _get_current_process() -> int:
        if raise_on == "GetCurrentProcess":
            raise OSError("GetCurrentProcess failed")
        return 0x1234

    def _close_handle(handle: Any) -> int:
        val = handle.value if hasattr(handle, "value") else handle
        closed.append(int(val or 0))
        return 1

    def _open_process_token(_proc: Any, _access: int, out_handle_ptr: Any) -> int:
        if raise_on == "OpenProcessToken":
            raise OSError("OpenProcessToken OSError")
        if open_ok:
            out_handle_ptr._obj.value = 0x5678
        return open_ok

    def _get_token_info(_tok: Any, _cls: int, buf_ptr: Any, _buf_len: int, ret_ptr: Any) -> int:
        if raise_on == "GetTokenInformation":
            raise ctypes.ArgumentError("bad Win32 arg")
        if info_ok:
            buf_ptr._obj.value = elevated_val
            ret_ptr._obj.value = ret_len_val
        return info_ok

    k32 = SimpleNamespace(GetCurrentProcess=_get_current_process, CloseHandle=_close_handle)
    adv32 = SimpleNamespace(OpenProcessToken=_open_process_token, GetTokenInformation=_get_token_info)
    return (k32, adv32, lambda: last_error), closed


@pytest.mark.parametrize(
    ("kwargs", "expected_elevated", "expect_warning", "expect_closed"),
    [
        ({"open_ok": 1, "info_ok": 1, "elevated_val": 0, "ret_len_val": 4}, False, False, True),
        ({"open_ok": 1, "info_ok": 1, "elevated_val": 1, "ret_len_val": 4}, True, False, True),
        ({"open_ok": 0, "last_error": 5}, True, True, False),
        ({"open_ok": 1, "info_ok": 0, "last_error": 1314}, True, True, True),
        ({"open_ok": 1, "info_ok": 1, "elevated_val": 0, "ret_len_val": 2}, True, True, True),
        ({"raise_on": "OpenProcessToken"}, True, True, False),
        ({"raise_on": "GetTokenInformation"}, True, True, True),
    ],
)
def test_probe_windows_token_elevation_fail_closed_on_every_error_and_allows_non_elevated(
    caplog: pytest.LogCaptureFixture,
    kwargs: dict[str, Any],
    expected_elevated: bool,
    expect_warning: bool,
    expect_closed: bool,
) -> None:
    win_api, closed = _make_fake_win_api(**kwargs)
    with caplog.at_level("WARNING", logger="topdown_agent.platform_layer"):
        result = platform_layer._probe_windows_token_elevation(win_api=win_api)

    assert result is expected_elevated
    assert bool(closed) is expect_closed
    assert bool(caplog.records) is expect_warning


def test_is_elevated_windows_process_fails_closed_when_probe_raises(caplog: pytest.LogCaptureFixture) -> None:
    def _boom() -> bool:
        raise OSError("unexpected probe failure")

    with caplog.at_level("WARNING", logger="topdown_agent.platform_layer"):
        assert platform_layer.is_elevated_windows_process(is_windows=True, probe=_boom) is True
    assert caplog.records
    assert "confirm" in offline_packs.ELEVATED_IMPORT_MESSAGE.lower()
    assert "normal" in offline_packs.ELEVATED_IMPORT_NEXT_STEP.lower()

