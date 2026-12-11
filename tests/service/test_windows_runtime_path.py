"""Red/green tests ensuring Windows tool launches expose bundled VC++ runtime DLLs on PATH."""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import pytest

from topdown_agent import platform_layer, tools_doctor
from topdown_agent.service import tool_discovery
from topdown_agent.service.execution import launch
from topdown_agent.service.models import ToolServiceConfig


def _make_runtime_root(
    root: Path,
    name: str = "rt",
    *,
    with_vcrt_dir: bool = True,
    with_python_vcrt: bool = True,
) -> tuple[Path, Path]:
    rt_root = root / name
    py_dir = rt_root / "python"
    py_dir.mkdir(parents=True, exist_ok=True)
    if with_python_vcrt:
        (py_dir / "vcruntime140.dll").write_bytes(b"MZ")
    vcrt_dir = rt_root / "vcrt"
    if with_vcrt_dir:
        vcrt_dir.mkdir(parents=True, exist_ok=True)
        (vcrt_dir / "vcruntime140.dll").write_bytes(b"MZ")
    return py_dir, vcrt_dir


def test_windows_runtime_dll_dirs_noop_on_posix(tmp_path: Path) -> None:
    py_dir, _vcrt_dir = _make_runtime_root(tmp_path)
    env = {"TOPDOWN_WINLAUNCH_PYTHON": str(py_dir / "python.exe")}
    assert platform_layer.windows_runtime_dll_dirs(env, is_windows=False, base_prefix=str(py_dir)) == ()
    out = platform_layer.with_windows_runtime_path(env, is_windows=False, base_prefix=str(py_dir))
    assert out == env and out is not env


def test_windows_runtime_dll_dirs_prefers_dedicated_vcrt_over_python(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    py_dir, vcrt_dir = _make_runtime_root(tmp_path, "bundle", with_vcrt_dir=True, with_python_vcrt=True)
    caplog.set_level(logging.WARNING)

    resolved = platform_layer.windows_runtime_dll_dirs(
        {"TOPDOWN_WINLAUNCH_PYTHON": str(py_dir / "python.exe")},
        is_windows=True,
        base_prefix=str(py_dir),
    )
    assert resolved == (str(vcrt_dir),)
    assert not caplog.records

    via_base = platform_layer.windows_runtime_dll_dirs({}, is_windows=True, base_prefix=str(py_dir))
    assert via_base == (str(vcrt_dir),)
    assert not caplog.records


def test_windows_runtime_dll_dirs_falls_back_to_python_and_logs_when_vcrt_missing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    py_dir, vcrt_dir = _make_runtime_root(tmp_path, "legacy", with_vcrt_dir=False, with_python_vcrt=True)
    empty_py, _ = _make_runtime_root(tmp_path, "empty", with_vcrt_dir=False, with_python_vcrt=False)
    caplog.set_level(logging.WARNING)

    fallback = platform_layer.windows_runtime_dll_dirs(
        {"TOPDOWN_WINLAUNCH_PYTHON": str(py_dir / "python.exe")},
        is_windows=True,
        base_prefix=str(empty_py),
    )
    assert fallback == (str(py_dir),)
    assert any(str(vcrt_dir) in rec.getMessage() for rec in caplog.records)

    none_found = platform_layer.windows_runtime_dll_dirs({}, is_windows=True, base_prefix=str(empty_py))
    assert none_found == ()


def test_with_windows_runtime_path_appends_vcrt_and_precedes_python(tmp_path: Path) -> None:
    py_dir, vcrt_dir = _make_runtime_root(tmp_path, "rt", with_vcrt_dir=True, with_python_vcrt=True)
    py_str, vcrt_str = str(py_dir), str(vcrt_dir)

    # Preserves mixed-case "Path" key and appends when python dir is absent from PATH.
    env = {"Path": r"C:\venv\Scripts;C:\Windows\System32"}
    updated = platform_layer.with_windows_runtime_path(env, is_windows=True, base_prefix=py_str, pathsep=";")
    assert "PATH" not in updated
    assert updated["Path"] == f"C:\\venv\\Scripts;C:\\Windows\\System32;{vcrt_str}"

    # When python dir is already on PATH (desktop agent), vcrt sits before python so 14.44 wins over 14.42.
    agent_env = {"PATH": f"C:\\venv\\Scripts;{py_str};C:\\Windows\\System32"}
    agent_out = platform_layer.with_windows_runtime_path(agent_env, is_windows=True, base_prefix=py_str, pathsep=";")
    assert agent_out["PATH"] == f"C:\\venv\\Scripts;{vcrt_str};{py_str};C:\\Windows\\System32"

    # Idempotent when vcrt is already present with different casing or trailing slash.
    already = {"PATH": f"C:\\Windows\\System32;{vcrt_str.upper()}/"}
    deduped = platform_layer.with_windows_runtime_path(already, is_windows=True, base_prefix=py_str, pathsep=";")
    assert deduped["PATH"] == already["PATH"]

    # Creates PATH when absent.
    created = platform_layer.with_windows_runtime_path({}, is_windows=True, base_prefix=py_str, pathsep=";")
    assert created["PATH"] == vcrt_str


def test_tool_env_appends_bundled_vcrt_dir_on_windows_even_when_path_overridden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    py_dir, vcrt_dir = _make_runtime_root(tmp_path, "rt", with_vcrt_dir=True, with_python_vcrt=True)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setenv("PATH", str(tmp_path / "venv" / "Scripts"))
    monkeypatch.setenv("TOPDOWN_WINLAUNCH_PYTHON", str(py_dir / "python.exe"))

    default_env = launch._tool_env(ToolServiceConfig())
    assert str(vcrt_dir) in default_env["PATH"].split(";")
    assert default_env["PATH"].endswith(f";{vcrt_dir}")
    assert str(py_dir) not in default_env["PATH"].split(";")

    overridden = launch._tool_env(ToolServiceConfig(env={"PATH": r"C:\custom\bin"}))
    assert overridden["PATH"] == f"C:\\custom\\bin;{vcrt_dir}"


def test_exec_version_argv_passes_windows_vcrt_path_to_popen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    py_dir, vcrt_dir = _make_runtime_root(tmp_path, "rt", with_vcrt_dir=True, with_python_vcrt=True)
    captured: dict[str, Any] = {}

    class _FakePopen:
        def __init__(self, argv: list[str], **kwargs: Any) -> None:
            captured["argv"] = argv
            captured["kwargs"] = kwargs
            self.stdout = io.BytesIO(b"1.0.0\n")
            self.stderr = io.BytesIO(b"")

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setenv("PATH", str(tmp_path / "venv" / "Scripts"))
    monkeypatch.setenv("TOPDOWN_WINLAUNCH_PYTHON", str(py_dir / "python.exe"))
    monkeypatch.setattr(tool_discovery.subprocess, "Popen", _FakePopen)

    timed_out, raw_out, os_err = tool_discovery._exec_version_argv(
        ["demo.exe", "--version"], cwd=tmp_path, timeout_s=5.0,
    )
    assert not timed_out and os_err is None and b"1.0.0" in raw_out
    passed_env = captured["kwargs"].get("env")
    assert isinstance(passed_env, dict)
    assert str(vcrt_dir) in passed_env["PATH"].split(";")
    assert "start_new_session" not in captured["kwargs"]


def test_tools_doctor_prepare_command_env_appends_vcrt_dir_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    py_dir, vcrt_dir = _make_runtime_root(tmp_path, "rt", with_vcrt_dir=True, with_python_vcrt=True)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setenv("PATH", str(tmp_path / "venv" / "Scripts"))
    monkeypatch.setenv("TOPDOWN_WINLAUNCH_PYTHON", str(py_dir / "python.exe"))

    probe = tools_doctor.Probe(name="demo", kind="tool", artifact="demo.exe", command=("demo.exe", "--version"))
    env = tools_doctor._prepare_command_env(probe)
    assert str(vcrt_dir) in env["PATH"].split(";")
