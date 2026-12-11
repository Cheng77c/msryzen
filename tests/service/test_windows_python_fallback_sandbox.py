"""Regression tests for Windows bundled-Python fallback and user-home sandbox refusal."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent import platform_layer
from topdown_agent.service import (
    pack_check,
    registry,
    service,
    tool_supply,
    toolpacks,
    toolsandbox,
    toolsandbox_mounts,
    user_packs,
)


def _make_pack(root: Path, *, name: str = "demo-pack", default_binary: str = "python3") -> Path:
    return write_pack_from_legacy(
        root,
        {
            "schema_version": 1,
            "name": name,
            "version": "0.1",
            "label": "Demo Pack",
            "summary": "demo pack for sandbox allowlist fallback tests",
            "family": ["utility"],
            "default_binary": default_binary,
            "supported_input_extensions": [".tsv"],
            "expected_output_patterns": ["out.tsv"],
            "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
            "params": [
                {
                    "name": "threshold",
                    "type": "float",
                    "default": 0.5,
                    "primary": True,
                    "description": "threshold",
                },
            ],
            "adapter": {
                "kind": "steps",
                "inputs": {"tables": {"suffixes": [".tsv"]}},
                "steps": [
                    {
                        "args": [
                            "binary",
                            "script:scripts/run.py",
                            "input:tables",
                            "output_dir",
                            "const:--threshold",
                            "param:threshold",
                        ],
                    },
                ],
            },
        },
        tool_files={"scripts/run.py": "pass\n"},
    )


def test_windows_bare_python_uses_bundled_interpreter_and_ignores_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Windows, bare python names must resolve only to sys.executable without searching PATH."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    which_calls: list[str] = []

    def _forbid_which(cmd: str) -> str | None:
        which_calls.append(cmd)
        return str(tmp_path / "home" / "AppData" / "Local" / "Microsoft" / "WindowsApps" / "python3.EXE")

    monkeypatch.setattr(shutil, "which", _forbid_which)

    for bare in ("python3", "python", "python3.12", "python.exe", "python3.exe"):
        assert toolpacks.resolve_bare_program(bare) == sys.executable
    assert which_calls == []
    assert toolsandbox_mounts._resolve_exe("python3") == sys.executable
    assert pack_check._find("python3") == Path(sys.executable)

    pack_dir = _make_pack(tmp_path / "src", default_binary="python3")
    inspected = user_packs.inspect(str(pack_dir), registry.default_locator)
    assert inspected.report["ok"] is True, inspected.report["errors"]
    assert inspected.report["availability"]["available"] is True
    assert which_calls == []


def test_windows_bare_python_does_not_fallback_to_path_when_bundled_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the bundled sys.executable is absent on Windows, bare python names return None instead of PATH."""
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    other_py = tmp_path / "other" / "python3.exe"
    other_py.parent.mkdir(parents=True)
    other_py.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing" / "python.exe"))
    monkeypatch.setattr(shutil, "which", lambda _cmd: str(other_py))

    assert toolpacks.resolve_bare_program("python3") is None
    assert pack_check._find("python3") is None


def test_windows_explicit_python_inside_home_is_refused_with_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit path to a non-bundled python inside the user home directory must be refused."""
    home = tmp_path / "home"
    stub_py = home / "AppData" / "Local" / "Microsoft" / "WindowsApps" / "python3.EXE"
    stub_py.parent.mkdir(parents=True)
    stub_py.write_text("", encoding="utf-8")
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))

    with pytest.raises(toolsandbox.ProgramLocationRefused) as exc_info:
        toolsandbox.check_program(str(stub_py))
    assert "user home directory" in str(exc_info.value)


def test_windows_non_python_bare_program_in_user_home_is_refused_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-python bare names resolving into the user home directory must fail with a clear error."""
    home = tmp_path / "home"
    home_tool = home / "bin" / "mytool.exe"
    home_tool.parent.mkdir(parents=True)
    home_tool.write_text("", encoding="utf-8")
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(shutil, "which", lambda cmd: str(home_tool) if cmd == "mytool" else None)

    assert toolpacks.resolve_bare_program("mytool") == str(home_tool)
    with pytest.raises(toolsandbox.ProgramLocationRefused) as exc_info:
        toolsandbox.check_program(str(home_tool))
    assert "user home directory" in str(exc_info.value)

    pack_dir = _make_pack(tmp_path / "src", name="home-tool-pack", default_binary="mytool")
    inspected = user_packs.inspect(str(pack_dir), registry.default_locator)
    assert inspected.report["ok"] is False
    assert any("用户主目录" in err for err in inspected.report["errors"])
    assert any("user home directory" in err for err in inspected.errors_en)


def test_posix_bare_python_binds_to_running_interpreter_not_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PATH python3 may lack the packages wrappers import; bind to the product interpreter."""
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    fake_py = str(tmp_path / "usr" / "bin" / "python3")
    monkeypatch.setattr(shutil, "which", lambda cmd: fake_py if cmd in ("python3", "mytool") else None)
    assert toolpacks.resolve_bare_program("python3") == sys.executable
    assert toolpacks.bind_bare_program("python3") == sys.executable
    assert toolpacks.resolve_bare_program("mytool") == fake_py
    assert toolpacks.bind_bare_program("mytool") == "mytool"
    for other in ("python2", "python2.7"):   # another language version is not the product's
        assert toolpacks.bind_bare_program(other) == other


def test_windows_resolve_bare_program_refuses_non_bare_and_drive_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing explicit or drive-relative Python paths must never silently resolve to sys.executable."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    svc = service.ToolService(verify_binaries=False)

    for non_bare in ("/missing/bin/python3", "../evil/python3.exe", r"C:\missing\python.exe", "C:python3.exe"):
        assert toolpacks.resolve_bare_program(non_bare) is None
        assert svc._resolve_command_path(non_bare) is None

    pack_dir = _make_pack(tmp_path / "src", name="drive-rel-pack", default_binary="C:python3.exe")
    inspected = user_packs.inspect(str(pack_dir), registry.default_locator)
    assert inspected.report["ok"] is False
    assert inspected.report["availability"]["available"] is False


def test_windows_tool_supply_and_locate_bind_bare_python_to_bundled_interpreter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execution-time locate/supply bind bare python3 to sys.executable, not PATH, on every platform."""
    spec = SimpleNamespace(
        name="demo-pack",
        label="Demo",
        origin="user",
        default_binary="python3",
        launcher=None,
        binary_under=None,
        binary_program=None,
    )
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(
        shutil, "which", lambda _cmd: r"C:\Users\alice\AppData\Local\Microsoft\WindowsApps\python3.EXE",
    )
    svc = service.ToolService(verify_binaries=False)

    assert tool_supply.resolve(spec).binary == sys.executable
    assert svc.locate(spec) == (sys.executable, None)

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/python3" if cmd == "python3" else None)
    assert tool_supply.resolve(spec).binary == sys.executable


def test_windows_bare_python_launcher_binds_to_bundled_interpreter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Windows, a bare python launcher must bind to sys.executable in supply and locate, never PATH."""
    script = tmp_path / "run.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    spec = SimpleNamespace(
        name="demo-launcher-pack",
        label="Demo Launcher",
        origin="user",
        default_binary=str(script),
        launcher="python3",
        binary_under=None,
        binary_program=None,
    )
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(
        shutil, "which", lambda _cmd: r"C:\Users\alice\AppData\Local\Microsoft\WindowsApps\python3.EXE",
    )
    svc = service.ToolService(verify_binaries=False)

    assert pack_check.effective_launcher(None, "python3") == sys.executable
    assert pack_check.effective_launcher("python", None) == sys.executable
    assert pack_check.effective_launcher(None, "java") == "java"
    assert tool_supply.resolve(spec).launcher == sys.executable
    assert svc.locate(spec) == (str(script), sys.executable)

    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing-python.exe"))
    assert pack_check.effective_launcher(None, "python3") == "python3"
    assert pack_check.check_environment(str(script), "python3").available is False

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    assert pack_check.effective_launcher(None, "python3") == "python3"
    assert tool_supply.resolve(spec).launcher == "python3"
