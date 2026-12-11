"""Tests for Windows wine-launcher clearing and relative/forward-slash tool paths."""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import pytest

from topdown_agent import platform_layer
from topdown_agent.service import pack_check, submit_guard, toolsandbox
from topdown_agent.service import service as service_mod
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

REPO = Path(__file__).resolve().parents[2]


def test_pack_check_find_handles_altsep_forward_slash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jar = tmp_path / "tools" / "fragpipe" / "MSFragger.jar"
    jar.parent.mkdir(parents=True)
    jar.write_bytes(b"PK")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pack_check.os, "sep", "\\")
    monkeypatch.setattr(pack_check.os, "altsep", "/")
    assert pack_check._find("tools/fragpipe/MSFragger.jar") == Path("tools/fragpipe/MSFragger.jar")


def test_from_config_file_anchors_relative_binary_and_launcher_and_clears_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    app_dir = tmp_path / "runtime" / "app"
    tools_dir = tmp_path / "runtime" / "tools"
    jre_dir = tmp_path / "runtime" / "jre" / "bin"
    app_dir.mkdir(parents=True)
    tools_dir.mkdir(parents=True)
    jre_dir.mkdir(parents=True)
    jar = tools_dir / "MSFragger.jar"
    jar.write_bytes(b"PK")
    java = jre_dir / "java.exe"
    java.write_bytes(b"MZ")
    exe = tools_dir / "msconvert.exe"
    exe.write_bytes(b"MZ")

    cfg = app_dir / "tool_service.windows.toml"
    cfg.write_text(
        '[tools.msfragger-closed]\n'
        'binary = "../tools/MSFragger.jar"\n'
        'launcher = "../jre/bin/java.exe"\n'
        '\n[tools.msconvert]\n'
        'binary = "../tools/msconvert.exe"\n'
        'launcher = ""\n',
        encoding="utf-8",
    )
    # Work from an unrelated directory so relative resolution cannot rely on cwd.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setitem(
        TOOL_SPECS, "msconvert", dataclasses.replace(TOOL_SPECS["msconvert"], launcher="wine"),
    )
    svc = ToolService.from_config_file(cfg)
    msf = svc._resolve_tool("msfragger-closed")
    assert Path(msf.binary) == jar
    assert Path(msf.launcher or "") == java
    msc = svc._resolve_tool("msconvert")
    assert Path(msc.binary) == exe
    assert msc.launcher is None


def test_windows_platform_drops_wine_launcher_runtime_and_path_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(pack_check.platform_layer, "IS_WINDOWS", True, raising=False)

    assert pack_check.effective_launcher(None, "wine") is None
    assert pack_check.effective_launcher(None, "wine64") is None
    assert pack_check.effective_launcher("", "wine") is None
    assert pack_check.effective_launcher("java", "wine") == "java"

    msc_spec = dataclasses.replace(TOOL_SPECS["msconvert"], default_binary=r"D:\tools\msconvert.exe", launcher="wine")
    assert toolsandbox.wine_runtime(msc_spec) is False
    assert submit_guard.wine_path_limit(msc_spec) is None


def test_from_config_file_anchors_params_env_and_supply_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True)
    # Mimics desktop native.ts:writeToolConfig (<rt>\tool_service.generated.toml,
    # one level above <rt>\app\) where binary/launcher are absolute and
    # params/env/supply still carry ../ relative to app\.
    cfg = runtime_dir / "tool_service.generated.toml"
    abs_bin = str(runtime_dir / "tools" / "percolator.exe")
    cfg.write_text(
        f'[env]\n'
        'OPENMS_DATA_PATH = "../tools/flashdeconv/share/OpenMS"\n'
        'X = "1"\n'
        '\n[tools.percolator-to-pepxml]\n'
        f'binary = {json.dumps(abs_bin)}\n'
        'launcher = ""\n'
        '\n[tools.percolator-to-pepxml.params]\n'
        'jar_path = "../tools/fragpipe-tools/fragpipe/fragpipe.jar"\n'
        'classpath_extra = "../tools/a.jar;../tools/b.jar"\n'
        'threads = 4\n'
        '\n[tools.msfragger-closed.params]\n'
        'isotope_error = "0/1/2/3"\n'
        'ion_series = "b/y"\n'
        '\n[supply]\n'
        'java = "../jre/bin/java.exe"\n',
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    svc = ToolService.from_config_file(cfg)
    app_parent = Path(service_mod.__file__).resolve().parents[2].parent
    assert svc.cfg_params("percolator-to-pepxml") == {
        "jar_path": os.path.normpath(
            str(app_parent / "tools" / "fragpipe-tools" / "fragpipe" / "fragpipe.jar"),
        ),
        "classpath_extra": ";".join([
            os.path.normpath(str(app_parent / "tools" / "a.jar")),
            os.path.normpath(str(app_parent / "tools" / "b.jar")),
        ]),
        "threads": 4,
    }
    assert svc.cfg_params("msfragger-closed") == {
        "isotope_error": "0/1/2/3",
        "ion_series": "b/y",
    }
    assert svc.config.env == {
        "OPENMS_DATA_PATH": os.path.normpath(str(app_parent / "tools" / "flashdeconv" / "share" / "OpenMS")),
        "X": "1",
    }
    assert svc.config.runtimes == {
        "java": os.path.normpath(str(app_parent / "jre" / "bin" / "java.exe")),
    }
