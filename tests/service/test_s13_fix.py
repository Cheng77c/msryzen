"""S13-FIX (DEC-092): the four defects of the S13-MATRIX pre-run and the D19 alignment.

PD-1 a disabled tool reads disabled in the list and the detail; PD-2 detection in two steps;
PD-3 the package's own Java / .NET are anchored to the install directory; PD-4 the .NET a tool
needs is the tool's own declaration; O-1 a program in a standard place in range is confirmed by
the detection, one in an odd place is not. Files in tmp_path, a fake `Source`, nothing real started.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from pathlib import Path

import pytest

from topdown_agent.service import (
    registry, service as service_mod, tool_catalog, tool_discovery, tool_settings, tool_status,
    tool_supply, trust,
)
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

THERE = "/bin/true"


class Src:
    def __init__(self, common=(), path=()):
        self.common, self.path = list(common), list(path)

    def uninstall_entries(self): return ()
    def app_paths(self): return ()
    def path_dirs(self): return list(self.path)
    def common_dirs(self): return list(self.common)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    monkeypatch.setenv(trust.ENV_TRUST_DIR, str(tmp_path / "trust"))
    for k in (tool_supply.ENV_BUNDLE_JSON, "TOOL_SERVICE_CONFIG"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    yield
    tool_supply._reset_for_tests()


def _prog(tmp_path: Path, rel: str, body: bytes = b"#!/bin/sh\nexit 0\n") -> str:
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    p.chmod(0o755)
    return str(p)


def _slim(**extra) -> ToolService:
    return ToolService(ToolServiceConfig(binaries=extra.pop("binaries", {}), bundled_tools=frozenset(), **extra))


# ── PD-1 ─────────────────────────────────────────────────────────────────

def test_pd1_a_disabled_tool_is_not_available_in_the_list_or_the_detail(tmp_path):
    tool_settings.set_enabled("sage", False)
    view = registry.view(None)
    locate = lambda spec: (THERE, None)                  # the program is there: that is the trap
    row = next(r for r in tool_catalog.describe_view(view, locate) if r["name"] == "sage")
    msg = tool_settings.disabled_message(TOOL_SPECS["sage"])
    assert (row["state"], row["source"], row["available"], row["unavailable_reason"]) == (
        "disabled", "disabled", False, msg)
    d = tool_catalog.detail(view.disabled["sage"], locate, enabled=False)
    assert (d["state"], d["available"], d["unavailable_reason"]) == ("disabled", False, msg)
    other = next(r for r in tool_catalog.describe_view(view, locate) if r["name"] == "topfd")
    assert other["available"] is True and other["state"] == "ok"      # only the disabled one changed


# ── PD-2 ─────────────────────────────────────────────────────────────────

def test_pd2_a_slow_version_read_does_not_hold_back_missing(tmp_path, monkeypatch):
    gate = threading.Event()
    exe = _prog(tmp_path, "apps/topfd/topfd.exe", b"MZ")
    monkeypatch.setattr(tool_discovery, "pe_file_version", lambda p: gate.wait(20))
    t0 = time.monotonic()
    snap = tool_supply.detect(source=Src(common=[str(tmp_path / "apps")]), budget=0.5)
    assert time.monotonic() - t0 < 3.0
    assert snap.complete and [c["path"] for c in snap.candidates] == [exe]
    # existence is decided: a tool that is not in the package and not found is missing now
    assert tool_status.status(TOOL_SPECS["sage"], _slim()).state == "missing"
    # what exists but has no version yet is not refused
    assert not tool_status.status(TOOL_SPECS["topfd"], _slim()).blocks_run
    gen = tool_supply.generation()
    gate.set()                                           # the slow step lands in the background ...
    for _ in range(100):
        if tool_supply.generation() != gen:
            break
        time.sleep(0.05)
    assert tool_supply.generation() != gen               # ... and the cache generation moves


# ── PD-3 ─────────────────────────────────────────────────────────────────

def test_pd3_runtime_paths_are_anchored_to_the_install_directory(tmp_path):
    root = tmp_path / "rt" / "app"
    assert service_mod._anchor_to_app("../jre/bin/java.exe", root) == str(tmp_path / "rt" / "jre/bin/java.exe")
    assert service_mod._anchor_to_app("java", root) == "java"                  # looked up on PATH as before
    assert service_mod._anchor_to_app("/opt/jre/bin/java", root) == "/opt/jre/bin/java"
    assert service_mod._anchor_to_app("C:\\jre\\bin\\java.exe", root) == "C:\\jre\\bin\\java.exe"
    assert service_mod._anchor_to_app("\\\\?\\C:\\jre\\java.exe", root) == "\\\\?\\C:\\jre\\java.exe"


def test_pd3_the_config_reader_anchors_the_supply_runtimes(tmp_path, monkeypatch):
    cfg = tmp_path / "tool_service.windows.toml"
    cfg.write_text('[supply]\nbundled = []\njava = "../jre/bin/java.exe"\ndotnet = "dotnet"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)                           # not the app directory: the old reading broke here
    svc = ToolService.from_config_file(cfg)
    app = Path(service_mod.__file__).resolve().parents[2]
    assert svc.config.runtimes["java"] == str((app.parent / "jre" / "bin" / "java.exe"))
    assert svc.config.runtimes["dotnet"] == "dotnet"


def test_pd3_a_bundled_java_is_found_whatever_the_working_directory(tmp_path, monkeypatch):
    java = _prog(tmp_path, "jre/bin/java")
    jar = _prog(tmp_path, "mine/MSFragger-4.4.jar", b"PK")
    monkeypatch.chdir(tmp_path / "mine")                  # a state folder, not app\
    launcher, problem = tool_supply._launcher_for(jar, {"java": False}, {"java": java}, "msfragger-closed")
    assert (launcher, problem) == (java, None)


# ── PD-4 ─────────────────────────────────────────────────────────────────

def _dotnet(tmp_path: Path, *majors: int) -> str:
    exe = _prog(tmp_path, "dn/dotnet")
    for m in majors:
        (tmp_path / "dn" / "shared" / "Microsoft.NETCore.App" / f"{m}.0.1").mkdir(parents=True)
    return exe


def test_pd4_opair_runs_on_the_bundled_dotnet6(tmp_path):
    dn = _dotnet(tmp_path, 6)
    dll = _prog(tmp_path, "opair/CMD.dll", b"MZ")
    assert tool_supply._launcher_for(dll, {"dotnet": False}, {"dotnet": dn}, "opair") == (dn, None)


def test_pd4_each_tool_names_its_own_dotnet(tmp_path):
    dn = _dotnet(tmp_path, 6)
    dll = _prog(tmp_path, "mq/MaxQuantCmd.dll", b"MZ")
    launcher, why = tool_supply._launcher_for(dll, {"dotnet": False}, {"dotnet": dn}, "maxquant")
    assert launcher is None and "需要 .NET 8 或更高" in why and "本机只有 .NET 6" in why
    dn8 = _dotnet(tmp_path / "x", 8)
    dll2 = _prog(tmp_path, "opair2/CMD.dll", b"MZ")
    _l, why = tool_supply._launcher_for(dll2, {"dotnet": False}, {"dotnet": dn8}, "opair")
    assert "需要 .NET 6" in why and ".NET 8" not in why.split("本机只有")[1].split("，")[1]
    assert tool_supply._launcher_for(dll2, {"dotnet": False}, {}, "opair")[1].startswith("缺少 .NET 6 运行库")


def test_pd4_a_tool_with_no_declaration_makes_no_version_claim(tmp_path):
    dn = _dotnet(tmp_path, 6)
    dll = _prog(tmp_path, "z/Some.dll", b"MZ")
    assert tool_supply._launcher_for(dll, {"dotnet": False}, {"dotnet": dn}, "some-tool") == (dn, None)


def test_the_state_says_when_the_slow_step_has_landed(tmp_path, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(tool_supply, "_probe_runtimes", lambda: gate.wait(20) and {"java": False, "dotnet": False,
                                                                                 "dotnet_path": None, "dotnet_majors": []})
    snap = tool_supply.detect(source=Src(), budget=0.3)
    s = tool_supply.summary()
    assert snap.complete and s["complete"] and s["settled"] is False       # existence known, probe still running
    gate.set()
    for _ in range(100):
        if tool_supply.summary()["settled"]:
            break
        time.sleep(0.05)
    assert tool_supply.summary()["settled"] is True
