"""Launcher resolution across tool_service.toml and ToolSpec.

A non-executable artifact (.exe / .dll / .jar) run without its launcher exits
126. Before this, `launcher` lived only in tool_service.toml AND
`from_config_file` only read the eight sections named in
`service._tool_order()` — so the other 22 registered tools silently lost any
binary/launcher/version override. service.py's MaxQuant comment is the fossil
of someone hitting exactly that and hand-adding maxquant to the list.

These tests are the only coverage for that fix: every tool that ships a
launcher today is already inside `_tool_order()`, and the repo's real
tool_service.toml declares exactly those same eight sections, so widening the
loop is a no-op against the committed config.
"""
from __future__ import annotations


import dataclasses
from pathlib import Path

import pytest

from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS


def _write(tmp_path: Path, body: str) -> Path:
    cfg = tmp_path / "tool_service.toml"
    cfg.write_text(body, encoding="utf-8")
    return cfg


class TestTomlReachesEveryRegisteredTool:
    def test_launcher_for_a_tool_outside_tool_order(self, tmp_path: Path):
        cfg = _write(tmp_path, '[tools.diann]\nlauncher = "wine"\nbinary = "/opt/diann/DiaNN.exe"\n')
        svc = ToolService.from_config_file(cfg)
        assert svc._config.binaries["diann"].launcher == "wine"
        assert svc._resolve_tool("diann").launcher == "wine"

    def test_launcher_only_section_falls_back_to_spec_binary(self, tmp_path: Path):
        # The toolpack shape: the manifest owns default_binary, the deployment
        # only overrides how it is launched.
        cfg = _write(tmp_path, '[tools.diann]\nlauncher = "mono"\n')
        svc = ToolService.from_config_file(cfg)
        assert svc._config.binaries["diann"].binary == TOOL_SPECS["diann"].default_binary
        assert svc._resolve_tool("diann").launcher == "mono"

    def test_version_only_section_is_honoured(self, tmp_path: Path):
        cfg = _write(tmp_path, '[tools.diann]\nversion = "1.9.9"\n')
        svc = ToolService.from_config_file(cfg)
        assert svc.introspect("diann").version == "1.9.9"

    def test_limits_only_section_declares_no_binary(self, tmp_path: Path):
        # [tools.x.limits] with no binary/launcher/version must not fabricate a
        # ToolBinaryConfig — it only carries resource caps.
        cfg = _write(tmp_path, "[tools.diann.limits]\nrss_percent = 90\n")
        svc = ToolService.from_config_file(cfg)
        assert "diann" not in svc._config.binaries
        assert svc._config.tool_limits == {"diann": {"rss_percent": 90}}

    def test_unknown_tool_name_is_rejected(self, tmp_path: Path):
        # Previously a typo here was silently ignored forever.
        cfg = _write(tmp_path, '[tools.topfdd]\nbinary = "/usr/bin/topfd"\n')
        with pytest.raises(ValueError, match="topfdd.*not a registered tool"):
            ToolService.from_config_file(cfg)


class TestSpecDeclaredLauncher:
    def test_spec_launcher_is_used_when_toml_is_silent(self, tmp_path: Path, monkeypatch):
        monkeypatch.setitem(
            TOOL_SPECS, "diann", dataclasses.replace(TOOL_SPECS["diann"], launcher="mono")
        )
        svc = ToolService.from_config_file(_write(tmp_path, "[env]\nX = \"1\"\n"))
        assert svc._resolve_tool("diann").launcher == "mono"

    def test_toml_launcher_overrides_the_spec(self, tmp_path: Path, monkeypatch):
        monkeypatch.setitem(
            TOOL_SPECS, "diann", dataclasses.replace(TOOL_SPECS["diann"], launcher="mono")
        )
        cfg = _write(tmp_path, '[tools.diann]\nlauncher = "wine"\n')
        svc = ToolService.from_config_file(cfg)
        assert svc._resolve_tool("diann").launcher == "wine"

    def test_no_launcher_anywhere_resolves_to_none(self, tmp_path: Path):
        svc = ToolService.from_config_file(_write(tmp_path, "[env]\nX = \"1\"\n"))
        assert svc._resolve_tool("diann").launcher is None


class TestRepoConfigStillResolves:
    def test_pbfgen_keeps_its_wine_launcher(self):
        # End-to-end against the committed tool_service.toml.
        svc = ToolService.auto()
        resolved = svc._resolve_tool("pbfgen")
        assert resolved.launcher == "wine"
        assert resolved.binary == "/opt/InformedProteomics/PbfGen.exe"

    def test_a_native_tool_has_no_launcher(self):
        assert ToolService.auto()._resolve_tool("topfd").launcher is None
