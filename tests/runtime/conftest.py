"""Fixtures shared by the runtime tests."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS


@pytest.fixture
def installed_programs(tmp_path_factory, monkeypatch):
    """Make the identity tests independent of what the host has installed.

    A step's identity is unknown (key None) when its program cannot be digested, so a test
    that asks for a key needs a program on disk. The specs' real paths (/opt/fragpipe-tools/...)
    exist on a developer machine and not in the test container; each test gets a stand-in file
    per tool instead, and nothing depends on the host.
    """
    root: Path = tmp_path_factory.mktemp("programs")

    def install(*tools: str) -> None:
        for tool in tools:
            binary = root / f"{tool}-bin"
            binary.write_text(f"#!/bin/sh\n# stand-in for {tool}\n")
            monkeypatch.setitem(TOOL_SPECS, tool, replace(TOOL_SPECS[tool], default_binary=str(binary)))

    return install
