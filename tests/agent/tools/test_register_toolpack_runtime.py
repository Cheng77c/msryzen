"""register_toolpack: the runtime/program check at the door, and a start-up check for wine packs.

A pack whose runtime cannot run the program it is handed (java given a `.py`)
used to register; it is now refused with the shape that works. A pack that
runs a Windows program through wine used to skip the start-up check entirely
(any declared launcher did); it is now started once as `wine <program>.exe
--version`, and wine's own refusal to start is a failure.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from tests.api.conftest import _FakeService
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import toolpack
from topdown_agent.service import toolsandbox

from tests.agent.tools.test_register_toolpack import PACK
from tests.service._toolyaml import write_tool_yaml

_PE_BUILTIN = Path("/usr/lib/x86_64-linux-gnu/wine/x86_64-windows/hostname.exe")
# Exits 0 when asked for --version (it ignores its arguments); hostname.exe answers it with
# "Invalid option" and exit 1, which the start-up check reports as version_unknown, not a pass.
_PE_EXITS_0 = _PE_BUILTIN.with_name("whoami.exe")


@pytest.fixture(autouse=True)
def _studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    studio = tmp_path / "studio"
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    return studio


class _Service(_FakeService):
    def locate(self, spec):
        return spec.default_binary, spec.launcher


async def _call(ws: Path, path: str) -> dict:
    adapter = AgentAdapter(Mock(), _Service(), ws)
    tool = toolpack.build_toolpack_tools(adapter)[0]
    return json.loads(await tool.ainvoke({"path": path}))


def _draft(ws: Path, name: str, fields: dict, files: dict[str, bytes] | None = None) -> Path:
    d = ws / ".msryzen" / "toolpacks" / name
    d.mkdir(parents=True)
    for rel, data in (files or {}).items():
        f = d / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        f.chmod(f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    manifest = {k: v for k, v in {**PACK, "name": name, **fields}.items() if v is not None}
    write_tool_yaml(d, yaml.safe_dump(manifest, sort_keys=False))
    return d


@pytest.mark.asyncio
async def test_java_handed_a_script_is_refused_with_the_correct_shape(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    fields = {"default_binary": "java", "command": None,
              "adapter": {"kind": "steps", "inputs": {"db": {"suffixes": [".fasta"]}},
                          "steps": [{"args": ["binary", "script:scripts/run.py", "input:db"]}]}}
    _draft(ws, "java-py", fields, {"scripts/run.py": b"print(1)\n"})

    env = await _call(ws, ".msryzen/toolpacks/java-py")

    assert env["ok"] is False and env["error_code"] == "TOOLPACK_INVALID", env
    errors = " ".join(env["data"]["errors"])
    assert "run.py" in errors and "const:-jar" in errors and "python3" in errors


@pytest.mark.skipif(not toolsandbox.available() or shutil.which("wine") is None
                    or not _PE_EXITS_0.is_file(), reason="needs bwrap, wine and a PE builtin")
@pytest.mark.asyncio
async def test_a_wine_pack_is_started_once_and_passes(tmp_path: Path) -> None:
    home_prefix = os.environ.get("WINEPREFIX") or os.path.join(os.environ.get("HOME", ""), ".wine")
    if not os.path.isdir(os.path.join(home_prefix, "drive_c")):
        pytest.skip("no initialised wine prefix on this host")
    ws = tmp_path / "ws"
    _draft(ws, "wine-pack", {"default_binary": "bin/whoami.exe", "launcher": "wine"},
           {"bin/whoami.exe": _PE_EXITS_0.read_bytes()})

    env = await _call(ws, ".msryzen/toolpacks/wine-pack")

    probe = env["data"]["smoke"]["probe"]
    assert probe["ran"] is True, probe
    assert probe["command"][0] == "wine" and probe["command"][1].endswith("whoami.exe")
    assert probe["exit_code"] == 0 and "version_unknown" not in probe, probe
    assert probe["ok"] is True, probe


@pytest.mark.skipif(not toolsandbox.available() or shutil.which("wine") is None
                    or not _PE_BUILTIN.is_file(), reason="needs bwrap, wine and a PE builtin")
@pytest.mark.asyncio
async def test_a_wine_pack_without_its_prefix_fails_the_start_up_check(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A prefix that is absent, under tmp_path: the check says so before wine is started
    # (wine would otherwise create one), whatever the host has under /usr/share.
    bottle = tmp_path / "no-such-wine-bottle"
    monkeypatch.setenv("WINEPREFIX", str(bottle))
    ws = tmp_path / "ws"
    _draft(ws, "wine-nobottle", {"default_binary": "bin/hostname.exe", "launcher": "wine"},
           {"bin/hostname.exe": _PE_BUILTIN.read_bytes()})

    env = await _call(ws, ".msryzen/toolpacks/wine-nobottle")

    probe = env["data"]["smoke"]["probe"]
    assert probe["ran"] is False and probe["ok"] is False, probe     # refused before wine is started
    assert "wine:" in probe["output"] and "does not exist" in probe["output"]
    assert "did not start in the tool sandbox" in env["message"]
    assert not bottle.exists()      # the check must not leave a prefix behind
