"""status accepts a bounded wait_s: it returns when the conversion finishes, not after the full wait."""
import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.agent.tools import build_agent_tools, library

DELAY = 1.5


@pytest.fixture
async def started(tmp_path, monkeypatch, file_workspace):
    """A background conversion whose worker idles for DELAY seconds before it converts."""
    source = source_table(tmp_path)
    script = tmp_path / "delayed_conversion.py"
    script.write_text(f'''import sys, time
sys.path.insert(0, {str(Path(library.__file__).resolve().parents[3])!r})
from topdown_agent.service import library_conversion as c
time.sleep({DELAY})
c.main()
''')
    spawn = library.proc.spawn
    async def delayed(kind, argv, **kw):
        return await spawn(kind, [sys.executable, str(script), *argv[3:]], **kw)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
    monkeypatch.setattr(library.proc, "spawn", delayed)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = next(t for t in build_agent_tools(tool_adapter) if t.name == "convert_library").with_config(config)
    submitted = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "converted.tsv"}))
    assert submitted["status"] == "background"
    yield tool, submitted
    await tool.ainvoke({"action": "cancel", "output_path": "converted.tsv"})


async def status(tool, **extra):
    began = time.monotonic()
    result = json.loads(await tool.ainvoke({"action": "status", "output_path": "converted.tsv", **extra}))
    return result, time.monotonic() - began


async def test_wait_returns_as_soon_as_the_conversion_finishes(started):
    tool, _ = started
    result, took = await status(tool, wait_s=60)
    assert result["status"] == "converted" and not result["active"], result
    assert DELAY * 0.5 < took < 30


async def test_wait_that_times_out_reports_running(started):
    tool, _ = started
    result, took = await status(tool, wait_s=0.4)
    assert result["status"] in ("running", "preflight", "preparing", "converting") and result["active"], result
    assert 0.3 < took < DELAY


async def test_wait_is_clamped_to_the_cap(started, monkeypatch):
    tool, _ = started
    monkeypatch.setattr(library, "MAX_WAIT_S", 0.4)
    result, took = await status(tool, wait_s=3600)
    assert result["active"] and 0.3 < took < DELAY, (result, took)


async def test_without_wait_s_status_answers_immediately_and_names_wait_s(started):
    tool, submitted = started
    result, took = await status(tool)
    assert result["active"] and took < 0.5
    assert submitted["next"]["action"] == "check_log" and "log" in submitted["next"]
    assert "wait_s" in result["next_action"] and "Poll" not in result["next_action"]
