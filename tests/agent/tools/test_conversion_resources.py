"""Worker outcomes keep distinct causes and committed conversion progress."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.agent.tools import library
from topdown_agent.platform_layer import proc


@pytest.mark.parametrize("cause,code,expected", [
    ("limit:CPU", -24, "cpu_limit"),
    ("limit:WALL", -15, "wall_clock_limit"),
    ("limit:MEM", -15, "memory_insufficient"),
    ("limit:DISK", -15, "disk_insufficient"),
    ("limit:FSIZE", -25, "disk_insufficient"),
    ("cancelled", -15, "cancelled"),
    ("exited", -9, "failed"),
])
async def test_worker_stop_survives_adapter_restart(tmp_path, monkeypatch, cause, code, expected, file_workspace):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    monkeypatch.setattr(library.conversion, "_BATCH_ROWS", 1)

    def stop(_):
        raise RuntimeError("neutral interruption")

    with pytest.raises(RuntimeError):
        library.conversion.convert_library(source, output, on_progress=stop)
    stderr = asyncio.StreamReader()
    stderr.feed_eof()
    outcome = proc.Outcome(cause, code, .1)
    handle = SimpleNamespace(stderr=stderr, wait=AsyncMock(return_value=outcome), stop=AsyncMock())
    spawn = AsyncMock(return_value=handle)
    monkeypatch.setattr(library.proc, "spawn", spawn)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    tool_config = await file_workspace(tool_adapter)
    tool = library.build_library_tools(tool_adapter)[0].with_config(tool_config)
    report = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": str(output),
                                          "resume": True, "wait": True}))
    assert report.get("ok") is False and report["error_code"] == f"CONVERSION_{expected.upper()}", report
    assert report["next_step"] and report["data"]["stop_reason"] == expected, report
    assert report["data"]["rows"] == 1 and report["data"]["resumable"]
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    tool_config = await file_workspace(tool_adapter)
    new_tool = library.build_library_tools(tool_adapter)[0].with_config(tool_config)
    status = json.loads(await new_tool.ainvoke({"action": "status", "output_path": str(output)}))
    assert status["stop_reason"] == expected and status["rows"] == 1


async def test_worker_uses_existing_service_limits(tmp_path, monkeypatch, file_workspace):
    source = source_table(tmp_path)
    captured = {}
    real = library.proc.spawn

    async def spawn(*args, **kwargs):
        captured.update(kwargs)
        return await real(*args, **kwargs)

    monkeypatch.setattr(library.proc, "spawn", spawn)
    config = SimpleNamespace(limits_default={"cpu_seconds": 120, "wall_seconds": 120}, tool_limits={})
    adapter = SimpleNamespace(_workspace_root=tmp_path, _svc=SimpleNamespace(_config=config))
    tool_config = await file_workspace(adapter)
    tool = library.build_library_tools(adapter)[0].with_config(tool_config)
    result = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "converted.tsv", "wait": True}))
    assert result["status"] == "converted", result
    assert captured.get("limits") is not None
    assert captured["limits"].cpu_seconds == captured["limits"].wall_seconds == 120


@pytest.mark.parametrize("dimension,expected", [("CPU", "cpu_limit"), ("WALL", "wall_clock_limit")])
async def test_actual_worker_limits_resume_the_committed_batch(
    tmp_path, monkeypatch, dimension, expected, file_workspace,
):
    source = source_table(tmp_path)
    script = tmp_path / "bounded_worker.py"
    script.write_text(f"""import pathlib,sys,time
sys.path.insert(0, {str(Path(library.__file__).resolve().parents[3])!r})
from topdown_agent.service import library_conversion as c
c._BATCH_ROWS = 1
def pause(report):
    if report['rows'] != 1: return
    if {dimension!r} == 'CPU':
        end = time.process_time() + 16
        while time.process_time() < end: pass
    else:
        time.sleep(16)
c.convert_library(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]),on_progress=pause)
""")
    real = library.proc.spawn

    async def spawn(kind, argv, **kwargs):
        return await real(kind, [sys.executable, str(script), *argv[3:5]], **kwargs)

    monkeypatch.setattr(library.proc, "spawn", spawn)
    # Leave time for the real reader's cold start, then stop inside the pause.
    limits = {"cpu_seconds": 5, "wall_seconds": 30} if dimension == "CPU" else {"wall_seconds": 8}
    config = SimpleNamespace(limits_default=limits, tool_limits={})
    adapter = SimpleNamespace(_workspace_root=tmp_path, _svc=SimpleNamespace(_config=config))
    tool_config = await file_workspace(adapter)
    tool = library.build_library_tools(adapter)[0].with_config(tool_config)
    output = tmp_path / "converted.tsv"
    report = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": str(output), "wait": True}))
    assert report.get("ok") is False and report["error_code"] == f"CONVERSION_{expected.upper()}", report
    assert report["data"]["stop_reason"] == expected, report
    assert report["data"]["rows"] == 1 and report["data"]["resumable"] and not output.exists()
    monkeypatch.setattr(library.proc, "spawn", real)
    config.limits_default = {}
    resumed = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": str(output),
                                          "resume": True, "wait": True}))
    assert resumed["status"] == "converted", resumed
    assert library.conversion.verify_conversion(source, output)["output_rows"] == 2
