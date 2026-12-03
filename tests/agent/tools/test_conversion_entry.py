import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.agent.test_edit_workflow import _edit, adapter  # noqa: F401
from tests.service.test_transition_streaming import source_table
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService


async def test_confirmed_format_advice_precedes_launch_without_refusal(adapter, tmp_path):  # noqa: F811
    source = source_table(tmp_path)
    result = await _edit(adapter, [{"op": "add_step", "tool": "diann",
                                  "params": {"library_path": str(source)}}])
    assert result["ok"] and result["data"]["ready_to_run"]
    assert "convert_library" in result["message"]
    assert "first" in result["message"].lower()
    assert "start it with run_workflow in this turn" not in result["message"]
    assert result["data"]["recommended_first_action"]["tool"] == "convert_library"


async def test_registered_entry_verifies_data_and_defers_engine_input_to_workflow(
    tmp_path, monkeypatch, file_workspace,
):
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    source = source_table(tmp_path, changes={"FragmentType": ["y", "b"], "FragmentCharge": [1, 1],
                                             "FragmentSeriesNumber": [3, 2]})
    service = ToolService(ToolServiceConfig(binaries={"diann": ToolBinaryConfig(
        binary="/opt/fragpipe-tools/diann/diann-1.8.1.8")}), verify_binaries=False)
    instance = SimpleNamespace(_workspace_root=tmp_path, _svc=service)
    config = await file_workspace(instance)
    tool = next(t for t in build_agent_tools(instance) if t.name == "convert_library").with_config(config)
    result = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "converted.tsv", "wait": True}))
    assert result["engine_read_verified"] is False, result
    assert result["status"] == "converted"
    assert "run_workflow" in result["next_action"]
    assert not list(tmp_path.glob("*.conversion-*/engine-read*"))
    receipt = json.loads((tmp_path / "converted.tsv.source.json").read_text())
    assert receipt["source_rows"] == receipt["output_rows"] == 2
    assert receipt["engine_read_verified"] is False


async def test_background_cancel_reaps_worker_and_can_resume(tmp_path, monkeypatch, file_workspace):
    import psutil

    from topdown_agent.agent.tools import library
    source = source_table(tmp_path)
    pid_file = tmp_path / "worker.pid"
    script = tmp_path / "paused_conversion.py"
    script.write_text(f'''import os, pathlib, sys, time
sys.path.insert(0, {str(Path(library.__file__).resolve().parents[3])!r})
from topdown_agent.service import library_conversion as c
pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))
c._BATCH_ROWS = 1
original = c.progress
def progress(output, **values):
    original(output, **values)
    if values.get("status") == "converting": time.sleep(20)
c.progress = progress
c.main()
''')
    spawn = library.proc.spawn
    async def paused(kind, argv, **kw):
        return await spawn(kind, [sys.executable, str(script), *argv[3:]], **kw)
    monkeypatch.setattr(library.proc, "spawn", paused)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
    instance = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(instance)
    tool = next(t for t in build_agent_tools(instance) if t.name == "convert_library").with_config(config)
    args = {"source_path": str(source), "output_path": "converted.tsv"}
    started = json.loads(await tool.ainvoke(args))
    assert started["status"] == "background"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = json.loads(await tool.ainvoke({"action": "status", "output_path": "converted.tsv"}))
        if result.get("rows") == 1: break
        await asyncio.sleep(.02)
    assert result["rows"] == 1 and result["active"], result
    before = time.monotonic()
    stopped = json.loads(await tool.ainvoke({"action": "cancel", "output_path": "converted.tsv"}))
    assert stopped["status"] == "cancelled" and stopped["resumable"]
    assert time.monotonic() - before < 2
    assert not psutil.pid_exists(int(pid_file.read_text()))
    monkeypatch.setattr(library.proc, "spawn", spawn)
    resumed = json.loads(await tool.ainvoke({**args, "resume": True, "wait": True}))
    assert resumed["status"] == "converted" and resumed["engine_read_verified"] is False, resumed
    assert "workflow" in resumed["reason"]
    assert library.conversion.verify_conversion(source, tmp_path / "converted.tsv")["verified"]


async def test_existing_engine_export_cannot_confirm_conversion_engine_input(tmp_path, monkeypatch, file_workspace):
    from topdown_agent.agent.tools import bash_ops, library
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    library.conversion.convert_library(source, output)
    directory = library.conversion.state_dir(output) / "engine-read"
    directory.mkdir()
    (directory / "loaded.tsv").write_text("previous export")
    service = SimpleNamespace(locate=lambda _: ("/bin/true", None),
                              introspect=lambda _: SimpleNamespace(version="neutral"))
    async def result(*a, **kw):
        return "Spectral library loaded: 1 precursors\n[Command succeeded with exit code 0]"
    monkeypatch.setattr(bash_ops, "run_sandboxed", result)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path, _svc=service)
    config = await file_workspace(tool_adapter)
    tool = library.build_library_tools(tool_adapter)[0].with_config(config)
    receipt = json.loads(await tool.ainvoke({"action": "verify", "source_path": str(source), "output_path": str(output), "wait": True}))
    assert not receipt["engine_read_verified"], "a previous export cannot confirm engine input"
    assert (directory / "loaded.tsv").read_text() == "previous export"


async def test_cancel_also_joins_full_conversion_verification(tmp_path, monkeypatch, file_workspace):
    import threading

    from topdown_agent.agent.tools import library
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    library.conversion.convert_library(source, output)
    started, stopped = threading.Event(), threading.Event()
    def slow_verify(*args, cancel=None, **kwargs):
        started.set()
        try:
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                if cancel is not None and cancel.is_set():
                    raise library.conversion.ConversionCancelled("synthetic verification cancellation")
                time.sleep(.01)
            raise RuntimeError("synthetic verification finished without cancellation")
        finally:
            stopped.set()
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
    monkeypatch.setattr(library.conversion, "verify_conversion", slow_verify)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = next(t for t in build_agent_tools(tool_adapter) if t.name == "convert_library").with_config(config)
    await tool.ainvoke({"action": "verify", "source_path": str(source), "output_path": str(output)})
    deadline = time.monotonic() + 2
    while not started.is_set() and time.monotonic() < deadline: await asyncio.sleep(.01)
    assert started.is_set()
    try:
        began = time.monotonic()
        result = json.loads(await tool.ainvoke({"action": "cancel", "output_path": str(output)}))
        assert result["status"] == "cancelled"
        assert stopped.is_set(), "verification work must stop before cancellation returns"
        assert time.monotonic() - began < .3
    finally:
        deadline = time.monotonic() + 2
        while not stopped.is_set() and time.monotonic() < deadline: await asyncio.sleep(.01)


@pytest.mark.parametrize("problem,expected", [("column", "LibraryIntensity"), ("unit", "RT unit evidence")])
async def test_registered_entry_returns_the_actual_preparation_error(tmp_path, problem, expected, file_workspace):
    import pyarrow.parquet as pq
    source = source_table(tmp_path, metadata=problem != "unit")
    if problem == "column":
        table = pq.read_table(source)
        pq.write_table(table.drop(["LibraryIntensity"]), source)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = next(t for t in build_agent_tools(tool_adapter) if t.name == "convert_library").with_config(config)
    result = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "converted.tsv",
                                         "rt_unit": "minutes", "wait": True}))
    assert result.get("ok") is False and result["error_code"] == "CONVERSION_FAILED" and result["next_step"], result
    assert result["data"]["status"] == "failed", result
    assert expected in result["data"]["error"] and expected in result["message"], result
    assert "producer" in result["data"]["error"].lower(), result
    assert not (tmp_path / "converted.tsv").exists()


@pytest.mark.parametrize("hold_before_start", [True, False])
async def test_status_names_the_phase_rows_and_elapsed_time(tmp_path, monkeypatch, hold_before_start, file_workspace):
    from topdown_agent.agent.tools import library
    source = source_table(tmp_path)
    script = tmp_path / "held_conversion.py"
    script.write_text(f'''import sys, time
sys.path.insert(0, {str(Path(library.__file__).resolve().parents[3])!r})
from topdown_agent.service import library_conversion as c
c._BATCH_ROWS = 1
original = c.progress
def progress(output, **values):
    original(output, **values)
    if values.get("status") == "converting": time.sleep(20)
c.progress = progress
if {hold_before_start!r}: time.sleep(20)
c.main()
''')
    spawn = library.proc.spawn
    async def held(kind, argv, **kw):
        return await spawn(kind, [sys.executable, str(script), *argv[3:]], **kw)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
    monkeypatch.setattr(library.proc, "spawn", held)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = next(t for t in build_agent_tools(tool_adapter) if t.name == "convert_library").with_config(config)
    await tool.ainvoke({"source_path": str(source), "output_path": "converted.tsv"})
    want = "preflight" if hold_before_start else "converting"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = json.loads(await tool.ainvoke({"action": "status", "output_path": "converted.tsv"}))
        if result.get("phase") == want and (hold_before_start or result.get("rows") == 1): break
        await asyncio.sleep(.02)
    try:
        assert result["active"] and result["phase"] == want, result
        assert result["status"] != "not_started" and isinstance(result["elapsed_seconds"], (int, float)), result
        if not hold_before_start:
            assert result["rows"] == 1 and result["total_rows"] == 2, result
    finally:
        await tool.ainvoke({"action": "cancel", "output_path": "converted.tsv"})


async def test_metadata_less_negative_rt_converts_via_sampled_basis_after_probe(tmp_path, file_workspace):
    from topdown_agent.service import input_formats
    from topdown_agent.service.specs import TOOL_SPECS
    n = 400
    retention = [-50.0 + 0.5 * i for i in range(100)] + [180.0 * (i + 1) / (n - 100) for i in range(n - 100)]
    source = source_table(tmp_path, metadata=False, changes={
        "ModifiedPeptide": [f"PEPTIDE{i % 20}K" for i in range(n)],
        "PrecursorCharge": [2] * n, "PrecursorMz": [400.25] * n,
        "Tr_recalibrated": retention, "ProductMz": [200.5 + i for i in range(n)],
        "LibraryIntensity": [0.5] * n, "Decoy": [False] * n,
    })
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = next(t for t in build_agent_tools(tool_adapter) if t.name == "convert_library").with_config(config)
    probe = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "out/lib.tsv", "wait": True}))
    assert probe.get("ok") is False and probe["error_code"] == "CONVERSION_FAILED" and probe["next_step"], probe
    assert probe["data"]["status"] == "failed"
    assert "without rescaling" in probe["data"]["error"].lower()
    assert "sampled negative" in probe["data"]["error"].lower()
    assert "sampled negative" in tool.description.lower() or "sampled negative" in str(tool.args_schema.model_json_schema()).lower()
    compat_note = input_formats.input_compatibility(TOOL_SPECS["diann"])["library"]["conversion_unit_evidence"].lower()
    assert "sampled negative" in compat_note and "without rescaling" in compat_note
    ok = json.loads(await tool.ainvoke({
        "source_path": str(source), "output_path": "out/lib.tsv", "rt_unit": "irt",
        "rt_basis": "Sampled RTs min -50, max 180, 25% negative; physical times excluded; missing source unit metadata.",
        "wait": True,
    }))
    assert ok["status"] == "converted", ok
    assert ok["engine_read_verified"] is False
    assert ok["source_rt_unit_declared"] is False
    assert ok["output_rt_unit"] == "irt"
    assert "sampled rts" in ok["rt_basis"].lower()
    assert "no rt unit metadata" in ok["rt_unit_assumption"].lower()
    assert "irt" in ok["rt_unit_assumption"].lower()
    assert "no rt unit metadata" in ok["reason"].lower()
    receipt = json.loads((tmp_path / "out/lib.tsv.source.json").read_text())
    assert receipt["source_rt_unit_declared"] is False
    assert "no rt unit metadata" in receipt["rt_unit_assumption"].lower()
    assert (tmp_path / "out/lib.tsv").is_file()
    refused = json.loads(await tool.ainvoke({
        "source_path": str(source), "output_path": "out/lib2.tsv", "rt_unit": "minutes",
        "rt_basis": "Sampled RTs min -50, max 180, 25% negative.", "wait": True,
    }))
    assert refused.get("ok") is False and refused["error_code"] == "CONVERSION_FAILED", refused
    assert refused["data"]["status"] == "failed" and "irt" in refused["data"]["error"]


async def test_declared_source_unit_keeps_declared_true_in_tool_report_and_blocks_outlier_irt(tmp_path, file_workspace):
    n = 400
    (tmp_path / "dec").mkdir()
    (tmp_path / "outl").mkdir()
    declared_src = source_table(tmp_path / "dec", metadata=True)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(tool_adapter)
    tool = next(t for t in build_agent_tools(tool_adapter) if t.name == "convert_library").with_config(config)
    ok = json.loads(await tool.ainvoke({
        "source_path": str(declared_src), "output_path": "out/dec.tsv", "wait": True,
    }))
    assert ok["status"] == "converted" and ok["source_rt_unit_declared"] is True
    assert "rt_unit_assumption" not in ok
    assert "no rt unit metadata" not in ok["reason"].lower()

    outlier_src = source_table(tmp_path / "outl", metadata=False, changes={
        "ModifiedPeptide": [f"PEPTIDE{i % 20}K" for i in range(n)],
        "PrecursorCharge": [2] * n, "PrecursorMz": [400.25] * n,
        "Tr_recalibrated": [-0.05] + [10.0 + i for i in range(n - 1)],
        "ProductMz": [200.5 + i for i in range(n)],
        "LibraryIntensity": [0.5] * n, "Decoy": [False] * n,
    })
    bad_sec = json.loads(await tool.ainvoke({
        "source_path": str(outlier_src), "output_path": "out/sec.tsv",
        "rt_unit": "seconds", "rt_basis": "producer notes", "wait": True,
    }))
    assert bad_sec.get("ok") is False and bad_sec["error_code"] == "CONVERSION_FAILED" and bad_sec["next_step"], bad_sec
    assert bad_sec["data"]["status"] == "failed"
    assert "nonnegative" in bad_sec["data"]["error"].lower()
    assert "transition row" not in bad_sec["data"]["error"].lower()
    bad_irt = json.loads(await tool.ainvoke({
        "source_path": str(outlier_src), "output_path": "out/bad_irt.tsv",
        "rt_unit": "irt", "rt_basis": "1 negative outlier (-0.05)", "wait": True,
    }))
    assert bad_irt.get("ok") is False and bad_irt["error_code"] == "CONVERSION_FAILED", bad_irt
    assert bad_irt["data"]["status"] == "failed"
    assert "irt" in bad_irt["data"]["error"].lower()
