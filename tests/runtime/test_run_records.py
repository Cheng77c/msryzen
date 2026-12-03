"""Run records land as files the agent reads with bash (design §10.1, C9)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from topdown_agent.runtime import run_records
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_records_read_back(tmp_path: Path) -> None:
    node = tmp_path / "node"
    run_records.write_execution(node, {"argv": ["topfd", "a.mzML"], "note": "中文",
                                       "where": tmp_path})
    run_records.write_facts(node, {"facts_status": "ok"})
    run_records.write_status(node, {"status": "RUNNING", "tool": "topfd"})
    run_records.write_run_manifest(tmp_path / "group", {"job_group_id": "g", "steps": []})

    d = run_records.run_dir(node)
    assert d == node / ".run"
    raw = (d / "execution.json").read_text(encoding="utf-8")
    assert "中文" in raw                      # ensure_ascii=False
    assert _read(d / "execution.json")["where"] == str(tmp_path)   # default=str
    assert _read(d / "facts.json") == {"facts_status": "ok"}
    status = _read(d / "status.json")
    assert status["status"] == "RUNNING" and status["updated_at"].endswith("+00:00")
    assert _read(tmp_path / "group" / ".run" / "run.json")["job_group_id"] == "g"


def test_overwriting_leaves_no_temp_file(tmp_path: Path) -> None:
    run_records.write_status(tmp_path, {"status": "RUNNING"})
    run_records.write_status(tmp_path, {"status": "COMPLETED"})
    assert [p.name for p in (tmp_path / ".run").iterdir()] == ["status.json"]
    assert _read(tmp_path / ".run" / "status.json")["status"] == "COMPLETED"


def test_an_unwritable_target_does_not_raise(tmp_path: Path) -> None:
    # A file where the node directory should be: mkdir fails even as root.
    blocker = tmp_path / "node"
    blocker.write_text("not a directory")
    run_records.write_status(blocker, {"status": "RUNNING"})
    run_records.write_execution(blocker, {"argv": []})
    run_records.write_json_atomic(blocker / ".run" / "x.json", {})
    assert blocker.read_text() == "not a directory"


@pytest.mark.asyncio
async def test_the_runner_heartbeat_writes_a_running_status(tmp_path: Path) -> None:
    """A quiet tool still refreshes .run/status.json on every heartbeat."""
    spec = ToolSpec(
        name="msconvert",  # type: ignore[arg-type]  any real ToolName literal
        default_binary=sys.executable,
        version="test",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=(),
        build_command=lambda params, inputs, out: [
            sys.executable, "-c", "import time; time.sleep(0.6)"],
        hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda inputs, params: None},
    )
    config = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05,
                               kill_grace_seconds=1.0)
    out = tmp_path / "out"
    result = await run_tool_process(
        spec, (), out, {"binary_path": sys.executable, "run_id": "r"}, config)
    assert result.status == "completed"
    status = _read(out / ".run" / "status.json")
    assert status["status"] == "RUNNING" and status["tool"] == "msconvert"
    assert status["started_at"] and status["elapsed_seconds"] > 0
    assert "message" in status and "last_log_line" in status
    unclaimed = result.metadata["execution"]["observation"]["unregistered_outputs"]
    assert not [u for u in unclaimed if "/.run/" in u["path"]]


@pytest.mark.asyncio
async def test_the_runner_writes_a_whitelisted_env_json(tmp_path: Path, monkeypatch) -> None:
    """P5-E1: .run/env.json appears beside status.json and carries white-listed fields only."""
    import asyncio
    from topdown_agent.runtime import env_fingerprint
    monkeypatch.setenv("TOPDOWN_FAKE_KEY", "sk-FAKEKEY-0123456789abcdef")
    spec = ToolSpec(
        name="msconvert",  # type: ignore[arg-type]
        default_binary=sys.executable, version="test", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=(),
        build_command=lambda params, inputs, out: [sys.executable, "-c", "pass"],
        hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda inputs, params: None},
    )
    config = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    out = tmp_path / "out"
    result = await run_tool_process(
        spec, (), out, {"binary_path": sys.executable, "run_id": "r"}, config)
    assert result.status == "completed"
    target = out / ".run" / "env.json"
    for _ in range(100):                      # written on its own thread, not awaited by the run
        if target.exists():
            break
        await asyncio.sleep(0.1)
    text = target.read_text(encoding="utf-8")
    doc = json.loads(text)
    assert env_fingerprint.whitelist(doc, env_fingerprint._TREE) == doc
    assert doc["tool"]["name"] == "msconvert" and doc["tool"]["size"] > 0
    assert "sk-FAKEKEY" not in text and "TOPDOWN_FAKE_KEY" not in text
    unclaimed = result.metadata["execution"]["observation"]["unregistered_outputs"]
    assert not [u for u in unclaimed if "env.json" in u["path"]]
