"""Behavioral snapshot tests locking ToolResult and progress shapes before runner split."""
from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import re
import signal
import sys
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.runtime import task_lifecycle
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import staging, toolsandbox
from topdown_agent.service.models import ToolProgress, ToolResult, ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import OutputDecl, ToolSpec

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
_WALL_MSG_RE = re.compile(r"\d+s elapsed > (\d+)s limit")
_STALL_MSG_RE = re.compile(r"for \d+s \(no output written")
_DiskUsage = namedtuple("DiskUsage", "total used free")


def _spec(
    code: str = "pass",
    *,
    name: str = "msconvert",
    outputs: tuple[OutputDecl, ...] = (),
    staged_input_indexes: tuple[int, ...] = (),
    copy_reason: str | None = None,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        default_binary=sys.executable,
        version="test",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=(),
        build_command=lambda params, inputs, out: [sys.executable, "-c", code],
        outputs=outputs,
        staged_input_indexes=staged_input_indexes,
        copy_reason=copy_reason,
    )


def _cfg(**overrides: Any) -> ToolServiceConfig:
    base: dict[str, Any] = {
        "heartbeat_interval": 0.05,
        "log_flush_interval": 0.05,
        "kill_grace_seconds": 0.5,
    }
    base.update(overrides)
    return ToolServiceConfig(**base)


def _inp(path: Path) -> InputSpec:
    return InputSpec(path=str(path), input_type=InputType.PRIMARY, name=path.name)


class _EventRecorder:
    def __init__(self) -> None:
        self.events: list[ToolProgress] = []

    async def __call__(self, progress: ToolProgress) -> None:
        self.events.append(progress)


def _norm_text(text: str | None, root: Path) -> str | None:
    if text is None:
        return None
    out = text.replace(str(root), "<ROOT>")
    out = _WALL_MSG_RE.sub(r"<ELAPSED>s elapsed > \1s limit", out)
    out = _STALL_MSG_RE.sub("for <IDLE>s (no output written", out)
    return out


def _snapshot(res: ToolResult, events: list[ToolProgress], root: Path) -> dict[str, Any]:
    assert _TS_RE.match(res.started_at) and res.started_at.endswith("+00:00")
    assert _TS_RE.match(res.finished_at) and res.finished_at.endswith("+00:00")
    assert isinstance(res.duration_seconds, float) and res.duration_seconds >= 0.0
    meta = dict(res.metadata)
    execution = dict(meta.pop("execution"))
    integrity = dict(meta.pop("input_integrity"))
    if "elapsed_seconds" in meta:
        assert isinstance(meta["elapsed_seconds"], float)
        meta["elapsed_seconds"] = "<ELAPSED>"
    if "idle_seconds" in meta:
        assert isinstance(meta["idle_seconds"], float)
        meta["idle_seconds"] = "<IDLE>"
    if "rss_used_bytes" in meta:
        assert isinstance(meta["rss_used_bytes"], int) and meta["rss_used_bytes"] > 0
        meta["rss_used_bytes"] = "<RSS>"
    return {
        "tool": res.tool,
        "run_id": res.run_id,
        "status": res.status,
        "output_dir": _norm_text(res.output_dir, root),
        "output_files": tuple(_norm_text(p, root) for p in res.output_files),
        "params_used": res.params_used,
        "exit_code": res.exit_code,
        "warnings": res.warnings,
        "log_file": _norm_text(res.log_file, root),
        "error_code": res.error_code,
        "error_message": _norm_text(res.error_message, root),
        "log_tail": _norm_text(res.log_tail, root),
        "cancelled_reason": res.cancelled_reason,
        "meta_extra": meta,
        "integrity_keys": sorted(integrity),
        "integrity_compare": integrity["compare"],
        "execution_keys": sorted(execution),
        "execution_sandbox": execution.get("sandbox"),
        "execution_network": execution.get("network"),
        "event_head": (events[0].status, events[0].message) if events else None,
        "event_tail": (events[-1].status, events[-1].message, events[-1].last_log_line) if events else None,
    }


@pytest.fixture(autouse=True)
def _disable_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(toolsandbox, "should_sandbox", lambda _spec: (False, "snapshot"))


async def test_snapshot_cancel_during_execution(tmp_path: Path) -> None:
    out = tmp_path / "out"
    rec = _EventRecorder()
    ready = tmp_path / "ready"
    code = f"import pathlib, time; pathlib.Path({str(ready)!r}).write_text('1'); time.sleep(30)"
    cancel = asyncio.Event()

    async def trip() -> None:
        while not (ready.exists() and any(e.status == "running" for e in rec.events)):
            await asyncio.sleep(0.02)
        cancel.set()

    tripper = asyncio.create_task(trip())
    try:
        res = await run_tool_process(
            _spec(code), (), out,
            {"binary_path": sys.executable, "run_id": "r-cancel"}, _cfg(),
            cancel_requested=cancel, on_progress=rec,
        )
    finally:
        if not tripper.done():
            tripper.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await tripper
    assert _snapshot(res, rec.events, tmp_path) == {
        "tool": "msconvert",
        "run_id": "r-cancel",
        "status": "cancelled",
        "output_dir": "<ROOT>/out",
        "output_files": (),
        "params_used": {},
        "exit_code": None,
        "warnings": (),
        "log_file": "<ROOT>/out/msconvert_stdout.log",
        "error_code": "CANCELLED",
        "error_message": "msconvert cancelled",
        "log_tail": "",
        "cancelled_reason": "run cancelled",
        "meta_extra": {},
        "integrity_keys": ["changed", "compare", "copies_changed", "unconfirmed"],
        "integrity_compare": "ok",
        "execution_keys": [
            "argv", "binary", "facts", "inputs", "manifest", "modifications",
            "network", "observation", "params_effective", "run_id", "sandbox",
            "staged_copies_changed", "staging_cleanup_errors", "tool_origin",
        ],
        "execution_sandbox": "none",
        "execution_network": "host",
        "event_head": ("running", "msconvert started"),
        "event_tail": ("failed", "msconvert cancelled", None),
    }


async def test_snapshot_cancel_during_staging(tmp_path: Path) -> None:
    src = tmp_path / "in" / "sample.mzML"
    src.parent.mkdir()
    src.write_text("data", encoding="utf-8")
    out = tmp_path / "out"
    rec = _EventRecorder()
    cancel = asyncio.Event()
    cancel.set()
    res = await run_tool_process(
        _spec(staged_input_indexes=(0,)), (_inp(src),), out,
        {"binary_path": sys.executable, "run_id": "r-stage-cancel"}, _cfg(),
        cancel_requested=cancel, on_progress=rec,
    )
    assert _snapshot(res, rec.events, tmp_path) == {
        "tool": "msconvert",
        "run_id": "r-stage-cancel",
        "status": "cancelled",
        "output_dir": "<ROOT>/out",
        "output_files": (),
        "params_used": {},
        "exit_code": None,
        "warnings": (),
        "log_file": "<ROOT>/out/msconvert_stdout.log",
        "error_code": "CANCELLED",
        "error_message": "msconvert cancelled",
        "log_tail": None,
        "cancelled_reason": "cancelled before staging sample.mzML",
        "meta_extra": {},
        "integrity_keys": ["changed", "compare", "copies_changed", "unconfirmed"],
        "integrity_compare": "ok",
        "execution_keys": [
            "binary", "facts", "inputs", "manifest", "modifications", "observation",
            "params_effective", "run_id", "tool_origin",
        ],
        "execution_sandbox": None,
        "execution_network": None,
        "event_head": ("failed", "msconvert cancelled"),
        "event_tail": ("failed", "msconvert cancelled", None),
    }


async def test_snapshot_shutdown_interrupts_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(task_lifecycle, "shutting_down", lambda: True)
    ready = tmp_path / "ready"
    code = f"import pathlib, time; pathlib.Path({str(ready)!r}).write_text('1'); time.sleep(30)"
    out = tmp_path / "out"
    rec = _EventRecorder()
    task = asyncio.create_task(
        run_tool_process(
            _spec(code), (), out,
            {"binary_path": sys.executable, "run_id": "r-shutdown"}, _cfg(),
            on_progress=rec,
        )
    )
    while not (ready.exists() and any(e.status == "running" for e in rec.events)):
        if task.done():
            res = await task
            pytest.fail(f"run_tool_process finished before ready: status={res.status} error={res.error_message!r}")
        await asyncio.sleep(0.02)
    task.cancel()
    res = await task
    assert _snapshot(res, rec.events, tmp_path) == {
        "tool": "msconvert",
        "run_id": "r-shutdown",
        "status": "failed",
        "output_dir": "<ROOT>/out",
        "output_files": (),
        "params_used": {},
        "exit_code": None,
        "warnings": (),
        "log_file": "<ROOT>/out/msconvert_stdout.log",
        "error_code": "INTERRUPTED",
        "error_message": "msconvert interrupted: the backend stopped",
        "log_tail": "",
        "cancelled_reason": None,
        "meta_extra": {},
        "integrity_keys": ["changed", "compare", "copies_changed", "unconfirmed"],
        "integrity_compare": "ok",
        "execution_keys": [
            "argv", "binary", "facts", "inputs", "manifest", "modifications",
            "network", "observation", "params_effective", "run_id", "sandbox",
            "staged_copies_changed", "staging_cleanup_errors", "tool_origin",
        ],
        "execution_sandbox": "none",
        "execution_network": "host",
        "event_head": ("running", "msconvert started"),
        "event_tail": ("failed", "msconvert interrupted: the backend stopped", None),
    }


async def test_snapshot_wall_timeout(tmp_path: Path) -> None:
    out = tmp_path / "out"
    rec = _EventRecorder()
    res = await run_tool_process(
        _spec("import time; time.sleep(30)"), (), out,
        {"binary_path": sys.executable, "run_id": "r-wall"},
        _cfg(limits_default={"wall_seconds": 1}),
        on_progress=rec,
    )
    assert _snapshot(res, rec.events, tmp_path) == {
        "tool": "msconvert",
        "run_id": "r-wall",
        "status": "failed",
        "output_dir": "<ROOT>/out",
        "output_files": (),
        "params_used": {},
        "exit_code": None,
        "warnings": (),
        "log_file": "<ROOT>/out/msconvert_stdout.log",
        "error_code": "RESOURCE_LIMIT_EXCEEDED",
        "error_message": "msconvert exceeded its wall-clock limit: <ELAPSED>s elapsed > 1s limit",
        "log_tail": "",
        "cancelled_reason": None,
        "meta_extra": {
            "limit_dimension": "WALL",
            "elapsed_seconds": "<ELAPSED>",
            "wall_limit_seconds": 1,
        },
        "integrity_keys": ["changed", "compare", "copies_changed", "unconfirmed"],
        "integrity_compare": "ok",
        "execution_keys": [
            "argv", "binary", "facts", "inputs", "launcher", "manifest", "modifications",
            "network", "observation", "params_effective", "run_id", "sandbox",
            "staged_copies_changed", "staging_cleanup_errors", "tool_origin",
        ],
        "execution_sandbox": "none",
        "execution_network": "host",
        "event_head": ("running", "msconvert started"),
        "event_tail": ("running", "msconvert started", None),
    }


async def test_snapshot_stall_timeout(tmp_path: Path) -> None:
    out = tmp_path / "out"
    rec = _EventRecorder()
    res = await run_tool_process(
        _spec("import time; time.sleep(30)"), (), out,
        {"binary_path": sys.executable, "run_id": "r-stall"},
        _cfg(heartbeat_interval=0.2, limits_default={"wall_seconds": 60, "stall_seconds": 1}),
        on_progress=rec,
    )
    assert _snapshot(res, rec.events, tmp_path) == {
        "tool": "msconvert",
        "run_id": "r-stall",
        "status": "failed",
        "output_dir": "<ROOT>/out",
        "output_files": (),
        "params_used": {},
        "exit_code": None,
        "warnings": (),
        "log_file": "<ROOT>/out/msconvert_stdout.log",
        "error_code": "RESOURCE_LIMIT_EXCEEDED",
        "error_message": "msconvert made no progress for <IDLE>s (no output written, nothing logged); the limit is 1s",
        "log_tail": "",
        "cancelled_reason": None,
        "meta_extra": {
            "limit_dimension": "STALL",
            "idle_seconds": "<IDLE>",
            "stall_limit_seconds": 1,
            "elapsed_seconds": "<ELAPSED>",
        },
        "integrity_keys": ["changed", "compare", "copies_changed", "unconfirmed"],
        "integrity_compare": "ok",
        "execution_keys": [
            "argv", "binary", "facts", "inputs", "manifest", "modifications",
            "network", "observation", "params_effective", "run_id", "sandbox",
            "staged_copies_changed", "staging_cleanup_errors", "tool_origin",
        ],
        "execution_sandbox": "none",
        "execution_network": "host",
        "event_head": ("running", "msconvert started"),
        "event_tail": ("running", "msconvert started", None),
    }


async def test_snapshot_resource_limit_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Pin host core count to 1 so cpu_seconds=1 is not multiplied by host cores.
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    out = tmp_path / "out"
    res = await run_tool_process(
        _spec("while True:\n    pass"), (), out,
        {"binary_path": sys.executable, "run_id": "r-cpu"},
        _cfg(limits_default={"cpu_seconds": 1}),
    )
    assert _snapshot(res, [], tmp_path) == {
        "tool": "msconvert",
        "run_id": "r-cpu",
        "status": "failed",
        "output_dir": "<ROOT>/out",
        "output_files": (),
        "params_used": {},
        "exit_code": -signal.SIGXCPU,
        "warnings": (),
        "log_file": "<ROOT>/out/msconvert_stdout.log",
        "error_code": "RESOURCE_LIMIT_EXCEEDED",
        "error_message": "msconvert terminated: exceeded CPU resource limit",
        "log_tail": "",
        "cancelled_reason": None,
        "meta_extra": {"limit_dimension": "CPU"},
        "integrity_keys": ["changed", "compare", "copies_changed", "unconfirmed"],
        "integrity_compare": "ok",
        "execution_keys": [
            "argv", "binary", "facts", "inputs", "launcher", "manifest", "modifications",
            "network", "observation", "params_effective", "run_id", "sandbox",
            "staged_copies_changed", "staging_cleanup_errors", "tool_origin",
        ],
        "execution_sandbox": "none",
        "execution_network": "host",
        "event_head": None,
        "event_tail": None,
    }


async def test_snapshot_resource_limit_mem(tmp_path: Path) -> None:
    out = tmp_path / "out"
    res = await run_tool_process(
        _spec("import time; buf = bytearray(64 * 1024 * 1024); time.sleep(30)"), (), out,
        {"binary_path": sys.executable, "run_id": "r-mem"},
        _cfg(heartbeat_interval=0.1, limits_default={"rss_bytes_abs": 8 * 1024 * 1024}),
    )
    snap = _snapshot(res, [], tmp_path)
    assert re.match(
        r"^msconvert exceeded memory limit: \d+\.\d{2} GiB used > 0\.01 GiB limit$",
        snap["error_message"] or "",
    )
    snap["error_message"] = "<MEM_MSG>"
    assert snap == {
        "tool": "msconvert",
        "run_id": "r-mem",
        "status": "failed",
        "output_dir": "<ROOT>/out",
        "output_files": (),
        "params_used": {},
        "exit_code": None,
        "warnings": (),
        "log_file": "<ROOT>/out/msconvert_stdout.log",
        "error_code": "RESOURCE_LIMIT_EXCEEDED",
        "error_message": "<MEM_MSG>",
        "log_tail": "",
        "cancelled_reason": None,
        "meta_extra": {
            "limit_dimension": "MEM",
            "rss_used_bytes": "<RSS>",
            "rss_limit_bytes": 8 * 1024 * 1024,
        },
        "integrity_keys": ["changed", "compare", "copies_changed", "unconfirmed"],
        "integrity_compare": "ok",
        "execution_keys": [
            "argv", "binary", "facts", "inputs", "launcher", "manifest", "modifications",
            "network", "observation", "params_effective", "run_id", "sandbox",
            "staged_copies_changed", "staging_cleanup_errors", "tool_origin",
        ],
        "execution_sandbox": "none",
        "execution_network": "host",
        "event_head": None,
        "event_tail": None,
    }


async def test_snapshot_staging_name_clash(tmp_path: Path) -> None:
    a = tmp_path / "a" / "sample.mzML"
    b = tmp_path / "b" / "sample.mzML"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_text("A", encoding="utf-8")
    b.write_text("B", encoding="utf-8")
    out = tmp_path / "out"
    res = await run_tool_process(
        _spec(copy_reason="writes_beside_inputs"), (_inp(a), _inp(b)), out,
        {"binary_path": sys.executable, "run_id": "r-clash"}, _cfg(),
    )
    assert _snapshot(res, [], tmp_path) == {
        "tool": "msconvert",
        "run_id": "r-clash",
        "status": "failed",
        "output_dir": "<ROOT>/out",
        "output_files": (),
        "params_used": {},
        "exit_code": None,
        "warnings": (),
        "log_file": "<ROOT>/out/msconvert_stdout.log",
        "error_code": "INPUT_NAME_CLASH",
        "error_message": (
            "two inputs stage to the same name 'sample.mzML': <ROOT>/a/sample.mzML "
            "and <ROOT>/b/sample.mzML. Each input needs its own file name in the "
            "step's directory; rename one of them."
        ),
        "log_tail": None,
        "cancelled_reason": None,
        "meta_extra": {},
        "integrity_keys": ["changed", "compare", "copies_changed", "unconfirmed"],
        "integrity_compare": "ok",
        "execution_keys": [
            "binary", "facts", "inputs", "manifest", "modifications", "observation",
            "params_effective", "run_id", "tool_origin",
        ],
        "execution_sandbox": None,
        "execution_network": None,
        "event_head": None,
        "event_tail": None,
    }


async def test_snapshot_staging_no_space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "in" / "big.mzML"
    src.parent.mkdir()
    src.write_text("x" * 100, encoding="utf-8")
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda _p: _DiskUsage(10**9, 10**9, 10))
    out = tmp_path / "out"
    res = await run_tool_process(
        _spec(staged_input_indexes=(0,), copy_reason="modifies_inputs"), (_inp(src),), out,
        {"binary_path": sys.executable, "run_id": "r-nospace"}, _cfg(),
    )
    snap = _snapshot(res, [], tmp_path)
    assert snap["error_code"] == "STAGING_NO_SPACE"
    assert snap["status"] == "failed"
    assert snap["log_tail"] is None
    assert snap["output_files"] == ()
    assert snap["error_message"]


async def test_snapshot_staging_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "in" / "sample.d"
    src.mkdir(parents=True)
    (src / "data.bin").write_text("data", encoding="utf-8")

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError(errno.EIO, "io failure")

    monkeypatch.setattr(staging, "copy_directory", boom)
    out = tmp_path / "out"
    res = await run_tool_process(
        _spec(staged_input_indexes=(0,), copy_reason="modifies_inputs"), (_inp(src),), out,
        {"binary_path": sys.executable, "run_id": "r-sterr"}, _cfg(),
    )
    assert _snapshot(res, [], tmp_path) == {
        "tool": "msconvert",
        "run_id": "r-sterr",
        "status": "failed",
        "output_dir": "<ROOT>/out",
        "output_files": (),
        "params_used": {},
        "exit_code": None,
        "warnings": (),
        "log_file": "<ROOT>/out/msconvert_stdout.log",
        "error_code": "STAGING_FAILED",
        "error_message": "[Errno 5] io failure",
        "log_tail": None,
        "cancelled_reason": None,
        "meta_extra": {},
        "integrity_keys": ["changed", "compare", "copies_changed", "unconfirmed"],
        "integrity_compare": "ok",
        "execution_keys": [
            "binary", "facts", "inputs", "manifest", "modifications", "observation",
            "params_effective", "run_id", "tool_origin",
        ],
        "execution_sandbox": None,
        "execution_network": None,
        "event_head": None,
        "event_tail": None,
    }


async def test_snapshot_completed_run(tmp_path: Path) -> None:
    out = tmp_path / "out"
    rec = _EventRecorder()
    res = await run_tool_process(
        _spec("print('hello', flush=True); open('result.txt', 'w').write('ok')",
              outputs=(OutputDecl("result.txt", required=True),)),
        (), out, {"binary_path": sys.executable, "run_id": "r-ok", "threads": 2}, _cfg(),
        on_progress=rec,
    )
    snap = _snapshot(res, rec.events, tmp_path)
    assert "judgement" in snap["meta_extra"]
    assert snap["meta_extra"]["judgement"]["fresh_outputs"] == 1
    assert snap["meta_extra"]["judgement"]["stale_outputs"] == []
    snap["meta_extra"] = {"judgement_keys": sorted(snap["meta_extra"]["judgement"])}
    assert snap == {
        "tool": "msconvert",
        "run_id": "r-ok",
        "status": "completed",
        "output_dir": "<ROOT>/out",
        "output_files": ("<ROOT>/out/result.txt",),
        "params_used": {"threads": 2},
        "exit_code": 0,
        "warnings": (),
        "log_file": "<ROOT>/out/msconvert_stdout.log",
        "error_code": None,
        "error_message": None,
        "log_tail": "hello",
        "cancelled_reason": None,
        "meta_extra": {
            "judgement_keys": [
                "empty_required", "fresh_outputs", "interrupted_step",
                "outputs_record", "reused_outputs", "stale_outputs",
            ],
        },
        "integrity_keys": ["changed", "compare", "copies_changed", "unconfirmed"],
        "integrity_compare": "ok",
        "execution_keys": [
            "argv", "binary", "facts", "inputs", "launcher", "manifest", "modifications",
            "network", "observation", "params_effective", "run_id", "sandbox",
            "staged_copies_changed", "staging_cleanup_errors", "tool_origin", "verification",
        ],
        "execution_sandbox": "none",
        "execution_network": "host",
        "event_head": ("running", "msconvert started"),
        "event_tail": ("completed", "msconvert completed", "hello"),
    }
