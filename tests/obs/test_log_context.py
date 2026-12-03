"""obs.log_context: thread and job fields on log lines written outside the LangGraph worker.

Lines are rendered with langgraph_api's own JSON formatter (the one ``LOG_JSON=true`` selects),
so what is asserted here is what a deployment's log carries.
"""
from __future__ import annotations

import asyncio
import importlib
import io
import json
import logging
import sys
from types import SimpleNamespace

import pytest

from topdown_agent.obs import log_context


@pytest.fixture()
def lg(monkeypatch: pytest.MonkeyPatch):
    """langgraph_api.logging as the server has it loaded; the logging context is reset after."""
    root_level = logging.getLogger().level
    module = importlib.import_module("langgraph_api.logging")
    logging.getLogger().setLevel(root_level)  # importing it sets the root level; keep other tests' as is
    token = module.worker_config.set(None)
    yield module
    module.worker_config.reset(token)


def _json_lines(lg, emit) -> list[dict]:
    """What ``emit(logger)`` writes through the LOG_JSON formatter, one dict per line."""
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(lg.OTLPFormatter(None, None, "%"))
    root = logging.getLogger()
    root.addHandler(handler)
    logger = logging.getLogger("topdown_agent.obs.probe")
    previous = logger.level
    logger.setLevel(logging.INFO)
    try:
        emit(logger)
    finally:
        root.removeHandler(handler)
        logger.setLevel(previous)
    return [json.loads(line) for line in buf.getvalue().splitlines()]


def test_a_bound_thread_id_is_on_every_later_line(lg) -> None:
    log_context.bind(thread_id="t-42")
    [line] = _json_lines(lg, lambda log: log.info("listing %s", "files"))
    assert line["thread_id"] == "t-42" and line["event"] == "listing files"


def test_fields_bound_inside_a_run_keep_the_workers_run_id(lg) -> None:
    lg.set_logging_context({"run_id": "r-1", "thread_id": "t-1"})   # what the worker binds per run
    log_context.bind(task="x")
    [line] = _json_lines(lg, lambda log: log.info("step"))
    assert (line["run_id"], line["thread_id"], line["task"]) == ("r-1", "t-1", "x")


def test_without_the_bind_the_line_has_no_thread_id(lg) -> None:
    [line] = _json_lines(lg, lambda log: log.info("step"))
    assert "thread_id" not in line


def test_without_langgraph_api_it_does_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scripts and tests that never load the LangGraph server: binding is a no-op, not an error."""
    monkeypatch.setitem(sys.modules, "langgraph_api.logging", None)
    log_context.bind(thread_id="t-1")


def test_it_does_not_load_langgraph_api_logging_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importing langgraph_api.logging reconfigures the root logger; only the server may do that."""
    monkeypatch.delitem(sys.modules, "langgraph_api.logging", raising=False)
    log_context.bind(thread_id="t-1")
    assert "langgraph_api.logging" not in sys.modules


# ── call site: the job monitor's periodic pass ───────────────────────────────


@pytest.mark.asyncio
async def test_the_job_monitor_pass_logs_under_its_own_task_name(lg) -> None:
    from topdown_agent.runtime.job_monitor import run_monitor_loop

    seen: list[dict | None] = []

    class _Manager:
        async def reconcile_orphans(self):
            seen.append(lg.worker_config.get())
            return SimpleNamespace(force_failed=[], lost=[], recovered_completed=[])

    loop = asyncio.create_task(run_monitor_loop(lambda: _Manager(), interval_seconds=0.01))
    deadline = asyncio.get_running_loop().time() + 2.0
    try:
        while not seen and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
    finally:
        loop.cancel()
    assert seen and (seen[0] or {}).get("task") == "job_monitor"


def test_start_replaces_what_the_task_inherited(lg) -> None:
    lg.set_logging_context({"run_id": "r-armer", "run_attempt": 2, "request_id": "req-armer"})
    log_context.start(thread_id="t-1")
    assert lg.worker_config.get() == {"thread_id": "t-1"}


def test_after_start_a_run_id_given_on_the_line_is_kept(lg) -> None:
    """The server names the new run on its access line; the task's context must not mask it."""
    import structlog

    lg.set_logging_context({"run_id": "r-armer"})
    log_context.start(thread_id="t-1")
    server = logging.getLogger("langgraph_api.server")
    previous = server.level
    server.setLevel(logging.INFO)
    try:
        [line] = _json_lines(lg, lambda log: structlog.stdlib.get_logger("langgraph_api.server").info(
            "POST /threads/t-1/runs 200", run_id="r-new"))
    finally:
        server.setLevel(previous)
    assert (line["run_id"], line["thread_id"]) == ("r-new", "t-1")
