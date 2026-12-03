"""P2-M2 fix round 2: locate failures, the configured parameters execution
really uses, structured drift for an edited pinned run, crate entities by full
identity, no blocking call on the event loop, a digest cache that survives bad
lines."""
from __future__ import annotations

import asyncio
import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.runtime import identity as ident
from topdown_agent.runtime import provenance, run_records
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from tests.runtime.test_step_identity_fix1 import _first, _run, _stub, _svc, store  # noqa: F401


# ── 1: a failed locate is an unknown program, never the spec's default ────────

class _FailingLocate:
    config = SimpleNamespace(binaries={})

    def locate(self, spec):
        raise RuntimeError("settings unreadable")


def test_a_failed_locate_gives_an_unknown_identity_not_the_default_programs(tmp_path):
    spec = TOOL_SPECS["topfd"]
    default = tmp_path / "default-topfd"
    default.write_text("#!/bin/sh\n")
    from dataclasses import replace
    spec = replace(spec, default_binary=str(default), launcher=None)   # a digestible default
    rt = ident.resolve_runtime(_FailingLocate(), spec)
    doc = ident.build_identity(spec, {}, [], rt)
    assert doc["key"] is None and doc["run_key"] is None and "<program>" in doc["unknown"]
    # control: the same spec through a service that does locate is known
    ok = SimpleNamespace(locate=lambda s: (str(default), None), config=SimpleNamespace(binaries={}))
    assert ident.build_identity(spec, {}, [], ident.resolve_runtime(ok, spec))["key"]


# ── 2: configured parameters as execution applies them ────────────────────────

def test_a_configured_parameter_file_read_through_the_executions_mapping_counts(tmp_path):
    jar = tmp_path / "app" / "tools" / "x.jar"
    jar.parent.mkdir(parents=True)
    jar.write_bytes(b"one")
    svc = ToolService(ToolServiceConfig(binaries={"topfd": ToolBinaryConfig(
        binary="/bin/true", params={"jar_path": str(jar)})}))
    spec = TOOL_SPECS["topfd"]

    def key():
        return ident.build_identity(spec, {}, [], ident.resolve_runtime(svc, spec))

    first = key()
    assert first["params"]["jar_path"] == str(jar)                 # what the tool is given
    assert ["param", "jar_path"] in [i["role"] for i in first["inputs"]]
    jar.write_bytes(b"two")
    assert key()["key"] != first["key"]


# ── 4: crate software entities by name + version + digest ─────────────────────

def _versioned(base: Path, step_id: str, version: str):
    d = base / step_id
    (d / ".run").mkdir(parents=True)
    run_records.write_json_atomic(d / ".run" / "manifest-r.json", {
        "schema": 1, "run_id": "r", "binary": {"path": "/bin/x", "sha256": "b" * 64, "size": 1},
        "inputs": [], "outputs": []})
    run_records.write_json_atomic(d / ".run" / "execution.json", {
        "binary": "/bin/x", "inputs": [], "params_effective": {}, "manifest": ".run/manifest-r.json",
        "observation": {"env": {"tool_version": version}, "outputs": []}})
    run_records.write_json_atomic(d / ".run" / "status.json",
                                  {"status": "COMPLETED", "tool": "alpha", "node_id": f"n{step_id}"})
    return d


def test_three_versions_of_one_program_are_three_entities(tmp_path):
    base = tmp_path / "wf"
    steps = []
    for i, v in enumerate(("1", "2", "3")):
        d = _versioned(base, f"s{i}", v)
        steps.append({"step_id": f"s{i}", "tool": "alpha", "status": "COMPLETED",
                      "node_id": f"ns{i}", "output_dir": str(d)})
    run_records.write_json_atomic(base / ".run" / "run.json", {
        "job_group_id": "g", "template_id": "wf", "steps": steps})
    graph = provenance.build_crate(base)["@graph"]
    by_id = {e["@id"]: e for e in graph}
    seen = [by_id[a["instrument"]["@id"]]["softwareVersion"]
            for a in graph if a.get("@type") == "CreateAction"]
    assert sorted(seen) == ["1", "2", "3"]
    assert len({a["instrument"]["@id"] for a in graph if a.get("@type") == "CreateAction"}) == 3


# ── 5: no blocking call on the event loop ─────────────────────────────────────

def _blockbuster():
    queue = pytest.importorskip("langgraph_runtime_inmem.queue")
    return queue._enable_blockbuster()


class _DiskLocate(ToolService):
    """A locate that goes to the disk, as the Windows installed-program path does
    (blockbuster, as langgraph dev installs it, refuses ``shutil.which`` on the loop)."""
    seen: list[str] = []

    def locate(self, spec):
        try:
            shutil.which("ls")
        except Exception as exc:  # noqa: BLE001 - resolve_runtime would swallow it too
            self.seen.append(type(exc).__name__)
        return super().locate(spec)


class _ThreadLocate(ToolService):
    """Records whether locate ran on the event loop's thread."""
    on_loop: list[bool] = []

    def locate(self, spec):
        try:
            asyncio.get_running_loop()
            self.on_loop.append(True)
        except RuntimeError:
            self.on_loop.append(False)
        return super().locate(spec)


@pytest.mark.asyncio
async def test_the_runner_resolves_the_runtime_off_the_event_loop(store, tmp_path):  # noqa: F811
    """(A whole tool run cannot go under blockbuster here: spawning the child is
    its own blocking call, waived with --allow-blocking. So the runner is checked
    by where locate runs; the adapter, below, by blockbuster itself.)"""
    v1 = _stub(tmp_path / "v1" / "topfd", "v1")
    mzml = tmp_path / "sample.mzML"
    mzml.write_text("<mzML/>")
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    svc = _ThreadLocate(_svc(v1).config)
    svc.on_loop = []                                    # after construction's own calls
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    step = await _run(jm, tmp_path, mzml, 1)
    assert step.status == "COMPLETED"
    assert svc.on_loop and not any(svc.on_loop)


@pytest.mark.asyncio
async def test_the_adapter_resolves_the_runtime_off_the_event_loop(store, tmp_path):  # noqa: F811
    from unittest.mock import MagicMock
    from topdown_agent.agent.adapter import AgentAdapter
    from tests.agent.test_dag_oneshot_and_sync import TestOneshotForwardResume as H
    spec = TOOL_SPECS["msconvert"]
    old = ident.build_identity(spec, {}, [], ident.Runtime("msconvert", None, spec.version))
    await H._setup_tab_with_completed_A(store, "thr-bb", "tab-bb")
    async with store.transaction() as db:
        await db.execute("UPDATE nodes SET identity = ? WHERE node_id = 'nodeA'", (json.dumps(old),))
    jm = MagicMock()
    jm._store = store
    svc = _DiskLocate(ToolServiceConfig())
    svc.seen = []
    adapter = AgentAdapter(jm, svc, tmp_path / "ws")
    bb = _blockbuster()
    try:
        await adapter._identity_drift("nodeA", "A", {"A": {"step_id": "A", "tool": "msconvert", "params": {}}},
                                      {"msconvert": spec}, store)
    finally:
        bb.deactivate()
    assert svc.seen == []                       # no BlockingError: locate ran in a thread


# ── 6: the digest cache: bad lines cost speed only; it does not grow ──────────

def _entry(real: str, size: int, sha: str) -> str:
    return json.dumps([json.dumps([real, size, 1, 2, 3]), sha]) + "\n"


def test_bad_cache_lines_are_skipped_with_a_warning_and_the_file_is_cleaned(tmp_path, caplog):
    f = tmp_path / "x.bin"
    f.write_text("x")
    path = tmp_path / "file_digests.jsonl"
    good = _entry(str(f), 1, "a" * 64)
    path.write_bytes(b"\xff\xfe not utf8\n" + b'["k", 5]\n' + b"{broken json\n"
                     + b'[1, "x"]\n' + b'"just a string"\n' + good.encode())
    cache = ident.DigestCache(path)
    with caplog.at_level(logging.WARNING):
        assert cache.get(json.dumps([str(f), 1, 1, 2, 3])) == "a" * 64
    assert any("bad line" in r.message for r in caplog.records)
    assert path.read_text(encoding="utf-8") == good                    # only the good line is left
    cache.put(json.dumps([str(f), 1, 1, 2, 3]), "a" * 64)               # and it still appends


def test_the_cache_drops_superseded_and_vanished_entries_on_load(tmp_path):
    f, gone = tmp_path / "x.bin", tmp_path / "gone.bin"
    f.write_text("x")
    path = tmp_path / "file_digests.jsonl"
    path.write_text(_entry(str(f), 1, "1" * 64) + _entry(str(f), 2, "2" * 64)
                    + _entry(str(gone), 1, "3" * 64) + _entry(str(f), 3, "4" * 64))
    cache = ident.DigestCache(path)
    assert cache.get(json.dumps([str(f), 3, 1, 2, 3])) == "4" * 64
    assert cache.get(json.dumps([str(f), 1, 1, 2, 3])) is None
    assert len(path.read_text().splitlines()) == 1


def test_a_cache_that_hashes_the_same_file_again_does_not_grow(tmp_path):
    f = tmp_path / "x.bin"
    path = tmp_path / "file_digests.jsonl"
    for i in range(5):
        f.write_text("x" * (i + 1))
        cache = ident.DigestCache(path)       # a new process each time
        assert ident.digest_path(f, cache)
    assert len(path.read_text().splitlines()) <= 2


@pytest.mark.parametrize("bad_key", [
    json.dumps([None, 1, 1, 2, 3]),                  # null path
    json.dumps([123, 1, 1, 2, 3]),                   # path not a string
    json.dumps(["/x", "1", 1, 2, 3]),                # size not an integer
    json.dumps(["/x", 1, 1.5, 2, 3]),                # mtime not an integer
    json.dumps(["/x", 1, 1]),                        # wrong length
    json.dumps({"a": 1}),                            # not a list
])
def test_a_cache_line_with_a_malformed_key_is_a_bad_line_not_an_error(tmp_path, caplog, bad_key):
    f = tmp_path / "x.bin"
    f.write_text("x")
    path = tmp_path / "file_digests.jsonl"
    good = _entry(str(f), 1, "a" * 64)
    path.write_text(json.dumps([bad_key, "b" * 64]) + "\n" + good)
    cache = ident.DigestCache(path)
    with caplog.at_level(logging.WARNING):
        assert cache.get(json.dumps([str(f), 1, 1, 2, 3])) == "a" * 64
    assert any("bad line" in r.message for r in caplog.records)
    assert path.read_text() == good
