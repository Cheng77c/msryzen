"""P2-S13 fix round 2: the blockers of the second review (cx recheck), one test group each.

Conventions as in test_tool_supply_fix1.py (files in tmp_path, a fake `Source`, nothing real started).
"""
from __future__ import annotations

import dataclasses
import os
import threading
import time
from pathlib import Path

import pytest

from topdown_agent.service import registry, tool_discovery, tool_settings, tool_status, tool_supply
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

from .test_tool_supply_fix1 import (  # noqa: F401  (fixtures are used by name)
    FakeSource, _detect, _detect_odd, _isolated, _pe_with_version, _program, _runtime, _slim, _st,
)

class _Failing(FakeSource):
    def common_dirs(self):
        raise OSError("the drive went away")


QUICK = 0.5          # a status query may take this long however slow the disk is


def _timed(fn, *a):
    t0 = time.monotonic()
    out = fn(*a)
    return out, time.monotonic() - t0


# ── 1. no slow disk work while holding the state lock ─────────────────────

def test_a_slow_cache_write_does_not_hold_up_a_status_query(tmp_path, monkeypatch):
    gate, inside = threading.Event(), threading.Event()

    def slow_write(snap, root):
        inside.set()
        gate.wait(10)

    monkeypatch.setattr(tool_supply, "_write_cache", slow_write)
    t = threading.Thread(target=lambda: _detect(tmp_path))
    t.start()
    try:
        assert inside.wait(5)
        snap, took = _timed(tool_supply.snapshot)
        assert took < QUICK, took
        assert snap is not None and snap.complete        # the result is already live in memory
    finally:
        gate.set()
        t.join(10)


def test_a_slow_first_read_of_the_cache_file_does_not_hold_up_other_queries(tmp_path, monkeypatch):
    _detect(tmp_path)                                    # leaves a cache file
    tool_supply.flush_cache()
    tool_supply._reset_for_tests()
    gate, inside = threading.Event(), threading.Event()
    real = tool_supply._load_cache

    def slow_load(root):
        inside.set()
        gate.wait(10)
        return real(root)

    monkeypatch.setattr(tool_supply, "_load_cache", slow_load)
    t = threading.Thread(target=tool_supply.load_cache)
    t.start()
    try:
        assert inside.wait(5)
        _, took = _timed(tool_supply.snapshot)
        assert took < QUICK, took
    finally:
        gate.set()
        t.join(10)


def test_the_older_cache_write_never_lands_after_a_newer_one(tmp_path):
    _program(tmp_path, "toppic/toppic")
    _detect(tmp_path)
    tool_supply.detect(source=_Failing())  # incomplete: merges, still has toppic
    tool_supply.flush_cache()
    tool_supply._reset_for_tests()
    tool_supply.load_cache()
    again = tool_supply.snapshot()
    assert again is not None and any(c["tool"] == "toppic-suite" for c in again.candidates)


# ── 2. runtime facts commit with the snapshot, in the same generation ─────

class _PausingLock:
    """A lock whose first entry from `victim` waits for `release`, to freeze a commit half-way."""

    def __init__(self, victim: str, release: threading.Event, entered: threading.Event) -> None:
        self._lock, self._victim, self._release, self._entered = (
            threading.Lock(), victim, release, entered)
        self._done = False

    def __enter__(self):
        if threading.current_thread().name == self._victim and not self._done:
            self._done = True
            self._entered.set()
            self._release.wait(10)
        self._lock.acquire()
        return self

    def __exit__(self, *exc):
        self._lock.release()


def test_an_old_scan_cannot_overwrite_the_runtime_facts_of_a_newer_one(tmp_path, monkeypatch):
    calls = []

    def probe():
        calls.append(1)
        return {"java": False, "dotnet": False, "dotnet_path": None, "dotnet_majors": [],
                "tag": "old" if len(calls) == 1 else "new"}

    monkeypatch.setattr(tool_supply, "_probe_runtimes", probe)
    release, entered = threading.Event(), threading.Event()
    monkeypatch.setattr(tool_supply, "_facts_lock", _PausingLock(f"tool-detect-{tool_supply._seq + 1}", release, entered))
    old = threading.Thread(target=lambda: _detect(tmp_path), name="old-scan")
    old.start()
    assert entered.wait(5), "the old scan never reached the commit of its facts"
    new = threading.Thread(target=lambda: _detect(tmp_path), name="new-scan")
    new.start()
    time.sleep(0.5)
    release.set()
    old.join(10)
    new.join(10)
    assert not old.is_alive() and not new.is_alive()
    assert tool_supply._facts["tag"] == "new", tool_supply._facts


# ── 4. the version is read from the file that will run ────────────────────

def test_a_configured_version_does_not_skip_the_check_of_the_real_file(tmp_path):
    _runtime(tmp_path, "java")
    jar = _program(tmp_path, "msfragger/MSFragger-4.4.jar")
    svc = ToolService(ToolServiceConfig(
        binaries={"msfragger-closed": ToolBinaryConfig(
            binary=jar, launcher="", version="5.1", supported_versions=(">=5.0",))},
        bundled_tools=frozenset({"msfragger-closed"})))
    tool_supply.program_version(jar)          # what the background detection has read by now
    st = _st(svc, "msfragger-closed")
    assert st.state == "broken" and "版本 4.4" in st.reason, st


def test_a_program_replaced_after_the_scan_is_judged_by_what_is_there_now(tmp_path):
    exe = _program(tmp_path, "inst/topfd.exe", _pe_with_version(1))
    _detect(tmp_path)
    cfg = ToolBinaryConfig(binary=TOOL_SPECS["topfd"].default_binary, supported_versions=("<2.0",))
    cfg = dataclasses.replace(cfg, declared=False)
    ok = tool_supply.resolve(TOOL_SPECS["topfd"], cfg, bundled_tools=frozenset())
    assert (ok.state, ok.version) == ("installed", "1.0.0.0") or ok.state == "installed", ok
    Path(exe).write_bytes(_pe_with_version(3) + b"\0" * 7)           # same path, other program
    os.utime(exe, ns=(1_000_000_000, 2_000_000_000))
    tool_supply.program_version(exe)
    bad = tool_supply.resolve(TOOL_SPECS["topfd"], cfg, bundled_tools=frozenset())
    assert bad.state == "broken" and "版本" in bad.reason, bad


def test_the_cached_status_notices_a_program_replaced_in_place(tmp_path):
    exe = _program(tmp_path, "inst/topfd.exe", _pe_with_version(1))
    _detect(tmp_path)
    cfg = ToolBinaryConfig(binary=TOOL_SPECS["topfd"].default_binary, declared=False,
                           supported_versions=("<2.0",))
    svc = ToolService(ToolServiceConfig(binaries={"topfd": cfg}, bundled_tools=frozenset()))
    assert tool_status.cached_status(TOOL_SPECS["topfd"], svc).state == "ok"
    Path(exe).write_bytes(_pe_with_version(3) + b"\0" * 7)
    os.utime(exe, ns=(1_000_000_000, 2_000_000_000))
    tool_supply.program_version(exe)
    assert tool_status.cached_status(TOOL_SPECS["topfd"], svc).state == "broken"


# ── 5. a damaged settings file is told to the agent every turn ────────────

def _damage_settings():
    root = tool_settings.registry_root()
    root.mkdir(parents=True, exist_ok=True)
    (root / tool_settings.SETTINGS_FILE).write_text("{not json", encoding="utf-8")


def test_a_damaged_settings_file_is_named_in_the_agents_block(tmp_path):
    _detect(tmp_path)
    _damage_settings()
    block = tool_status.build_unavailable_block(registry.view(None), _slim())
    assert tool_settings.SETTINGS_FILE in block and "无法读取" in block
    assert len(block) <= tool_status.UNAVAILABLE_BLOCK_CHARS


def test_the_warning_is_in_the_block_even_when_every_tool_can_run(tmp_path, monkeypatch):
    _damage_settings()
    monkeypatch.setattr(tool_status, "cached_status", lambda spec, service: tool_status.ToolStatus(
        spec.name, "ok", True, True, None, "bundled"))
    block = tool_status.build_unavailable_block(registry.view(None), _slim())
    assert block.count("\n") <= 2 and "无法读取" in block, block


def test_the_warning_counts_toward_the_limit_with_long_reasons(tmp_path, monkeypatch):
    _damage_settings()
    monkeypatch.setattr(tool_status, "cached_status", lambda spec, service: tool_status.ToolStatus(
        spec.name, "broken", False, True, "很长的原因" * 80, "broken"))
    block = tool_status.build_unavailable_block(registry.view(None), _slim())
    assert len(block) <= tool_status.UNAVAILABLE_BLOCK_CHARS, len(block)
    assert "无法读取" in block and "另有" in block


def test_a_good_settings_file_adds_no_warning(tmp_path):
    _detect(tmp_path)
    block = tool_status.build_unavailable_block(registry.view(None), _slim())
    assert "无法读取" not in block
