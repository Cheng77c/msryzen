"""P2-S13 fix round 3 (DEC-073): no disk read on the query path, the version comes from the file,
file identity is taken before the read and checked after it.

Conventions as in test_tool_supply_fix1.py.
"""
from __future__ import annotations

import dataclasses
import os
import threading
import time
from pathlib import Path

from topdown_agent.service import tool_discovery, tool_supply
from topdown_agent.service.models import ToolBinaryConfig
from topdown_agent.service.specs import TOOL_SPECS

from .test_tool_supply_fix1 import (  # noqa: F401  (fixtures are used by name)
    FakeSource, _detect, _isolated, _pe_with_version, _program, _slim, _st,
)

QUICK = 0.5


class _Registry(FakeSource):
    """A scan that finds topfd through the registry, with a DisplayVersion of its own."""

    def __init__(self, exe: str, display_version: str) -> None:
        super().__init__()
        self.exe, self.dv = exe, display_version

    def uninstall_entries(self):
        return [{"DisplayName": "TopFD", "DisplayIcon": self.exe, "DisplayVersion": self.dv}]


def _cfg(supported=("<2.0",)):
    return ToolBinaryConfig(binary=TOOL_SPECS["topfd"].default_binary, declared=False,
                            supported_versions=supported)


def _resolve():
    return tool_supply.resolve(TOOL_SPECS["topfd"], _cfg(), bundled_tools=frozenset())


def _replace(exe: str, major: int) -> None:
    Path(exe).write_bytes(_pe_with_version(major) + b"\0" * 7)
    os.utime(exe, ns=(1_000_000_000, 2_000_000_000 + major))


# ── 1. a status query reads no disk ────────────────────────────────────────

def test_the_first_query_does_not_read_the_cache_file(tmp_path, monkeypatch):
    _program(tmp_path, "toppic/toppic")
    _detect(tmp_path)
    tool_supply._reset_for_tests()
    calls = []
    real = tool_supply._load_cache
    monkeypatch.setattr(tool_supply, "_load_cache", lambda root: calls.append(1) or real(root))
    assert tool_supply.snapshot() is None                       # not loaded yet: unknown
    assert _st(_slim(), "toppic").state == "unverified"
    assert not calls, "a status query read the cache file"


def test_the_background_detection_loads_the_cache_and_merges_without_the_queries(tmp_path):
    _program(tmp_path, "toppic/toppic")
    _detect(tmp_path)
    tool_supply.flush_cache()
    tool_supply._reset_for_tests()

    class Boom(FakeSource):
        def common_dirs(self):
            raise OSError("gone")

    tool_supply.detect(source=Boom())                           # incomplete: merges what the cache had
    assert any(c["tool"] == "toppic-suite" for c in tool_supply.snapshot().candidates)


def test_detect_returns_before_the_merge_and_the_cache_write_finish(tmp_path, monkeypatch):
    _program(tmp_path, "toppic/toppic")
    _detect(tmp_path)
    gate, inside = threading.Event(), threading.Event()
    real_isfile = os.path.isfile
    monkeypatch.setattr(os.path, "isfile", lambda p: (inside.set(), gate.wait(10), real_isfile(p))[2]
                        if str(p).endswith("toppic/toppic") else real_isfile(p))

    def slow_write(snap, root):
        inside.set()
        gate.wait(10)

    monkeypatch.setattr(tool_supply, "_write_cache", slow_write)
    out = {}
    t = threading.Thread(target=lambda: out.update(snap=tool_supply.detect(
        source=FakeSource(), budget=0.0)))
    t0 = time.monotonic()
    t.start()
    try:
        t.join(QUICK)
        assert not t.is_alive(), "detect waited for the merge or the cache write"
        assert time.monotonic() - t0 < QUICK
    finally:
        gate.set()
        t.join(10)


# ── 2. the version comes from the file ─────────────────────────────────────

def test_a_registry_version_does_not_stand_in_for_the_files_own(tmp_path):
    exe = _program(tmp_path, "inst/topfd.exe", _pe_with_version(3))
    tool_supply.detect(source=_Registry(exe, "1.0"))            # the registry says 1.0, the file is 3.0
    sup = _resolve()
    assert sup.state == "broken" and sup.version == "3.0.0.0", sup
    assert sup.version_source == "file_resource", sup


def test_the_registry_version_is_the_fallback_and_says_so(tmp_path):
    exe = _program(tmp_path, "inst/topfd.exe", b"MZ no version resource")
    tool_supply.detect(source=_Registry(exe, "1.5"))
    sup = _resolve()
    assert sup.state == "installed" and sup.version == "1.5", sup
    assert sup.version_source == "registry", sup


def test_a_configured_version_is_the_fallback_and_says_so(tmp_path):
    exe = _program(tmp_path, "msfragger/fragger.bin")
    tool_supply.program_version(exe)
    svc_cfg = ToolBinaryConfig(binary=exe, launcher="", version="4.1", supported_versions=(">=4.0",))
    sup = tool_supply.resolve(TOOL_SPECS["msfragger-closed"], svc_cfg,
                              bundled_tools=frozenset({"msfragger-closed"}))
    assert (sup.version, sup.version_source) == ("4.1", "config"), sup


# ── 3. identity before the read, checked after it ──────────────────────────

def test_a_program_replaced_during_the_scan_is_not_bound_to_the_old_version(tmp_path, monkeypatch):
    exe = _program(tmp_path, "inst/topfd.exe", b"MZ no version resource")
    real = tool_discovery._candidate

    def replaced_after_read(tool, path, found_by, registry_version=None, **kw):
        c = real(tool, path, found_by, registry_version, **kw)
        _replace(exe, 3)                                   # swapped once the scan has read it
        return c

    monkeypatch.setattr(tool_discovery, "_candidate", replaced_after_read)
    tool_supply.detect(source=_Registry(exe, "1.0"))
    sup = _resolve()
    assert sup.state == "broken" and sup.version == "3.0.0.0", sup


def test_a_program_replaced_while_its_version_is_read_is_read_again(tmp_path, monkeypatch):
    exe = _program(tmp_path, "inst/topfd.exe", _pe_with_version(1))
    _detect(tmp_path)
    real = tool_discovery.pe_file_version
    seen = []

    def swapped_mid_read(path):
        v = real(path)
        if not seen:
            seen.append(1)
            _replace(exe, 3)
        return v

    monkeypatch.setattr(tool_discovery, "pe_file_version", swapped_mid_read)
    tool_supply._version_cache.clear()
    assert tool_supply.program_version(exe) == "3.0.0.0"
    sup = _resolve()
    assert sup.version == "3.0.0.0" and sup.state == "broken", sup


def test_a_program_that_keeps_changing_is_unfinished_not_guessed(tmp_path, monkeypatch):
    exe = _program(tmp_path, "inst/topfd.exe", _pe_with_version(1))
    _detect(tmp_path)
    real = tool_discovery.pe_file_version
    n = [0]

    def always_swapped(path):
        v = real(path)
        n[0] += 1
        _replace(exe, 1 + n[0])
        return v

    monkeypatch.setattr(tool_discovery, "pe_file_version", always_swapped)
    tool_supply._version_cache.clear()
    assert tool_supply.program_version(exe) is None                 # never settled, so never cached
    sup = _resolve()
    tool_supply.flush_versions()
    assert sup.state == "unverified", sup


def test_a_registry_version_read_across_a_replacement_is_not_bound_to_the_new_file(tmp_path, monkeypatch):
    exe = _program(tmp_path, "inst/topfd.exe", b"MZ no version resource")
    real = tool_discovery._stat_identity
    calls = []

    def swapped_after_first_stat(path):
        out = real(path)
        if not calls:
            calls.append(1)
            Path(exe).write_bytes(b"MZ another program, still no resource")
            os.utime(exe, ns=(1_000_000_000, 2_000_000_000))
        return out

    monkeypatch.setattr(tool_discovery, "_stat_identity", swapped_after_first_stat)
    tool_supply.detect(source=_Registry(exe, "1.0"))
    sup = _resolve()
    assert sup.state == "installed" and sup.version is None, sup     # the old 1.0 is not the new file's


# ── 4. round 4: a status query never reads a program file (DEC-073) ────────

def _slow_pe(monkeypatch):
    gate, inside = threading.Event(), threading.Event()
    real = tool_discovery.pe_file_version

    def slow(path):
        inside.set()
        gate.wait(10)
        return real(path)

    monkeypatch.setattr(tool_discovery, "pe_file_version", slow)
    return gate, inside


def test_a_query_does_not_read_a_scanned_program_for_its_version(tmp_path, monkeypatch):
    exe = _program(tmp_path, "inst/topfd.exe", _pe_with_version(3))
    _detect(tmp_path)
    tool_supply._version_cache.clear()                   # nothing read yet for this file
    gate, inside = _slow_pe(monkeypatch)
    try:
        t0 = time.monotonic()
        sup = _resolve()
        assert time.monotonic() - t0 < QUICK, "the query read the program file"
        assert sup.state == "unverified", sup            # version not known yet: unfinished
    finally:
        gate.set()
    tool_supply.flush_versions()
    sup = _resolve()
    assert sup.state == "broken" and sup.version == "3.0.0.0", sup


def test_a_query_does_not_read_a_bundled_program_for_its_version(tmp_path, monkeypatch):
    exe = _program(tmp_path, "inst/topfd.exe", _pe_with_version(3))
    cfg = ToolBinaryConfig(binary=exe, launcher="", supported_versions=("<2.0",))
    gate, inside = _slow_pe(monkeypatch)
    try:
        t0 = time.monotonic()
        sup = tool_supply.resolve(TOOL_SPECS["topfd"], cfg, bundled_tools=frozenset({"topfd"}))
        assert time.monotonic() - t0 < QUICK, "the query read the program file"
        assert sup.state == "unverified", sup
    finally:
        gate.set()
    tool_supply.flush_versions()
    sup = tool_supply.resolve(TOOL_SPECS["topfd"], cfg, bundled_tools=frozenset({"topfd"}))
    assert sup.state == "broken" and "3.0" in sup.reason, sup
