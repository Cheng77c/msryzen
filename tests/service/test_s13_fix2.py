"""S13-FIX round 2: settled state transitions, cancellation polling, and .NET runtimeconfig checks."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from topdown_agent.service import tool_discovery, tool_supply, trust

from .test_s13_fix import Src, _isolated, _prog  # noqa: F401  (fixtures by name)


def _workers(timeout: float = 30.0) -> None:
    for t in [t for t in threading.enumerate() if t.name.startswith("tool-detect")]:
        t.join(timeout)


def _wait(cond, timeout: float = 10.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


# ── PD-4: what the dll itself says ──────────────────────────────────────────

def _dotnet_at(tmp_path: Path, *majors: int) -> str:
    exe = _prog(tmp_path, "dn/dotnet")
    for m in majors:
        (tmp_path / "dn" / "shared" / "Microsoft.NETCore.App" / f"{m}.0.1").mkdir(parents=True, exist_ok=True)
    return exe


def _runtimeconfig(dll: str, version: str, roll: str | None = None, frameworks: bool = False) -> None:
    import json
    fw = {"name": "Microsoft.NETCore.App", "version": version}
    opts: dict = {"frameworks": [fw]} if frameworks else {"framework": fw}
    if roll:
        opts["rollForward"] = roll
    Path(dll[:-4] + ".runtimeconfig.json").write_text(json.dumps({"runtimeOptions": opts}), encoding="utf-8")


@pytest.mark.parametrize("roll,frameworks,have,ok", [
    (None, False, (6,), False),          # needs 8, the machine has only 6
    (None, False, (8,), True),
    (None, False, (9,), False),          # the default does not roll to a newer major
    ("Major", False, (9,), True),        # unless the file says it may
    ("LatestMajor", True, (10,), True),
    ("Minor", True, (6,), False),
])
def test_pd4_the_runtimeconfig_decides_what_an_undeclared_dll_needs(tmp_path, roll, frameworks, have, ok):
    dn = _dotnet_at(tmp_path, *have)
    dll = _prog(tmp_path, "ext/Tool.dll", b"MZ")
    _runtimeconfig(dll, "8.0.0", roll, frameworks)
    launcher, why = tool_supply._launcher_for(dll, {"dotnet": False}, {"dotnet": dn}, "some-extension")
    assert (why is None) is ok, why
    if not ok:
        assert ".NET 8" in why


def test_pd4_without_a_runtimeconfig_the_tools_declaration_stands(tmp_path):
    dn = _dotnet_at(tmp_path, 6)
    dll = _prog(tmp_path, "mq/MaxQuantCmd.dll", b"MZ")
    assert "需要 .NET 8" in tool_supply._launcher_for(dll, {"dotnet": False}, {"dotnet": dn}, "maxquant")[1]
    (tmp_path / "mq" / "MaxQuantCmd.runtimeconfig.json").write_text("{ not json", encoding="utf-8")
    assert "需要 .NET 8" in tool_supply._launcher_for(dll, {"dotnet": False}, {"dotnet": dn}, "maxquant")[1]


# ── the pending reading, settled, the unstable order ────────────────────────

def _gated_probe(monkeypatch):
    gate = threading.Event()
    facts = {"java": False, "dotnet": False, "dotnet_path": None, "dotnet_majors": []}
    monkeypatch.setattr(tool_supply, "_probe_runtimes", lambda: gate.wait(20) and facts)
    return gate


def test_settled_does_not_carry_over_to_a_detection_that_has_not_landed(tmp_path, monkeypatch):
    tool_supply.detect(source=Src())
    for t in [t for t in threading.enumerate() if t.name.startswith("tool-detect")]:
        t.join(30)
    assert tool_supply.summary()["settled"] is True
    gate = threading.Event()
    real = tool_discovery.discover
    monkeypatch.setattr(tool_discovery, "discover",
                        lambda *a, **k: (gate.wait(20), real(*a, **k))[1])
    t = threading.Thread(target=lambda: tool_supply.detect(source=Src(), budget=0.3))
    t.start()
    assert _wait(lambda: any(th.name.startswith("tool-detect") and th.is_alive() for th in threading.enumerate()))
    assert tool_supply.summary()["settled"] is False        # the new one started: the old flag is not its
    gate.set()
    t.join(20)
    assert _wait(lambda: tool_supply.summary()["settled"])


def test_a_worker_left_by_an_earlier_test_does_not_settle_the_next_one(tmp_path, monkeypatch):
    """E5: `_reset_for_tests` used to restart the ticket numbers, so a worker still alive from the
    previous test shared a number with the next test's detection and marked it settled."""
    old_gate = _gated_probe(monkeypatch)
    tool_supply.detect(source=Src(), budget=0.3)                              # the previous test's leftover
    tool_supply._reset_for_tests()                                              # the next test begins
    new_gate = threading.Event()
    facts = {"java": False, "dotnet": False, "dotnet_path": None, "dotnet_majors": []}
    monkeypatch.setattr(tool_supply, "_probe_runtimes", lambda: new_gate.wait(20) and facts)
    tool_supply.detect(source=Src(), budget=0.3)
    old_gate.set()                                                              # the leftover finishes now
    time.sleep(0.5)
    assert tool_supply.summary()["settled"] is False
    new_gate.set()
    assert _wait(lambda: tool_supply.summary()["settled"])


# ── time limits, no leaked threads ──────────────────────────────────────────

def test_a_replaced_detections_slow_read_stops_and_its_thread_ends(tmp_path, monkeypatch):
    _prog(tmp_path, "apps/topfd/topfd.exe", b"MZ")
    started = threading.Event()

    def slow(path):                                      # a version read stuck on a slow disk, between chunks
        stop = getattr(tool_discovery._read_stop, "fn", None)
        started.set()
        while True:
            if stop is not None and stop():
                raise trust.ReadStopped(path)
            time.sleep(0.01)

    real = tool_discovery.pe_file_version
    monkeypatch.setattr(tool_discovery, "pe_file_version", slow)
    tool_supply.detect(source=Src(common=[str(tmp_path / "apps")]), budget=0.3)
    assert started.wait(10)
    old = [t for t in threading.enumerate() if t.name.startswith("tool-detect")]
    assert old
    monkeypatch.setattr(tool_discovery, "pe_file_version", real)
    tool_supply.detect(source=Src(), budget=2.0)                    # re-detect: the old one is replaced
    for t in old:
        t.join(5)
    assert not any(t.is_alive() for t in old)


def test_the_hash_and_the_pe_read_poll_the_stop(tmp_path):
    exe = _prog(tmp_path, "a/p.exe", b"MZ" + b"\0" * 100)
    with pytest.raises(trust.ReadStopped):
        trust.file_sha256(exe, stop=lambda: True)
    assert trust.program_state(exe)[0] == trust.UNCONFIRMED
    tool_discovery.set_read_stop(lambda: True)
    try:
        with pytest.raises(trust.ReadStopped):
            tool_discovery.pe_file_version(exe)
    finally:
        tool_discovery.set_read_stop(None)
    assert tool_discovery.pe_file_version(exe) is None            # no stop set: reads as before


@pytest.mark.parametrize("props", [None, [], {"System.Runtime.RollForward": "Major"}])
def test_a_runtimeconfig_with_odd_config_properties_does_not_raise(tmp_path, props):
    import json
    dll = _prog(tmp_path, "x/T.dll", b"MZ")
    Path(dll[:-4] + ".runtimeconfig.json").write_text(json.dumps({"runtimeOptions": {
        "framework": {"name": "Microsoft.NETCore.App", "version": "8.0.0"}, "configProperties": props}}))
    assert tool_supply._runtimeconfig_need(dll) == ((8, None) if isinstance(props, dict) else (8, 8))


def test_trigger_detect_delayed_past_reset_cannot_leak_snapshot(tmp_path, monkeypatch):
    """A background trigger_detect parked before ticket allocation must not commit after _reset_for_tests."""
    from topdown_agent.service.service import ToolService
    from topdown_agent.service.specs import TOOL_SPECS

    _prog(tmp_path, "apps/philosopher/philosopher")
    entered, release = threading.Event(), threading.Event()
    real_load = tool_supply._load_cache

    def gated_load(root):
        entered.set()
        release.wait(10)
        return real_load(root)

    monkeypatch.setattr(tool_supply, "_load_cache", gated_load)
    tool_supply.trigger_detect(source=Src(common=[str(tmp_path / "apps")]))
    assert entered.wait(5)
    pending = [t for t in threading.enumerate() if t.name == "tool-detect-trigger"]
    tool_supply._reset_for_tests()
    release.set()
    for t in pending:
        t.join(5)
    assert tool_supply.snapshot() is None
    assert ToolService().supply(TOOL_SPECS["abacus"]).state == "missing"


def test_load_cache_in_flight_across_reset_does_not_repopulate_snapshot(tmp_path, monkeypatch):
    """An in-flight load_cache reading disk across _reset_for_tests must not repopulate _snapshot."""
    _prog(tmp_path, "apps/philosopher/philosopher")
    tool_supply.detect(source=Src(common=[str(tmp_path / "apps")]))
    tool_supply.flush_cache()
    tool_supply._reset_for_tests()

    entered, release = threading.Event(), threading.Event()
    real_load = tool_supply._load_cache

    def gated_load(root):
        entered.set()
        release.wait(10)
        return real_load(root)

    monkeypatch.setattr(tool_supply, "_load_cache", gated_load)
    loader = threading.Thread(target=tool_supply.load_cache, daemon=True)
    loader.start()
    assert entered.wait(5)
    tool_supply._reset_for_tests()
    release.set()
    loader.join(5)
    assert tool_supply.snapshot() is None
