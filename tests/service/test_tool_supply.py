"""P2-S13: where each tool's program comes from, and whether that source is usable.

The matrix of the test strategy §3.8 that can run on Linux: full package, two cut
packages, slim package with nothing / a program in a standard place / a program in
an odd place / a program that is there but cannot be used, a tool installed while
the app is open. Everything here is files in a temp directory and a fake `Source`;
no real tool is started and nothing outside tmp_path is written.
"""
from __future__ import annotations

import json
import threading
import os
import time
from pathlib import Path

import pytest

from topdown_agent.service import tool_discovery, tool_settings, tool_status, tool_supply, trust
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

THERE = "/bin/true"     # any real program: the "bundled" tools point here


class FakeSource:
    """A machine whose only install root is `root` (no registry, empty PATH)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def uninstall_entries(self):
        return ()

    def app_paths(self):
        return ()

    def path_dirs(self):
        return []

    def common_dirs(self):
        return [str(self.root)]


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    monkeypatch.setenv(trust.ENV_TRUST_DIR, str(tmp_path / "trust"))
    monkeypatch.delenv(tool_supply.ENV_BUNDLE_JSON, raising=False)
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    # PATH: a bin dir that holds exactly the runtimes a test installs
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    yield
    tool_supply._reset_for_tests()


def _program(tmp_path: Path, rel: str, body: bytes = b"#!/bin/sh\nexit 0\n") -> str:
    p = tmp_path / "apps" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    p.chmod(0o755)
    return str(p)


def _runtime(tmp_path: Path, name: str, script: str = "exit 0") -> None:
    f = tmp_path / "bin" / name
    f.write_text(f"#!/bin/sh\n{script}\n")
    f.chmod(0o755)


def _slim(bundled: set[str], **extra) -> ToolService:
    """A package that ships only `bundled` (each pointed at a real program)."""
    binaries = {n: ToolBinaryConfig(binary=THERE, launcher="") for n in bundled}
    return ToolService(ToolServiceConfig(
        binaries=binaries, bundled_tools=frozenset(bundled), **extra))


def _detect(tmp_path: Path, **kw):
    return tool_supply.detect(source=FakeSource(tmp_path / "apps"), **kw)


def _st(svc: ToolService, name: str):
    return tool_status.status(TOOL_SPECS[name], svc)


# ── the matrix ───────────────────────────────────────────────────────────

def test_full_package_every_tool_is_available_and_bundled():
    every = ToolService(ToolServiceConfig(
        binaries={n: ToolBinaryConfig(binary=THERE, launcher="") for n in TOOL_SPECS}))
    for name in TOOL_SPECS:
        st = _st(every, name)
        assert (st.state, st.source) == ("ok", "bundled"), name


@pytest.mark.parametrize("kept", [
    "all-but-msfragger-family",
    "top-down-only",
])
def test_a_cut_package_treats_what_it_left_out_as_not_shipped(kept, tmp_path):
    _detect(tmp_path)                 # a finished scan that found nothing: only then is it "missing"
    family = {"msfragger-closed", "ionquant", "crystalc", "ptmshepherd", "diatracer", "msbooster"}
    if kept == "all-but-msfragger-family":
        bundled = set(TOOL_SPECS) - family
    else:
        bundled = {"topfd", "toppic", "flashdeconv", "msconvert", "pbfgen", "promex", "mspathfindert"}
    svc = _slim(bundled)
    for name in TOOL_SPECS:
        st = _st(svc, name)
        if name in bundled:
            assert (st.state, st.source) == ("ok", "bundled"), name
        else:
            assert (st.state, st.source) == ("missing", "missing"), name
            assert "未随安装包" in st.reason and "重新检测" in st.reason, (name, st.reason)
            assert st.blocks_run


def test_slim_package_with_nothing_installed_refuses_and_says_why(tmp_path):
    svc = _slim(set())
    _detect(tmp_path)
    st = _st(svc, "msfragger-closed")
    assert st.state == "missing" and st.blocks_run
    blocked = tool_status.blocking({"msfragger-closed": st}, ["msfragger-closed"])
    assert list(blocked) == ["msfragger-closed"]


def test_a_program_in_a_standard_place_is_found_and_used_without_a_prompt(tmp_path):
    svc = _slim(set())
    jar = _program(tmp_path, "msfragger/MSFragger-4.4.jar")
    _runtime(tmp_path, "java")
    assert _st(svc, "msfragger-closed").state == "unverified"   # not looked for yet: unknown
    snap = _detect(tmp_path)
    assert snap.complete
    sup = svc.supply(TOOL_SPECS["msfragger-closed"])
    assert (sup.state, sup.binary) == ("broken", jar)           # found; no license confirmed
    tool_settings.set_license("msfragger-closed", True)
    st = _st(svc, "msfragger-closed")
    assert (st.state, st.source) == ("ok", "installed")
    assert svc.locate(TOOL_SPECS["msfragger-closed"]) == (jar, TOOL_SPECS["msfragger-closed"].launcher)


def test_a_program_in_an_odd_place_works_once_the_user_points_at_it(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(tmp_path / "apps")]))
    svc = _slim(set())
    _detect(tmp_path)                                           # finds nothing
    exe = _program(tmp_path, "weird-place/topfd", b"#!/bin/sh\nexit 0\n")
    _program(tmp_path, "weird-place/toppic", b"#!/bin/sh\necho 'Version: 1.8.1'\n")
    assert _st(svc, "topfd").state == "missing"
    real, why = tool_supply.validate_path(TOOL_SPECS["topfd"], exe)
    assert why is None and real == os.path.realpath(exe)
    tool_settings.set_path("topfd", real)
    st = _st(svc, "topfd")
    assert (st.state, st.source) == ("ok", "configured")
    assert svc.locate(TOOL_SPECS["topfd"])[0] == real
    tool_settings.set_path("topfd", None)
    assert _st(svc, "topfd").state == "missing"


@pytest.mark.parametrize("raw, fragment", [
    ("", "不能为空"),
    ("relative/topfd", "绝对路径"),
    ("/no/such/file/topfd", "没有这个文件"),
])
def test_a_bad_path_is_refused_with_a_reason(raw, fragment):
    real, why = tool_supply.validate_path(TOOL_SPECS["topfd"], raw)
    assert real is None and fragment in why


def test_a_file_that_is_not_that_tool_is_refused(tmp_path):
    other = _program(tmp_path, "x/notepad")
    real, why = tool_supply.validate_path(TOOL_SPECS["topfd"], other)
    assert real is None and "不像是" in why


def test_the_four_kinds_of_trouble_each_say_which(tmp_path):
    svc = _slim(set())
    jar = _program(tmp_path, "msfragger/MSFragger-4.4.jar")
    tool_settings.set_license("msfragger-closed", True)
    dll = _program(tmp_path, "maxquant/MaxQuantCmd.dll")

    # 1. no Java
    _detect(tmp_path)
    java = _st(svc, "msfragger-closed")
    assert java.state == "broken" and "Java" in java.reason, java
    # 2. no .NET at all
    net_none = _st(svc, "maxquant")
    assert net_none.state == "broken" and ".NET 8" in net_none.reason, net_none
    # 3. .NET, but only 6
    _runtime(tmp_path, "dotnet", 'echo "Microsoft.NETCore.App 6.0.36 [/usr/share/dotnet]"')
    _detect(tmp_path)
    net6 = _st(svc, "maxquant")
    assert net6.state == "broken" and ".NET 6" in net6.reason, net6
    _runtime(tmp_path, "dotnet", 'echo "Microsoft.NETCore.App 8.0.4 [/usr/share/dotnet]"')
    _detect(tmp_path)
    assert _st(svc, "maxquant").state == "ok"
    # 4. a version outside the supported range
    _runtime(tmp_path, "java")
    cfg = ToolServiceConfig(
        binaries={"msfragger-closed": ToolBinaryConfig(
            binary=TOOL_SPECS["msfragger-closed"].default_binary, launcher=None,
            supported_versions=(">=5.0",))},
        bundled_tools=frozenset())
    ranged = ToolService(cfg)
    _detect(tmp_path)
    old = _st(ranged, "msfragger-closed")
    assert old.state == "broken" and "版本 4.4" in old.reason and ">=5.0" in old.reason, old
    # 5. a license that is not valid
    tool_settings.set_license("msfragger-closed", False)
    bad = _st(svc, "msfragger-closed")
    assert bad.state == "broken" and "许可证无效" in bad.reason, bad
    tool_settings.set_license("msfragger-closed", True, expires="2001-01-01")
    assert "已于 2001-01-01 过期" in _st(svc, "msfragger-closed").reason
    assert jar and dll


def test_installing_while_the_app_is_open_shows_after_a_redetect_not_before(tmp_path):
    svc = _slim(set())
    _runtime(tmp_path, "java")
    tool_settings.set_license("msfragger-closed", True)
    _detect(tmp_path)
    rev_before = tool_status.revision(_view(), svc)
    assert _st(svc, "msfragger-closed").state == "missing"
    _program(tmp_path, "msfragger/MSFragger-4.4.jar")
    assert _st(svc, "msfragger-closed").state == "missing"       # a scan is what finds it
    _detect(tmp_path)
    assert _st(svc, "msfragger-closed").state == "ok"
    assert tool_status.revision(_view(), svc) != rev_before       # the palette refetches
    # and uninstalling: the program is gone, the old finding does not linger
    Path(svc.supply(TOOL_SPECS["msfragger-closed"]).binary).unlink()
    assert _st(svc, "msfragger-closed").state == "missing"


def _view():
    from topdown_agent.service import registry
    return registry.view(None)


# ── detection: time limit, cache, bad data ───────────────────────────────

def test_detection_returns_at_its_time_limit_says_it_was_cut_short_and_finishes_later(tmp_path):
    """S13-FIX: the budget is how long the call waits; the scan goes on in the background."""
    gate = threading.Event()

    class Slow(FakeSource):
        def common_dirs(self):
            gate.wait(20)
            return []

    t0 = time.monotonic()
    snap = tool_supply.detect(source=Slow(tmp_path), budget=0.2)
    assert time.monotonic() - t0 < 2.0
    assert snap.complete is False
    # cut short is not "missing": what the scan did not get to is unknown; with no program located
    # (and the scan still going) a run is refused as pending, not as missing
    st = _st(_slim(set()), "topfd")
    assert st.state == "unverified" and not st.blocks_run
    assert st.blocks_submit and st.reason_code == "DETECTION_PENDING"
    gate.set()
    for _ in range(100):
        if tool_supply.snapshot().complete:
            break
        time.sleep(0.05)
    assert tool_supply.snapshot().complete is True          # landed without a redetect
    assert _st(_slim(set()), "topfd").state == "missing"


def test_the_scan_result_is_cached_and_a_damaged_cache_is_ignored(tmp_path):
    _program(tmp_path, "toppic/toppic")
    _detect(tmp_path)
    tool_supply.flush_cache()
    cache = tmp_path / "studio" / ".msryzen/state/registry" / tool_supply.CACHE_FILE
    assert json.loads(cache.read_text())["candidates"]
    tool_supply._reset_for_tests()                                 # a fresh process: the background load reads the cache
    tool_supply.load_cache()
    assert any(c["tool"] == "toppic-suite" for c in tool_supply.snapshot().candidates)
    tool_supply._reset_for_tests()
    cache.write_text("{not json")
    tool_supply.load_cache()
    assert tool_supply.snapshot() is None                         # nothing raised
    assert _st(_slim(set()), "toppic").state == "unverified"       # no scan result: unknown
    tool_supply._reset_for_tests()
    cache.write_text(json.dumps({"schema_version": 1, "candidates": [{"tool": 3}]}))
    tool_supply.load_cache()
    assert not (tool_supply.snapshot() and tool_supply.snapshot().candidates)   # bad rows are dropped


def test_bad_settings_never_stop_the_status(tmp_path):
    base = tmp_path / "studio" / ".msryzen/state/registry"
    base.mkdir(parents=True)
    (base / tool_settings.SETTINGS_FILE).write_text(json.dumps(
        {"schema_version": 1, "disabled": [], "paths": ["not", "a", "dict"], "licenses": 7}))
    assert tool_settings.read_paths() == {} and tool_settings.read_licenses() == {}
    assert _st(_slim({"topfd"}), "topfd").state == "ok"
    (base / tool_settings.SETTINGS_FILE).write_text("{broken")
    assert tool_settings.read_paths() == {}


def test_the_other_settings_survive_a_path_write(tmp_path):
    tool_settings.set_enabled("msbooster", False)
    tool_settings.set_path("topfd", "/x/topfd")
    tool_settings.set_license("ionquant", True)
    assert tool_settings.read_disabled() == frozenset({"msbooster"})
    assert tool_settings.read_paths() == {"topfd": "/x/topfd"}
    tool_settings.set_enabled("msbooster", True)
    assert tool_settings.read_paths() == {"topfd": "/x/topfd"}
    assert tool_settings.read_licenses()["ionquant"]["confirmed"] is True


# The thirteen known programs and what each binds to: test_tool_supply_fix1.py (DEC-069).

# ── the sources of the list ──────────────────────────────────────────────

def test_the_config_list_and_bundle_json_both_say_what_the_package_carries(tmp_path, monkeypatch):
    _detect(tmp_path)
    spec = TOOL_SPECS["topfd"]
    cfg = ToolBinaryConfig(binary=THERE, launcher="")
    # config list only
    assert tool_supply.resolve(spec, cfg, bundled_tools=frozenset({"topfd"})).state == "bundled"
    assert tool_supply.resolve(spec, cfg, bundled_tools=frozenset()).state == "missing"
    # bundle.json wins when it can be found
    bj = tmp_path / "bundle.json"
    bj.write_text(json.dumps({"tools": {"topfd": {"bundled": False}}}))
    monkeypatch.setenv(tool_supply.ENV_BUNDLE_JSON, str(bj))
    assert tool_supply.resolve(spec, cfg, bundled_tools=frozenset({"topfd"})).state == "missing"
    bj.write_text(json.dumps({"tools": {"topfd": {"bundled": True}}}))
    assert tool_supply.resolve(spec, cfg, bundled_tools=frozenset()).state == "bundled"
    bj.write_text("garbage")                       # unreadable: no claim, the config list decides
    assert tool_supply.resolve(spec, cfg, bundled_tools=frozenset()).state == "missing"


def test_the_block_for_the_agent_names_what_cannot_run_and_stays_small(tmp_path):
    _detect(tmp_path)
    svc = _slim({"topfd"})
    block = tool_status.build_unavailable_block(_view(), svc)
    assert block.startswith("## 本机不可用的工具")
    assert "- msfragger-closed（missing）" in block and "- topfd" not in block
    lines = [ln for ln in block.splitlines() if ln.startswith("- ")]
    assert len(lines) <= tool_status.UNAVAILABLE_MAX_ITEMS
    assert len(block) <= tool_status.UNAVAILABLE_BLOCK_CHARS
    assert "另有" in block and "find_tools" in block              # the rest is counted, not listed
    assert tool_status.build_unavailable_block(
        _view(), ToolService(ToolServiceConfig(
            binaries={n: ToolBinaryConfig(binary=THERE, launcher="") for n in TOOL_SPECS}))) == ""


def test_changing_the_program_or_the_license_shows_at_once_not_after_the_cache_expires(tmp_path):
    """The revision and the agent's block read a 60-second probe cache; a change must not wait for it."""
    svc = _slim(set())
    _runtime(tmp_path, "java")
    a = _program(tmp_path, "a/MSFragger-4.4.jar")
    _detect(tmp_path)
    # the same program, broken for want of a license, then fine once it is acknowledged
    block = tool_status.build_unavailable_block(_view(), svc)
    assert "- msfragger-closed（broken）" in block and "许可证无效" in block
    tool_settings.set_license("msfragger-closed", True)
    assert "msfragger-closed" not in tool_status.build_unavailable_block(_view(), svc)
    # two programs, both fine: pointing at the other one still changes the revision
    b = _program(tmp_path, "b/MSFragger-4.4.jar")
    tool_settings.set_path("msfragger-closed", a)
    rev_a = tool_status.revision(_view(), svc)
    tool_settings.set_path("msfragger-closed", b)
    rev_b = tool_status.revision(_view(), svc)
    assert _st(svc, "msfragger-closed").source == "configured"
    assert rev_a != rev_b
