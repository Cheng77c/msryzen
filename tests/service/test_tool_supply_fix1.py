"""P2-S13 fix round 1: the blockers of the first review (cx + opus), one test group each.

Same conventions as test_tool_supply.py: files in tmp_path, a fake `Source`, no real tool
started.
"""
from __future__ import annotations

import dataclasses
import json
import os
import struct
import threading
import time
from pathlib import Path

import pytest

from topdown_agent.service import (
    registry, tool_discovery, tool_settings, tool_status, tool_supply, trust,
)
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

THERE = "/bin/true"


class FakeSource:
    def __init__(self, common: list[str] | None = None, path: list[str] | None = None) -> None:
        self.common = common or []
        self.path = path or []

    def uninstall_entries(self):
        return ()

    def app_paths(self):
        return ()

    def path_dirs(self):
        return list(self.path)

    def common_dirs(self):
        return list(self.common)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    monkeypatch.setenv(trust.ENV_TRUST_DIR, str(tmp_path / "trust"))
    monkeypatch.delenv(tool_supply.ENV_BUNDLE_JSON, raising=False)
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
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


def _slim(bundled: set[str] = frozenset(), **extra) -> ToolService:
    binaries = {n: ToolBinaryConfig(binary=THERE, launcher="") for n in bundled}
    return ToolService(ToolServiceConfig(
        binaries=binaries, bundled_tools=frozenset(bundled), **extra))


def _st(svc: ToolService, name: str):
    return tool_status.status(TOOL_SPECS[name], svc)


def _detect(tmp_path: Path, **kw):
    return tool_supply.detect(source=FakeSource([str(tmp_path / "apps")]), **kw)


def _detect_odd(tmp_path: Path, rel: str = "topfd/topfd.exe") -> str:
    """A program on a PATH directory of its own, outside every install root: found, not standard."""
    exe = _program(tmp_path, rel)
    tool_supply.detect(source=FakeSource(path=[str(Path(exe).parent)]))
    return exe


# ── 1. detection that did not finish is not "missing" ────────────────────

def test_a_tool_nobody_looked_for_yet_is_unknown_not_missing():
    st = _st(_slim(), "topfd")
    assert st.state == "unverified" and not st.blocks_run, st
    assert st.blocks_submit and st.reason_code == "DETECTION_PENDING", st     # no program located: a run cannot start
    assert "检测" in st.reason


def test_a_scan_cut_short_leaves_unfound_tools_unknown(tmp_path):
    gate = threading.Event()

    class Slow(FakeSource):
        def common_dirs(self):
            gate.wait(20)
            return []

    snap = tool_supply.detect(source=Slow(), budget=0.2)
    assert snap.complete is False
    st = _st(_slim(), "topfd")
    assert st.state == "unverified" and not st.blocks_run, st
    assert st.blocks_submit and st.reason_code == "DETECTION_PENDING", st
    # the scan goes on in the background: when it lands it is a finished scan, no redetect needed
    gate.set()
    for _ in range(100):
        if tool_supply.snapshot() is not None and tool_supply.snapshot().complete:
            break
        time.sleep(0.05)
    assert _st(_slim(), "topfd").state == "missing"


def test_a_scan_that_raises_is_incomplete_and_keeps_the_last_result(tmp_path):
    _program(tmp_path, "toppic/toppic")
    _detect(tmp_path)
    assert _st(_slim(), "toppic").state == "ok"

    class Boom(FakeSource):
        def path_dirs(self):
            raise RuntimeError("registry went away")

    snap = tool_supply.detect(source=Boom([str(tmp_path / "apps")]))
    assert snap.complete is False
    st = _st(_slim(), "toppic")
    assert st.state == "ok", st                    # what the last scan found still stands
    assert _st(_slim(), "topfd").state == "unverified"


def test_an_incomplete_scan_merges_with_the_previous_result(tmp_path):
    _program(tmp_path, "toppic/toppic")
    _detect(tmp_path)
    _detect(tmp_path, budget=0.0)
    assert _st(_slim(), "toppic").state == "ok"
    assert any(c["tool"] == "toppic-suite" for c in tool_supply.snapshot().candidates)


def test_a_late_old_scan_does_not_overwrite_a_newer_result(tmp_path):
    release = threading.Event()
    old_prog = _program(tmp_path, "old/toppic")

    class Slow(FakeSource):
        def common_dirs(self):
            release.wait(10)
            return [str(tmp_path / "apps" / "old")]

    out: dict = {}

    def run_old():
        out["snap"] = tool_supply.detect(source=Slow(), budget=8.0)

    t = threading.Thread(target=run_old)
    t.start()
    time.sleep(0.3)                                  # the old scan is in flight
    newer = _program(tmp_path, "new/topfd")
    tool_supply.detect(source=FakeSource([str(tmp_path / "apps" / "new")]))
    release.set()
    t.join(15)
    assert not t.is_alive()
    tools_found = {c["tool"] for c in tool_supply.snapshot().candidates}
    paths_found = {c["path"] for c in tool_supply.snapshot().candidates}
    assert tools_found == {"toppic-suite"} and paths_found == {newer}, (tools_found, paths_found)
    assert os.path.isfile(old_prog) and os.path.isfile(newer)


def test_an_availability_computed_before_a_change_is_not_cached_after_it(monkeypatch):
    spec = TOOL_SPECS["topfd"]
    calls = {"n": 0}
    real = registry.availability

    def slow_then_changed(s, locate):
        calls["n"] += 1
        got = real(s, locate)
        tool_status.invalidate()                      # a settings change lands mid-probe
        return got

    monkeypatch.setattr(registry, "availability", slow_then_changed)
    svc = _slim({"topfd"})
    tool_status.cached_status(spec, svc)
    tool_status.cached_status(spec, svc)
    assert calls["n"] == 2, "the stale answer was written back after invalidate()"


def test_the_availability_cache_key_moves_with_the_supply_generation(monkeypatch):
    spec = TOOL_SPECS["topfd"]
    calls = {"n": 0}
    real = registry.availability

    def counting(s, locate):
        calls["n"] += 1
        return real(s, locate)

    monkeypatch.setattr(registry, "availability", counting)
    svc = _slim({"topfd"})
    tool_status.cached_status(spec, svc)
    tool_supply._generation += 1                      # no invalidate(): the key alone must notice
    tool_status.cached_status(spec, svc)
    assert calls["n"] == 2


# ── 2. the time limit covers the whole detection ─────────────────────────

def test_a_source_that_hangs_cannot_hold_the_conclusion_past_the_limit(tmp_path):
    gate = threading.Event()

    class Hang(FakeSource):
        def common_dirs(self):
            gate.wait(20)
            return []

    t0 = time.monotonic()
    snap = tool_supply.detect(source=Hang(), budget=0.5)
    took = time.monotonic() - t0
    gate.set()
    assert took < 3.0, took
    assert snap.complete is False


def test_a_hanging_runtime_probe_does_not_hold_the_existence_answer(monkeypatch):
    gate = threading.Event()

    def hang():
        gate.wait(20)
        return {"java": True, "dotnet": False, "dotnet_majors": []}

    monkeypatch.setattr(tool_supply, "_probe_runtimes", hang)
    t0 = time.monotonic()
    snap = tool_supply.detect(source=FakeSource(), budget=0.5)
    took = time.monotonic() - t0
    gate.set()
    assert took < 3.0, took
    assert snap.complete is True            # S13-FIX: "is it there" is answered before the probe


def test_a_slow_app_paths_and_a_slow_version_read_are_inside_the_limit(tmp_path, monkeypatch):
    """The program is found without opening it: a slow version read cannot hold the answer back."""
    gate = threading.Event()
    prog = _program(tmp_path, "topfd/topfd.exe")

    class Reg(FakeSource):
        def app_paths(self):
            yield ("topfd.exe", prog)

    def slow_pe(path):
        gate.wait(20)

    monkeypatch.setattr(tool_discovery, "pe_file_version", slow_pe)
    t0 = time.monotonic()
    snap = tool_supply.detect(source=Reg(), budget=0.5)
    took = time.monotonic() - t0
    gate.set()
    assert took < 3.0, took
    assert snap.complete is True and [c["tool"] for c in snap.candidates] == ["toppic-suite"]


# ── 3. user and workspace packs are not judged by the package list ───────

@pytest.mark.parametrize("origin", ["user", "workspace"])
def test_a_pack_the_user_added_runs_whatever_the_package_list_says(origin, tmp_path, monkeypatch):
    bj = tmp_path / "bundle.json"
    bj.write_text(json.dumps({"tools": {"topfd": {"bundled": True}}}))
    monkeypatch.setenv(tool_supply.ENV_BUNDLE_JSON, str(bj))
    spec = dataclasses.replace(TOOL_SPECS["sage"], name="mypack", origin=origin,
                               default_binary=THERE)
    sup = tool_supply.resolve(spec, None, bundled_tools=frozenset({"topfd"}))
    assert sup.state not in ("missing", "unverified"), sup
    assert sup.binary == THERE


def test_a_user_pack_whose_program_is_absent_is_judged_by_its_own_program(tmp_path, monkeypatch):
    bj = tmp_path / "bundle.json"
    bj.write_text(json.dumps({"tools": {}}))
    monkeypatch.setenv(tool_supply.ENV_BUNDLE_JSON, str(bj))
    spec = dataclasses.replace(TOOL_SPECS["sage"], name="mypack", origin="user",
                               default_binary="/nonexistent/mypack")
    svc = _slim()
    st = tool_status.status(spec, svc)
    assert st.state == "missing" and "找不到程序" in st.reason, st
    assert "未随安装包" not in st.reason


# ── 4. settings: a failed read is never an empty file ────────────────────

def _settings_file(tmp_path: Path) -> Path:
    base = tmp_path / "studio" / ".msryzen/state/registry"
    base.mkdir(parents=True, exist_ok=True)
    return base / tool_settings.SETTINGS_FILE


def test_a_read_error_while_changing_a_setting_leaves_the_file_alone(tmp_path, monkeypatch):
    f = _settings_file(tmp_path)
    tool_settings.set_enabled("msbooster", False)
    tool_settings.set_path("topfd", "/x/topfd")
    tool_settings.set_license("ionquant", True)
    before = f.read_bytes()
    real = Path.read_text

    def flaky(self, *a, **k):
        if self.name == tool_settings.SETTINGS_FILE:
            raise PermissionError(13, "sharing violation")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", flaky)
    for change in (lambda: tool_settings.set_license("ionquant", False),
                   lambda: tool_settings.set_enabled("msbooster", True),
                   lambda: tool_settings.set_path("topfd", None)):
        with pytest.raises(Exception):
            change()
    monkeypatch.setattr(Path, "read_text", real)
    assert f.read_bytes() == before


def test_an_undecodable_file_is_not_overwritten_by_a_setting_change(tmp_path):
    f = _settings_file(tmp_path)
    f.write_bytes(b"\xff\xfe{ not json")
    before = f.read_bytes()
    with pytest.raises(Exception):
        tool_settings.set_path("topfd", "/x/topfd")
    assert f.read_bytes() == before


@pytest.mark.parametrize("content", [b"{broken", b"[]", b"", b'{"disabled": 7, "paths": 3}',
                                     b'{"disabled": [["x"]]}'])
def test_a_damaged_settings_file_only_resets_what_it_damaged(tmp_path, content):
    _settings_file(tmp_path).write_bytes(content)
    assert tool_settings.read_disabled() == frozenset() or content.startswith(b'{"disabled": [[')
    view = registry.view(None)                                   # used to raise
    assert "topfd" in view.tools
    assert tool_status.status(TOOL_SPECS["topfd"], _slim({"topfd"})).state == "ok"
    assert tool_settings.problem() is not None                   # and says so


def test_a_good_settings_file_has_no_problem(tmp_path):
    assert tool_settings.problem() is None
    tool_settings.set_enabled("msbooster", False)
    assert tool_settings.problem() is None


# ── 7. a customer's jar / dll goes through its own launcher ──────────────

def test_a_customers_jar_uses_the_bundled_java_when_the_machine_has_none(tmp_path):
    jre = tmp_path / "jre" / "bin"
    jre.mkdir(parents=True)
    (jre / "java").write_text("#!/bin/sh\nexit 0\n")
    (jre / "java").chmod(0o755)
    bundled_java = str(jre / "java")                  # not on PATH: the machine has no `java`
    svc = ToolService(ToolServiceConfig(
        binaries={"crystalc": ToolBinaryConfig(binary=THERE, launcher=bundled_java)},
        bundled_tools=frozenset({"crystalc"})))
    tool_settings.set_license("msfragger-closed", True)
    jar = _program(tmp_path, "msfragger/MSFragger-4.4.jar")
    real, why = tool_supply.validate_path(
        TOOL_SPECS["msfragger-closed"], jar, svc.config.binaries.get("msfragger-closed"),
        runtimes=svc._runtimes())
    assert why is None, why
    tool_settings.set_path("msfragger-closed", real)
    sup = svc.supply(TOOL_SPECS["msfragger-closed"])
    assert (sup.state, sup.binary, sup.launcher) == ("configured", real, bundled_java), sup
    assert svc.locate(TOOL_SPECS["msfragger-closed"]) == (real, bundled_java)


def test_a_customers_dll_is_started_by_dotnet_never_run_directly(tmp_path):
    _runtime(tmp_path, "dotnet", 'echo "Microsoft.NETCore.App 8.0.4 [x]"')
    dll = _program(tmp_path, "maxquant/MaxQuantCmd.dll")
    svc = _slim()
    tool_settings.set_path("maxquant", dll)
    sup = svc.supply(TOOL_SPECS["maxquant"])
    assert sup.state == "configured", sup
    assert sup.launcher and os.path.basename(sup.launcher) == "dotnet", sup
    assert svc.locate(TOOL_SPECS["maxquant"])[1] == sup.launcher


def test_the_bundled_dotnet_is_looked_for_before_the_path_and_must_be_eight(tmp_path):
    root = tmp_path / "dotnet8"
    (root / "shared" / "Microsoft.NETCore.App" / "8.0.1").mkdir(parents=True)
    bundled = root / "dotnet"
    bundled.write_text("#!/bin/sh\nexit 0\n")
    bundled.chmod(0o755)
    _runtime(tmp_path, "dotnet", 'echo "Microsoft.NETCore.App 6.0.1 [x]"')
    dll = _program(tmp_path, "maxquant/MaxQuantCmd.dll")
    svc = ToolService(ToolServiceConfig(bundled_tools=frozenset(), runtimes={"dotnet": str(bundled)}))
    tool_settings.set_path("maxquant", dll)
    sup = svc.supply(TOOL_SPECS["maxquant"])
    assert (sup.state, sup.launcher) == ("configured", str(bundled)), sup
    # a bundled .NET 6 alone does not satisfy .NET 8, and the PATH one is 6 as well
    six = tmp_path / "dotnet6"
    (six / "shared" / "Microsoft.NETCore.App" / "6.0.1").mkdir(parents=True)
    (six / "dotnet").write_text("#!/bin/sh\nexit 0\n")
    (six / "dotnet").chmod(0o755)
    svc6 = ToolService(ToolServiceConfig(bundled_tools=frozenset(), runtimes={"dotnet": str(six / "dotnet")}))
    tool_supply.runtime_facts(refresh=True)
    sup6 = svc6.supply(TOOL_SPECS["maxquant"])
    assert sup6.state == "broken" and ".NET" in sup6.reason, sup6


# ── 8. one way of choosing a source, one way of checking it ──────────────

def test_a_declared_program_that_is_gone_falls_back_to_the_detected_one(tmp_path):
    prog = _program(tmp_path, "toppic/toppic")
    svc = ToolService(ToolServiceConfig(
        binaries={"toppic": ToolBinaryConfig(binary="/nonexistent/toppic", launcher="")},
        bundled_tools=frozenset({"toppic"})))
    _detect(tmp_path)
    sup = svc.supply(TOOL_SPECS["toppic"])
    assert (sup.state, sup.binary) == ("installed", prog), sup


def test_only_supported_versions_in_the_config_does_not_make_a_tool_bundled(tmp_path, monkeypatch):
    toml = tmp_path / "tool_service.toml"
    toml.write_text('[tools.toppic]\nsupported_versions = [">=1.0"]\n')
    bj = tmp_path / "bundle.json"
    bj.write_text(json.dumps({"bundle_version": "1"}))           # an old manifest: no `tools`
    monkeypatch.setenv(tool_supply.ENV_BUNDLE_JSON, str(bj))
    svc = ToolService.from_config_file(toml)
    assert svc.config.binaries["toppic"].supported_versions == (">=1.0",)
    _detect(tmp_path)
    sup = svc.supply(TOOL_SPECS["toppic"])
    assert sup.state in ("missing", "unverified") and sup.state != "bundled", sup


def test_a_bundled_program_outside_the_supported_versions_is_broken(tmp_path):
    jar = _program(tmp_path, "msfragger/MSFragger-4.4.jar")
    svc = ToolService(ToolServiceConfig(
        binaries={"msfragger-closed": ToolBinaryConfig(
            binary=jar, launcher="", supported_versions=(">=5.0",))},
        bundled_tools=frozenset({"msfragger-closed"})))
    tool_supply.program_version(jar)          # what the background detection has read by now
    st = _st(svc, "msfragger-closed")
    assert st.state == "broken" and "版本 4.4" in st.reason, st


def _pe_with_version(major: int) -> bytes:
    return (b"MZ" + tool_discovery._VS_KEY + b"\0\0" + tool_discovery._VS_SIGNATURE
            + struct.pack("<I", 0x10000) + struct.pack("<II", major << 16, 0))


# ── 11. the thirteen known programs, by DEC-069 ──────────────────────────

BOUND = {
    "crystalc": ["crystalc"],
    "dia-umpire": ["diaumpire"],
    "diann": ["diann"],
    "diatracer": ["diatracer"],
    "easypqp": ["easypqp"],
    "informed-proteomics": ["mspathfindert", "pbfgen", "promex"],
    "ionquant": ["ionquant"],
    "maxquant": ["maxquant"],
    "msbooster": ["msbooster"],
    "msconvert": ["msconvert"],
    "msfragger": ["msfragger-closed"],
    "opair": ["opair"],
    "openms": ["decoy-database", "flashdeconv"],
    "percolator": ["percolator"],
    "percolator-to-pepxml": ["percolator-to-pepxml"],
    "philosopher": ["philosopher-database", "peptideprophet", "iprophet", "proteinprophet",
                    "philosopher-report", "freequant", "labelquant", "abacus"],
    "ptmprophet": ["ptmprophet"],
    "ptmshepherd": ["ptmshepherd"],
    "sage": ["sage"],
    "tmtintegrator": ["tmtintegrator"],
    "toppic-suite": ["topfd", "toppic"],
}
DETECT_ONLY = ("comet", "msgfplus", "skyline", "mzmine")


def _fake_runtimes(tmp_path):
    _runtime(tmp_path, "java")
    _runtime(tmp_path, "dotnet", 'echo "Microsoft.NETCore.App 8.0.1 [x]\nMicrosoft.NETCore.App 6.0.1 [x]"')
    for licensed in tool_supply.LICENSED:
        tool_settings.set_license(licensed, True)


@pytest.mark.parametrize("known", sorted(BOUND))
def test_a_known_program_with_a_tool_definition_binds_to_every_such_tool(known, tmp_path):
    expected_by_tool: dict[str, str] = {}
    for name in BOUND[known]:
        globs = tool_supply._filenames(TOOL_SPECS[name], known)
        expected_by_tool[name] = _program(tmp_path, f"{known}/{globs[0].replace('*', '4.4')}")
    _fake_runtimes(tmp_path)
    _detect(tmp_path)
    for name in BOUND[known]:
        sup = tool_supply.resolve(TOOL_SPECS[name], None, bundled_tools=frozenset())
        assert (sup.state, sup.binary) == ("installed", expected_by_tool[name]), (known, name, sup)


def test_fragpipe_binds_the_programs_in_its_install_directory(tmp_path):
    fp = tmp_path / "far" / "away" / "FragPipe-22"
    for rel in ("bin/fragpipe.bat", "tools/MSFragger-4.4/MSFragger-4.4.jar",
                "tools/IonQuant-1.11.20/IonQuant-1.11.20.jar",
                "tools/Philosopher/philosopher.exe"):
        p = fp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/bin/sh\nexit 0\n")
        p.chmod(0o755)
    _fake_runtimes(tmp_path)
    tool_settings.set_license("ionquant", True)
    tool_supply.detect(source=FakeSource(path=[str(fp / "bin")]))
    for name, want in (("msfragger-closed", "MSFragger-4.4.jar"), ("ionquant", "IonQuant-1.11.20.jar"),
                       ("philosopher-database", "philosopher.exe")):
        sup = tool_supply.resolve(TOOL_SPECS[name], None, bundled_tools=frozenset())
        assert sup.state == "installed" and sup.binary.endswith(want), (name, sup)


def test_openms_binds_the_registered_tools_in_its_install_directory(tmp_path):
    om = tmp_path / "far" / "OpenMS-3.5"
    for rel in ("bin/FileInfo.exe", "bin/FLASHDeconv.exe", "bin/DecoyDatabase.exe"):
        p = om / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/bin/sh\nexit 0\n")
        p.chmod(0o755)
    tool_supply.detect(source=FakeSource(path=[str(om / "bin")]))
    for name, want in (("flashdeconv", "FLASHDeconv.exe"), ("decoy-database", "DecoyDatabase.exe")):
        sup = tool_supply.resolve(TOOL_SPECS[name], None, bundled_tools=frozenset())
        assert sup.state == "installed" and sup.binary.endswith(want), (name, sup)


@pytest.mark.parametrize("known", DETECT_ONLY)
def test_a_known_program_with_no_tool_definition_is_detect_only_and_says_why(known, tmp_path):
    kt = tool_discovery.program(known)
    assert kt is not None
    prog = _program(tmp_path, f"{known}/{kt.files[0].replace('*', '4.4')}")
    _detect(tmp_path)
    rows = {r["tool"]: r for r in tool_supply.summary()["detect_only"]}
    assert rows[known]["path"] == prog
    assert "没有对应的工具定义" in rows[known]["reason"]
    assert tool_supply.bound_tools(known) == [], known


def test_every_known_program_is_accounted_for():
    ids = {k.id for k in tool_discovery.known_probes()}
    assert ids == set(BOUND) | set(DETECT_ONLY) | {"fragpipe"}
    for known in ids:
        bound = tool_supply.bound_tools(known)
        if known in DETECT_ONLY:
            assert bound == [], known
        else:
            assert bound, f"{known} binds nothing: say why it is detect-only"
            assert all(n in TOOL_SPECS for n in bound), (known, bound)


# ── the agent's block, strictly bounded ──────────────────────────────────

def test_the_block_never_exceeds_its_limit_even_with_long_reasons(monkeypatch):
    svc = _slim()
    long_reason = "很长的原因" * 80
    monkeypatch.setattr(tool_status, "cached_status", lambda spec, service: tool_status.ToolStatus(
        spec.name, "broken", False, True, long_reason, "broken"))
    block = tool_status.build_unavailable_block(registry.view(None), svc)
    assert 0 < len(block) <= tool_status.UNAVAILABLE_BLOCK_CHARS, len(block)
    assert "另有" in block


# ── the path a user types ────────────────────────────────────────────────

def test_a_link_called_like_the_tool_that_leads_elsewhere_is_refused(tmp_path):
    other = _program(tmp_path, "x/notepad")
    link = tmp_path / "apps" / "topfd"
    link.symlink_to(other)
    real, why = tool_supply.validate_path(TOOL_SPECS["topfd"], str(link))
    assert real is None and "不像是" in why, (real, why)


def test_a_tool_with_no_known_program_takes_only_the_file_its_definition_names(tmp_path):
    spec = dataclasses.replace(
        TOOL_SPECS["easypqp"], name="custom-unprobed", default_binary="custom-unprobed", pack=None,
    )
    right = _program(tmp_path, "ep/custom-unprobed")
    wrong = _program(tmp_path, "ep/notepad")
    assert tool_supply.known_id("custom-unprobed") is None
    assert tool_supply.validate_path(spec, wrong)[0] is None
    assert tool_supply.validate_path(spec, right)[0] == os.path.realpath(right)


def test_pointing_at_a_program_and_clearing_it_show_at_once(tmp_path):
    svc = _slim()
    spec = TOOL_SPECS["topfd"]
    _detect(tmp_path)
    assert tool_status.cached_status(spec, svc).state == "missing"
    exe = _program(tmp_path, "odd/topfd")
    tool_settings.set_path("topfd", exe)
    assert tool_status.cached_status(spec, svc).state == "ok"
    tool_settings.set_path("topfd", None)
    assert tool_status.cached_status(spec, svc).state == "missing"
    tool_settings.set_path("topfd", exe)
    assert tool_status.cached_status(spec, svc).state == "ok"
    Path(exe).unlink()                                    # the program itself goes away
    assert tool_status.cached_status(spec, svc).state == "missing"
