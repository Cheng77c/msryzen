"""Tests for probe-driven tool discovery, packs/_detect, schema tightening, and sandboxed link verification."""
from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import tool_discovery, tool_settings, tool_status, tool_supply, toolsandbox, trust
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.specs import TOOL_SPECS

REPO = Path(__file__).resolve().parents[2]
DETECT_DIR = REPO / "packs" / "_detect"

# Snapshot of KNOWN_TOOLS / COMPANION_PROGRAMS / COMPANIONS from f9a44b9eb~8 (pre-MOVE)
# used for the equivalence test against probe-driven discovery.
_LEGACY_KNOWN_TOOLS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ("maxquant", "MaxQuant", ("MaxQuantCmd.exe", "MaxQuantCmd.dll", "MaxQuant.exe"), r"maxquant"),
    ("fragpipe", "FragPipe", ("fragpipe.exe", "fragpipe.bat", "fragpipe"), r"fragpipe"),
    ("msfragger", "MSFragger", ("MSFragger*.jar",), r"msfragger"),
    ("diann", "DIA-NN", ("DiaNN.exe", "diann.exe", "diann-linux", "diann", "diann-[0-9]*"), r"dia-?nn"),
    ("msconvert", "ProteoWizard msconvert", ("msconvert.exe", "msconvert"), r"proteowizard"),
    ("toppic", "TopPIC", ("toppic.exe", "toppic"), r"toppic"),
    ("topfd", "TopFD", ("topfd.exe", "topfd"), r"toppic|topfd"),
    ("comet", "Comet", ("comet.exe", "comet.*.exe", "comet"), r"^comet\b"),
    ("msgfplus", "MS-GF+", ("MSGFPlus.jar",), r"ms-?gf\+?"),
    ("skyline", "Skyline", ("SkylineCmd.exe",), r"skyline"),
    (
        "philosopher",
        "Philosopher",
        ("philosopher.exe", "philosopher", "philosopher-v*.exe", "philosopher_v*.exe"),
        r"philosopher",
    ),
    ("mzmine", "MZmine", ("MZmine.exe", "mzmine"), r"mzmine"),
    ("openms", "OpenMS (FileInfo)", ("FileInfo.exe", "FileInfo"), r"openms"),
    ("sage", "Sage", ("sage", "sage.exe"), r"sage"),
    ("percolator", "Percolator", ("percolator", "percolator.exe"), r"percolator"),
)

_LEGACY_COMPANION_PROGRAMS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("ionquant", "IonQuant", ("IonQuant*.jar",)),
    ("crystalc", "Crystal-C", ("original-crystalc*.jar", "crystalc*.jar")),
    ("ptmshepherd", "PTM-Shepherd", ("ptmshepherd*.jar",)),
    ("msbooster", "MSBooster", ("MSBooster*.jar",)),
    ("diatracer", "diaTracer", ("diaTracer*.jar",)),
    ("flashdeconv", "FLASHDeconv", ("FLASHDeconv.exe", "FLASHDeconv")),
    ("decoy-database", "DecoyDatabase", ("DecoyDatabase.exe", "DecoyDatabase")),
)

_LEGACY_COMPANIONS: dict[str, tuple[str, ...]] = {
    "fragpipe": ("msfragger", "ionquant", "philosopher", "crystalc", "ptmshepherd", "msbooster", "diatracer"),
    "openms": ("flashdeconv", "decoy-database"),
}

# Expected legacy-id -> suite-id mapping under decision #24.
_LEGACY_TO_SUITE_ID: dict[str, str] = {
    "toppic": "toppic-suite",
    "topfd": "toppic-suite",
    "flashdeconv": "openms",
    "decoy-database": "openms",
}


class _SyntheticSource:
    def __init__(
        self,
        *,
        common: list[str] | None = None,
        path: list[str] | None = None,
        uninstall: list[dict[str, str]] | None = None,
        app_paths: list[tuple[str, str]] | None = None,
    ) -> None:
        self._common = list(common or [])
        self._path = list(path or [])
        self._uninstall = list(uninstall or [])
        self._app_paths = list(app_paths or [])

    def uninstall_entries(self) -> list[dict[str, str]]:
        return list(self._uninstall)

    def app_paths(self) -> list[tuple[str, str]]:
        return list(self._app_paths)

    def path_dirs(self) -> list[str]:
        return list(self._path)

    def common_dirs(self) -> list[str]:
        return list(self._common)


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    monkeypatch.setenv(trust.ENV_TRUST_DIR, str(tmp_path / "trust"))
    monkeypatch.delenv(tool_supply.ENV_BUNDLE_JSON, raising=False)
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    yield
    tool_supply._reset_for_tests()


def _mk_prog(root: Path, rel: str, body: bytes = b"#!/bin/sh\nexit 0\n") -> str:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    p.chmod(0o755)
    return str(p)


def _legacy_matches(files: tuple[str, ...], name: str) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatchcase(low, g.lower()) for g in files)


def _legacy_add(
    found: dict[str, tuple[str, str, str | None]],
    tid: str,
    fpath: str,
    reg_ver: str | None = None,
) -> None:
    key = os.path.normcase(os.path.realpath(fpath))
    if key in found:
        return
    ver = reg_ver
    if not ver and fpath.lower().endswith((".exe", ".dll")):
        ver = tool_discovery.pe_file_version(fpath)
    if not ver:
        ver = tool_discovery._version_from_name(fpath)
    found[key] = (tid, fpath, ver)


def _legacy_scan_uninstall(
    source: _SyntheticSource, found: dict[str, tuple[str, str, str | None]],
) -> None:
    for entry in source.uninstall_entries():
        name = entry.get("DisplayName", "")
        reg_ver = entry.get("DisplayVersion")
        icon = (entry.get("DisplayIcon") or "").split(",")[0].strip().strip('"')
        loc = entry.get("InstallLocation")
        for tid, _lbl, files, disp in _LEGACY_KNOWN_TOOLS:
            if not re.search(disp, name, re.I):
                continue
            if icon and os.path.isfile(icon) and _legacy_matches(files, os.path.basename(icon)):
                _legacy_add(found, tid, icon, reg_ver)
            if loc and os.path.isdir(loc):
                _legacy_scan_tree(loc, [(tid, files)], found, reg_ver=reg_ver)


def _legacy_scan_tree(
    root: str,
    specs: list[tuple[str, tuple[str, ...]]],
    found: dict[str, tuple[str, str, str | None]],
    *,
    depth: int = 3,
    reg_ver: str | None = None,
) -> None:
    for f in tool_discovery._walk(root, depth=depth):
        base = os.path.basename(f)
        for tid, files in specs:
            if _legacy_matches(files, base):
                _legacy_add(found, tid, f, reg_ver)


def _legacy_match_one(
    name: str,
    full: str,
    specs: list[tuple[str, tuple[str, ...]]],
    found: dict[str, tuple[str, str, str | None]],
) -> None:
    for tid, files in specs:
        if _legacy_matches(files, name):
            _legacy_add(found, tid, full)


def _legacy_scan_path_dirs(
    path_dirs: list[str],
    specs: list[tuple[str, tuple[str, ...]]],
    found: dict[str, tuple[str, str, str | None]],
) -> None:
    for d in path_dirs:
        for n in os.listdir(d):
            full = os.path.join(d, n)
            if os.path.isfile(full):
                _legacy_match_one(n, full, specs, found)


def _legacy_discover(source: _SyntheticSource) -> list[tuple[str, str, str | None]]:
    """Reference implementation of pre-MOVE KNOWN_TOOLS discovery for equivalence testing."""
    by_id = {t[0]: t[2] for t in _LEGACY_KNOWN_TOOLS}
    by_id.update({cid: cfiles for cid, _clabel, cfiles in _LEGACY_COMPANION_PROGRAMS})
    known_pairs = [(tid, files) for tid, _lbl, files, _disp in _LEGACY_KNOWN_TOOLS]
    found: dict[str, tuple[str, str, str | None]] = {}

    _legacy_scan_uninstall(source, found)
    _legacy_scan_path_dirs(source.path_dirs(), known_pairs, found)
    for root in source.common_dirs():
        if os.path.isdir(root):
            _legacy_scan_tree(root, known_pairs, found)
    for tid, fpath, _ver in list(found.values()):
        cids = _LEGACY_COMPANIONS.get(tid, ())
        if not cids:
            continue
        parent = os.path.dirname(fpath)
        install_root = os.path.dirname(parent) if os.path.basename(parent).lower() == "bin" else parent
        _legacy_scan_tree(install_root, [(cid, by_id[cid]) for cid in cids], found, depth=5)
    return sorted(found.values(), key=lambda r: (_LEGACY_TO_SUITE_ID.get(r[0], r[0]), r[1]))


# ── 1. Hardcoded lists removed & packs/_detect schema ──────────────────────

def test_known_tools_and_companion_programs_are_removed() -> None:
    assert not hasattr(tool_discovery, "KNOWN_TOOLS")
    assert not hasattr(tool_discovery, "COMPANION_PROGRAMS")
    assert not hasattr(tool_discovery, "COMPANIONS")


def test_detect_files_exist_validate_and_do_not_enter_tool_registry() -> None:
    expected = {"fragpipe", "comet", "msgfplus", "skyline", "mzmine"}
    found_files = {p.stem: p for p in DETECT_DIR.glob("*.yml")}
    assert expected.issubset(found_files)
    for name, path in found_files.items():
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert pack_schema.detect_problems(data) == [], (name, data)
        assert data["id"] == name
        assert name not in TOOL_SPECS


@pytest.mark.parametrize(
    "bad_file",
    ["../evil", "sub/bin", r"sub\bin", "/abs/bin", "a..b", ".", "..", "", "bin\x00x"],
)
def test_probe_schema_rejects_path_separators_and_dotdot_in_files(bad_file: str) -> None:
    probe = {"files": [bad_file]}
    assert pack_schema.probe_problems(probe), bad_file
    suite = {
        "pack_schema": 1,
        "id": "demo",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}},
        "probe": probe,
    }
    assert pack_schema.suite_problems(suite), bad_file
    detect = {"pack_schema": 1, "id": "demo", "label": "Demo", "probe": probe}
    assert pack_schema.detect_problems(detect), bad_file


@pytest.mark.parametrize(
    "bad_version",
    [
        {"cmd": ["/bin/sh", "-c", "id"], "regex": r"(\d+)"},
        {"cmd": ["../evil", "--version"], "regex": r"(\d+)"},
        {"cmd": ["sh", "-c", "id"], "regex": r"(\d+)"},
        {"cmd": ["demo", "--version"], "regex": "[unclosed"},
        {"cmd": ["demo", "--version"]},
    ],
)
def test_probe_schema_rejects_unsafe_version_cmd_and_invalid_regex(bad_version: dict[str, Any]) -> None:
    probe = {"files": ["demo", "demo.exe"], "version": bad_version}
    assert pack_schema.probe_problems(probe), bad_version


# ── 2. Read-only discovery, Windows uninstall names, conflicts, equivalence ─

def test_discovery_is_strictly_read_only_and_never_marks_version_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("discovery must never spawn a subprocess")

    for attr in ("Popen", "run", "call", "check_output"):
        monkeypatch.setattr(subprocess, attr, boom)

    apps = tmp_path / "apps"
    _mk_prog(apps, "toppic/toppic")
    _mk_prog(apps, "sage/sage")
    _mk_prog(apps, "perc/percolator")
    found = tool_discovery.discover(_SyntheticSource(common=[str(apps)]))
    by_tool = {c.tool for c in found}
    assert {"toppic-suite", "sage", "percolator"}.issubset(by_tool)
    for c in found:
        d = c.as_dict(trust.UNCONFIRMED)
        assert "version_verified" not in d
        assert d["version_source"] != "probe_cmd"


def test_discovery_matches_windows_uninstall_names_including_toppic_suite_and_sage(tmp_path: Path) -> None:
    toppic_dir = tmp_path / "TopPIC"
    sage_dir = tmp_path / "Sage"
    topfd_exe = _mk_prog(toppic_dir, "topfd.exe")
    sage_exe = _mk_prog(sage_dir, "sage.exe")
    src = _SyntheticSource(
        uninstall=[
            {"DisplayName": "TopFD 1.8.1", "InstallLocation": str(toppic_dir), "DisplayVersion": "1.8.1"},
            {"DisplayName": "Sage Search Engine", "DisplayIcon": sage_exe, "DisplayVersion": "0.14.7"},
        ],
    )
    found = tool_discovery.discover(src)
    pairs = {(c.tool, c.path, c.version, c.found_by) for c in found}
    assert ("toppic-suite", topfd_exe, "1.8.1", "registry") in pairs
    assert ("sage", sage_exe, "0.14.7", "registry") in pairs


def test_discovery_conflict_uses_deterministic_priority_and_reports_conflict(tmp_path: Path) -> None:
    apps = tmp_path / "apps"
    exe = _mk_prog(apps, "shared-bin")
    probes = (
        tool_discovery.ProbeSpec("alpha", "Alpha", ("shared-bin",), origin="builtin"),
        tool_discovery.ProbeSpec("beta", "Beta", ("shared-bin",), origin="user"),
    )
    res = tool_discovery.discover(_SyntheticSource(common=[str(apps)]), tools=probes)
    assert [(c.tool, c.path) for c in res] == [("alpha", exe)]
    assert len(res.conflicts) == 1
    conflict = res.conflicts[0]
    assert conflict["winner"] == "alpha"
    assert conflict["candidates"] == ["alpha", "beta"]
    assert os.path.samefile(conflict["path"], exe)


def test_equivalence_with_pre_move_known_tools_on_synthetic_install_tree(tmp_path: Path) -> None:
    common = tmp_path / "opt"
    fp_bin = tmp_path / "far" / "FragPipe-22" / "bin"
    fp_root = fp_bin.parent
    om_bin = tmp_path / "far" / "OpenMS-3.5" / "bin"
    reg_dir = tmp_path / "reg" / "TopPIC-1.8"

    # Synthetic install tree covering every legacy KNOWN_TOOLS & COMPANION_PROGRAMS entry.
    _mk_prog(common, "maxquant/MaxQuantCmd.dll")
    _mk_prog(common, "diann/diann-1.8.1.8")
    _mk_prog(common, "pwiz/msconvert.exe")
    _mk_prog(common, "toppic/toppic")
    _mk_prog(common, "comet/comet.2024.exe")
    _mk_prog(common, "msgf/MSGFPlus.jar")
    _mk_prog(common, "skyline/SkylineCmd.exe")
    _mk_prog(common, "mzmine/mzmine")
    _mk_prog(common, "sage/sage")
    _mk_prog(common, "percolator/percolator")
    _mk_prog(fp_bin, "fragpipe.bat")
    _mk_prog(fp_root, "tools/MSFragger-4.4/MSFragger-4.4.jar")
    _mk_prog(fp_root, "tools/IonQuant-1.11.20/IonQuant-1.11.20.jar")
    _mk_prog(fp_root, "tools/Philosopher/philosopher.exe")
    _mk_prog(fp_root, "tools/crystalc/original-crystalc-1.5.10.jar")
    _mk_prog(fp_root, "tools/ptmshepherd/ptmshepherd-3.0.11.jar")
    _mk_prog(fp_root, "tools/msbooster/MSBooster-1.4.14.jar")
    _mk_prog(fp_root, "tools/diatracer/diaTracer-2.2.1.jar")
    _mk_prog(om_bin, "FileInfo.exe")
    _mk_prog(om_bin, "FLASHDeconv.exe")
    _mk_prog(om_bin, "DecoyDatabase.exe")
    _mk_prog(reg_dir, "topfd.exe")

    src = _SyntheticSource(
        common=[str(common)],
        path=[str(fp_bin), str(om_bin)],
        uninstall=[{"DisplayName": "TopPIC Suite", "InstallLocation": str(reg_dir), "DisplayVersion": "1.8.1"}],
    )
    old_rows = [(_LEGACY_TO_SUITE_ID.get(tid, tid), path, ver) for tid, path, ver in _legacy_discover(src)]
    new_rows = [(c.tool, c.path, c.version) for c in tool_discovery.discover(src)]
    assert new_rows == sorted(old_rows, key=lambda r: (r[0], r[1]))


def test_discovery_includes_new_pack_probes_and_registered_user_pack_probe(tmp_path: Path) -> None:
    reg_root = tool_settings.registry_root()
    user_pack = tool_settings.user_packs_dir(reg_root) / "custom-suite" / "1.0.0"
    user_pack.mkdir(parents=True)
    (user_pack / "suite.yml").write_text(
        yaml.safe_dump({
            "pack_schema": 1,
            "id": "custom-suite",
            "version": "1.0.0",
            "pack_rev": 1,
            "license": {"spdx": "MIT", "redistributable": True},
            "platforms": {"linux-64": {"source": "link"}},
            "probe": {"files": ["custom-ms-tool"]},
        }),
        encoding="utf-8",
    )
    apps = tmp_path / "apps"
    easypqp_bin = _mk_prog(apps, "easypqp/easypqp")
    custom_bin = _mk_prog(apps, "custom/custom-ms-tool")

    found = {(c.tool, c.path) for c in tool_discovery.discover(_SyntheticSource(common=[str(apps)]))}
    assert ("easypqp", easypqp_bin) in found
    assert ("custom-suite", custom_bin) in found


# ── 3. Sandboxed probe.version verification on link / validate_path ────────

def _bwrap_probe_baseline_s(exec_root: Path) -> float:
    fast = _mk_prog(exec_root, "_baseline/fast", b"#!/bin/sh\necho 'ok 1.0.0'\n")
    probe = tool_discovery.ProbeSpec(
        id="baseline-demo",
        label="Baseline Demo",
        files=("fast",),
        version=tool_discovery.ProbeVersion(cmd=("fast", "--version"), regex=r"ok (\d+(?:\.\d+)+)"),
        origin="builtin",
    )
    t0 = time.monotonic()
    res = tool_discovery.verify_probe_version(probe, fast, timeout_seconds=30.0)
    assert res.ok is True, res
    return time.monotonic() - t0


def test_link_path_accepts_matching_version_and_reported_as_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    exec_root = tmp_path / "exec_tools"
    exec_root.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(exec_root)]))
    probe_timeout = max(5.0, _bwrap_probe_baseline_s(exec_root) * 5.0)
    sage = _mk_prog(exec_root, "bin/sage", b"#!/bin/sh\necho 'sage 0.14.6'\n")
    res = tool_supply.validate_path_result(TOOL_SPECS["sage"], sage, timeout_seconds=probe_timeout)
    assert res.ok is True, res
    assert res.path == os.path.realpath(sage)
    assert res.reported_version == "0.14.6"
    assert res.version == "0.14.7"

    toppic = _mk_prog(exec_root, "bin/toppic", b"#!/bin/sh\necho 'TopPIC\nVersion: 1.8.1'\n")
    res_tp = tool_supply.validate_path_result(TOOL_SPECS["toppic"], toppic, timeout_seconds=probe_timeout)
    assert res_tp.ok is True, res_tp
    assert res_tp.version == "1.8.1"


def test_link_path_rejects_version_mismatch_and_unreadable_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    exec_root = tmp_path / "exec_tools"
    exec_root.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(exec_root)]))
    probe_timeout = max(5.0, _bwrap_probe_baseline_s(exec_root) * 5.0)
    wrong_sage = _mk_prog(exec_root, "bad/sage", b"#!/bin/sh\necho 'sage 0.9.0'\n")
    res_bad = tool_supply.validate_path_result(TOOL_SPECS["sage"], wrong_sage, timeout_seconds=probe_timeout)
    assert res_bad.ok is False
    assert res_bad.error_code == "VERSION_MISMATCH"
    assert res_bad.path is None

    silent_sage = _mk_prog(exec_root, "silent/sage", b"#!/bin/sh\nexit 0\n")
    res_silent = tool_supply.validate_path_result(TOOL_SPECS["sage"], silent_sage, timeout_seconds=probe_timeout)
    assert res_silent.ok is False
    assert res_silent.error_code == "PROBE_VERSION_UNREADABLE"
    assert res_silent.path is None


def test_link_path_rejects_version_command_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    exec_root = tmp_path / "exec_tools"
    exec_root.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(exec_root)]))
    slow_sage = _mk_prog(exec_root, "slow/sage", b"#!/bin/sh\nsleep 10\n")
    res = tool_supply.validate_path_result(TOOL_SPECS["sage"], slow_sage, timeout_seconds=0.3)
    assert res.ok is False
    assert res.error_code == "PROBE_VERSION_TIMEOUT"
    assert res.path is None


def test_link_allows_system_directory_binary_via_runtime_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STUDIO_SANDBOX_EXEC_PREFIXES", raising=False)
    sys_bin = "/usr/bin/env"
    if not os.path.isfile(sys_bin):
        pytest.skip("/usr/bin/env unavailable")
    probe = tool_discovery.ProbeSpec(
        id="sys-demo",
        label="Sys Demo",
        files=("env",),
        version=tool_discovery.ProbeVersion(cmd=("env", "--version"), regex=r"(\d+(?:\.\d+)+)"),
        origin="builtin",
    )
    res = tool_discovery.verify_probe_version(probe, sys_bin)
    assert res.ok is True, res
    assert res.version and re.match(r"^\d+(?:\.\d+)+$", res.version)


def test_link_rejects_binary_in_location_refused_by_runtime_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not (toolsandbox.available() and not toolsandbox.disabled()):
        pytest.skip("bubblewrap unavailable")
    monkeypatch.delenv("STUDIO_SANDBOX_EXEC_PREFIXES", raising=False)
    untrusted_sage = _mk_prog(tmp_path, "untrusted/sage", b"#!/bin/sh\necho 'sage 0.14.6'\n")
    res = tool_supply.validate_path_result(TOOL_SPECS["sage"], untrusted_sage)
    assert res.ok is False
    assert res.error_code == "TOOL_LOCATION_REFUSED"
    assert res.path is None


def test_link_rejects_secondary_tool_when_suite_version_binary_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    exec_root = tmp_path / "exec_tools"
    exec_root.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(exec_root)]))
    standalone_topfd = _mk_prog(exec_root, "suite/topfd", b"#!/bin/sh\nexit 0\n")
    res_missing = tool_supply.validate_path_result(TOOL_SPECS["topfd"], standalone_topfd)
    assert res_missing.ok is False
    assert res_missing.error_code == "PROBE_VERSION_UNREADABLE"
    assert res_missing.path is None

    _mk_prog(exec_root, "suite/toppic", b"#!/bin/sh\necho 'TopPIC\nVersion: 1.8.1'\n")
    res_ok = tool_supply.validate_path_result(TOOL_SPECS["topfd"], standalone_topfd)
    assert res_ok.ok is True, res_ok
    assert res_ok.version == "1.8.1"


@pytest.mark.parametrize("bad_regex", [r"(a+)+$", r"([a-z]+)*$", r"(a+){2,}$", r"(foo)\1"])
def test_probe_schema_rejects_catastrophic_backtracking_and_backref_regexes(bad_regex: str) -> None:
    assert pack_schema.probe_problems({"files": ["demo"], "uninstall_names": [bad_regex]})
    assert pack_schema.probe_problems({
        "files": ["demo"],
        "version": {"cmd": ["demo", "--version"], "regex": bad_regex},
    })


def _uninstall_check_limit_s(inproc_s: float) -> float:
    return min(5.0, max(1.5, inproc_s * 10.0 + 1.0))


def _version_probe_limits(base_s: float) -> tuple[float, float]:
    return min(30.0, max(5.0, base_s * 4.0 + 2.0)), min(20.0, max(2.0, base_s * 3.0 + 1.5))


def test_regex_timeout_bounds_decouple_uninstall_and_cap_bwrap_scaling() -> None:
    assert _uninstall_check_limit_s(0.01) <= 5.0
    assert _uninstall_check_limit_s(30.0) <= 5.0
    cmd_t, wall_t = _version_probe_limits(30.0)
    assert cmd_t <= 30.0
    assert wall_t <= 20.0


def test_probe_regex_matching_times_out_safely_on_backtracking_pattern(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    exec_root = tmp_path / "exec_tools"
    exec_root.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(exec_root)]))
    base_s = _bwrap_probe_baseline_s(exec_root)
    evil = r"(a|aa)+$"
    payload = "a" * 45 + "!"

    benign_probe = tool_discovery.ProbeSpec(
        id="inproc-base", label="Inproc Base", files=("demo",), uninstall_names=(r"demo (\d+)",), origin="builtin",
    )
    t_in = time.monotonic()
    assert tool_discovery._matches_uninstall(benign_probe, payload) is False
    inproc_s = time.monotonic() - t_in

    t0 = time.monotonic()
    probe = tool_discovery.ProbeSpec(
        id="redos-demo",
        label="ReDoS Demo",
        files=("demo",),
        uninstall_names=(evil,),
        version=tool_discovery.ProbeVersion(cmd=("demo", "--version"), regex=evil),
        origin="builtin",
    )
    assert tool_discovery._matches_uninstall(probe, payload) is False
    assert time.monotonic() - t0 < _uninstall_check_limit_s(inproc_s)

    demo = _mk_prog(exec_root, "r/demo", f"#!/bin/sh\necho '{payload}'\n".encode())
    cmd_timeout, wall_limit = _version_probe_limits(base_s)
    t1 = time.monotonic()
    res = tool_discovery.verify_probe_version(probe, demo, timeout_seconds=cmd_timeout)
    assert time.monotonic() - t1 < wall_limit
    assert res.ok is False
    assert res.error_code == "PROBE_VERSION_TIMEOUT"
    assert "正则" in res.message


def test_user_pack_probe_version_refuses_when_sandbox_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(toolsandbox, "available", lambda: False)
    user_bin = _mk_prog(tmp_path, "u/mybin", b"#!/bin/sh\necho 'mybin 1.0.0'\n")
    probe = tool_discovery.ProbeSpec(
        id="user-suite",
        label="User Suite",
        files=("mybin",),
        version=tool_discovery.ProbeVersion(cmd=("mybin", "--version"), regex=r"mybin (\d+(?:\.\d+)+)"),
        origin="user",
        expected_version="1.0.0",
    )
    res = tool_supply.verify_probe_version(probe, user_bin)
    assert res.ok is False
    assert res.error_code == "PROBE_SANDBOX_UNAVAILABLE"


def test_exec_version_argv_waits_for_starved_reader_thread_after_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = threading.Event()

    class _SlowJoinThread(threading.Thread):
        def run(self) -> None:
            gate.wait(timeout=2.0)
            super().run()

        def join(self, timeout: float | None = None) -> None:
            if timeout is not None and timeout > 2.0:
                gate.set()
                super().join(timeout)

    monkeypatch.setattr(tool_discovery.threading, "Thread", _SlowJoinThread)
    try:
        timed_out, raw_out, err = tool_discovery._exec_version_argv(
            ["/bin/sh", "-c", "echo ok-123"], cwd=tmp_path, timeout_s=5.0,
        )
    finally:
        gate.set()
    assert err is None
    assert timed_out is False
    assert b"ok-123" in raw_out


def test_exec_version_argv_shares_join_deadline_across_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [100.0]
    seen_timeouts: list[float | None] = []

    class _FakeProc:
        pid = 999999
        stdout = stderr = None

        def wait(self, timeout: float | None = None) -> int:
            raise subprocess.TimeoutExpired(["demo"], timeout or 0.1)

        def kill(self) -> None:
            pass

    class _RecordingThread:
        def __init__(self, target=None, args=(), daemon=False) -> None:
            pass

        def start(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            seen_timeouts.append(timeout)
            if timeout is not None:
                clock[0] += timeout

    monkeypatch.setattr(tool_discovery.subprocess, "Popen", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr(tool_discovery, "_kill_proc_tree", lambda proc: None)
    monkeypatch.setattr(tool_discovery.threading, "Thread", _RecordingThread)
    monkeypatch.setattr(tool_discovery.time, "monotonic", lambda: clock[0])
    tool_discovery._exec_version_argv(["demo"], cwd=tmp_path, timeout_s=0.1)
    assert len(seen_timeouts) == 2
    assert sum(t or 0.0 for t in seen_timeouts) <= 2.01
