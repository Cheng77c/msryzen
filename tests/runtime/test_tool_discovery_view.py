"""Unit tests for discovery status, SHA-256 caching, host satisfaction, and scenario diff."""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.launcher.manifest import (
    ArchiveSpec,
    ModuleSpec,
    RestrictedToolSpec,
    ToolRecord,
)
from topdown_agent.runtime import tool_discovery_view as dv
from topdown_agent.service import tool_supply


def _mod(
    name: str,
    *,
    size: int = 1000,
    depends: tuple[str, ...] = (),
    tools: tuple[str, ...] = (),
) -> ModuleSpec:
    return ModuleSpec(
        name=name,
        version="1.0.0",
        digest="a" * 12,
        depends=depends,
        default=False,
        payload=ArchiveSpec(file=f"{name}.tar.gz", size=size, sha256="b" * 64),
        vendor_licenses=(),
        tools=tuple(ToolRecord(name=t, version="1.0.0", license="MIT") for t in tools),
    )


def _restricted(name: str, sha: str) -> RestrictedToolSpec:
    return RestrictedToolSpec(
        name=name,
        version="4.4",
        acquire="import",
        accepted_sha256=(sha,),
        requires=("java21",),
        license_url="https://example.org/license",
        official_url="https://example.org/",
    )


def test_discovery_status_transitions_idle_scanning_ready() -> None:
    tool_supply._reset_for_tests()
    assert tool_supply.discovery_status() == "idle"

    entered = threading.Event()
    release = threading.Event()

    class _SlowSource:
        def uninstall_entries(self) -> tuple[Any, ...]:
            entered.set()
            release.wait(timeout=5.0)
            return ()

        def app_paths(self) -> tuple[Any, ...]:
            return ()

        def path_dirs(self) -> list[str]:
            return []

        def common_dirs(self) -> list[str]:
            return []

    status = tool_supply.trigger_detect(source=_SlowSource())
    assert status == "scanning"
    assert entered.wait(timeout=3.0)
    assert tool_supply.discovery_status() == "scanning"

    # Idempotent trigger while scanning does not break state.
    assert tool_supply.trigger_detect(source=_SlowSource(), if_idle=True) == "scanning"

    release.set()
    tool_supply.flush_detect(timeout=5.0)
    deadline = time.monotonic() + 3.0
    while tool_supply.discovery_status() != "ready" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert tool_supply.discovery_status() == "ready"
    tool_supply._reset_for_tests()


def test_cached_sha256_hashes_once_per_unchanged_file_and_rehashes_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dv.reset_discovery_caches()
    sample = tmp_path / "MSFragger-4.4.jar"
    sample.write_bytes(b"first-content")

    calls: list[Path] = []
    real_hash = dv._hash_regular_nofollow

    def _counting_sha(path: Path, expected: tuple[int, int, int, int]) -> str | None:
        calls.append(path)
        return real_hash(path, expected)

    monkeypatch.setattr(dv, "_hash_regular_nofollow", _counting_sha)

    h1 = dv.cached_sha256(sample)
    h2 = dv.cached_sha256(sample)
    assert h1 == hashlib.sha256(b"first-content").hexdigest()
    assert h2 == h1
    assert len(calls) == 1

    # Changing content invalidates the (path, mtime_ns, size) cache entry.
    sample.write_bytes(b"second-content-longer")
    h3 = dv.cached_sha256(sample)
    assert h3 == hashlib.sha256(b"second-content-longer").hexdigest()
    assert len(calls) == 2


def test_module_host_satisfaction_and_scenario_diff_split_modules() -> None:
    modules = {
        "wine": _mod("wine", size=500),
        "toppic": _mod("toppic", size=100, tools=("topfd", "toppic")),
        "raw-converter": _mod("raw-converter", size=200, depends=("wine",), tools=("msconvert",)),
        "openms": _mod("openms", size=300, tools=("flashdeconv", "decoy-database")),
        "informed-proteomics": _mod("informed-proteomics", size=400, depends=("wine",), tools=("pbfgen", "promex")),
        "sage": _mod("sage", size=50, tools=("sage",)),
        "fragpipe-open": _mod("fragpipe-open", size=150, tools=("philosopher", "percolator")),
        "java21": _mod("java21", size=600),
        "dotnet8": _mod("dotnet8", size=700),
        "stats-r": _mod("stats-r", size=800),
    }
    restricted = {
        "msfragger": _restricted("msfragger", "c" * 64),
        "ionquant": _restricted("ionquant", "d" * 64),
        "diatracer": _restricted("diatracer", "e" * 64),
    }

    # Host has system java21, wine, and both topfd + toppic.
    host_ready = frozenset({"java21", "wine", "topfd", "toppic"})
    all_ready = host_ready | frozenset({"sage"})  # sage installed as module

    sat_toppic, found_toppic, miss_toppic = dv.module_host_satisfaction(modules["toppic"], host_ready)
    assert sat_toppic is True
    assert found_toppic == ["topfd", "toppic"]
    assert miss_toppic == []

    sat_java, found_java, miss_java = dv.module_host_satisfaction(modules["java21"], host_ready)
    assert sat_java is True
    assert found_java == ["java21"]
    assert miss_java == []

    sat_fp, found_fp, miss_fp = dv.module_host_satisfaction(modules["fragpipe-open"], host_ready)
    assert sat_fp is False
    assert found_fp == []
    assert miss_fp == ["philosopher", "percolator"]

    module_states: dict[str, tuple[bool, bool]] = {}
    for name, spec in modules.items():
        sat, _, _ = dv.module_host_satisfaction(spec, host_ready)
        module_states[name] = (name == "sage", sat)

    scenarios = (
        dv.ScenarioSpec(
            id="topdown-default",
            required_tools=("topfd", "toppic", "msconvert", "flashdeconv"),
            candidate_modules=("toppic", "raw-converter", "openms", "informed-proteomics", "wine", "topdown"),
            restricted=(),
        ),
        dv.ScenarioSpec(
            id="bottomup-fragpipe",
            required_tools=("java21", "philosopher", "percolator", "msfragger", "ionquant", "diatracer"),
            candidate_modules=("java21", "fragpipe-open", "bottomup-open"),
            restricted=("msfragger", "ionquant", "diatracer"),
        ),
    )

    rows = {r["id"]: r for r in dv.build_scenario_rows(scenarios, modules, restricted, module_states, all_ready)}

    td = rows["topdown-default"]
    assert td["modules"] == ["toppic", "raw-converter", "openms", "informed-proteomics", "wine"]
    assert td["satisfied_tools"] == ["topfd", "toppic"]
    assert td["missing_tools"] == ["msconvert", "flashdeconv"]
    # Only modules providing missing tools (raw-converter, openms) need download; informed-proteomics is skipped.
    assert td["missing_modules"] == ["raw-converter", "openms"]
    assert td["estimated_bytes"] == 200 + 300

    fp = rows["bottomup-fragpipe"]
    assert fp["modules"] == ["java21", "fragpipe-open"]
    assert fp["satisfied_tools"] == ["java21"]
    assert fp["missing_tools"] == ["philosopher", "percolator", "msfragger", "ionquant", "diatracer"]
    assert fp["missing_modules"] == ["fragpipe-open"]
    assert fp["estimated_bytes"] == 150


def test_scenario_diff_includes_transitive_missing_dependencies() -> None:
    modules = {
        "wine": _mod("wine", size=500),
        "raw-converter": _mod("raw-converter", size=200, depends=("wine",), tools=("msconvert",)),
    }
    module_states = {"wine": (False, False), "raw-converter": (False, False)}
    scenarios = (
        dv.ScenarioSpec(
            id="custom",
            required_tools=("msconvert",),
            candidate_modules=("raw-converter",),
            restricted=(),
        ),
    )
    rows = dv.build_scenario_rows(scenarios, modules, {}, module_states, frozenset())
    assert rows[0]["missing_modules"] == ["wine", "raw-converter"]
    assert rows[0]["estimated_bytes"] == 700


def test_broken_or_disabled_host_tool_is_not_marked_installed_or_host_satisfied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.launcher.conftest import make_test_paths
    from topdown_agent.service import tool_settings

    dv.reset_discovery_caches()
    tool_supply._reset_for_tests()
    paths = make_test_paths(tmp_path / "xdg")
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))

    apps = tmp_path / "apps"
    apps.mkdir()
    sage_file = apps / "sage"
    sage_file.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    sage_file.chmod(0o644)  # non-executable -> broken

    class _Src:
        def uninstall_entries(self) -> tuple[Any, ...]:
            return ()

        def app_paths(self) -> tuple[Any, ...]:
            return ()

        def path_dirs(self) -> list[str]:
            return []

        def common_dirs(self) -> list[str]:
            return [str(apps)]

    tool_supply.detect(source=_Src(), root=paths.state_dir / "registry")
    bundle_broken = dv.build_discovery_bundle(paths, {}, {}, None)
    assert "sage" not in bundle_broken.host_ready_ids
    assert "sage" not in bundle_broken.all_ready_ids
    assert all(row["tool"] != "sage" for row in bundle_broken.discovery["open_tools"])
    assert dv.module_host_satisfaction(_mod("sage", tools=("sage",)), bundle_broken.host_ready_ids)[0] is False

    # Now make sage executable, but disable it in tool_settings -> still must NOT count as ready.
    sage_file.chmod(0o755)
    tool_settings.set_enabled("sage", False, root=paths.state_dir / "registry")
    tool_supply.detect(source=_Src(), root=paths.state_dir / "registry")
    bundle_disabled = dv.build_discovery_bundle(paths, {}, {}, None)
    assert "sage" not in bundle_disabled.host_ready_ids
    assert "sage" not in bundle_disabled.all_ready_ids
    assert all(row["tool"] != "sage" for row in bundle_disabled.discovery["open_tools"])
    assert dv.module_host_satisfaction(_mod("sage", tools=("sage",)), bundle_disabled.host_ready_ids)[0] is False
    tool_supply._reset_for_tests()


def test_umbrella_launcher_in_snapshot_does_not_leak_restricted_or_absent_companions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.launcher.conftest import make_test_paths

    dv.reset_discovery_caches()
    tool_supply._reset_for_tests()
    paths = make_test_paths(tmp_path / "xdg")
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))

    apps = tmp_path / "apps"
    (apps / "fp" / "bin").mkdir(parents=True)
    (apps / "om" / "bin").mkdir(parents=True)
    for rel in ("fp/bin/fragpipe", "om/bin/FileInfo"):
        exe = apps / rel
        exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        exe.chmod(0o755)

    class _Src:
        def uninstall_entries(self) -> tuple[Any, ...]:
            return ()

        def app_paths(self) -> tuple[Any, ...]:
            return ()

        def path_dirs(self) -> list[str]:
            return []

        def common_dirs(self) -> list[str]:
            return [str(apps)]

    restricted = {
        "msfragger": _restricted("msfragger", "c" * 64),
        "ionquant": _restricted("ionquant", "d" * 64),
        "diatracer": _restricted("diatracer", "e" * 64),
    }
    tool_supply.detect(source=_Src(), root=paths.state_dir / "registry")
    bundle = dv.build_discovery_bundle(paths, restricted, {}, None)
    leaked = {"ionquant", "diatracer", "msfragger", "msfragger-closed", "flashdeconv", "decoy-database"}
    assert leaked.isdisjoint(bundle.all_ready_ids), bundle.all_ready_ids
    assert leaked.isdisjoint(bundle.host_ready_ids), bundle.host_ready_ids
    assert all(row["tool"] not in (leaked | {"fragpipe", "openms"}) for row in bundle.discovery["open_tools"])
    tool_supply._reset_for_tests()


@pytest.mark.parametrize("rt_id", ["java21", "dotnet8", "stats-r", "wine"])
def test_runtime_probe_fails_closed_on_nonzero_exit_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rt_id: str,
) -> None:
    import subprocess

    dv.reset_discovery_caches()
    stub = tmp_path / f"{rt_id}-bin"
    stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)

    def _nonzero(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[str(stub)],
            returncode=127,
            stdout="",
            stderr="error while loading shared libraries: libwine.so.1.0: cannot open\n",
        )

    monkeypatch.setattr(dv.subprocess, "run", _nonzero)
    assert dv._probe_system_runtime(rt_id, str(stub)) == (False, None)

    dv.reset_discovery_caches()

    def _timeout(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=[str(stub)], timeout=2.0)

    monkeypatch.setattr(dv.subprocess, "run", _timeout)
    assert dv._probe_system_runtime(rt_id, str(stub)) == (False, None)


@pytest.mark.parametrize("rt_id", ["java21", "dotnet8", "stats-r", "wine"])
@pytest.mark.parametrize("stdout_text", ["", "unexpected banner without digits\n"])
def test_runtime_probe_fails_closed_on_empty_or_unparseable_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rt_id: str, stdout_text: str,
) -> None:
    import subprocess

    dv.reset_discovery_caches()
    stub = tmp_path / f"{rt_id}-empty"
    stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)

    monkeypatch.setattr(
        dv.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=[str(stub)], returncode=0, stdout=stdout_text, stderr=""),
    )
    assert dv._probe_system_runtime(rt_id, str(stub)) == (False, None)


def test_absent_bundled_binary_is_not_reported_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.launcher.conftest import make_test_paths
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService

    dv.reset_discovery_caches()
    tool_supply._reset_for_tests()
    paths = make_test_paths(tmp_path / "xdg")
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))

    stale_svc = ToolService(
        ToolServiceConfig(
            binaries={"sage": ToolBinaryConfig(binary=str(tmp_path / "missing-sage"), launcher="")},
            bundled_tools=frozenset({"sage"}),
        )
    )
    bundle = dv.build_discovery_bundle(paths, {}, {}, stale_svc)
    assert "sage" not in bundle.all_ready_ids
    assert "sage" not in bundle.host_ready_ids
    assert all(row["tool"] != "sage" for row in bundle.discovery["open_tools"])
    tool_supply._reset_for_tests()


def test_topdown_default_and_dia_scenarios_do_not_pull_unused_modules() -> None:
    from topdown_agent.api.tools_setup import _SCENARIO_DEFS

    modules = {
        "wine": _mod("wine", size=500),
        "toppic": _mod("toppic", size=100, tools=("topfd", "toppic")),
        "raw-converter": _mod("raw-converter", size=200, depends=("wine",), tools=("msconvert",)),
        "openms": _mod("openms", size=300, tools=("flashdeconv", "decoy-database")),
        "informed-proteomics": _mod("informed-proteomics", size=400, depends=("wine",), tools=("pbfgen", "promex")),
        "java21": _mod("java21", size=600),
        "fragpipe-open": _mod("fragpipe-open", size=150, tools=("philosopher-database", "percolator")),
    }
    # Host has topfd, toppic, msconvert, flashdeconv, java21 — NO wine, NO informed-proteomics, NO philosopher.
    host_ready = frozenset({"topfd", "toppic", "msconvert", "flashdeconv", "java21"})
    module_states = {
        name: (False, dv.module_host_satisfaction(spec, host_ready)[0]) for name, spec in modules.items()
    }
    rows = {r["id"]: r for r in dv.build_scenario_rows(_SCENARIO_DEFS, modules, {}, module_states, host_ready)}

    td = rows["topdown-default"]
    assert td["missing_tools"] == []
    assert td["missing_modules"] == []
    assert td["estimated_bytes"] == 0

    dia = rows["dia"]
    assert dia["modules"] == ["java21"]
    assert dia["missing_modules"] == []
    assert dia["estimated_bytes"] == 0

    # fragpipe-open declares philosopher-database (bound to known_id 'philosopher') -> must be included!
    fp = rows["bottomup-fragpipe"]
    assert "philosopher" in fp["missing_tools"]
    assert fp["missing_modules"] == ["fragpipe-open"]
    assert fp["estimated_bytes"] == 150


def test_cached_sha256_rejects_symlinks_and_non_regular_files(tmp_path: Path) -> None:
    dv.reset_discovery_caches()
    target = tmp_path / "real.jar"
    target.write_bytes(b"real-jar-payload")
    link = tmp_path / "link.jar"
    link.symlink_to(target)

    assert dv.cached_sha256(link) is None
    assert dv.cached_sha256(tmp_path) is None
    assert dv.cached_sha256(target) == hashlib.sha256(b"real-jar-payload").hexdigest()


def test_same_tool_mismatch_deduplication_in_discovery_and_scan_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.launcher.conftest import make_test_paths
    from topdown_agent.launcher.manifest import ReleaseManifest, RuntimeManifest
    from topdown_agent.launcher.tool_scan import scan_directory_for_restricted_tools

    dv.reset_discovery_caches()
    tool_supply._reset_for_tests()
    paths = make_test_paths(tmp_path / "xdg")
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))

    mq_dll_bytes = b"maxquant-verified-dll"
    mq_exe_bytes = b"maxquant-unverified-exe"
    msf_verified_sha = hashlib.sha256(b"msfragger-verified-jar").hexdigest()
    mq_verified_sha = hashlib.sha256(mq_dll_bytes).hexdigest()

    restricted = {
        "maxquant": _restricted("maxquant", mq_verified_sha),
        "msfragger": _restricted("msfragger", msf_verified_sha),
    }
    manifest = ReleaseManifest(
        schema=1,
        product_version="0.2.0",
        source_commit="",
        runtime=RuntimeManifest(digest="000000000000", archives=()),
        modules={},
        restricted=restricted,
    )

    dir_a = tmp_path / "dir-a"
    dir_b = tmp_path / "dir-b"
    dir_a.mkdir()
    dir_b.mkdir()
    mq_dll = dir_a / "MaxQuantCmd.dll"
    mq_exe = dir_a / "MaxQuantCmd.exe"
    msf_old = dir_a / "MSFragger-3.0.jar"
    mq_dll.write_bytes(mq_dll_bytes)
    mq_exe.write_bytes(mq_exe_bytes)
    msf_old.write_bytes(b"msfragger-old-unverified")

    # Single directory scan: maxquant has matched dll -> suppress mismatched exe; msfragger keeps mismatch.
    report_a = scan_directory_for_restricted_tools(dir_a, manifest)
    serialized_a = dv.serialize_scan_report(paths, report_a)
    mq_cands = [c for c in serialized_a["candidates"] if c["tool"] == "maxquant"]
    msf_cands = [c for c in serialized_a["candidates"] if c["tool"] == "msfragger"]
    assert [c["path"] for c in mq_cands] == [str(mq_dll)]
    assert mq_cands[0]["sha256_matched"] is True
    assert [c["path"] for c in msf_cands] == [str(msf_old)]
    assert msf_cands[0]["sha256_matched"] is False

    # Discovery bundle also suppresses maxquant mismatch and retains msfragger mismatch.
    bundle = dv.build_discovery_bundle(paths, restricted, {}, None)
    disc_mq = [c for c in bundle.discovery["restricted_candidates"] if c["tool"] == "maxquant"]
    disc_msf = [c for c in bundle.discovery["restricted_candidates"] if c["tool"] == "msfragger"]
    assert [c["path"] for c in disc_mq] == [str(mq_dll)]
    assert [c["path"] for c in disc_msf] == [str(msf_old)]

    # Cross-directory scan_all_configured_dirs: mismatch in dir_b is suppressed by match in dir_a.
    (dir_b / "MaxQuantCmd.exe").write_bytes(mq_exe_bytes)
    monkeypatch.setattr("topdown_agent.launcher.scan_dirs.default_linux_scan_dirs", lambda home=None: [str(dir_b)])
    monkeypatch.setattr("topdown_agent.launcher.scan_dirs.read_custom_scan_dirs", lambda _sd: [str(dir_a)])
    merged = dv.scan_all_configured_dirs(paths, manifest, max_depth=3, max_entries=500, timeout_s=5.0)
    merged_mq = [c for c in merged["candidates"] if c["tool"] == "maxquant"]
    assert [c["path"] for c in merged_mq] == [str(mq_dll)]


def test_serialize_restricted_and_scenarios_reflect_host_usable_and_mismatch_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.launcher.conftest import make_test_paths
    from topdown_agent.launcher.tool_scan import ScannedToolCandidate

    dv.reset_discovery_caches()
    tool_supply._reset_for_tests()
    paths = make_test_paths(tmp_path / "xdg")
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))

    mq_bytes = b"maxquant-verified"
    msf_bytes = b"msfragger-old"
    mq_file = tmp_path / "MaxQuantCmd.dll"
    msf_file = tmp_path / "MSFragger-3.0.jar"
    mq_file.write_bytes(mq_bytes)
    msf_file.write_bytes(msf_bytes)

    restricted = {
        "maxquant": _restricted("maxquant", hashlib.sha256(mq_bytes).hexdigest()),
        "msfragger": _restricted("msfragger", hashlib.sha256(b"msfragger-4.4").hexdigest()),
        "ionquant": _restricted("ionquant", hashlib.sha256(b"ionquant-1.11").hexdigest()),
    }
    dv.record_scan_candidates(
        tmp_path,
        [
            ScannedToolCandidate(
                "maxquant", mq_file, mq_file.name, hashlib.sha256(mq_bytes).hexdigest(), True, "2.8",
            ),
            ScannedToolCandidate(
                "msfragger", msf_file, msf_file.name, hashlib.sha256(msf_bytes).hexdigest(), False, "4.4",
            ),
        ],
    )

    bundle = dv.build_discovery_bundle(paths, restricted, {}, None)
    cands = bundle.discovery["restricted_candidates"]

    mq_row = dv.serialize_restricted(paths, restricted["maxquant"], cands)
    assert mq_row["installed"] is False
    assert mq_row["host_matched_path"] == str(mq_file)
    assert mq_row["host_mismatch_path"] is None
    assert mq_row["host_usable"] is True

    msf_row = dv.serialize_restricted(paths, restricted["msfragger"], cands)
    assert msf_row["installed"] is False
    assert msf_row["host_matched_path"] is None
    assert msf_row["host_mismatch_path"] == str(msf_file)
    assert msf_row["host_usable"] is False

    iq_row = dv.serialize_restricted(paths, restricted["ionquant"], cands)
    assert iq_row["host_matched_path"] is None
    assert iq_row["host_mismatch_path"] is None
    assert iq_row["host_usable"] is False

    scenarios = (
        dv.ScenarioSpec(
            id="maxquant",
            required_tools=("dotnet8", "maxquant"),
            candidate_modules=(),
            restricted=("maxquant",),
        ),
        dv.ScenarioSpec(
            id="bottomup-fragpipe",
            required_tools=("msfragger", "ionquant"),
            candidate_modules=(),
            restricted=("msfragger", "ionquant"),
        ),
    )
    rows = {r["id"]: r for r in dv.build_scenario_rows(scenarios, {}, restricted, {}, bundle.all_ready_ids)}
    assert rows["maxquant"]["restricted"] == ["maxquant"]
    assert "maxquant" in rows["maxquant"]["satisfied_tools"]
    assert "maxquant" not in rows["maxquant"]["missing_tools"]
    assert "msfragger" not in rows["bottomup-fragpipe"]["satisfied_tools"]
    assert "msfragger" in rows["bottomup-fragpipe"]["missing_tools"]


def test_find_managed_runtimes_uses_dict_key_for_installed_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: InstalledModule has (digest, version) without .name; key is rt_id."""
    from tests.launcher.conftest import make_test_paths
    from topdown_agent.launcher.generations import InstalledModule

    dv.reset_discovery_caches()
    tool_supply._reset_for_tests()
    paths = make_test_paths(tmp_path / "xdg")
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    mod_dir = paths.data_dir / "modules" / "dotnet8-abcdef123456"
    mod_dir.mkdir(parents=True)
    monkeypatch.setattr(dv, "_find_system_runtime", lambda _rt: (False, None, None))
    monkeypatch.setattr(dv, "_collect_inventory_runtimes", lambda _d: {})
    monkeypatch.setattr(tool_supply, "_live_config_runtimes", lambda: {})
    installed = {"dotnet8": InstalledModule(digest="abcdef123456", version="8.0.34")}

    bundle = dv.build_discovery_bundle(paths, {}, installed, None)

    dotnet = next(r for r in bundle.discovery["runtimes"] if r["id"] == "dotnet8")
    assert dotnet["ready"] is True
    assert dotnet["source"] == "managed"
    assert dotnet["path"] == str(mod_dir)
    assert dotnet["version"] == "8.0.34"
    assert "dotnet8" in bundle.all_ready_ids


def test_load_setup_scenarios_reads_detect_declaration_and_rejects_invalid(tmp_path: Path) -> None:
    """Setup scenarios load from packs/_setup/scenarios.yml and fail closed on invalid schema."""
    from topdown_agent.runtime.tool_catalog_rows import load_setup_scenarios

    loaded = load_setup_scenarios()
    by_id = {s.id: s for s in loaded}
    assert "bottomup-fragpipe" in by_id
    assert "fragpipe-open" in by_id["bottomup-fragpipe"].candidate_modules
    assert "msfragger" in by_id["bottomup-fragpipe"].restricted

    bad_dir = tmp_path / "packs" / "_setup"
    bad_dir.mkdir(parents=True)
    (bad_dir / "scenarios.yml").write_text(
        "pack_schema: 1\nscenarios:\n  - id: dup\n    required_tools: [a]\n    candidate_modules: []\n"
        "  - id: dup\n    required_tools: [b]\n    candidate_modules: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate scenario id"):
        load_setup_scenarios(tmp_path / "packs")

    with pytest.raises(ValueError, match="missing setup scenarios"):
        load_setup_scenarios(tmp_path / "absent")




