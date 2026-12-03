"""Unit tests for module discovery, tool_service.toml generation, wine prefix hook, and doctor hook."""
from __future__ import annotations

import io
import json
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

from tests.launcher.conftest import FakeClock, FakeProcessRunner, make_fake_runtime, make_test_paths
from topdown_agent import tools_doctor
from topdown_agent.config.settings import LauncherEnv
from topdown_agent.launcher import doctor_tools
from topdown_agent.launcher.commands import CommandDeps, cmd_doctor
from topdown_agent.launcher.config_gen import (
    discover_installed_modules,
    generate_tool_service_config,
    unavailable_module_tools,
)
from topdown_agent.launcher.doctor import CheckStatus, DoctorContext, register_doctor_hook
from topdown_agent.launcher.paths import LauncherError
from topdown_agent.launcher.state import SupervisorPhase
from topdown_agent.launcher.supervisor import SupervisorController, SupervisorDeps
from topdown_agent.platform_layer import launcher_posix, proc
from topdown_agent.service.service import ToolService
from topdown_agent.wine_prefix import STATUS_CREATED, STATUS_FAILED, PrefixResult


def _touch_exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_module(
    data_dir: Path,
    name: str,
    digest: str,
    manifest_overrides: dict[str, Any],
    *,
    files: tuple[str, ...] = (),
    dirs: tuple[str, ...] = (),
) -> Path:
    mod_dir = data_dir / "modules" / f"{name}-{digest}"
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "licenses").mkdir(exist_ok=True)
    for rel in files:
        target = mod_dir / rel
        if rel.endswith(".exe"):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"MZ-fake")
        else:
            _touch_exe(target)
    for rel in dirs:
        (mod_dir / rel).mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": 1,
        "name": name,
        "version": "1.0.0",
        "digest": digest,
        "depends": [],
        "default": True,
        "vendor_licenses": [],
        "conda_envs": [],
        "roots": {},
        "env": {},
        "env_paths": {},
        "runtimes": {},
        "tools": {},
        **manifest_overrides,
    }
    (mod_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mod_dir


def _write_installed(data_dir: Path, modules: dict[str, dict[str, str]]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    payload = {"schema": 1, "modules": modules}
    (data_dir / "installed.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _install_default_fixtures(data_dir: Path) -> tuple[Path, Path, Path]:
    wine_dir = _write_module(
        data_dir,
        "wine",
        "aaaaaaaaaaaa",
        {
            "version": "11.23-wow64+mono-11.3.0",
            "env": {"WINEDEBUG": "-all", "WINEDLLOVERRIDES": "mshtml=d"},
            "runtimes": {
                "wine": {
                    "binary": "bin/wine",
                    "version": "11.23-wow64+mono-11.3.0",
                    "license": "LGPL-2.1-or-later",
                    "license_file": "licenses/wine-LGPL-2.1.txt",
                }
            },
        },
        files=("bin/wine", "bin/wineserver", "licenses/wine-LGPL-2.1.txt"),
    )
    td_dir = _write_module(
        data_dir,
        "topdown",
        "bbbbbbbbbbbb",
        {
            "version": "1.8.1+openms-3.5.0+pwiz-3.0.26058",
            "depends": ["wine"],
            "roots": {"proteowizard": "ProteoWizard_Win"},
            "env_paths": {"OPENMS_DATA_PATH": "openms/share/OpenMS"},
            "tools": {
                "msconvert": {"binary": "ProteoWizard_Win/msconvert.exe", "launcher": "wine", "version": "3.0.26058"},
                "topfd": {"binary": "toppic-suite/bin/topfd", "version": "1.8.1"},
                "toppic": {"binary": "toppic-suite/bin/toppic", "version": "1.8.1"},
                "flashdeconv": {"binary": "openms/bin/FLASHDeconv", "version": "3.5.0"},
                "decoy-database": {"binary": "openms/bin/DecoyDatabase", "version": "3.5.0"},
            },
        },
        files=(
            "ProteoWizard_Win/msconvert.exe",
            "toppic-suite/bin/topfd",
            "toppic-suite/bin/toppic",
            "openms/bin/FLASHDeconv",
            "openms/bin/DecoyDatabase",
        ),
        dirs=("openms/share/OpenMS",),
    )
    ip_dir = _write_module(
        data_dir,
        "informed-proteomics",
        "cccccccccccc",
        {
            "version": "1.1.7867",
            "depends": ["wine"],
            "roots": {"informed_proteomics": "InformedProteomics"},
            "tools": {
                "pbfgen": {"binary": "InformedProteomics/PbfGen.exe", "launcher": "wine", "version": "1.1.7867"},
                "promex": {"binary": "InformedProteomics/ProMex.exe", "launcher": "wine", "version": "1.1.7867"},
                "mspathfindert": {
                    "binary": "InformedProteomics/MSPathFinderT.exe",
                    "launcher": "wine",
                    "version": "1.1.7867",
                    "limits": {"rss_percent": 90},
                },
            },
        },
        files=(
            "InformedProteomics/PbfGen.exe",
            "InformedProteomics/ProMex.exe",
            "InformedProteomics/MSPathFinderT.exe",
        ),
    )
    _write_installed(
        data_dir,
        {
            "wine": {"digest": "aaaaaaaaaaaa", "version": "11.23-wow64+mono-11.3.0"},
            "topdown": {"digest": "bbbbbbbbbbbb", "version": "1.8.1+openms-3.5.0+pwiz-3.0.26058"},
            "informed-proteomics": {"digest": "cccccccccccc", "version": "1.1.7867"},
        },
    )
    return wine_dir, td_dir, ip_dir


def test_generate_tool_service_toml_with_cjk_spaces_and_absolute_wine_launcher(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path / "安装 路径 测试")
    runtime = make_fake_runtime(paths.data_dir)
    wine_dir, td_dir, ip_dir = _install_default_fixtures(paths.data_dir)

    out = generate_tool_service_config(runtime, paths)
    assert out == paths.run_dir / "tool_service.toml"
    parsed = tomllib.loads(out.read_text(encoding="utf-8"))

    expected_wine = str((wine_dir / "bin" / "wine").resolve())
    for tool_name in ("msconvert", "pbfgen", "promex", "mspathfindert"):
        assert parsed["tools"][tool_name]["launcher"] == expected_wine
    assert parsed["tools"]["msconvert"]["binary"] == str((td_dir / "ProteoWizard_Win" / "msconvert.exe").resolve())
    assert parsed["tools"]["msconvert"]["version"] == "3.0.26058"
    assert parsed["tools"]["topfd"]["binary"] == str((td_dir / "toppic-suite" / "bin" / "topfd").resolve())
    assert parsed["tools"]["mspathfindert"]["limits"]["rss_percent"] == 90
    assert parsed["roots"]["proteowizard"] == str((td_dir / "ProteoWizard_Win").resolve())
    assert parsed["roots"]["informed_proteomics"] == str((ip_dir / "InformedProteomics").resolve())
    assert parsed["env"]["WINEPREFIX"] == str(paths.wine_prefix_dir)
    assert parsed["env"]["WINEDEBUG"] == "-all"
    assert parsed["env"]["WINEDLLOVERRIDES"] == "mshtml=d"
    assert parsed["env"]["OPENMS_DATA_PATH"] == str((td_dir / "openms" / "share" / "OpenMS").resolve())
    assert set(parsed["supply"]["bundled"]) == {
        "decoy-database",
        "flashdeconv",
        "msconvert",
        "mspathfindert",
        "pbfgen",
        "promex",
        "topfd",
        "toppic",
    }

    # Verify ToolService.from_config_file accepts the generated TOML end to end.
    svc = ToolService.from_config_file(out, verify_binaries=False)
    assert svc.config.binaries["msconvert"].launcher == expected_wine


def test_attack_manifest_digest_mismatch_rejected_and_not_emitted(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    _write_module(
        paths.data_dir,
        "topdown",
        "111111111111",
        {
            "digest": "999999999999",
            "tools": {"topfd": {"binary": "toppic-suite/bin/topfd", "version": "1.8.1"}},
        },
        files=("toppic-suite/bin/topfd",),
    )
    _write_installed(paths.data_dir, {"topdown": {"digest": "111111111111", "version": "1.8.1"}})

    inv = discover_installed_modules(paths.data_dir)
    assert "topdown" not in inv.modules
    assert len(inv.problems) == 1
    assert inv.problems[0].module == "topdown"
    assert "does not match directory" in inv.problems[0].reason

    out = generate_tool_service_config(runtime, paths)
    parsed = tomllib.loads(out.read_text(encoding="utf-8"))
    assert "tools" not in parsed or "topfd" not in parsed.get("tools", {})
    assert parsed["supply"]["bundled"] == []


def test_attack_two_module_versions_picks_recorded_installed_digest(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    _write_module(
        paths.data_dir,
        "topdown",
        "111111111111",
        {"version": "1.8.0", "tools": {"topfd": {"binary": "bin/topfd", "version": "1.8.0"}}},
        files=("bin/topfd",),
    )
    newer = _write_module(
        paths.data_dir,
        "topdown",
        "222222222222",
        {"version": "1.8.1", "tools": {"topfd": {"binary": "bin/topfd", "version": "1.8.1"}}},
        files=("bin/topfd",),
    )
    _write_installed(paths.data_dir, {"topdown": {"digest": "222222222222", "version": "1.8.1"}})

    out = generate_tool_service_config(runtime, paths)
    parsed = tomllib.loads(out.read_text(encoding="utf-8"))
    assert parsed["tools"]["topfd"]["binary"] == str((newer / "bin" / "topfd").resolve())
    assert parsed["tools"]["topfd"]["version"] == "1.8.1"


def test_attack_wine_missing_while_topdown_installed_omits_msconvert_without_crash(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    td_dir = _write_module(
        paths.data_dir,
        "topdown",
        "bbbbbbbbbbbb",
        {
            "depends": ["wine"],
            "roots": {"proteowizard": "ProteoWizard_Win"},
            "tools": {
                "msconvert": {"binary": "ProteoWizard_Win/msconvert.exe", "launcher": "wine", "version": "3.0.26058"},
                "topfd": {"binary": "toppic-suite/bin/topfd", "version": "1.8.1"},
            },
        },
        files=("ProteoWizard_Win/msconvert.exe", "toppic-suite/bin/topfd"),
    )
    _write_installed(paths.data_dir, {"topdown": {"digest": "bbbbbbbbbbbb", "version": "1.8.1"}})

    inv = discover_installed_modules(paths.data_dir)
    assert unavailable_module_tools(inv) == {"msconvert": "requires wine module"}

    out = generate_tool_service_config(runtime, paths)
    parsed = tomllib.loads(out.read_text(encoding="utf-8"))
    assert "msconvert" not in parsed.get("tools", {})
    assert "proteowizard" not in parsed.get("roots", {})
    assert parsed["tools"]["topfd"]["binary"] == str((td_dir / "toppic-suite" / "bin" / "topfd").resolve())
    assert parsed["supply"]["bundled"] == ["topfd"]


def test_attack_stale_tool_service_toml_is_overwritten_on_start(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    stale_file = paths.run_dir / "tool_service.toml"
    stale_file.write_text('[tools.stale]\nbinary = "/opt/old/stale"\n', encoding="utf-8")

    out = generate_tool_service_config(runtime, paths)
    parsed = tomllib.loads(out.read_text(encoding="utf-8"))
    assert "stale" not in parsed.get("tools", {})
    assert parsed["supply"]["bundled"] == []


def test_corrupt_installed_json_raises_launcher_error(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    (paths.data_dir / "installed.json").write_text("{not-json", encoding="utf-8")

    with pytest.raises(LauncherError, match="installed.json"):
        generate_tool_service_config(runtime, paths)


def test_supervisor_calls_ensure_prefix_before_backend_when_wine_installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    wine_dir, _, _ = _install_default_fixtures(paths.data_dir)
    workspace = tmp_path / "ws"
    workspace.mkdir()

    events: list[str] = []
    runner = FakeProcessRunner()
    orig_start = runner.start_service

    def track_start(spec):
        events.append(f"start:{spec.name}")
        return orig_start(spec)

    monkeypatch.setattr(runner, "start_service", track_start)
    prefix_calls: list[tuple[Path, Path]] = []

    def fake_ensure(wine_bin: Path, prefix: Path) -> PrefixResult:
        events.append("ensure_prefix")
        prefix_calls.append((wine_bin, prefix))
        return PrefixResult(status=STATUS_CREATED, prefix=prefix)

    clock = FakeClock()
    deps = SupervisorDeps(
        runner=runner,
        port_probe=lambda _p: True,
        clock=clock,
        sleep_fn=clock.sleep,
        token_factory=lambda: "tok-" + "a" * 60,
        ensure_wine_prefix=fake_ensure,
        probe_viewer=lambda _p: True,
        probe_backend=lambda _p: True,
        probe_frontend=lambda _p, _t: True,
        home=tmp_path / "home",
        username="tester",
        service_start_timeout=5.0,
        stop_grace_seconds=1.0,
        poll_interval=0.1,
    )
    ctrl = SupervisorController(runtime, paths, workspace, deps=deps)
    status = ctrl.start_all()
    assert status.phase is SupervisorPhase.RUNNING
    assert prefix_calls == [((wine_dir / "bin").resolve(), paths.wine_prefix_dir)]
    assert events.index("ensure_prefix") < events.index("start:backend")

    # Failure in ensure_prefix aborts startup cleanly and cleans up started services.
    fail_deps = SupervisorDeps(
        runner=FakeProcessRunner(),
        port_probe=lambda _p: True,
        clock=FakeClock(),
        sleep_fn=lambda _s: None,
        token_factory=lambda: "tok-" + "b" * 60,
        ensure_wine_prefix=lambda _w, p: PrefixResult(status=STATUS_FAILED, prefix=p, reason="wineboot failed"),
        probe_viewer=lambda _p: True,
        probe_backend=lambda _p: True,
        probe_frontend=lambda _p, _t: True,
        home=tmp_path / "home",
        username="tester",
        service_start_timeout=5.0,
    )
    failed = SupervisorController(runtime, paths, workspace, deps=fail_deps).start_all()
    assert failed.phase is SupervisorPhase.FAILED
    assert failed.error and "wineboot failed" in failed.error


def test_launcher_doctor_tools_hook_reports_ok_not_installed_and_digest_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = make_test_paths(tmp_path / "m")
    make_fake_runtime(paths.data_dir, with_sha256=True)
    launcher_posix.ensure_private_dir(paths.run_dir)
    _install_default_fixtures(paths.data_dir)
    (paths.wine_prefix_dir / "drive_c").mkdir(parents=True)
    (paths.wine_prefix_dir / "system.reg").write_text("WINE\n", encoding="utf-8")
    (paths.wine_prefix_dir / "user.reg").write_text("WINE\n", encoding="utf-8")

    def fake_run_sync(argv, **kwargs):
        cmd = " ".join(argv)
        if argv[0] == "ldd":
            out = "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6\n"
        elif "--version" in argv:
            out = "wine-11.23\n"
        elif "msconvert.exe" in cmd:
            out = "Usage: msconvert\nProteoWizard release: 3.0.26058\n"
        elif "topfd" in cmd or "toppic" in cmd:
            out = "TopPIC Suite 1.8.1 options\n"
        elif "FLASHDeconv" in cmd:
            out = "FLASHDeconv 3.5.0 options\n"
        elif "DecoyDatabase" in cmd:
            out = "DecoyDatabase 3.5.0 options\n"
        else:
            out = f"Usage: {Path(argv[-1]).name}\n"
        return (proc.Outcome(reason=proc.EXITED, exit_code=0, wall_seconds=0.0), out.encode(), b"")

    monkeypatch.setattr(tools_doctor.proc, "run_sync", fake_run_sync)
    register_doctor_hook("tools", doctor_tools.check_launcher_tools)

    out_ok = io.StringIO()
    rc = cmd_doctor(
        paths,
        LauncherEnv(),
        deps=CommandDeps(runner=FakeProcessRunner(), port_probe=lambda _p: True, out=out_ok),
    )
    text = out_ok.getvalue()
    assert rc == 0, text
    assert "[PASS] tool:wine:" in text
    assert "[PASS] tool:msconvert:" in text
    assert "[PASS] tool:toppic:" in text
    assert "[PASS] tool:pbfgen:" in text
    assert "[SKIP] module:bottomup-open: not installed" in text
    assert "[SKIP] module:stats-r: not installed" in text

    # Corrupt digest in manifest.json -> doctor must FAIL.
    manifest_file = paths.data_dir / "modules" / "topdown-bbbbbbbbbbbb" / "manifest.json"
    data = json.loads(manifest_file.read_text(encoding="utf-8"))
    data["digest"] = "000000000000"
    manifest_file.write_text(json.dumps(data), encoding="utf-8")

    ctx = DoctorContext(paths=paths, runtime=None, status=None, env=LauncherEnv(), runner=FakeProcessRunner())
    checks = doctor_tools.check_launcher_tools(ctx)
    assert any(c.name == "module:topdown" and c.status is CheckStatus.FAIL for c in checks)
    assert subprocess.CompletedProcess is not None


def test_launcher_doctor_treats_missing_wine_prefix_as_pending_and_broken_as_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = make_test_paths(tmp_path / "p")
    make_fake_runtime(paths.data_dir, with_sha256=True)
    launcher_posix.ensure_private_dir(paths.run_dir)
    _, td_dir, _ = _install_default_fixtures(paths.data_dir)
    assert not paths.wine_prefix_dir.exists()

    invoked: list[str] = []

    allow_wine_exec = False

    def fake_run_sync(argv, **kwargs):
        cmd = " ".join(argv)
        invoked.append(cmd)
        if argv[0] == "ldd":
            out = "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6\n"
        elif "--version" in argv:
            out = "wine-11.23\n"
        elif "topfd" in cmd or "toppic" in cmd:
            out = "TopPIC Suite 1.8.1 options\n"
        elif "FLASHDeconv" in cmd:
            out = "FLASHDeconv 3.5.0 options\n"
        elif "DecoyDatabase" in cmd:
            out = "DecoyDatabase 3.5.0 options\n"
        elif allow_wine_exec:
            return (proc.Outcome(reason=proc.EXITED, exit_code=1, wall_seconds=0.0), b"", b"wine failed\n")
        else:
            raise AssertionError(f"wine tool smoke command must not run before prefix init: {argv}")
        return (proc.Outcome(reason=proc.EXITED, exit_code=0, wall_seconds=0.0), out.encode(), b"")

    monkeypatch.setattr(tools_doctor.proc, "run_sync", fake_run_sync)
    register_doctor_hook("tools", doctor_tools.check_launcher_tools)

    out_pending = io.StringIO()
    rc_pending = cmd_doctor(
        paths,
        LauncherEnv(),
        deps=CommandDeps(runner=FakeProcessRunner(), port_probe=lambda _p: True, out=out_pending),
    )
    text_pending = out_pending.getvalue()
    assert rc_pending == 0, text_pending
    assert "[SKIP] tool:wine-prefix: pending (created on first start)" in text_pending
    for wine_tool in ("msconvert", "mspathfindert", "pbfgen", "promex"):
        assert f"[SKIP] tool:{wine_tool}: pending (wine prefix created on first start)" in text_pending
    assert "[PASS] tool:wine:" in text_pending
    assert "[PASS] tool:toppic:" in text_pending

    # Missing wine-tool binary must still FAIL even while wine-prefix is not created yet.
    msconvert_exe = td_dir / "ProteoWizard_Win" / "msconvert.exe"
    saved_bytes = msconvert_exe.read_bytes()
    msconvert_exe.unlink()
    out_missing_exe = io.StringIO()
    rc_missing = cmd_doctor(
        paths,
        LauncherEnv(),
        deps=CommandDeps(runner=FakeProcessRunner(), port_probe=lambda _p: True, out=out_missing_exe),
    )
    assert rc_missing == 1
    assert "[FAIL] tool:msconvert: artifact is missing" in out_missing_exe.getvalue()
    msconvert_exe.write_bytes(saved_bytes)

    # An existing but incomplete wine prefix must still FAIL.
    allow_wine_exec = True
    paths.wine_prefix_dir.mkdir(parents=True)
    ctx = DoctorContext(paths=paths, runtime=None, status=None, env=LauncherEnv(), runner=FakeProcessRunner())
    checks_broken = doctor_tools.check_launcher_tools(ctx, execute=True)
    by_name = {c.name: c for c in checks_broken}
    assert by_name["tool:wine-prefix"].status is CheckStatus.FAIL

    # A broken symlink at wine_prefix_dir must also FAIL rather than look pending.
    paths.wine_prefix_dir.rmdir()
    paths.wine_prefix_dir.symlink_to(tmp_path / "dangling-target")
    checks_link = doctor_tools.check_launcher_tools(ctx, execute=False)
    by_name_link = {c.name: c for c in checks_link}
    assert by_name_link["tool:wine-prefix"].status is CheckStatus.FAIL

