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


def _install_runtime_fixtures(data_dir: Path) -> tuple[Path, Path]:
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
    java_dir = _write_module(
        data_dir,
        "java21",
        "bbbbbbbbbbbb",
        {
            "version": "21.0.5",
            "runtimes": {
                "java": {
                    "binary": "bin/java",
                    "version": "21.0.5",
                    "license": "GPL-2.0-with-classpath-exception",
                    "license_file": "licenses/java-LICENSE",
                }
            },
        },
        files=("bin/java", "licenses/java-LICENSE"),
    )
    _write_installed(
        data_dir,
        {
            "wine": {"digest": "aaaaaaaaaaaa", "version": "11.23-wow64+mono-11.3.0"},
            "java21": {"digest": "bbbbbbbbbbbb", "version": "21.0.5"},
        },
    )
    return wine_dir, java_dir


def test_generate_tool_service_toml_with_cjk_spaces_is_tool_agnostic(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path / "安装 路径 测试")
    runtime = make_fake_runtime(paths.data_dir)
    wine_dir, java_dir = _install_runtime_fixtures(paths.data_dir)

    out = generate_tool_service_config(runtime, paths)
    assert out == paths.run_dir / "tool_service.toml"
    parsed = tomllib.loads(out.read_text(encoding="utf-8"))

    assert "tools" not in parsed
    assert "roots" not in parsed
    assert parsed["supply"]["bundled"] == []
    assert parsed["supply"]["tools_root"] == str(paths.tools_dir)
    assert parsed["supply"]["wine"] == str((wine_dir / "bin" / "wine").resolve())
    assert parsed["supply"]["java"] == str((java_dir / "bin" / "java").resolve())
    assert parsed["env"]["WINEPREFIX"] == str(paths.wine_prefix_dir)
    assert parsed["env"]["WINEDEBUG"] == "-all"
    assert parsed["env"]["WINEDLLOVERRIDES"] == "mshtml=d"

    # Verify ToolService.from_config_file accepts the tool-agnostic TOML end to end.
    svc = ToolService.from_config_file(out, verify_binaries=False)
    assert svc.config.binaries == {}


def test_attack_manifest_digest_mismatch_rejected_and_not_emitted(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    _write_module(
        paths.data_dir,
        "wine",
        "111111111111",
        {
            "digest": "999999999999",
            "runtimes": {"wine": {"binary": "bin/wine", "version": "11.23"}},
        },
        files=("bin/wine",),
    )
    _write_installed(paths.data_dir, {"wine": {"digest": "111111111111", "version": "11.23"}})

    inv = discover_installed_modules(paths.data_dir)
    assert "wine" not in inv.modules
    assert len(inv.problems) == 1
    assert inv.problems[0].module == "wine"
    assert "does not match directory" in inv.problems[0].reason

    out = generate_tool_service_config(runtime, paths)
    parsed = tomllib.loads(out.read_text(encoding="utf-8"))
    assert "tools" not in parsed
    assert "wine" not in parsed["supply"]
    assert parsed["supply"]["bundled"] == []


def test_attack_two_module_versions_picks_recorded_installed_digest(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    _write_module(
        paths.data_dir,
        "wine",
        "111111111111",
        {"version": "11.20", "runtimes": {"wine": {"binary": "bin/wine", "version": "11.20"}}},
        files=("bin/wine",),
    )
    newer = _write_module(
        paths.data_dir,
        "wine",
        "222222222222",
        {"version": "11.23", "runtimes": {"wine": {"binary": "bin/wine", "version": "11.23"}}},
        files=("bin/wine",),
    )
    _write_installed(paths.data_dir, {"wine": {"digest": "222222222222", "version": "11.23"}})

    out = generate_tool_service_config(runtime, paths)
    parsed = tomllib.loads(out.read_text(encoding="utf-8"))
    assert "tools" not in parsed
    assert parsed["supply"]["wine"] == str((newer / "bin" / "wine").resolve())


def test_config_gen_without_wine_omits_wine_env_and_tools_sections(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    java_dir = _write_module(
        paths.data_dir,
        "java21",
        "bbbbbbbbbbbb",
        {"version": "21.0.5", "runtimes": {"java": {"binary": "bin/java", "version": "21.0.5"}}},
        files=("bin/java",),
    )
    _write_installed(paths.data_dir, {"java21": {"digest": "bbbbbbbbbbbb", "version": "21.0.5"}})

    out = generate_tool_service_config(runtime, paths)
    parsed = tomllib.loads(out.read_text(encoding="utf-8"))
    assert "tools" not in parsed
    assert "roots" not in parsed
    assert "wine" not in parsed["supply"]
    assert "WINEPREFIX" not in parsed.get("env", {})
    assert parsed["supply"]["java"] == str((java_dir / "bin" / "java").resolve())
    assert parsed["supply"]["bundled"] == []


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
    wine_dir, _ = _install_runtime_fixtures(paths.data_dir)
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
    import shutil

    empty_path = tmp_path / "empty-path"
    empty_path.mkdir()
    if bwrap := shutil.which("bwrap"):
        (empty_path / "bwrap").symlink_to(bwrap)
    monkeypatch.setenv("PATH", str(empty_path))
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)

    paths = make_test_paths(tmp_path / "m")
    make_fake_runtime(paths.data_dir, with_sha256=True)
    launcher_posix.ensure_private_dir(paths.run_dir)
    _install_runtime_fixtures(paths.data_dir)
    (paths.wine_prefix_dir / "drive_c").mkdir(parents=True)
    (paths.wine_prefix_dir / "system.reg").write_text("WINE\n", encoding="utf-8")
    (paths.wine_prefix_dir / "user.reg").write_text("WINE\n", encoding="utf-8")
    _touch_exe(paths.tools_dir / "toppic-suite" / "1.8.1" / "payload" / "bin" / "toppic")

    def fake_run_sync(argv, **kwargs):
        cmd = " ".join(argv)
        if argv[0] == "ldd":
            out = "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6\n"
        elif "wine" in argv[0]:
            out = "wine-11.23\n"
        elif "java" in argv[0]:
            out = "openjdk 21.0.5\n"
        elif "toppic" in cmd:
            out = "TopPIC Suite 1.8.1 options\n"
        else:
            out = f"Usage: {Path(argv[-1]).name}\n"
        return (proc.Outcome(reason=proc.EXITED, exit_code=0, wall_seconds=0.0), out.encode(), b"")

    monkeypatch.setattr(tools_doctor.proc, "run_sync", fake_run_sync)
    register_doctor_hook("tools", doctor_tools.check_launcher_tools)

    out_ok = io.StringIO()
    rc = cmd_doctor(
        paths,
        LauncherEnv(),
        deps=CommandDeps(
            runner=FakeProcessRunner(),
            port_probe=lambda _p: True,
            bwrap_probe_fn=lambda: (True, "bwrap"),
            out=out_ok,
        ),
    )
    text = out_ok.getvalue()
    assert rc == 0, text
    assert "[PASS] runtime:wine:" in text
    assert "[PASS] runtime:wine-prefix:" in text
    assert "[PASS] runtime:java:" in text
    assert "[PASS] tool:toppic-suite:" in text
    assert "[SKIP] tool:sage: not installed" in text

    # Corrupt digest in manifest.json -> doctor must FAIL.
    manifest_file = paths.data_dir / "modules" / "wine-aaaaaaaaaaaa" / "manifest.json"
    data = json.loads(manifest_file.read_text(encoding="utf-8"))
    data["digest"] = "000000000000"
    manifest_file.write_text(json.dumps(data), encoding="utf-8")

    ctx = DoctorContext(paths=paths, runtime=None, status=None, env=LauncherEnv(), runner=FakeProcessRunner())
    checks = doctor_tools.check_launcher_tools(ctx)
    assert any(c.name == "module:wine" and c.status is CheckStatus.FAIL for c in checks)
    assert subprocess.CompletedProcess is not None


def test_launcher_doctor_treats_missing_wine_prefix_as_pending_and_broken_as_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil

    empty_path = tmp_path / "empty-path"
    empty_path.mkdir()
    if bwrap := shutil.which("bwrap"):
        (empty_path / "bwrap").symlink_to(bwrap)
    monkeypatch.setenv("PATH", str(empty_path))
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)

    paths = make_test_paths(tmp_path / "p")
    make_fake_runtime(paths.data_dir, with_sha256=True)
    launcher_posix.ensure_private_dir(paths.run_dir)
    _install_runtime_fixtures(paths.data_dir)
    _touch_exe(paths.tools_dir / "toppic-suite" / "1.8.1" / "payload" / "bin" / "toppic")
    assert not paths.wine_prefix_dir.exists()

    def fake_run_sync(argv, **kwargs):
        cmd = " ".join(argv)
        if argv[0] == "ldd":
            out = "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6\n"
        elif "wine" in argv[0]:
            out = "wine-11.23\n"
        elif "java" in argv[0]:
            out = "openjdk 21.0.5\n"
        elif "toppic" in cmd:
            out = "TopPIC Suite 1.8.1 options\n"
        else:
            out = "ok\n"
        return (proc.Outcome(reason=proc.EXITED, exit_code=0, wall_seconds=0.0), out.encode(), b"")

    monkeypatch.setattr(tools_doctor.proc, "run_sync", fake_run_sync)
    register_doctor_hook("tools", doctor_tools.check_launcher_tools)

    out_pending = io.StringIO()
    rc_pending = cmd_doctor(
        paths,
        LauncherEnv(),
        deps=CommandDeps(
            runner=FakeProcessRunner(),
            port_probe=lambda _p: True,
            bwrap_probe_fn=lambda: (True, "bwrap"),
            out=out_pending,
        ),
    )
    text_pending = out_pending.getvalue()
    assert rc_pending == 0, text_pending
    assert "[SKIP] runtime:wine-prefix: pending (created on first start)" in text_pending
    assert "[PASS] runtime:wine:" in text_pending
    assert "[PASS] tool:toppic-suite:" in text_pending

    # An existing but incomplete wine prefix must still FAIL.
    paths.wine_prefix_dir.mkdir(parents=True)
    ctx = DoctorContext(paths=paths, runtime=None, status=None, env=LauncherEnv(), runner=FakeProcessRunner())
    checks_broken = doctor_tools.check_launcher_tools(ctx, execute=True)
    by_name = {c.name: c for c in checks_broken}
    assert by_name["runtime:wine-prefix"].status is CheckStatus.FAIL

    # A broken symlink at wine_prefix_dir must also FAIL rather than look pending.
    paths.wine_prefix_dir.rmdir()
    paths.wine_prefix_dir.symlink_to(tmp_path / "dangling-target")
    checks_link = doctor_tools.check_launcher_tools(ctx, execute=False)
    by_name_link = {c.name: c for c in checks_link}
    assert by_name_link["runtime:wine-prefix"].status is CheckStatus.FAIL

