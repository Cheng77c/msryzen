"""Tests for registry-driven tools_doctor, probe.smoke schema validation, and launcher doctor_tools."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from ci import check_tool_name_mentions
from tests.launcher.conftest import FakeProcessRunner, make_fake_runtime, make_test_paths
from topdown_agent import tools_doctor
from topdown_agent.config.settings import LauncherEnv
from topdown_agent.launcher import doctor_tools
from topdown_agent.launcher.doctor import CheckStatus, DoctorContext
from topdown_agent.platform_layer import proc
from topdown_agent.service import tool_supply
from topdown_agent.service.packs import schema as pack_schema

REPO = Path(__file__).resolve().parents[2]


def _via_launcher(monkeypatch: pytest.MonkeyPatch, fake_run) -> None:
    def run_sync(argv, **kwargs):
        done = fake_run(list(argv), **kwargs)
        return (
            proc.Outcome(reason=proc.EXITED, exit_code=done.returncode, wall_seconds=0.0),
            done.stdout.encode(),
            done.stderr.encode(),
        )

    monkeypatch.setattr(tools_doctor.proc, "run_sync", run_sync)


def test_doctor_modules_remove_hardcoded_tool_lists_and_zero_tool_names() -> None:
    """REQUIRED_PROBES, KNOWN_MODULE_TOOLS, and _PROBE_TEMPLATES must be removed; 0 tool mentions."""
    assert not hasattr(tools_doctor, "REQUIRED_PROBES")
    assert not hasattr(tools_doctor, "KNOWN_MODULE_TOOLS")
    assert not hasattr(tools_doctor, "_PROBE_TEMPLATES")

    rx = check_tool_name_mentions.pattern(check_tool_name_mentions.tool_names(REPO))
    for rel in ("topdown_agent/tools_doctor.py", "topdown_agent/launcher/doctor_tools.py"):
        hits = rx.findall((REPO / rel).read_text(encoding="utf-8"))
        assert hits == [], f"Unexpected tool-name mentions in {rel}: {hits}"


def test_suite_schema_validates_probe_smoke_and_rejects_unsafe_regex() -> None:
    base = {
        "pack_schema": 1,
        "id": "demo-suite",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}},
    }
    valid = {**base, "probe": {"files": ["demo"], "smoke": {"args": ["--version"], "expect_regex": r"demo\s+1\.0"}}}
    assert pack_schema.suite_problems(valid) == []

    # Backreference rejected (safe regex rule).
    backref = {**base, "probe": {"smoke": {"args": ["--version"], "expect_regex": r"(a+)\1"}}}
    assert pack_schema.suite_problems(backref)

    # Invalid regex syntax rejected.
    bad_syntax = {**base, "probe": {"smoke": {"args": ["--version"], "expect_regex": "[unclosed"}}}
    assert pack_schema.suite_problems(bad_syntax)

    # Overlong regex rejected.
    too_long = {**base, "probe": {"smoke": {"args": ["--version"], "expect_regex": "a" * 1025}}}
    assert pack_schema.suite_problems(too_long)


def test_base_suites_declare_valid_probe_smoke() -> None:
    for rel in ("packs/toppic-suite/1.8.1/suite.yml", "packs/sage/0.14.7/suite.yml"):
        doc = yaml.safe_load((REPO / rel).read_text(encoding="utf-8"))
        assert pack_schema.suite_problems(doc) == []
        smoke = doc["probe"]["smoke"]
        assert isinstance(smoke["args"], list) and smoke["args"]
        assert isinstance(smoke["expect_regex"], str) and smoke["expect_regex"]


def _isolated_path_with_bwrap(tmp_path: Path) -> str:
    import shutil

    path_dir = tmp_path / "empty-path"
    path_dir.mkdir(exist_ok=True)
    if bwrap := shutil.which("bwrap"):
        link = path_dir / "bwrap"
        if not link.exists():
            link.symlink_to(bwrap)
    return str(path_dir)


def test_doctor_checks_registry_suites_by_suite_id_and_runtimes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool_supply._reset_for_tests()
    paths = make_test_paths(tmp_path / "doc")
    make_fake_runtime(paths.data_dir, with_sha256=True)
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(paths.data_dir))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("PATH", _isolated_path_with_bwrap(tmp_path))
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)

    # Install a fake sage binary inside the tools root.
    sage_dir = paths.data_dir / "tools" / "sage" / "0.14.7" / "payload"
    sage_dir.mkdir(parents=True)
    sage_bin = sage_dir / "sage"
    sage_bin.write_text("#!/bin/sh\necho 'sage 0.14.6'\n", encoding="utf-8")
    sage_bin.chmod(0o755)

    # Install a fake java runtime module.
    java_mod = paths.data_dir / "modules" / "java21-aaaaaaaaaaaa"
    (java_mod / "java" / "bin").mkdir(parents=True)
    java_bin = java_mod / "java" / "bin" / "java"
    java_bin.write_text("#!/bin/sh\necho 'openjdk version 21'\n", encoding="utf-8")
    java_bin.chmod(0o755)
    (java_mod / "manifest.json").write_text(
        '{"schema":1,"name":"java21","version":"21.0.9","digest":"aaaaaaaaaaaa",'
        '"runtimes":{"java":{"binary":"java/bin/java","version":"21.0.9"}}}',
        encoding="utf-8",
    )
    (paths.data_dir / "installed.json").write_text(
        '{"schema":1,"modules":{"java21":{"digest":"aaaaaaaaaaaa","version":"21.0.9"}}}',
        encoding="utf-8",
    )

    def fake_run(argv, **kwargs):
        if argv[0] == "ldd":
            return subprocess.CompletedProcess(argv, 0, stdout="\tlibc.so.6 => /lib/libc.so.6\n", stderr="")
        if "-version" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="openjdk version 21.0.9\n", stderr="")
        if "--version" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="sage 0.14.6\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")

    _via_launcher(monkeypatch, fake_run)

    # 1. Standalone tools_doctor reports suites by suite id.
    report = tools_doctor.run_doctor(execute=True)
    assert report["ok"] is True, report
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["sage"]["status"] == "pass"
    assert by_name["toppic-suite"]["status"] == "not_installed"
    # Tool names inside a multi-tool suite must not be duplicated as separate checks; suite id is shown.
    assert "topfd" not in by_name
    assert "toppic" not in by_name

    # 2. Launcher doctor_tools reports installed runtime and suites by suite id.
    ctx = DoctorContext(paths=paths, runtime=None, status=None, env=LauncherEnv(), runner=FakeProcessRunner())
    checks = doctor_tools.check_launcher_tools(ctx, execute=True)
    l_by_name = {c.name: c for c in checks}
    assert l_by_name["runtime:java"].status is CheckStatus.PASS
    assert l_by_name["tool:sage"].status is CheckStatus.PASS
    assert l_by_name["tool:toppic-suite"].status is CheckStatus.SKIP
    assert "not installed" in l_by_name["tool:toppic-suite"].detail


def test_doctor_runs_suite_smoke_inside_tool_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Suite probe.smoke must execute wrapped in toolsandbox (bwrap --unshare-net), never raw."""
    from topdown_agent.service import toolsandbox

    tool_supply._reset_for_tests()
    paths = make_test_paths(tmp_path / "sbx")
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(paths.data_dir))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("PATH", _isolated_path_with_bwrap(tmp_path))
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    monkeypatch.setattr(toolsandbox, "script_sandbox_status", lambda: (True, "bwrap"))

    sage_dir = paths.data_dir / "tools" / "sage" / "0.14.7" / "payload"
    sage_dir.mkdir(parents=True)
    sage_bin = sage_dir / "sage"
    sage_bin.write_text("#!/bin/sh\necho 'sage 0.14.6'\n", encoding="utf-8")
    sage_bin.chmod(0o755)

    captured_argvs: list[list[str]] = []

    def fake_run(argv, **kwargs):
        captured_argvs.append(list(argv))
        if argv[0] == "ldd":
            return subprocess.CompletedProcess(argv, 0, stdout="\tlibc.so.6 => /lib/libc.so.6\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="sage 0.14.6\n", stderr="")

    _via_launcher(monkeypatch, fake_run)
    report = tools_doctor.run_doctor(execute=True)
    assert report["ok"] is True, report
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["sage"]["status"] == "pass"

    smoke_argvs = [argv for argv in captured_argvs if argv and argv[0] != "ldd"]
    assert len(smoke_argvs) == 1
    smoke_argv = smoke_argvs[0]
    assert "bwrap" in smoke_argv
    assert "--unshare-net" in smoke_argv
    assert str(sage_bin) in smoke_argv


def test_doctor_marks_suite_unverified_when_tool_sandbox_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When tool sandbox is unavailable, suite smoke must be skipped and marked 'unverified'."""
    from topdown_agent.service import toolsandbox

    tool_supply._reset_for_tests()
    paths = make_test_paths(tmp_path / "nosbx")
    make_fake_runtime(paths.data_dir, with_sha256=True)
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(paths.data_dir))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    monkeypatch.setattr(toolsandbox, "script_sandbox_status", lambda: (False, "sandbox disabled"))

    sage_dir = paths.data_dir / "tools" / "sage" / "0.14.7" / "payload"
    sage_dir.mkdir(parents=True)
    sage_bin = sage_dir / "sage"
    sage_bin.write_text("#!/bin/sh\necho 'sage 0.14.6'\n", encoding="utf-8")
    sage_bin.chmod(0o755)

    invoked: list[list[str]] = []

    def fake_run(argv, **kwargs):
        invoked.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="should not run\n", stderr="")

    _via_launcher(monkeypatch, fake_run)
    report = tools_doctor.run_doctor(execute=True)
    assert report["ok"] is True, report
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["sage"]["status"] == "unverified"
    assert "sandbox" in by_name["sage"]["reason"].lower()
    assert report["summary"]["unverified"] == 1
    assert invoked == []

    ctx = DoctorContext(paths=paths, runtime=None, status=None, env=LauncherEnv(), runner=FakeProcessRunner())
    checks = doctor_tools.check_launcher_tools(ctx, execute=True)
    l_by_name = {c.name: c for c in checks}
    assert l_by_name["tool:sage"].status is CheckStatus.SKIP
    assert "unverified" in l_by_name["tool:sage"].detail.lower()
    assert invoked == []
