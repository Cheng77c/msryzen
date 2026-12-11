"""Unit tests for registry- and config-derived tools_doctor probes and hardcoded-path regression checks."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from topdown_agent import tools_doctor
from topdown_agent.platform_layer import proc
from topdown_agent.service import tool_supply
from topdown_agent.tools_doctor import derive_probes_from_config, run_doctor


def _via_launcher(monkeypatch: pytest.MonkeyPatch, fake_run) -> None:
    def run_sync(argv, **kwargs):
        done = fake_run(list(argv), **kwargs)
        return (
            proc.Outcome(reason=proc.EXITED, exit_code=done.returncode, wall_seconds=0.0),
            done.stdout.encode(),
            done.stderr.encode(),
        )

    monkeypatch.setattr(tools_doctor.proc, "run_sync", run_sync)


def _write_exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_config_install(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    base = tmp_path / "模块 安装 测试"
    wine_bin = _write_exe(base / "wine" / "bin" / "wine")
    java_bin = _write_exe(base / "java" / "bin" / "java")
    tools_root = base / "tools"
    toppic_bin = _write_exe(tools_root / "toppic-suite" / "1.8.1" / "payload" / "bin" / "toppic")
    topfd_bin = _write_exe(tools_root / "toppic-suite" / "1.8.1" / "payload" / "bin" / "topfd")
    sage_bin = _write_exe(tools_root / "sage" / "0.14.7" / "payload" / "sage")
    prefix = base / "state" / "wine"
    (prefix / "drive_c").mkdir(parents=True, exist_ok=True)
    (prefix / "system.reg").write_text("WINE\n", encoding="utf-8")
    (prefix / "user.reg").write_text("WINE\n", encoding="utf-8")

    cfg = base / "run" / "tool_service.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        f"""
[supply]
bundled = []
tools_root = "{tools_root}"
wine = "{wine_bin}"
java = "{java_bin}"

[env]
WINEPREFIX = "{prefix}"
WINEDEBUG = "-all"
WINEDLLOVERRIDES = "mshtml=d"
""",
        encoding="utf-8",
    )
    return cfg, {
        "wine": wine_bin,
        "java": java_bin,
        "tools_root": tools_root,
        "toppic": toppic_bin,
        "topfd": topfd_bin,
        "sage": sage_bin,
        "prefix": prefix,
    }


def test_tools_doctor_derives_runtime_and_registry_suite_probes_from_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool_supply._reset_for_tests()
    cfg, _paths = _make_config_install(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    import shutil

    empty_path = tmp_path / "empty-path"
    empty_path.mkdir(exist_ok=True)
    if bwrap := shutil.which("bwrap"):
        (empty_path / "bwrap").symlink_to(bwrap)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    monkeypatch.setenv("PATH", str(empty_path))
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("MSRYZEN_DATA_DIR", raising=False)
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    observed_envs: list[dict[str, str]] = []

    def fake_run(argv, **kwargs):
        if argv[0] == "ldd":
            return subprocess.CompletedProcess(argv, 0, stdout="\tlibc.so.6 => /lib/libc.so.6\n", stderr="")
        observed_envs.append(dict(kwargs["env"]))
        inner = argv[argv.index("--") + 1 :] if "--" in argv else argv
        joined = " ".join(inner)
        if "wine" in joined:
            return subprocess.CompletedProcess(argv, 0, stdout="wine-11.23\n", stderr="")
        if "java" in joined:
            return subprocess.CompletedProcess(argv, 0, stdout="openjdk version 21.0.9\n", stderr="")
        if "sage" in joined:
            return subprocess.CompletedProcess(argv, 0, stdout="sage 0.14.6\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="TopPIC Suite 1.8.1 options\n", stderr="")

    _via_launcher(monkeypatch, fake_run)
    report = run_doctor(execute=True)

    assert report["ok"] is True, report
    assert report["summary"]["failed"] == 0
    assert report["summary"]["not_installed"] > 0

    by_name = {c["name"]: c for c in report["checks"]}
    for ok_item in ("wine", "wine-prefix", "java", "toppic-suite", "sage"):
        assert by_name[ok_item]["status"] == "pass"
    assert by_name["openms"]["status"] == "not_installed"
    assert by_name["msconvert"]["status"] == "not_installed"

    # Config-derived runs must not inject legacy /opt LD_LIBRARY_PATH.
    assert observed_envs
    for env in observed_envs:
        assert "/opt/openms3/lib" not in env.get("LD_LIBRARY_PATH", "")


def test_tools_doctor_config_derivation_never_uses_hardcoded_opt_paths_t5_red(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-5 red check: derived probes must never fall back to /opt or /usr/bin paths."""
    tool_supply._reset_for_tests()
    cfg, paths = _make_config_install(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    monkeypatch.delenv("MSRYZEN_DATA_DIR", raising=False)
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    derived = derive_probes_from_config(cfg)

    for probe in derived.probes:
        assert "/opt/" not in probe.artifact, f"hardcoded /opt path leaked into {probe}"
        assert probe.artifact != "/usr/bin/FLASHDeconv"
        for tok in probe.command:
            assert "/opt/" not in tok, f"hardcoded /opt path leaked into command of {probe}"

    # Remove the configured wine binary; doctor must FAIL even if /opt/wine/bin/wine exists under root.
    paths["wine"].unlink()
    _write_exe(tmp_path / "opt" / "wine" / "bin" / "wine")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    report = run_doctor(execute=False)

    assert report["ok"] is False
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["wine"]["status"] == "fail"
    assert by_name["wine"]["reason"] == "artifact is missing"
