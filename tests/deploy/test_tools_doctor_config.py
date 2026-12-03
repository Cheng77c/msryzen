"""Unit tests for config-derived tools_doctor probes and hardcoded-path regression checks."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from topdown_agent import tools_doctor
from topdown_agent.platform_layer import proc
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
    msconvert_exe = base / "topdown" / "ProteoWizard_Win" / "msconvert.exe"
    msconvert_exe.parent.mkdir(parents=True, exist_ok=True)
    msconvert_exe.write_bytes(b"MZ")
    topfd_bin = _write_exe(base / "topdown" / "toppic-suite" / "bin" / "topfd")
    toppic_bin = _write_exe(base / "topdown" / "toppic-suite" / "bin" / "toppic")
    openms_share = base / "topdown" / "openms" / "share" / "OpenMS"
    openms_share.mkdir(parents=True, exist_ok=True)
    prefix = base / "state" / "wine"
    (prefix / "drive_c").mkdir(parents=True, exist_ok=True)
    (prefix / "system.reg").write_text("WINE\n", encoding="utf-8")
    (prefix / "user.reg").write_text("WINE\n", encoding="utf-8")

    cfg = base / "run" / "tool_service.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        f"""
[tools.msconvert]
launcher = "{wine_bin}"
binary = "{msconvert_exe}"
version = "3.0.26058"

[tools.topfd]
binary = "{topfd_bin}"
version = "1.8.1"

[tools.toppic]
binary = "{toppic_bin}"
version = "1.8.1"

[env]
WINEPREFIX = "{prefix}"
WINEDEBUG = "-all"
WINEDLLOVERRIDES = "mshtml=d"
OPENMS_DATA_PATH = "{openms_share}"
""",
        encoding="utf-8",
    )
    return cfg, {
        "wine": wine_bin,
        "msconvert": msconvert_exe,
        "topfd": topfd_bin,
        "toppic": toppic_bin,
        "openms_share": openms_share,
        "prefix": prefix,
    }


def test_tools_doctor_derives_probes_from_tool_service_config_and_marks_uninstalled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, paths = _make_config_install(tmp_path)
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)  # the assertion is about what doctor adds
    observed_envs: list[dict[str, str]] = []

    def fake_run(argv, **kwargs):
        if argv[0] == "ldd":
            return subprocess.CompletedProcess(argv, 0, stdout="\tlibc.so.6 => /lib/libc.so.6\n", stderr="")
        observed_envs.append(dict(kwargs["env"]))
        joined = " ".join(argv)
        if "--version" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="wine-11.23\n", stderr="")
        if "msconvert.exe" in joined:
            return subprocess.CompletedProcess(
                argv, 0, stdout="Usage: msconvert\nProteoWizard release: 3.0.26058\n", stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="TopPIC Suite 1.8.1 options\n", stderr="")

    _via_launcher(monkeypatch, fake_run)
    report = run_doctor(execute=True)

    assert report["ok"] is True
    assert report["summary"]["failed"] == 0
    assert report["summary"]["not_installed"] > 0

    by_name = {c["name"]: c for c in report["checks"]}
    for ok_tool in ("wine", "wine-prefix", "openms-data", "msconvert", "topfd", "toppic"):
        assert by_name[ok_tool]["status"] == "pass"
    for uninstalled in ("pbfgen", "sage", "percolator", "rscript", "java", "dotnet8"):
        assert by_name[uninstalled]["status"] == "not_installed"

    # Config-derived runs must not inject legacy /opt LD_LIBRARY_PATH.
    assert observed_envs
    for env in observed_envs:
        assert "/opt/openms3/lib" not in env.get("LD_LIBRARY_PATH", "")
        assert env["OPENMS_DATA_PATH"] == str(paths["openms_share"])


def test_tools_doctor_config_derivation_never_uses_hardcoded_opt_paths_t5_red(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-5 red check: derived probes must never fall back to /opt or /usr/bin paths."""
    cfg, paths = _make_config_install(tmp_path)
    derived = derive_probes_from_config(cfg)

    for probe in derived.probes:
        assert "/opt/" not in probe.artifact, f"hardcoded /opt path leaked into {probe}"
        assert probe.artifact != "/usr/bin/FLASHDeconv"
        for tok in probe.command:
            assert "/opt/" not in tok, f"hardcoded /opt path leaked into command of {probe}"

    # Remove the configured topfd binary; doctor must FAIL even if /opt/toppic-suite/bin/topfd exists under root.
    paths["topfd"].unlink()
    _write_exe(tmp_path / "opt" / "toppic-suite" / "bin" / "topfd")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    report = run_doctor(execute=False)

    assert report["ok"] is False
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["topfd"]["status"] == "fail"
    assert by_name["topfd"]["reason"] == "artifact is missing"
