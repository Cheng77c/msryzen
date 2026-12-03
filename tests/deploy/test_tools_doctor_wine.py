from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from topdown_agent import tools_doctor
from topdown_agent.platform_layer import proc
from topdown_agent.tools_doctor import Probe, _missing_libraries, build_wine_probes, run_doctor


def _via_launcher(monkeypatch: pytest.MonkeyPatch, fake_run) -> None:
    def run_sync(argv, **kwargs):
        done = fake_run(list(argv), **kwargs)
        return (
            proc.Outcome(reason=proc.EXITED, exit_code=done.returncode, wall_seconds=0.0),
            done.stdout.encode(),
            done.stderr.encode(),
        )

    monkeypatch.setattr(tools_doctor.proc, "run_sync", run_sync)


def _make_wow64_wine_tree(root: Path) -> Path:
    wine_root = root / "modules" / "wine-abc123"
    bin_dir = wine_root / "bin"
    unix_dir = wine_root / "lib" / "wine" / "x86_64-unix"
    bin_dir.mkdir(parents=True)
    unix_dir.mkdir(parents=True)
    for rel in ("bin/wine", "bin/wineserver"):
        binary = wine_root / rel
        binary.write_bytes(b"\x7fELFfake-bin")
        binary.chmod(0o755)
    for so_name in ("ntdll.so", "win32u.so", "ws2_32.so", "winex11.so", "winealsa.so"):
        so_path = unix_dir / so_name
        so_path.write_bytes(b"\x7fELFfake-so")
        so_path.chmod(0o755)
    return wine_root


def _make_ready_prefix(prefix: Path) -> None:
    (prefix / "drive_c").mkdir(parents=True, exist_ok=True)
    (prefix / "system.reg").write_text("WINE REGISTRY Version 2\n", encoding="utf-8")
    (prefix / "user.reg").write_text("WINE REGISTRY Version 2\n", encoding="utf-8")


def test_missing_libraries_filters_bundled_unix_libs_and_keeps_real_missing(tmp_path: Path) -> None:
    wine_root = _make_wow64_wine_tree(tmp_path)
    unix_dir = wine_root / "lib" / "wine" / "x86_64-unix"
    ldd_output = (
        "\tntdll.so => not found\n"
        "\twin32u.so => not found\n"
        "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0000000000)\n"
    )

    # Without bundled_dirs, the old behavior falsely reports Wine's own sibling libraries.
    assert _missing_libraries(ldd_output) == ["ntdll.so", "win32u.so"]
    assert _missing_libraries(ldd_output, bundled_dirs=[unix_dir]) == []

    # T-5 red check: a genuinely missing host library is still reported.
    with_real_missing = ldd_output + "\tlibgcc_s.so.1 => not found\n"
    assert _missing_libraries(with_real_missing, bundled_dirs=[unix_dir]) == ["libgcc_s.so.1"]


def test_wow64_wine_probe_ignores_optional_plugins_and_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wine_root = _make_wow64_wine_tree(tmp_path)
    unix_dir = wine_root / "lib" / "wine" / "x86_64-unix"
    wine_bin = wine_root / "bin" / "wine"
    ldd_targets: list[tuple[str, str]] = []

    def fake_run(argv, **kwargs):
        if argv[0] == "ldd":
            target = argv[1]
            ldd_targets.append((target, kwargs["env"].get("LD_LIBRARY_PATH", "")))
            if Path(target).name in {"winex11.so", "winealsa.so"}:
                return subprocess.CompletedProcess(
                    argv, 0, stdout="\tlibX11.so.6 => not found\n\tntdll.so => not found\n", stderr=""
                )
            return subprocess.CompletedProcess(
                argv, 0, stdout="\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6\n", stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="wine-11.23\n", stderr="")

    _via_launcher(monkeypatch, fake_run)
    probe = Probe("wine", str(wine_bin), ("{artifact}", "--version"), r"wine-", executable=True, dynamic=True)

    report = run_doctor(probes=(probe,), root=Path("/"))

    assert report["ok"] is True
    checked_names = [Path(target).name for target, _ in ldd_targets]
    assert checked_names == ["wine", "wineserver", "ntdll.so"]
    assert all(str(unix_dir) in ld_path for _, ld_path in ldd_targets)


def test_wow64_wine_probe_fails_when_core_ntdll_misses_host_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wine_root = _make_wow64_wine_tree(tmp_path)
    wine_bin = wine_root / "bin" / "wine"

    def fake_run(argv, **kwargs):
        if argv[0] == "ldd" and Path(argv[1]).name == "ntdll.so":
            return subprocess.CompletedProcess(
                argv, 0, stdout="\tlibgcc_s.so.1 => not found\n", stderr=""
            )
        if argv[0] == "ldd":
            return subprocess.CompletedProcess(
                argv, 0, stdout="\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6\n", stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="wine-11.23\n", stderr="")

    _via_launcher(monkeypatch, fake_run)
    probe = Probe("wine", str(wine_bin), ("{artifact}", "--version"), r"wine-", executable=True, dynamic=True)

    report = run_doctor(probes=(probe,), root=Path("/"))

    assert report["ok"] is False
    assert report["checks"][0]["reason"] == "unresolved dynamic libraries"
    assert report["checks"][0]["missing_libraries"] == ["libgcc_s.so.1"]


def test_system_wine_shell_wrapper_skips_ldd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wine_wrapper = tmp_path / "bin" / "wine"
    wine_wrapper.parent.mkdir(parents=True)
    wine_wrapper.write_text("#!/bin/sh -e\nexec /usr/lib/wine/wine64 \"$@\"\n", encoding="utf-8")
    wine_wrapper.chmod(0o755)
    ldd_called = False

    def fake_run(argv, **kwargs):
        nonlocal ldd_called
        if argv[0] == "ldd":
            ldd_called = True
            return subprocess.CompletedProcess(argv, 1, stdout="\tnot a dynamic executable\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="wine-9.0\n", stderr="")

    _via_launcher(monkeypatch, fake_run)
    probe = Probe("wine", str(wine_wrapper), ("{artifact}", "--version"), r"wine-", executable=True, dynamic=True)

    report = run_doctor(probes=(probe,), root=Path("/"))

    assert report["ok"] is True
    assert ldd_called is False


def test_wine_prefix_probe_detects_incomplete_prefix_on_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = tmp_path / "state \u72b6\u6001" / "wine \u524d\u7f00"
    prefix.mkdir(parents=True)
    monkeypatch.setenv("WINEPREFIX", str(prefix))
    probe = Probe("wine-prefix", "$WINEPREFIX", directory=True)

    # T-5 red check: empty directory fails when execute=True.
    incomplete = run_doctor(probes=(probe,), root=Path("/"), execute=True)
    assert incomplete["ok"] is False
    assert incomplete["checks"][0]["reason"] == "wine prefix is incomplete or not initialized"

    _make_ready_prefix(prefix)
    complete = run_doctor(probes=(probe,), root=Path("/"), execute=True)
    assert complete["ok"] is True


def test_wine_probe_sanitizes_dead_display_and_unset_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wine_root = _make_wow64_wine_tree(tmp_path / "space \u6d4b\u8bd5")
    wine_bin = wine_root / "bin" / "wine"
    prefix = tmp_path / "state \u72b6\u6001" / "wine-prefix"
    _make_ready_prefix(prefix)
    pwiz = tmp_path / "pwiz"
    ip_dir = tmp_path / "ip"
    pwiz.mkdir()
    ip_dir.mkdir()
    (pwiz / "msconvert.exe").write_text("exe", encoding="utf-8")
    for exe in ("PbfGen.exe", "ProMex.exe", "MSPathFinderT.exe"):
        (ip_dir / exe).write_text("exe", encoding="utf-8")

    monkeypatch.setenv("WINEPREFIX", str(prefix))
    monkeypatch.setenv("DISPLAY", ":99")
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.delenv("WINEDLLOVERRIDES", raising=False)
    observed_envs: list[dict[str, str]] = []

    def fake_run(argv, **kwargs):
        if argv[0] == "ldd":
            return subprocess.CompletedProcess(argv, 0, stdout="\tlibc.so.6 => /lib/libc.so.6\n", stderr="")
        observed_envs.append(dict(kwargs["env"]))
        if "--version" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="wine-11.23\n", stderr="")
        if "msconvert.exe" in argv[1]:
            return subprocess.CompletedProcess(
                argv, 0, stdout="Usage: msconvert\nProteoWizard release: 3.0.26058\n", stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout=f"Usage: {Path(argv[1]).name}\n", stderr="")

    _via_launcher(monkeypatch, fake_run)
    probes = build_wine_probes(
        wine_bin=wine_bin,
        proteowizard_dir=pwiz,
        informed_proteomics_dir=ip_dir,
    )
    report = run_doctor(probes=probes, root=Path("/"), execute=True)

    assert report["ok"] is True
    assert report["summary"] == {"passed": 6, "failed": 0, "total": 6}
    assert len(observed_envs) == 5
    for env in observed_envs:
        assert "DISPLAY" not in env
        assert env["WINEDLLOVERRIDES"] == "mshtml=d"
        assert env["WINEDEBUG"] == "-all"
        assert env["HOME"] == str(prefix.parent)


def test_wine_prefix_probe_handles_unresolvable_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WINEPREFIX", raising=False)

    def fail_home(_cls):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", classmethod(fail_home))
    probe = Probe("wine-prefix", "$WINEPREFIX", directory=True)

    report = run_doctor(probes=(probe,), root=Path("/"), execute=False)

    assert report["ok"] is False
    assert report["checks"][0]["reason"] == "artifact is missing"
