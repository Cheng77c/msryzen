"""Tests for OpenMS share directory binding and OPENMS_DATA_PATH in toolsandbox."""
from __future__ import annotations

import inspect
import json
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from topdown_agent import tools_doctor
from topdown_agent.service import seccomp as seccomp_mod
from topdown_agent.service import toolsandbox

needs_bwrap = pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")
_HOST_FILEINFO = Path("/usr/bin/FileInfo")
_HOST_OPENMS_DATA = Path("/usr/share/OpenMS")
_HOST_FASTA = (
    Path(__file__).resolve().parents[2]
    / "topdown_agent"
    / "service"
    / "tooldefs"
    / "decoy-database"
    / "example"
    / "input.fasta"
)


def _ro_binds(argv: list[str]) -> list[tuple[str, str]]:
    detached = seccomp_mod.detach(argv)
    return [(detached[i + 1], detached[i + 2]) for i, tok in enumerate(detached) if tok == "--ro-bind"]


def _setenv_map(argv: list[str]) -> dict[str, str]:
    detached = seccomp_mod.detach(argv)
    return {detached[i + 1]: detached[i + 2] for i, tok in enumerate(detached) if tok == "--setenv"}


def _make_stub_openms(prefix: Path, *, name: str = "FileInfo", script_body: str) -> tuple[Path, Path]:
    (prefix / "bin").mkdir(parents=True, exist_ok=True)
    (prefix / "lib").mkdir(parents=True, exist_ok=True)
    (prefix / "lib" / "libOpenMS.so").write_text("", encoding="utf-8")
    share = prefix / "share" / "OpenMS"
    (share / "CHEMISTRY").mkdir(parents=True, exist_ok=True)
    (share / "CHEMISTRY" / "unimod.xml").write_text("<unimod/>\n", encoding="utf-8")
    exe = prefix / "bin" / name
    exe.write_text("#!/bin/sh\n" + script_body, encoding="utf-8")
    exe.chmod(0o755)
    return exe, share


@needs_bwrap
def test_stub_openms_prefix_mounts_share_and_sets_openms_data_path(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENMS_DATA_PATH", raising=False)
    prefix = tmp_path / "opt" / "openms3"
    out = tmp_path / "out"
    out.mkdir()
    script = (
        'if [ -z "$OPENMS_DATA_PATH" ] || [ ! -f "$OPENMS_DATA_PATH/CHEMISTRY/unimod.xml" ]; then\n'
        '  echo "OpenMS FATAL ERROR: Cannot find shared data!" >&2\n'
        "  exit 1\n"
        "fi\n"
        'echo "OPENMS_OK:$OPENMS_DATA_PATH"\n'
    )
    exe, share = _make_stub_openms(prefix, script_body=script)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(prefix)]))
    argv = toolsandbox.build_argv(["/usr/bin/prlimit", "--cpu=1", str(exe)], output_root=out, binary=str(exe))
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"OPENMS_OK:{share}" in proc.stdout
    assert (str(share), str(share)) in _ro_binds(argv)
    assert _setenv_map(argv).get("OPENMS_DATA_PATH") == str(share)


@needs_bwrap
def test_openms_stub_without_lib_still_gets_share_and_runs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENMS_DATA_PATH", raising=False)
    prefix = tmp_path / "opt" / "openms_nolib"
    out = tmp_path / "out"
    out.mkdir()
    script = (
        'if [ -z "$OPENMS_DATA_PATH" ] || [ ! -f "$OPENMS_DATA_PATH/CHEMISTRY/unimod.xml" ]; then\n'
        '  echo "Cannot find shared data!" >&2\n'
        "  exit 1\n"
        "fi\n"
        'echo "OPENMS_OK:$OPENMS_DATA_PATH"\n'
    )
    (prefix / "bin").mkdir(parents=True)
    share = prefix / "share" / "OpenMS"
    (share / "CHEMISTRY").mkdir(parents=True)
    (share / "CHEMISTRY" / "unimod.xml").write_text("<unimod/>\n", encoding="utf-8")
    exe = prefix / "bin" / "FileInfo"
    exe.write_text("#!/bin/sh\n" + script, encoding="utf-8")
    exe.chmod(0o755)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(prefix)]))
    argv = toolsandbox.build_argv([str(exe)], output_root=out, binary=str(exe))
    assert (str(share), str(share)) in _ro_binds(argv)
    assert _setenv_map(argv).get("OPENMS_DATA_PATH") == str(share)
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and f"OPENMS_OK:{share}" in proc.stdout, proc.stdout + proc.stderr


@needs_bwrap
def test_symlinked_openms_binary_resolves_prefix_share_and_mounts_target_dir(
    tmp_path: Path, monkeypatch
) -> None:
    """Symlinked executables inside allowlisted directories mount their real target dir read-only."""
    monkeypatch.delenv("OPENMS_DATA_PATH", raising=False)
    prefix = tmp_path / "opt" / "openms3"
    out = tmp_path / "out"
    out.mkdir()
    script = (
        '[ -f "$OPENMS_DATA_PATH/CHEMISTRY/unimod.xml" ] || { echo "Cannot find shared data!" >&2; exit 1; }\n'
        'echo "SYMLINK_OK:$OPENMS_DATA_PATH"\n'
    )
    real_exe, share = _make_stub_openms(prefix, name="FLASHDeconv", script_body=script)
    wrapper_dir = tmp_path / "local" / "bin"
    wrapper_dir.mkdir(parents=True)
    link_exe = wrapper_dir / "FLASHDeconv"
    link_exe.symlink_to(real_exe)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(wrapper_dir), str(prefix)]))
    argv = toolsandbox.build_argv([str(link_exe)], output_root=out, binary=str(link_exe))
    binds = _ro_binds(argv)
    assert (str(real_exe.parent), str(real_exe.parent)) in binds
    assert (str(share), str(share)) in binds
    assert _setenv_map(argv).get("OPENMS_DATA_PATH") == str(share)
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"SYMLINK_OK:{share}" in proc.stdout


@needs_bwrap
@pytest.mark.skipif(
    not (_HOST_FILEINFO.is_file() and _HOST_OPENMS_DATA.is_dir() and _HOST_FASTA.is_file()),
    reason="host OpenMS FileInfo or share/OpenMS not installed",
)
def test_real_host_fileinfo_receives_openms_data_path_and_runs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENMS_DATA_PATH", raising=False)
    out = tmp_path / "out"
    out.mkdir()
    fasta = tmp_path / "input.fasta"
    shutil.copy(_HOST_FASTA, fasta)
    argv = toolsandbox.build_argv(
        [str(_HOST_FILEINFO), "-in", str(fasta)],
        output_root=out,
        inputs=(fasta,),
        binary=str(_HOST_FILEINFO),
    )
    assert _setenv_map(argv).get("OPENMS_DATA_PATH") == "/usr/share/OpenMS"
    assert _setenv_map(argv).get("OPENMS_DATA_PATH") == getattr(toolsandbox, "DEFAULT_OPENMS_DATA_PATH", None)
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Number of sequences" in proc.stdout


@needs_bwrap
def test_openms_share_mount_is_read_only_inside_sandbox(tmp_path: Path, monkeypatch) -> None:
    prefix = tmp_path / "opt" / "openms3"
    out = tmp_path / "out"
    out.mkdir()
    script = (
        '[ -n "$OPENMS_DATA_PATH" ] && [ -f "$OPENMS_DATA_PATH/CHEMISTRY/unimod.xml" ] || '
        '{ echo "MISSING_SHARE" >&2; exit 1; }\n'
        'if echo tampered >> "$OPENMS_DATA_PATH/CHEMISTRY/unimod.xml" 2>/dev/null; then\n'
        '  echo "EXISTING_WRITTEN"\n'
        "  exit 1\n"
        "fi\n"
        'if echo created > "$OPENMS_DATA_PATH/new.txt" 2>/dev/null; then\n'
        '  echo "NEW_WRITTEN"\n'
        "  exit 1\n"
        "fi\n"
        'echo "READONLY_OK"\n'
    )
    exe, share = _make_stub_openms(prefix, script_body=script)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(prefix)]))
    argv = toolsandbox.build_argv([str(exe)], output_root=out, binary=str(exe))
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and "READONLY_OK" in proc.stdout, proc.stdout + proc.stderr
    assert (share / "CHEMISTRY" / "unimod.xml").read_text(encoding="utf-8") == "<unimod/>\n"
    assert not (share / "new.txt").exists()


@needs_bwrap
def test_non_openms_tool_clears_env_and_does_not_mount_share(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENMS_DATA_PATH", "/host/openms-leak")
    monkeypatch.setenv("LEAKY_SECRET", "sk-do-not-pass")
    out = tmp_path / "out"
    out.mkdir()
    py = shutil.which("python3") or "/usr/bin/python3"
    for cmd, binary in ((["/bin/sh", "-c", "env"], None), ([py, "-c", "import os; print(sorted(os.environ))"], py)):
        argv = toolsandbox.build_argv(cmd, output_root=out, binary=binary)
        detached = seccomp_mod.detach(argv)
        assert "--clearenv" in detached
        assert "OPENMS_DATA_PATH" not in _setenv_map(argv)
        assert "LEAKY_SECRET" not in detached and "/host/openms-leak" not in detached
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "OPENMS_DATA_PATH" not in proc.stdout and "LEAKY_SECRET" not in proc.stdout

    suite = tmp_path / "opt" / "suite"
    for sub in ("bin", "lib", "share"):
        (suite / sub).mkdir(parents=True)
    share_marker = suite / "share" / "marker.txt"
    share_marker.write_text("NO_SHARE\n", encoding="utf-8")
    non_openms = suite / "bin" / "other"
    non_openms.write_text(
        "#!/bin/sh\n"
        f'[ -e "{suite / "share"}" ] && echo SHARE_MOUNTED || echo SHARE_ABSENT\n'
        f'[ -e "{share_marker}" ] && echo MARKER_MOUNTED || echo MARKER_ABSENT\n'
        "env\n",
        encoding="utf-8",
    )
    non_openms.chmod(0o755)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(suite)]))
    suite_argv = toolsandbox.build_argv([str(non_openms)], output_root=out, binary=str(non_openms))
    assert str(suite / "share") not in suite_argv
    assert "OPENMS_DATA_PATH" not in _setenv_map(suite_argv)
    proc = subprocess.run(suite_argv, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SHARE_ABSENT" in proc.stdout and "SHARE_MOUNTED" not in proc.stdout
    assert "MARKER_ABSENT" in proc.stdout and "MARKER_MOUNTED" not in proc.stdout
    assert "OPENMS_DATA_PATH" not in proc.stdout and "LEAKY_SECRET" not in proc.stdout


@needs_bwrap
@pytest.mark.parametrize("escape_level", ["openms_dir", "share_dir"])
def test_openms_share_symlink_outside_prefix_is_never_mounted(
    tmp_path: Path, escape_level: str, monkeypatch
) -> None:
    monkeypatch.delenv("OPENMS_DATA_PATH", raising=False)
    outside = tmp_path / "outside_secret"
    (outside / "OpenMS").mkdir(parents=True)
    secret = outside / "marker.txt"
    secret.write_text("TOP_SECRET\n", encoding="utf-8")
    (outside / "OpenMS" / "marker.txt").write_text("TOP_SECRET\n", encoding="utf-8")

    prefix = tmp_path / "opt" / "openms_escape"
    (prefix / "bin").mkdir(parents=True)
    if escape_level == "openms_dir":
        (prefix / "share").mkdir()
        (prefix / "share" / "OpenMS").symlink_to(outside)
    else:
        (prefix / "share").symlink_to(outside)

    probe = prefix / "bin" / "FileInfo"
    probe.write_text(
        f'#!/bin/sh\n[ -e "{secret}" ] && echo ESCAPED_DIRECT\n'
        f'[ -e "{outside / "OpenMS" / "marker.txt"}" ] && echo ESCAPED_SUB\n'
        '[ -n "$OPENMS_DATA_PATH" ] && echo "GOT_ENV=$OPENMS_DATA_PATH"\n'
        'echo DONE\n',
        encoding="utf-8",
    )
    probe.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(prefix)]))
    argv = toolsandbox.build_argv([str(probe)], output_root=out, binary=str(probe))
    binds = _ro_binds(argv)
    assert all(str(outside) not in src and str(outside) not in dst for src, dst in binds)
    assert all(str(prefix / "share") not in src for src, _ in binds)
    assert str(outside) not in (_setenv_map(argv).get("OPENMS_DATA_PATH") or "")
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and "DONE" in proc.stdout, proc.stdout + proc.stderr
    assert "ESCAPED" not in proc.stdout and "GOT_ENV=" not in proc.stdout


@needs_bwrap
def test_openms_share_symlink_inside_prefix_resolves_within_bounds(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENMS_DATA_PATH", raising=False)
    prefix = tmp_path / "opt" / "openms_internal_link"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "share").mkdir()
    real_share = prefix / "data" / "OpenMS"
    (real_share / "CHEMISTRY").mkdir(parents=True)
    (real_share / "CHEMISTRY" / "unimod.xml").write_text("<unimod/>\n", encoding="utf-8")
    (prefix / "share" / "OpenMS").symlink_to(real_share)
    exe = prefix / "bin" / "FileInfo"
    exe.write_text(
        '#!/bin/sh\n[ -f "$OPENMS_DATA_PATH/CHEMISTRY/unimod.xml" ] && echo "INTERNAL_LINK_OK:$OPENMS_DATA_PATH"\n',
        encoding="utf-8",
    )
    exe.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(prefix)]))
    argv = toolsandbox.build_argv([str(exe)], output_root=out, binary=str(exe))
    assert (str(real_share), str(real_share)) in _ro_binds(argv)
    assert _setenv_map(argv).get("OPENMS_DATA_PATH") == str(real_share)
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and f"INTERNAL_LINK_OK:{real_share}" in proc.stdout, proc.stdout + proc.stderr


def test_tools_doctor_shares_openms_data_default_with_toolsandbox(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENMS_DATA_PATH", raising=False)
    expected_default = "/usr/share/OpenMS"
    assert getattr(toolsandbox, "DEFAULT_OPENMS_DATA_PATH", None) == expected_default
    assert getattr(toolsandbox, "OPENMS_DATA_ENV", None) == "OPENMS_DATA_PATH"
    assert getattr(tools_doctor, "DEFAULT_OPENMS_DATA_PATH", None) is toolsandbox.DEFAULT_OPENMS_DATA_PATH
    assert getattr(tools_doctor, "OPENMS_DATA_ENV", None) is toolsandbox.OPENMS_DATA_ENV
    openms_probe = next(p for p in tools_doctor.REQUIRED_PROBES if p.name == "openms-data")
    assert openms_probe.artifact == toolsandbox.DEFAULT_OPENMS_DATA_PATH
    assert '"/usr/share/OpenMS"' not in inspect.getsource(tools_doctor)

    binary = tmp_path / "tool"
    binary.write_text("stub", encoding="utf-8")
    seen_env: list[dict[str, str]] = []

    def fake_run(argv, *, timeout, env):
        seen_env.append(dict(env))
        return 0, "ok"

    monkeypatch.setattr(tools_doctor, "_run", fake_run)
    probe = tools_doctor.Probe(name="example", artifact=str(binary), command=("{artifact}",))
    report = tools_doctor.run_doctor(probes=(probe,), root=Path("/"))
    assert report["ok"] is True
    assert seen_env and seen_env[0]["OPENMS_DATA_PATH"] == toolsandbox.DEFAULT_OPENMS_DATA_PATH


def test_malformed_elf64_large_offset_does_not_crash_build_argv(tmp_path: Path, monkeypatch) -> None:
    prefix = tmp_path / "opt" / "badelf"
    (prefix / "bin").mkdir(parents=True)
    exe = prefix / "bin" / "tool"
    header = bytearray(64)
    header[0:4] = b"\x7fELF"
    header[4] = 2  # ELFCLASS64
    header[5] = 1  # ELFDATA2LSB
    struct.pack_into("<QIHHHHH", header, 40, (1 << 63) + 4096, 0, 64, 56, 1, 64, 1)
    exe.write_bytes(bytes(header))
    exe.chmod(0o755)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(prefix)]))
    out = tmp_path / "out"
    out.mkdir()
    assert toolsandbox._links_libopenms(exe) is False
    argv = toolsandbox.build_argv([str(exe)], output_root=out, binary=str(exe))
    assert "OPENMS_DATA_PATH" not in _setenv_map(argv)


def test_openms_share_symlink_to_prefix_itself_is_not_mounted(tmp_path: Path, monkeypatch) -> None:
    prefix = tmp_path / "opt" / "selflink_openms"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "share").mkdir()
    (prefix / "share" / "OpenMS").symlink_to(prefix)
    exe = prefix / "bin" / "FileInfo"
    exe.write_text("#!/bin/sh\necho OK\n", encoding="utf-8")
    exe.chmod(0o755)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(prefix)]))
    out = tmp_path / "out"
    out.mkdir()
    argv = toolsandbox.build_argv([str(exe)], output_root=out, binary=str(exe))
    binds = _ro_binds(argv)
    assert (str(prefix), str(prefix)) not in binds
    assert "OPENMS_DATA_PATH" not in _setenv_map(argv)
