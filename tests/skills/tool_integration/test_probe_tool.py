"""Unit tests for tool-integration probe_tool.py (L5S sections 2.5, 2.8, Attack A4)."""
from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "topdown_agent/skills/tool-integration/scripts/probe_tool.py"
DECOY_INI = Path(__file__).resolve().parent / "fixtures" / "DecoyDemo.ini"


def _run(ws: Path, *args: str, path_env: str = "/usr/bin:/bin") -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ws,
        capture_output=True,
        text=True,
        env={"PATH": path_env, "PYTHONPATH": ""},
    )
    return proc.returncode, json.loads(proc.stdout) if proc.stdout.strip() else {}


def _write_pe(target: Path, *, plus: bool = False, extra: bytes = b"") -> Path:
    buf = bytearray(0x200)
    buf[0:2] = b"MZ"
    e_lfanew = 0x80
    buf[0x3C:0x40] = e_lfanew.to_bytes(4, "little")
    buf[e_lfanew:e_lfanew + 4] = b"PE\x00\x00"
    opt_off = e_lfanew + 24
    buf[opt_off:opt_off + 2] = (0x20B if plus else 0x10B).to_bytes(2, "little")
    target.write_bytes(bytes(buf) + extra)
    return target


def _write_exec_script(target: Path, body: str) -> Path:
    target.write_text(body, encoding="utf-8")
    target.chmod(target.stat().st_mode | stat.S_IXUSR)
    return target


def _load_module():
    spec = importlib.util.spec_from_file_location("probe_tool_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_probe_elf_binary_records_bash_sandbox_scope(tmp_path: Path) -> None:
    elf = tmp_path / "dummy_elf"
    elf.write_bytes(b"\x7fELF" + b"\x02\x01\x01\x00" + b"\x00" * 56)
    rc, env = _run(tmp_path, "--program", str(elf), "--name", "dummy-elf", "--source-url", "https://example.org/elf")
    assert rc == 0 and env["ok"], env
    data = env["data"]
    assert data["kind"] == "elf"
    assert data["needs_wine"] is False
    assert data["scope"] == "bash_sandbox"
    assert data["source_url"] == "https://example.org/elf"
    assert len(data["sha256"]) == 64 and data["size_bytes"] == 64
    probe_json = tmp_path / ".msryzen" / "integrations" / "dummy-elf" / "probe.json"
    assert probe_json.is_file()
    saved = json.loads(probe_json.read_text(encoding="utf-8"))
    assert saved["scope"] == "bash_sandbox"


@pytest.mark.parametrize("plus", [False, True])
def test_probe_pe_sets_needs_wine(tmp_path: Path, plus: bool) -> None:
    exe = _write_pe(tmp_path / "win_tool.exe", plus=plus)
    rc, env = _run(tmp_path, "--program", str(exe), "--name", "win-tool")
    assert rc == 0 and env["ok"], env
    assert env["data"]["kind"] == "pe32"
    assert env["data"]["needs_wine"] is True
    assert env["data"]["scope"] == "bash_sandbox"


@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ("nsis-setup.exe", b"NSIS payload NullsoftInst end"),
        ("inno-setup.exe", b"Inno Setup Setup Data (6.2)"),
    ],
)
def test_probe_rejects_pe_installers(tmp_path: Path, filename: str, payload: bytes) -> None:
    installer = _write_pe(tmp_path / filename, extra=payload)
    rc, env = _run(tmp_path, "--program", str(installer), "--name", "win-installer")
    assert rc == 1 and not env["ok"]
    assert env["error_code"] == "INSTALLER_NOT_SUPPORTED"
    assert env["needs_human"] is True


def test_probe_rejects_msi_installer(tmp_path: Path) -> None:
    msi = tmp_path / "setup.msi"
    msi.write_bytes(b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1" + b"\x00" * 512)
    rc, env = _run(tmp_path, "--program", str(msi), "--name", "msi-installer")
    assert rc == 1 and not env["ok"]
    assert env["error_code"] == "INSTALLER_NOT_SUPPORTED"
    assert env["needs_human"] is True


def test_probe_jar_archive(tmp_path: Path) -> None:
    jar = tmp_path / "app.jar"
    with zipfile.ZipFile(jar, "w") as zf:
        zf.writestr("META-INF/MANIFEST.MF", "Manifest-Version: 1.0\nMain-Class: Demo\n")
    rc, env = _run(tmp_path, "--program", str(jar), "--name", "java-app")
    assert rc == 0 and env["ok"], env
    assert env["data"]["kind"] == "jar"
    assert env["data"]["needs_wine"] is False


def test_probe_shebang_script_and_path_lookup(tmp_path: Path) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _write_exec_script(
        bindir / "mycli",
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'mycli 2.1'; exit 0; fi\n"
        "echo 'Usage: mycli --in FILE'\n",
    )
    rc, env = _run(tmp_path, "--program", "mycli", "--name", "mycli", path_env=f"{bindir}:/usr/bin:/bin")
    assert rc == 0 and env["ok"], env
    data = env["data"]
    assert data["kind"] == "script"
    assert "2.1" in data["version_text"]
    help_info = data["introspection"]["help"]
    assert (tmp_path / help_info["path"]).is_file()


def test_probe_openms_tool_writes_ini_and_points_to_scaffold(tmp_path: Path) -> None:
    ini_text = DECOY_INI.read_text(encoding="utf-8")
    tool = _write_exec_script(
        tmp_path / "DecoyDemo",
        f"#!/bin/sh\nif [ \"$1\" = \"-write_ini\" ]; then cat <<'EOF' > \"$2\"\n{ini_text}\nEOF\nexit 0\nfi\n"
        "echo 'DecoyDemo 3.1'\n",
    )
    rc, env = _run(tmp_path, "--program", str(tool), "--name", "decoy-demo")
    assert rc == 0 and env["ok"], env
    data = env["data"]
    assert data["kind"] == "openms"
    ini_rel = data["introspection"]["write_ini"]["path"]
    assert (tmp_path / ini_rel).is_file()
    assert "scaffold_manifest.py" in env["next"] and "--openms-ini" in env["next"]


def test_probe_missing_program_and_non_program(tmp_path: Path) -> None:
    rc, env = _run(tmp_path, "--program", "/no/such/binary", "--name", "nope")
    assert rc == 1 and env["error_code"] == "PROGRAM_NOT_FOUND"
    note = tmp_path / "readme.txt"
    note.write_text("plain text, not executable\n", encoding="utf-8")
    rc2, env2 = _run(tmp_path, "--program", str(note), "--name", "not-prog")
    assert rc2 == 1 and env2["error_code"] == "NOT_A_PROGRAM"


def test_probe_rejects_outside_workspace_output(tmp_path: Path) -> None:
    tool = _write_exec_script(tmp_path / "tool.sh", "#!/bin/sh\necho ok\n")
    rc, env = _run(tmp_path, "--program", str(tool), "--name", "../../outside")
    assert rc == 1 and env["error_code"] == "OUT_PATH_OUTSIDE_WORKSPACE"
    rc2, env2 = _run(tmp_path, "--program", str(tool), "--name", "safe-name", "--out-dir", "/etc/evil_out")
    assert rc2 == 1 and env2["error_code"] == "OUT_PATH_OUTSIDE_WORKSPACE"


def test_probe_write_ini_timeout_completes_gracefully(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    mod = _load_module()
    monkeypatch.setattr(mod, "INTROSPECTION_TIMEOUT_S", 0.2)
    monkeypatch.chdir(tmp_path)
    tool = _write_exec_script(
        tmp_path / "slow_ini.sh",
        "#!/bin/sh\nif [ \"$1\" = \"-write_ini\" ]; then sleep 5; exit 0; fi\n"
        "if [ \"$1\" = \"--help\" ]; then echo 'slow usage'; exit 0; fi\nexit 0\n",
    )
    rc = mod.main(["--program", os.fspath(tool), "--name", "slow-tool"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["ok"], out
    assert out["data"]["introspection"]["write_ini"]["timed_out"] is True
    assert out["data"]["kind"] == "script"
