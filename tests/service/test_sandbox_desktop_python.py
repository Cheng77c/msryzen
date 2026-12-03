"""Desktop-profile agent python shim PATH tests (Defect A)."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from topdown_agent.config import preflight, settings
from topdown_agent.service import sandbox


def _make_python_shim_dir(base: Path, target: Path, *, mode: int = 0o700) -> Path:
    shim = base / "agent-bin"
    shim.mkdir(parents=True, exist_ok=True)
    for name in ("python", "python3"):
        link = shim / name
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(str(target.resolve()), link)
    os.chmod(shim, mode)
    return shim


def test_desktop_path_prepends_private_python_bin_and_runs_core_interpreter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    state = tmp_path / "state"
    fake_core_bin = tmp_path / "fake-core" / "bin"
    fake_core_bin.mkdir(parents=True)
    # Place a sibling binary next to the core interpreter to confirm it is NOT exposed.
    sibling = fake_core_bin / "msryzen_only_sibling_tool"
    sibling.write_text("#!/bin/sh\necho leaked\n", encoding="utf-8")
    os.chmod(sibling, 0o755)
    core_py = fake_core_bin / "python"
    os.symlink(sys.executable, core_py)

    shim = _make_python_shim_dir(state, core_py)
    monkeypatch.setenv("STUDIO_DESKTOP_PYTHON_BIN", str(shim))

    argv = sandbox.build_direct_argv(
        command=(
            'printf "PATH=%s\\n" "$PATH"; '
            'printf "PY3=%s\\n" "$(command -v python3)"; '
            'printf "PY=%s\\n" "$(command -v python)"; '
            'printf "SIB=%s\\n" "$(command -v msryzen_only_sibling_tool || echo missing)"; '
            'python3 -c "import sys; print(sys.prefix)"; '
            'python -c "import sys; print(sys.prefix)"'
        ),
        cwd=str(ws),
    )
    path_entries = [a.split("=", 1)[1] for a in argv if a.startswith("PATH=")]
    assert len(path_entries) == 1
    parts = path_entries[0].split(os.pathsep)
    assert parts[0] == str(shim)
    assert parts[1:] == list(sandbox._SYSTEM_BIN)

    proc = subprocess.run(argv, capture_output=True, text=True, check=True, timeout=30)
    lines = proc.stdout.strip().splitlines()
    assert lines[0] == f"PATH={path_entries[0]}"
    assert lines[1] == f"PY3={shim / 'python3'}"
    assert lines[2] == f"PY={shim / 'python'}"
    assert lines[3] == "SIB=missing"
    # The shim points at the resolved interpreter (launcher contract), whose prefix can differ
    # from sys.prefix when the test runs inside a venv; compare with that interpreter directly.
    expected = subprocess.run(
        [str(core_py.resolve()), "-c", "import sys; print(sys.prefix)"],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip()
    assert lines[4] == expected
    assert lines[5] == expected


def test_desktop_path_drops_python_bin_inside_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    shim = _make_python_shim_dir(ws, Path(sys.executable))
    monkeypatch.setenv("STUDIO_DESKTOP_PYTHON_BIN", str(shim))

    argv = sandbox.build_direct_argv(command="true", cwd=str(ws))
    path_val = next(a.split("=", 1)[1] for a in argv if a.startswith("PATH="))
    assert str(shim) not in path_val.split(os.pathsep)
    assert path_val == sandbox.DESKTOP_PATH


@pytest.mark.parametrize("kind", ["relative", "missing", "symlink", "world_readable"])
def test_desktop_path_rejects_untrusted_python_bin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    if kind == "relative":
        raw = "relative/agent-bin"
    elif kind == "missing":
        raw = str(tmp_path / "does-not-exist")
    elif kind == "symlink":
        real_dir = _make_python_shim_dir(tmp_path / "real", Path(sys.executable))
        link_dir = tmp_path / "link-bin"
        os.symlink(str(real_dir), link_dir)
        raw = str(link_dir)
    else:
        bad_dir = _make_python_shim_dir(tmp_path / "bad", Path(sys.executable), mode=0o755)
        assert stat.S_IMODE(os.lstat(bad_dir).st_mode) == 0o755
        raw = str(bad_dir)

    monkeypatch.setenv("STUDIO_DESKTOP_PYTHON_BIN", raw)
    argv = sandbox.build_direct_argv(command="true", cwd=str(ws))
    path_val = next(a.split("=", 1)[1] for a in argv if a.startswith("PATH="))
    assert path_val == sandbox.DESKTOP_PATH


def test_server_sandbox_profile_ignores_desktop_python_bin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    shim = _make_python_shim_dir(tmp_path / "state", Path(sys.executable))
    monkeypatch.setenv("STUDIO_DESKTOP_PYTHON_BIN", str(shim))
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)

    bwrap = shutil.which("bwrap") or "/usr/bin/bwrap"
    argv = sandbox.build_bwrap_argv(
        bwrap=bwrap,
        command="echo ok",
        allow_write=[str(ws)],
        deny_read=[],
        deny_write=[],
        cwd=str(ws),
    )
    assert str(shim) not in " ".join(argv)


def test_settings_and_preflight_echo_desktop_python_bin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shim = _make_python_shim_dir(tmp_path / "state", Path(sys.executable))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("LLM_PREFLIGHT_PROBE", "0")
    monkeypatch.setenv("STUDIO_DESKTOP_PYTHON_BIN", str(shim))
    settings.get_settings.cache_clear()
    try:
        assert settings.studio_desktop_python_bin() == shim
        assert settings.get_settings().desktop_python_bin == shim
        assert settings.echoed_env()["STUDIO_DESKTOP_PYTHON_BIN"] == str(shim)
        items = {i.domain: i for i in preflight.build_report(probe=False).items}
        assert items["STUDIO_DESKTOP_PYTHON_BIN"].fields == {"value": str(shim), "source": "env"}
    finally:
        settings.get_settings.cache_clear()
