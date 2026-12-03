"""Tests for launcher creation of the private agent python shim directory."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from tests.launcher.conftest import make_fake_runtime, make_test_paths
from topdown_agent.launcher.config_gen import (
    LaunchContext,
    build_service_specs,
    ensure_agent_python_bin,
)
from topdown_agent.launcher.paths import LauncherError
from topdown_agent.launcher.ports import PortSet


def test_ensure_agent_python_bin_creates_private_dir_with_only_python_symlinks(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path / "路径 空间")
    runtime = make_fake_runtime(paths.data_dir)

    shim_dir = ensure_agent_python_bin(runtime.core_python, paths.agent_bin_dir)

    assert shim_dir == paths.state_dir / "agent-bin"
    st = os.lstat(shim_dir)
    assert stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode)
    assert stat.S_IMODE(st.st_mode) == 0o700
    assert st.st_uid == os.getuid()
    entries = sorted(p.name for p in shim_dir.iterdir())
    assert entries == ["python", "python3"]
    for name in ("python", "python3"):
        link = shim_dir / name
        assert link.is_symlink()
        assert Path(os.readlink(link)) == runtime.core_python.resolve()


def test_ensure_agent_python_bin_prunes_stray_entries_and_updates_on_runtime_switch(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    rt1 = make_fake_runtime(paths.data_dir, name="runtime-0.2.0-111111111111")
    rt2 = make_fake_runtime(paths.data_dir, name="runtime-0.2.1-222222222222")

    shim_dir = ensure_agent_python_bin(rt1.core_python, paths.agent_bin_dir)
    (shim_dir / "pip").write_text("stray", encoding="utf-8")
    stray_sub = shim_dir / "stray_dir"
    stray_sub.mkdir()
    (stray_sub / "x").write_text("y", encoding="utf-8")

    ensure_agent_python_bin(rt2.core_python, paths.agent_bin_dir)

    assert sorted(p.name for p in shim_dir.iterdir()) == ["python", "python3"]
    for name in ("python", "python3"):
        assert Path(os.readlink(shim_dir / name)) == rt2.core_python.resolve()


def test_ensure_agent_python_bin_refuses_symlinked_dir(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    outside = tmp_path / "outside"
    outside.mkdir()
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(str(outside), paths.agent_bin_dir)

    with pytest.raises(LauncherError, match="symlink"):
        ensure_agent_python_bin(runtime.core_python, paths.agent_bin_dir)


def test_build_service_specs_wires_desktop_python_bin_to_backend_only(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path / "状态 目录")
    runtime = make_fake_runtime(paths.data_dir)
    workspace = tmp_path / "工作 目录"
    workspace.mkdir()
    ctx = LaunchContext(
        runtime=runtime,
        paths=paths,
        ports=PortSet.from_base(51010),
        workspace=workspace,
        token="a" * 64,
        home=tmp_path / "home",
        username="tester",
    )

    specs = build_service_specs(ctx)
    be_env = specs["backend"].env
    fe_env = specs["frontend"].env
    vw_env = specs["viewer"].env

    assert be_env["STUDIO_DESKTOP_PYTHON_BIN"] == str(paths.agent_bin_dir)
    assert "STUDIO_DESKTOP_PYTHON_BIN" not in fe_env
    assert "STUDIO_DESKTOP_PYTHON_BIN" not in vw_env
    assert sorted(p.name for p in paths.agent_bin_dir.iterdir()) == ["python", "python3"]
