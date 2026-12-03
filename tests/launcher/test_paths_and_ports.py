"""Unit tests for launcher path resolution, socket length fallback, runtime discovery, and port selection."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.config.settings import LauncherEnv, launcher_env
from topdown_agent.launcher.paths import (
    PG_SOCKET_MAX_BYTES,
    LauncherError,
    load_current_runtime,
    pg_socket_path_bytes,
    resolve_paths,
)
from topdown_agent.launcher.ports import BASE_PORT, PortSet, read_ports, select_port_group, write_ports


def test_resolve_paths_uses_xdg_dirs_when_set(tmp_path: Path) -> None:
    env = LauncherEnv(
        xdg_data_home=tmp_path / "data",
        xdg_state_home=tmp_path / "state",
        xdg_runtime_dir=tmp_path / "run",
    )
    paths = resolve_paths(env, home=tmp_path / "home", uid=1001, tmp_root=tmp_path / "tmp")
    assert paths.data_dir == tmp_path / "data" / "msryzen"
    assert paths.state_dir == tmp_path / "state" / "msryzen"
    assert paths.run_dir == tmp_path / "run" / "msryzen"
    assert paths.run_dir_from_xdg is True
    assert paths.pg_sock_dir == tmp_path / "run" / "msryzen" / "pg"
    assert paths.pg_sock_fallback is False
    assert pg_socket_path_bytes(paths.pg_sock_dir) < PG_SOCKET_MAX_BYTES


def test_resolve_paths_falls_back_to_state_run_when_xdg_runtime_unset(tmp_path: Path) -> None:
    short_home = Path("/tmp/u1")
    env = LauncherEnv(xdg_data_home=None, xdg_state_home=None, xdg_runtime_dir=None)
    paths = resolve_paths(env, home=short_home, uid=1001, tmp_root=tmp_path)
    assert paths.data_dir == short_home / ".local" / "share" / "msryzen"
    assert paths.state_dir == short_home / ".local" / "state" / "msryzen"
    assert paths.run_dir == short_home / ".local" / "state" / "msryzen" / "run"
    assert paths.run_dir_from_xdg is False
    assert paths.pg_sock_fallback is False


def test_resolve_paths_uses_short_socket_fallback_for_long_state_path(tmp_path: Path) -> None:
    deep_state = tmp_path / ("very_long_segment_" * 5) / "中文状态"
    env = LauncherEnv(xdg_state_home=deep_state, xdg_runtime_dir=None)
    paths = resolve_paths(env, home=tmp_path, uid=1001, tmp_root=Path("/tmp"))
    assert paths.run_dir == deep_state / "msryzen" / "run"
    assert paths.pg_sock_fallback is True
    assert paths.pg_sock_dir.parent == Path("/tmp")
    assert pg_socket_path_bytes(paths.pg_sock_dir) < PG_SOCKET_MAX_BYTES


def test_launcher_env_reads_xdg_and_display_vars(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "s"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "r"))
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    env = launcher_env()
    assert env.xdg_data_home == tmp_path / "d"
    assert env.xdg_state_home == tmp_path / "s"
    assert env.xdg_runtime_dir == tmp_path / "r"
    assert env.has_graphical_session is True

    monkeypatch.delenv("DISPLAY")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert launcher_env().has_graphical_session is True

    monkeypatch.delenv("WAYLAND_DISPLAY")
    assert launcher_env().has_graphical_session is False


def test_load_current_runtime_valid_and_invalid_cases(tmp_path: Path) -> None:
    data_dir = tmp_path / "msryzen"
    rt_dir = data_dir / "runtime-0.2.0-abc"
    rt_dir.mkdir(parents=True)
    (data_dir / "current.json").write_text(
        json.dumps({"current": "runtime-0.2.0-abc", "previous": None}),
        encoding="utf-8",
    )
    layout = load_current_runtime(data_dir)
    assert layout.name == "runtime-0.2.0-abc"
    assert layout.previous is None
    assert layout.root == rt_dir

    (data_dir / "current.json").write_text(json.dumps({"current": "../escape", "previous": None}), encoding="utf-8")
    with pytest.raises(LauncherError, match="invalid path"):
        load_current_runtime(data_dir)

    (data_dir / "current.json").write_text(json.dumps({"current": "missing-rt", "previous": None}), encoding="utf-8")
    with pytest.raises(LauncherError, match="does not exist"):
        load_current_runtime(data_dir)


def test_select_port_group_returns_default_when_all_free() -> None:
    ports = select_port_group(probe=lambda _p: True)
    assert ports == PortSet(base=BASE_PORT, frontend=51003, backend=51004, viewer=51005)


@pytest.mark.parametrize("busy_port", [51003, 51004, 51005])
def test_select_port_group_moves_whole_group_when_any_port_busy(busy_port: int) -> None:
    ports = select_port_group(probe=lambda p: p != busy_port)
    assert ports == PortSet(base=51010, frontend=51013, backend=51014, viewer=51015)


def test_select_port_group_skips_multiple_busy_groups_and_fails_when_exhausted() -> None:
    busy = {51004, 51015, 51023}
    ports = select_port_group(probe=lambda p: p not in busy)
    assert ports == PortSet(base=51030, frontend=51033, backend=51034, viewer=51035)

    with pytest.raises(LauncherError, match="no free port group"):
        select_port_group(probe=lambda _p: False, max_groups=5)


def test_ports_json_round_trip(tmp_path: Path) -> None:
    ports_file = tmp_path / "ports.json"
    ports = PortSet.from_base(51020)
    sock_dir = tmp_path / "pg"
    write_ports(ports_file, ports, sock_dir)
    loaded = read_ports(ports_file)
    assert loaded == (ports, sock_dir)
