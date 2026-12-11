"""Tests for stepwise symlink resolution before '..' normalization in workspace.paths."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._links import symlink_or_skip
from topdown_agent.workspace import paths as ws_paths


def test_resolve_stepwise_resolves_symlink_before_dotdot(tmp_path: Path) -> None:
    """Resolving links before '..' reveals escapes that lexical normpath would hide."""
    own = tmp_path / "own"
    other = tmp_path / "other"
    nested = other / "nested"
    own.mkdir()
    nested.mkdir(parents=True)
    secret = other / "secret.txt"
    secret.write_text("secret", encoding="utf-8")

    link = own / "link"
    symlink_or_skip(link, nested, target_is_directory=True)

    assert ws_paths._resolve_stepwise(link / "..") == other.resolve()
    assert ws_paths._resolve_stepwise(link / ".." / "secret.txt") == secret.resolve()

    hop_one = own / "hop1"
    hop_two = other / "hop2"
    deep = tmp_path / "outside" / "sub" / "leaf"
    deep.mkdir(parents=True)
    (tmp_path / "outside" / "target.txt").write_text("ok", encoding="utf-8")
    symlink_or_skip(hop_two, deep, target_is_directory=True)
    symlink_or_skip(hop_one, hop_two, target_is_directory=True)

    assert ws_paths._resolve_stepwise(hop_one / ".." / ".." / "target.txt") == (
        tmp_path / "outside" / "target.txt"
    ).resolve()


def test_resolve_stepwise_handles_dangling_relative_and_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dangling links, relative '..' paths, and symlink loops remain well-behaved."""
    outside = tmp_path / "outside"
    outside.mkdir()
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    link = ws / "dangling_dir"
    symlink_or_skip(link, outside / "missing_child", target_is_directory=True)

    assert ws_paths._resolve_stepwise(link / ".." / "note.txt") == (outside / "note.txt").resolve()

    monkeypatch.chdir(ws / "sub")
    assert ws_paths._resolve_stepwise(Path("..")) == ws.resolve()

    root_anchor = ws.anchor
    assert ws_paths._resolve_stepwise(Path(root_anchor) / "..") == Path(root_anchor).resolve()

    loop_a = ws / "loop_a"
    loop_b = ws / "loop_b"
    symlink_or_skip(loop_a, loop_b)
    symlink_or_skip(loop_b, loop_a)
    fake_nt = SimpleNamespace(**{**vars(os), "name": "nt"})
    monkeypatch.setattr(ws_paths, "os", fake_nt)
    with pytest.raises(ws_paths.PathResolutionError):
        ws_paths.resolve_host(loop_a / "..")


def test_resolve_host_uses_stepwise_only_when_windows_and_dotdot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows paths with '..' route through _resolve_stepwise; direct paths keep fast resolve."""
    called: list[Path] = []
    real_stepwise = ws_paths._resolve_stepwise

    def spy_stepwise(cand: Path) -> Path:
        called.append(cand)
        return real_stepwise(cand)

    monkeypatch.setattr(ws_paths, "_resolve_stepwise", spy_stepwise)
    monkeypatch.setattr(ws_paths, "os", SimpleNamespace(**{**vars(os), "name": "nt"}))

    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    assert ws_paths.resolve_host(ws / "sub") == (ws / "sub").resolve()
    assert called == []

    assert ws_paths.resolve_host(ws / "sub" / "..") == ws.resolve()
    assert called == [ws / "sub" / ".."]


def test_validate_host_read_path_refuses_dotdot_symlink_escape_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """validate_host_read_path routes through resolve_host so <link>/.. escapes are refused."""
    from topdown_agent.service import toolsandbox_host

    own = tmp_path / "own"
    outside = tmp_path / "outside"
    nested = outside / "nested"
    own.mkdir()
    nested.mkdir(parents=True)
    secret = outside / "secret.txt"
    secret.write_text("secret", encoding="utf-8")

    dotdot_link = own / "dotdot_link"
    symlink_or_skip(dotdot_link, nested, target_is_directory=True)

    monkeypatch.setattr(ws_paths, "os", SimpleNamespace(**{**vars(os), "name": "nt"}))
    policy = toolsandbox_host.build_host_policy(own)
    with pytest.raises(toolsandbox_host.ProgramLocationRefused, match="escapes workspace scope"):
        toolsandbox_host.validate_host_read_path(
            dotdot_link / ".." / "secret.txt", policy, base_dir=own,
        )


def test_touches_own_ws_handles_verbatim_readlink_hop_and_validate_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """External symlink hopping into own_ws via Windows \\\\?\\ readlink is detected and refused."""
    from topdown_agent.service import toolsandbox_host

    own = tmp_path / "own"
    outside = tmp_path / "outside"
    own.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("secret", encoding="utf-8")

    inner_link = own / "hist.txt"
    ext_hop = tmp_path / "ext_hop.txt"
    symlink_or_skip(inner_link, secret)
    symlink_or_skip(ext_hop, inner_link)

    real_readlink = os.readlink
    monkeypatch.setattr(
        toolsandbox_host.os, "readlink",
        lambda p: (
            "\\\\?\\" + real_readlink(p).removeprefix("\\\\?\\")
            if str(p) == str(ext_hop) else real_readlink(p)
        ),
    )
    assert toolsandbox_host._touches_own_ws(str(ext_hop), str(own.resolve())) is True

    policy = toolsandbox_host.build_host_policy(own)
    with pytest.raises(toolsandbox_host.ProgramLocationRefused, match="escapes workspace scope"):
        toolsandbox_host.validate_host_read_path(ext_hop, policy, base_dir=own)


def test_resolve_host_windows_direct_path_refuses_symlink_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct paths without '..' still refuse symlink loops via resolve_windows_path on Windows."""
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(ws_paths.sys, "platform", "win32")
    monkeypatch.setattr(ws_paths, "os", SimpleNamespace(**{**vars(os), "name": "nt"}))

    def fail_loop(cand: Path) -> Path:
        raise RuntimeError(f"Symlink loop at {cand}")

    monkeypatch.setattr(ws_paths, "resolve_windows_path", fail_loop)
    with pytest.raises(ws_paths.PathResolutionError) as exc_info:
        ws_paths.resolve_host(ws / "loop" / "report.html")
    assert exc_info.value.code == "PATH_OUT_OF_SCOPE"
