"""Regression tests for sandbox shared empty-directory self-healing and isolation."""
from __future__ import annotations

import importlib.util
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.service import sandbox, seccomp, toolsandbox

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_GOLDEN_DIR = REPO_ROOT / "scripts" / "golden"


@pytest.fixture(autouse=True)
def _reset_empty_dir() -> Any:
    sandbox.cleanup_empty_dir()
    yield
    sandbox.cleanup_empty_dir()


def _load_golden_sections() -> Any:
    if str(SCRIPTS_GOLDEN_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_GOLDEN_DIR))
    mod_spec = importlib.util.spec_from_file_location("_sections", SCRIPTS_GOLDEN_DIR / "_sections.py")
    assert mod_spec is not None and mod_spec.loader is not None
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["_sections"] = mod
    mod_spec.loader.exec_module(mod)
    return mod


def _curl_home_from_argv(argv: list[str]) -> str:
    detached = seccomp.detach(argv)
    for idx in range(len(detached) - 2):
        if detached[idx] == "--setenv" and detached[idx + 1] == "CURL_HOME":
            return detached[idx + 2]
    raise AssertionError("CURL_HOME not found in bwrap argv")


async def test_prepare_empty_dir_recreates_after_external_deletion() -> None:
    """Deleting the cached empty dir externally triggers recreation on next prepare."""
    first = await sandbox.prepare_empty_dir()
    assert os.path.isdir(first)
    shutil.rmtree(first)
    assert not os.path.exists(first)

    second = await sandbox.prepare_empty_dir()
    assert second != first
    assert os.path.isdir(second)
    assert await sandbox.prepare_empty_dir() == second


def test_empty_dir_recreates_when_populated_or_replaced_with_symlink(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A populated owned dir is cleaned up on replacement; a symlink is abandoned with a warning."""
    first = sandbox._empty_dir()
    (Path(first) / "stray.txt").write_text("x", encoding="utf-8")
    second = sandbox._empty_dir()
    assert second != first
    assert not os.path.exists(first)
    assert os.path.isdir(second) and not os.listdir(second)

    link_path = second
    shutil.rmtree(link_path)
    os.symlink(str(tmp_path), link_path)
    try:
        with caplog.at_level(logging.WARNING):
            third = sandbox._empty_dir()
        assert third != link_path
        assert os.path.isdir(third) and not os.path.islink(third)
        assert os.path.islink(link_path)
        assert tmp_path.is_dir()
        assert "abandoning replaced empty dir" in caplog.text
    finally:
        if os.path.islink(link_path):
            os.unlink(link_path)


def test_build_bwrap_argv_and_sandbox_recover_after_empty_dir_deleted(tmp_path: Path) -> None:
    """Building bwrap argv and running bwrap succeed after the cached empty dir is deleted."""
    ws = tmp_path / "ws"
    ws.mkdir()
    first = sandbox._empty_dir()
    shutil.rmtree(first)

    bwrap = shutil.which("bwrap") or "/usr/bin/bwrap"
    argv = sandbox.build_bwrap_argv(
        bwrap=bwrap,
        command="true",
        allow_write=[str(ws)],
        deny_read=[],
        deny_write=[".git/hooks"],
        cwd=str(ws),
        fresh_proc=False,
    )
    rebuilt = _curl_home_from_argv(argv)
    assert rebuilt != first
    assert os.path.isdir(rebuilt)

    ok, _ = toolsandbox.bwrap_functional()
    if ok:
        proc = subprocess.run(argv, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def test_toolsandbox_recovers_after_empty_dir_deleted(tmp_path: Path) -> None:
    """toolsandbox.build_argv and live execution recover when the cached empty dir vanishes."""
    ok, reason = toolsandbox.script_sandbox_status()
    if not ok:
        pytest.skip(f"live tool sandbox unavailable: {reason}")

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    first = sandbox._empty_dir()
    shutil.rmtree(first)

    argv = toolsandbox.build_argv([sys.executable, "-c", "print('ok')"], output_root=out_dir)
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


async def test_prepare_empty_dir_recreates_off_event_loop_under_blockbuster() -> None:
    """Recreating a deleted empty dir via prepare_empty_dir never blocks the event loop."""
    from blockbuster import blockbuster_ctx

    first = await sandbox.prepare_empty_dir()
    shutil.rmtree(first)

    with blockbuster_ctx():
        second = await sandbox.prepare_empty_dir()

    assert second != first
    assert os.path.isdir(second)


def test_toolsandbox_build_argv_uses_single_empty_dir_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """toolsandbox.build_argv resolves _empty_dir() once so mid-build rotation cannot fail self-verification."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    monkeypatch.setattr(toolsandbox, "available", lambda: True)
    monkeypatch.setattr(sandbox, "fresh_proc_mountable", lambda _b: False)

    calls = 0
    real_empty = sandbox._empty_dir

    def spy_empty_dir() -> str:
        nonlocal calls
        calls += 1
        return real_empty()

    monkeypatch.setattr(sandbox, "_empty_dir", spy_empty_dir)
    argv = toolsandbox.build_argv([sys.executable, "-c", "print('ok')"], output_root=out_dir)
    assert calls == 1
    assert "--ro-bind" in seccomp.detach(argv)


def test_golden_isolated_case_dir_cleans_sandbox_empty_dir_in_scratch() -> None:
    """_isolated_case_dir cleans sandbox empty_dir when created inside its scratch, and preserves external ones."""
    sections_mod = _load_golden_sections()
    sandbox.cleanup_empty_dir()

    with sections_mod._isolated_case_dir("test-sbx") as base:
        created_inside = sandbox._empty_dir()
        assert Path(created_inside).resolve().is_relative_to(base.resolve())
    assert sandbox._EMPTY_DIR is None
    assert not os.path.exists(created_inside)

    external = sandbox._empty_dir()
    try:
        with sections_mod._isolated_case_dir("test-sbx") as _base:
            assert sandbox._empty_dir() == external
        assert external == sandbox._EMPTY_DIR
        assert os.path.isdir(external)
    finally:
        sandbox.cleanup_empty_dir()


def test_sandbox_secret_paths_and_bwrap_argv_do_not_import_agent_package(tmp_path: Path) -> None:
    """Sandbox secret/creatable path lookup must not cold-import topdown_agent.agent."""
    ws = tmp_path / "ws"
    ws.mkdir()
    probe = (
        "import sys; "
        "from topdown_agent.service import sandbox; "
        "sandbox.product_secret_paths(); "
        f"sandbox.build_bwrap_argv(bwrap='/usr/bin/bwrap', command='true', allow_write=[{str(ws)!r}], "
        f"deny_read=sandbox.default_deny_read(), deny_write=[], cwd={str(ws)!r}, fresh_proc=False); "
        "assert 'topdown_agent.agent' not in sys.modules, 'topdown_agent.agent was cold-imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_empty_dir_abandons_dir_with_foreign_owner(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """A dir owned by another user is never removed, only abandoned with a warning."""
    first = sandbox._empty_dir()
    real_lstat = os.lstat

    def fake_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        st = real_lstat(path, *args, **kwargs)
        if str(path) != first:
            return st
        fields = list(st)
        fields[4] = os.geteuid() + 1
        return os.stat_result(fields)

    monkeypatch.setattr(os, "lstat", fake_lstat)
    with caplog.at_level(logging.WARNING):
        second = sandbox._empty_dir()
    monkeypatch.undo()
    assert second != first
    assert os.path.isdir(first)
    assert "abandoning replaced empty dir" in caplog.text
    shutil.rmtree(first)


def test_empty_dir_abandons_when_listdir_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """An unreadable cached dir is replaced with a fresh one and a warning is logged."""
    first = sandbox._empty_dir()
    real_listdir = os.listdir

    def fake_listdir(path: Any = ".") -> list[str]:
        if str(path) == first:
            raise PermissionError("denied")
        return real_listdir(path)

    monkeypatch.setattr(os, "listdir", fake_listdir)
    with caplog.at_level(logging.WARNING):
        second = sandbox._empty_dir()
    monkeypatch.undo()
    assert second != first
    assert "abandoning stale empty dir" in caplog.text
    shutil.rmtree(first)
