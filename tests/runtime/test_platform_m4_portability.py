"""Tests for M4 cross-platform I/O, symlink fallbacks, temp paths, and UTF-8 encodings."""
from __future__ import annotations

import ast
import ctypes
import errno
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

from topdown_agent import platform_layer
from topdown_agent.agent.tools import file_ops
from topdown_agent.common import atomic
from topdown_agent.launcher import config_gen
from topdown_agent.models import secrets as model_secrets
from topdown_agent.platform_layer import fd as fd_helpers
from topdown_agent.platform_layer import fs
from topdown_agent.runtime import artifact_store
from topdown_agent.skills._scriptkit import envelope
from topdown_agent.workspace import ledger


def test_fd_open_nofollow_sync_dir_and_safe_fchmod(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "data.txt"
    target.write_text("ok", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(target)

    fd_ok = fd_helpers.open_nofollow(target, os.O_RDONLY)
    try:
        assert os.read(fd_ok, 10) == b"ok"
    finally:
        os.close(fd_ok)

    fd_helpers.sync_dir(tmp_path)
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
    monkeypatch.delattr(os, "fchmod", raising=False)

    fd_win = fd_helpers.open_nofollow(target, os.O_RDONLY)
    try:
        fd_helpers.safe_fchmod(fd_win, 0o600)
        assert os.read(fd_win, 10) == b"ok"
    finally:
        os.close(fd_win)

    with pytest.raises(OSError) as exc_info:
        fd_helpers.open_nofollow(link, os.O_RDONLY)
    assert exc_info.value.errno == errno.ELOOP
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    fd_helpers.sync_dir(tmp_path)


def test_fd_read_and_write_beneath_windows_fallback(monkeypatch, tmp_path: Path) -> None:
    run_dir = tmp_path / ".msryzen" / "runs" / "r1"
    run_dir.mkdir(parents=True)
    sub = tmp_path / "outside.json"
    sub.write_text('{"secret": 1}', encoding="utf-8")

    real_open = os.open

    def _no_dir_fd_open(path, flags, mode=0o777, *, dir_fd=None):
        assert dir_fd is None, f"dir_fd must not be passed in Windows fallback: {dir_fd}"
        return real_open(path, flags, mode)

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    assert fd_helpers._use_dir_fd() is False
    monkeypatch.setattr(os, "open", _no_dir_fd_open)
    fd_helpers.write_beneath_run_file(tmp_path, (".msryzen", "runs", "r1"), {"kind": "ok"})
    fd_helpers.write_beneath_run_file(tmp_path, (".msryzen", "runs", "r1"), b"line1\n")

    raw = fd_helpers.read_beneath_bytes(tmp_path, (".msryzen", "runs", "r1", "result.json"), max_bytes=4096)
    assert b'"kind"' in raw
    assert (run_dir / "output.log").read_bytes() == b"line1\n"

    bad_link = run_dir / "escape.json"
    bad_link.symlink_to(sub)
    with pytest.raises(OSError) as exc_info:
        fd_helpers.read_beneath_bytes(tmp_path, (".msryzen", "runs", "r1", "escape.json"), max_bytes=4096)
    assert exc_info.value.errno == errno.ELOOP
    with pytest.raises(OSError) as escape_info:
        fd_helpers.read_beneath_bytes(tmp_path, ("..", "outside.json"), max_bytes=4096)
    assert escape_info.value.errno == errno.EXDEV


def test_atomic_and_secrets_windows_simulation(monkeypatch, tmp_path: Path) -> None:
    secret_dir = model_secrets.secrets_dir(tmp_path)
    secret_dir.mkdir(parents=True)
    secret_file = secret_dir / "openai"
    secret_file.write_text("sk-test-value\n", encoding="utf-8")
    os.chmod(secret_file, 0o644)
    link_secret = secret_dir / "sym"
    link_secret.symlink_to(secret_file)

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(os, "O_NONBLOCK", raising=False)
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
    monkeypatch.delattr(os, "getuid", raising=False)

    out = tmp_path / "state.json"
    with atomic.atomic_write(out) as stream:
        stream.write(b"{}")
    src = tmp_path / "src.tmp"
    src.write_bytes(b"hello")
    atomic.commit_atomic(src, out, sync_file=True)
    assert out.read_bytes() == b"hello"

    link_src = tmp_path / "link.tmp"
    link_src.symlink_to(out)
    with pytest.raises(OSError) as exc_info:
        atomic.commit_atomic(link_src, out, sync_file=True)
    assert exc_info.value.errno == errno.ELOOP

    assert model_secrets.read_secret(tmp_path, "openai") == "sk-test-value"
    with pytest.raises(model_secrets.SecretError):
        model_secrets.read_secret(tmp_path, "sym")


def test_file_ops_ledger_and_artifact_store_without_nofollow(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("a", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"updated")

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(os, "O_NONBLOCK", raising=False)
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)

    file_ops._replace_text(target, "b", target.lstat(), append=True)
    assert target.read_text(encoding="utf-8") == "ab"
    file_ops._replace_existing_text(target, "cd", target.lstat(), append=False)
    assert target.read_text(encoding="utf-8") == "cd"
    with pytest.raises(OSError) as exc_info:
        file_ops._replace_text(link, "x", target.lstat(), append=True)
    assert exc_info.value.errno == errno.ELOOP

    ws_file = tmp_path / "ws.txt"
    ws_file.write_text("1", encoding="utf-8")
    ledger.record_write(tmp_path, "t1", ws_file, "write_file")
    assert [row.rel for row in ledger.read_written(tmp_path, "t1")] == ["ws.txt"]

    assert artifact_store._read_regular_bytes(target) == b"cd"
    with pytest.raises(artifact_store._SymlinkTargetError):
        artifact_store._read_regular_bytes(link)
    artifact_store._write_back_file(target, str(payload))
    assert target.read_bytes() == b"updated"


def test_fs_link_or_copy_and_rename_windows_fallbacks(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "src.txt"
    src.write_text("mzml", encoding="utf-8")
    dst_hard = tmp_path / "hard.txt"
    dst_copy = tmp_path / "copy.txt"
    src_dir = tmp_path / "dir_src"
    src_dir.mkdir()
    (src_dir / "item.txt").write_text("dir", encoding="utf-8")

    priv_err = OSError("privilege not held")
    priv_err.winerror = 1314  # type: ignore[attr-defined] - simulate Win32 ERROR_PRIVILEGE_NOT_HELD
    perm_err = OSError("not permitted")
    perm_err.winerror = 5  # type: ignore[attr-defined] - simulate non-1314 Win32 error

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(os, "symlink", lambda *_a, **_kw: (_ for _ in ()).throw(priv_err))
    assert fs.link_or_copy(src, dst_hard) == "hardlink"
    assert fs.link_or_copy(src_dir, tmp_path / "dir_dst") == "copy"
    with pytest.raises(FileExistsError):
        fs.link_or_copy(src, dst_hard)

    monkeypatch.setattr(os, "link", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EXDEV, "cross")))
    assert fs.link_or_copy(src, dst_copy) == "copy"

    monkeypatch.setattr(os, "symlink", lambda *_a, **_kw: (_ for _ in ()).throw(perm_err))
    with pytest.raises(OSError) as err_info:
        fs.link_or_copy(src, tmp_path / "fail.txt")
    assert getattr(err_info.value, "winerror", None) == 5

    last_err = 0
    move_res = 1
    kernel = types.SimpleNamespace(MoveFileW=Mock(side_effect=lambda *_a: move_res))
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_kw: kernel, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: last_err, raising=False)
    fs.rename_noreplace(src, tmp_path / "moved.txt")
    move_res, last_err = 0, 183
    with pytest.raises(FileExistsError):
        fs.rename_noreplace(src, tmp_path / "exists.txt")
    move_res, last_err = 0, 2
    with pytest.raises(FileNotFoundError):
        fs.rename_noreplace(src, tmp_path / "missing.txt")
    with pytest.raises(fs.RenameNotSupported):
        fs.rename_noreplace(src, tmp_path / "dfd.txt", src_dir_fd=1)


def test_config_gen_windows_cmd_shim_and_envelope_tmp_root(monkeypatch, tmp_path: Path) -> None:
    core_py = tmp_path / "core" / "python.exe"
    core_py.parent.mkdir(parents=True)
    core_py.write_text("", encoding="utf-8")
    bin_dir = tmp_path / "agent_bin"

    from topdown_agent.platform_layer import launcher_posix, securehome

    is_real_windows = sys.platform == "win32"
    priv_err = OSError("privilege not held")
    priv_err.winerror = 1314  # type: ignore[attr-defined] - simulate Win32 ERROR_PRIVILEGE_NOT_HELD
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(launcher_posix, "IS_WINDOWS", True)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "symlink", lambda *_a, **_kw: (_ for _ in ()).throw(priv_err))
    monkeypatch.delattr(os, "getuid", raising=False)
    if not is_real_windows:
        def _fake_create(path, **_kw):
            Path(path).mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(securehome, "create_private_dir", _fake_create)

    out_dir = config_gen.ensure_agent_python_bin(core_py, bin_dir)
    for name in ("python.cmd", "python3.cmd"):
        shim = out_dir / name
        assert shim.is_file()
        assert str(core_py.resolve()) in shim.read_text(encoding="utf-8")

    custom_tmp = tmp_path / "custom_tmp"
    custom_tmp.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(custom_tmp))
    resolved = envelope.resolve_out_dir(custom_tmp / "out", workspace=tmp_path / "ws")
    assert resolved == (custom_tmp / "out").resolve()


def test_m4_files_specify_explicit_utf8_encodings() -> None:
    repo = Path(__file__).resolve().parents[2]
    if importlib.util.find_spec("ruff") is not None or shutil.which("ruff") is not None:
        cmd = [sys.executable, "-m", "ruff"] if importlib.util.find_spec("ruff") is not None else ["ruff"]
        ruff_res = subprocess.run(
            [*cmd, "check", "--preview", "--select", "PLW1514", "topdown_agent"],
            cwd=str(repo), capture_output=True, text=True, encoding="utf-8", check=False,
        )
        assert ruff_res.returncode in (0, 1), ruff_res.stdout + ruff_res.stderr
        assert ruff_res.returncode == 0, ruff_res.stdout + ruff_res.stderr

    subproc_files = [
        "topdown_agent/agent/goal_replay.py",
        "topdown_agent/launcher/installer.py",
        "topdown_agent/obs/segment_row.py",
        "topdown_agent/runtime/experimentalist/capabilities.py",
        "topdown_agent/runtime/tool_discovery_view.py",
        "topdown_agent/service/tool_supply.py",
        "topdown_agent/service/user_packs.py",
        "topdown_agent/skills/bio-proteomics-differential-abundance/scripts/differential_abundance.py",
        "topdown_agent/skills/tool-integration/scripts/lint_pack.py",
        "topdown_agent/skills/tool-integration/scripts/probe_tool.py",
    ]
    missing: list[str] = []
    for rel in subproc_files:
        tree = ast.parse((repo / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "run" and any(kw.arg == "text" for kw in node.keywords)
                    and not any(kw.arg == "encoding" for kw in node.keywords)):
                missing.append(f"{rel}:{node.lineno}")
    assert missing == [], f"missing explicit encoding: {missing}"


def test_commit_atomic_sync_file_uses_rdwr_on_windows_and_rdonly_on_posix(monkeypatch, tmp_path: Path) -> None:
    flags_seen: list[int] = []
    real_open = os.open

    def _spy_open(path, flags, mode=0o777, *, dir_fd=None):
        flags_seen.append(flags)
        return real_open(path, flags, mode) if dir_fd is None else real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", _spy_open)
    if sys.platform != "win32":
        monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
        src_p, dst_p = tmp_path / "p.src", tmp_path / "p.dst"
        src_p.write_bytes(b"posix")
        atomic.commit_atomic(src_p, dst_p, sync_file=True)
        assert (flags_seen[0] & os.O_RDWR) == 0

    flags_seen.clear()
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(os, "O_NONBLOCK", raising=False)
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
    src_w, dst_w = tmp_path / "w.src", tmp_path / "w.dst"
    src_w.write_bytes(b"win")
    atomic.commit_atomic(src_w, dst_w, sync_file=True)
    assert (flags_seen[0] & os.O_RDWR) == os.O_RDWR


def _posix_module_offenders(rel: str, path: Path, bad_imports: set[str], bad_signals: set[str]) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            offenders.extend(f"{rel}:{stmt.lineno} import {a.name}" for a in stmt.names if a.name in bad_imports)
        roots = stmt.decorator_list if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) else (
            () if isinstance(stmt, ast.Try) else (stmt,)
        )
        for root in roots:
            offenders.extend(
                f"{rel}:{node.lineno} signal.{node.attr}"
                for node in ast.walk(root)
                if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == "signal" and node.attr in bad_signals)
            )
    return offenders


def test_posix_only_test_files_guard_platform_imports_and_signals() -> None:
    repo = Path(__file__).resolve().parents[2]
    guarded = [
        "tests/runtime/test_platform_fd.py",
        "tests/runtime/test_platform_process_ops.py",
        "tests/runtime/test_platform_supervisor.py",
        "tests/runtime/test_sweep_bridge_beneath.py",
        "tests/service/test_runner_pty_concurrent.py",
        "tests/service/test_wine_display_lifecycle.py",
    ]
    bad_imports = {"pty", "termios", "fcntl", "psutil._pslinux"}
    bad_signals = {"SIGHUP", "SIGKILL"}
    offenders = [
        item for rel in guarded
        for item in _posix_module_offenders(rel, repo / rel, bad_imports, bad_signals)
    ]
    assert offenders == [], f"unguarded POSIX module-level references: {offenders}"
