"""D146 on a real file system: a credential location reached through a link,
another letter case or (Windows) an 8.3 short name is refused on the desktop, in
both approval modes. tests/agent/test_desktop_windows_shell.py covers the
spellings on Linux with a string model of Git Bash; this file is in the
runtime suite so that the winpc gate runs it on NTFS (junctions, short names,
case-insensitive lookups).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from topdown_agent.agent.permissions import decide

WINDOWS = sys.platform == "win32"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A user home with a key in .ssh, and a workspace beside it; the desktop profile."""
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_rsa").write_text("SECRET\n")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "f").write_text("a\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    yield home, ws


def _dir_link(link: Path, target: Path) -> None:
    if WINDOWS:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))   # no privilege needed
    else:
        link.symlink_to(target)


def _both_modes(tool: str, args: dict, ws: Path) -> list[str]:
    return [
        decide(tool, args, {"approval_mode": mode}, workspace_root=str(ws),
               thread_id=thread).behavior
        for mode, thread in (("auto", None), ("interactive", "t-i"))
    ]


def _bash(cmd: str, ws: Path) -> list[str]:
    return _both_modes("bash", {"commands": cmd}, ws)


def test_a_directory_link_into_ssh_is_refused(home):
    home, ws = home
    _dir_link(ws / "keys", home / ".ssh")
    for cmd in ("cat keys/id_rsa", "ls keys", "grep -r x keys", "cat 'keys/id_rsa'", "cat k*/id_rsa"):
        assert _bash(cmd, ws) == ["deny", "deny"], cmd
    assert _both_modes("read_file", {"file_path": "keys/id_rsa"}, ws) == ["deny", "deny"]
    assert _both_modes("list_directory", {"dir_path": "keys"}, ws) == ["deny", "deny"]


def _traversable(link: Path) -> bool:
    """winpc refuses to traverse a junction a non-administrator made (WinError 448),
    in every process: under TOKEN=low nothing, bash included, reads through it."""
    try:
        os.listdir(link)
        return True
    except OSError:
        return False


def test_a_link_elsewhere_is_judged_as_usual(home):
    home, ws = home
    (home / "data").mkdir()
    _dir_link(ws / "shared", home / "data")
    if _traversable(ws / "shared"):
        assert "deny" not in _bash("ls shared", ws)
    else:
        # where it leads cannot be known: judged as if it led to a credential,
        # and the judgement itself does not fail (it raised WinError 448 before)
        assert _bash("ls shared", ws) == ["deny", "deny"]
    assert "deny" not in _bash("cat f", ws)


@pytest.mark.skipif(not WINDOWS, reason="case-insensitive lookups: NTFS")
def test_another_letter_case_is_the_same_file_on_windows(home):
    home, ws = home
    _dir_link(ws / "keys", home / ".ssh")
    assert _bash("cat KEYS/ID_RSA", ws) == ["deny", "deny"]


def _short_name(path: Path) -> str | None:
    import ctypes
    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))
    return buf.value if n and buf.value.lower() != str(path).lower() else None


@pytest.mark.skipif(not WINDOWS, reason="8.3 short names: NTFS")
def test_an_8dot3_short_name_is_refused(home):
    home, ws = home
    short = _short_name(home / ".ssh")
    if short is None:
        pytest.skip("this volume does not generate 8.3 names")
    git_bash = "/" + short[0].lower() + short[2:].replace("\\", "/")
    for cmd in (f"cat {git_bash}/id_rsa", f"cat '{short}\\id_rsa'"):
        assert _bash(cmd, ws) == ["deny", "deny"], cmd
    assert _both_modes("read_file", {"file_path": short + "\\id_rsa"}, ws) == ["deny", "deny"]
