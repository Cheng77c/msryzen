"""Tests for Windows and POSIX path containment/joining in repos.threads."""
from __future__ import annotations

from topdown_agent.repos.threads import rel_under, root_join


def test_rel_under_windows_paths_and_rejections() -> None:
    root = r"D:\win-desktop-e2e-v2\workspace\s1_main\.msryzen\runs\r1"
    child = rf"{root}\database\philosopher-database_stdout.log"
    assert rel_under(root, child) == "database/philosopher-database_stdout.log"
    assert rel_under(root, root) == ""
    assert rel_under(root + "\\", child) == "database/philosopher-database_stdout.log"
    # Mixed separators & case-insensitive match preserving child segment case
    mixed_child = "d:/win-desktop-e2e-v2/workspace/S1_MAIN/.msryzen/runs/r1/SubDir/Out.tsv"
    assert rel_under(root, mixed_child) == "SubDir/Out.tsv"
    # Drive root and UNC paths
    assert rel_under("D:\\", r"D:\ws\results.json") == "ws/results.json"
    assert rel_under(r"\\srv\share\ws", r"\\SRV\Share\ws\Sub\Out.tsv") == "Sub/Out.tsv"
    # Rejections: sibling prefix, different drive, parent shorter, empty
    assert rel_under(r"D:\ws", r"D:\ws2\out.tsv") is None
    assert rel_under(r"D:\ws", r"C:\ws\out.tsv") is None
    assert rel_under(r"D:\ws\sub", r"D:\ws") is None
    assert rel_under("", child) is None
    assert rel_under(root, "") is None
    assert rel_under(".", child) is None


def test_rel_under_posix_paths() -> None:
    assert rel_under("/ws/run", "/ws/run") == ""
    assert rel_under("/ws/run", "/ws/run/a/b.tsv") == "a/b.tsv"
    assert rel_under("/", "/ws/run/a.tsv") == "ws/run/a.tsv"
    assert rel_under("/ws", "/ws2/a.tsv") is None


def test_root_join_roundtrip_windows_and_posix() -> None:
    win_root = r"D:\ws\run_1"
    assert root_join(win_root, "") == win_root
    joined_win = root_join(win_root, "Sub/Out.tsv")
    assert joined_win == r"D:\ws\run_1\Sub\Out.tsv"
    assert rel_under(win_root, joined_win) == "Sub/Out.tsv"

    posix_root = "/ws/run_1"
    assert root_join(posix_root, "") == posix_root
    joined_posix = root_join(posix_root, "sub/out.tsv")
    assert joined_posix == "/ws/run_1/sub/out.tsv"
    assert rel_under(posix_root, joined_posix) == "sub/out.tsv"
