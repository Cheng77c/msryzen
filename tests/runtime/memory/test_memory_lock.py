import time
from pathlib import Path
from topdown_agent.runtime.memory.memory_lock import memory_lock


def test_serializes_same_file(tmp_path):
    target = tmp_path / "f.md"
    target.write_text("0", encoding="utf-8")
    for _ in range(5):
        with memory_lock(target):
            n = int(target.read_text())
            target.write_text(str(n + 1), encoding="utf-8")
    assert target.read_text() == "5"


def test_different_files_independent_locks(tmp_path):
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    with memory_lock(a):
        with memory_lock(b):
            assert (tmp_path / ".locks" / "a.md.lock").exists()
            assert (tmp_path / ".locks" / "b.md.lock").exists()
