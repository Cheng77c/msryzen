"""Tests for the memory-root resolver (runtime/memory_paths.py)."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime import memory_paths as mp


def test_memory_root_prefers_explicit_env(monkeypatch, tmp_path: Path) -> None:
    explicit = tmp_path / "custom_mem"
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(explicit))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    assert mp.memory_root() == explicit


def test_memory_root_falls_back_to_state_dir(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("STUDIO_MEMORY_DIR", raising=False)
    st = tmp_path / "state"
    monkeypatch.setenv("STUDIO_STATE_DIR", str(st))
    assert mp.memory_root() == st / "memory" / "user"


def test_memory_root_state_default_when_unset(monkeypatch) -> None:
    monkeypatch.delenv("STUDIO_MEMORY_DIR", raising=False)
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.delenv("STUDIO_WORKSPACE", raising=False)
    assert mp.memory_root() == Path("/tmp/topdown_workspace") / "memory" / "user"
