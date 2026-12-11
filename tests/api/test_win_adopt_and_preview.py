"""Windows compatibility unit tests for tools_setup_adopt and workspace_file."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from topdown_agent.api import tools_setup_adopt, workspace_file


def test_world_writable_ancestor_check_skips_posix_mode_bits_on_nt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    target_dir = tmp_path / "nested"
    target_dir.mkdir()
    binary = target_dir / "MSFragger-4.4.jar"
    binary.write_bytes(b"jar")

    monkeypatch.setattr(tools_setup_adopt.os, "name", "nt")
    assert tools_setup_adopt._has_world_writable_nonsticky_ancestor(binary) is False


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits only enforced on POSIX")
def test_world_writable_ancestor_check_still_flags_posix_0777_dir(tmp_path: Path) -> None:
    open_dir = tmp_path / "world_open"
    open_dir.mkdir()
    os.chmod(open_dir, 0o777)
    try:
        assert tools_setup_adopt._has_world_writable_nonsticky_ancestor(open_dir / "tool.jar") is True
    finally:
        os.chmod(open_dir, 0o755)


def test_open_preview_fd_maps_winerror_206_to_400(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    def _raise_206(*_args, **_kwargs):
        exc = FileNotFoundError(2, "The filename or extension is too long")
        exc.winerror = 206
        raise exc

    monkeypatch.setattr(workspace_file.os, "open", _raise_206)
    with pytest.raises(workspace_file._Refused) as err:
        workspace_file._open_preview_fd(tmp_path / ("a" * 256))
    assert err.value.status == 400
