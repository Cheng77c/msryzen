"""Upload partial cleanup tests covering Windows FILE_SHARE_DELETE handling."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.workspace import upload_partials


def test_cleanup_normal_chunks_deletes_registered_part_and_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    root = ws / "uploads"
    part_dir = root / ".chunks" / "up-win"
    part_dir.mkdir(parents=True)
    part = part_dir / "chunk-00000"
    payload = b"hello"
    part.write_bytes(payload)
    st = part.stat()
    identity = (st.st_dev, st.st_ino)

    reg_dir = tmp_path / "owners"
    reg_dir.mkdir(mode=0o700)
    monkeypatch.setattr(upload_partials, "_ownership_directory", lambda: reg_dir)
    monkeypatch.setattr(upload_partials, "_ownership_record", lambda r, uid: reg_dir / f"{uid.replace(':', '_')}")
    upload_partials.register_partial(root, "up-win:00000", identity)

    upload_partials.cleanup_normal_chunks(root, "up-win")
    assert not part.exists()
    assert not part_dir.exists()


def test_unlink_registered_chunk_uses_open_shared_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    part = tmp_path / "chunk-00000"
    part.write_bytes(b"abc")
    called: list[Path] = []
    real_open_shared = upload_partials._fd_helpers.open_shared_read

    def _spy_open_shared(path: Path):
        called.append(path)
        return real_open_shared(path)

    monkeypatch.setattr(upload_partials._fd_helpers, "open_shared_read", _spy_open_shared)
    monkeypatch.setattr(upload_partials, "registered_partial", lambda *_args: True)
    monkeypatch.setattr(upload_partials, "partial_matches", lambda *_args: True)

    upload_partials._unlink_registered_chunk(tmp_path, part, "u:0")
    assert called == [part]
    assert not part.exists()
