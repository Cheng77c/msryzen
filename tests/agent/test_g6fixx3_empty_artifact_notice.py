"""g6fixX3 P5: registering an empty file or an archive without entries still succeeds,
but the receipt says so and gives the entry count. Ordinary files get no notice."""
from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tools.artifact_ops import build_artifact_tools
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.workspace import Workspace


class _Adapter(SimpleNamespace):
    """The tool resolves a registered conversation's workspace through the adapter."""

    async def get_workspace_for_thread(self, thread_id: str) -> Workspace:
        return Workspace(workspace_root=str(self._workspace_root))

    async def path_context(self, thread_id: str, *, elevated_paths: tuple[str, ...] = ()):
        from topdown_agent.workspace.paths import path_context

        return await path_context(thread_id, self._database, elevated_paths=elevated_paths)

#: The conversation the artifacts are published in (an artifact belongs to a registered thread).
TH = "t-empty-artifact"


async def _register(tmp_path: Path, name: str, title: str = "T") -> dict:
    workspace = tmp_path / "workspace"
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, TH, workspace)
    tool = build_artifact_tools(
        _Adapter(_workspace_root=workspace, _database=job_store.database),
        artifact_store=ArtifactStore(job_store),
    )[0]
    try:
        return json.loads(await tool.ainvoke({"path": name, "title": title},
                                             config={"configurable": {"thread_id": TH}}))
    finally:
        await job_store.close()


def _ws(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


@pytest.mark.asyncio
async def test_zero_byte_file_is_registered_with_a_notice(tmp_path: Path) -> None:
    (_ws(tmp_path) / "empty.tsv").write_bytes(b"")
    result = await _register(tmp_path, "empty.tsv")
    assert result["ok"] is True
    assert "the registered file is empty" in result["message"].lower()


@pytest.mark.asyncio
async def test_empty_zip_is_registered_with_a_notice_and_entry_count(tmp_path: Path) -> None:
    with zipfile.ZipFile(_ws(tmp_path) / "bundle.zip", "w"):
        pass
    result = await _register(tmp_path, "bundle.zip")
    assert result["ok"] is True
    message = result["message"].lower()
    assert "archive contains no files" in message and "entries: 0" in message


@pytest.mark.asyncio
async def test_empty_tar_is_registered_with_a_notice(tmp_path: Path) -> None:
    with tarfile.open(_ws(tmp_path) / "bundle.tar", "w"):
        pass
    result = await _register(tmp_path, "bundle.tar")
    assert result["ok"] is True
    assert "archive contains no files" in result["message"].lower()


@pytest.mark.asyncio
async def test_zip_with_only_a_directory_entry_counts_the_entry(tmp_path: Path) -> None:
    with zipfile.ZipFile(_ws(tmp_path) / "dirs.zip", "w") as archive:
        archive.writestr("sub/", "")
    result = await _register(tmp_path, "dirs.zip")
    message = result["message"].lower()
    assert "archive contains no files" in message and "entries: 1" in message


@pytest.mark.asyncio
async def test_ordinary_zip_and_file_get_no_notice(tmp_path: Path) -> None:
    workspace = _ws(tmp_path)
    with zipfile.ZipFile(workspace / "ok.zip", "w") as archive:
        archive.writestr("report.md", "# r\n")
    (workspace / "ok.tsv").write_text("a\tb\n1\t2\n", encoding="utf-8")
    for name in ("ok.zip", "ok.tsv"):
        message = (await _register(tmp_path, name))["message"].lower()
        assert "empty" not in message and "no files" not in message


@pytest.mark.asyncio
async def test_archive_of_zero_byte_files_is_not_called_empty(tmp_path: Path) -> None:
    with zipfile.ZipFile(_ws(tmp_path) / "z.zip", "w") as archive:
        archive.writestr("a.txt", "")
    message = (await _register(tmp_path, "z.zip"))["message"].lower()
    assert "no files" not in message and "empty" not in message


def test_tar_count_stops_at_the_first_file_entry(tmp_path: Path) -> None:
    from topdown_agent.agent.tools.artifact_ops import _empty_content_notice

    path = tmp_path / "big.tar"
    with tarfile.open(path, "w") as archive:
        for i in range(50):
            info = tarfile.TarInfo(f"f{i}")
            info.size = 1
            archive.addfile(info, io.BytesIO(b"x"))
    seen = []
    real = tarfile.TarFile.__iter__

    def spy(self):
        for member in real(self):
            seen.append(member.name)
            yield member

    tarfile.TarFile.__iter__ = spy
    try:
        assert _empty_content_notice(path) == ""
    finally:
        tarfile.TarFile.__iter__ = real
    assert seen == ["f0"]
