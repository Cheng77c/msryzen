from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from topdown_agent.workspace import Workspace, WorkspaceError
from topdown_agent.workspace.paths import PathContext, RootRef, classify


def classify_read(root: Path, raw: str) -> Path:
    ctx = PathContext("test", RootRef("ws", root), {"ws": root}, Mock())
    return classify(raw, ctx, purpose="read")


def test_classify_read_rejects_missing_absolute_path(tmp_path: Path) -> None:
    ws = Workspace(str(tmp_path / "workspace"))

    with pytest.raises(WorkspaceError, match="does not exist"):
        classify_read(ws.root, str(tmp_path / "missing.raw"))


def test_classify_read_rejects_missing_relative_path(tmp_path: Path) -> None:
    ws = Workspace(str(tmp_path / "workspace"))

    with pytest.raises(WorkspaceError, match="does not exist"):
        classify_read(ws.root, "dataset/definitely_missing_input.fasta")


def test_classify_read_uses_workspace_for_relative_inputs(tmp_path: Path) -> None:
    ws = Workspace(str(tmp_path / "workspace"))
    target = ws.root / "dataset" / "input.fasta"
    target.parent.mkdir()
    target.write_text(">sp|P1|Test\nMPEPTIDE\n", encoding="utf-8")

    assert classify_read(ws.root, "dataset/input.fasta") == target.resolve()


def test_classify_read_uses_workspace_for_jobs_artifacts(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    target = workspace_root / "jobs" / "run-1" / "attempt-01" / "result.tsv"
    target.parent.mkdir(parents=True)
    target.write_text("col1\tcol2\n", encoding="utf-8")

    ws = Workspace(str(workspace_root))

    assert classify_read(ws.root, "jobs/run-1/attempt-01/result.tsv") == target.resolve()
