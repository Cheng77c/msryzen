"""P0-1: path_bounds library, SEC-3 (step_id in loader and dag_runner)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from topdown_agent.path_bounds import PathBoundsError, check_ident, is_within, resolve_within
from topdown_agent.templates.loader import TemplateValidationError, validate


# ── library ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("ok", ["a", "search", "msfragger-closed", "step_2", "A-b_9", "x" * 64])
def test_check_ident_accepts(ok: str) -> None:
    assert check_ident(ok) == ok


@pytest.mark.parametrize("bad", ["", ".", "..", "../x", "a/b", "a\\b", "/abs", "a b", "a.b",
                                 "x" * 65, "a\x00b", "é", None, 5])
def test_check_ident_rejects(bad) -> None:
    with pytest.raises(PathBoundsError):
        check_ident(bad)


def test_is_within_basic(tmp_path: Path) -> None:
    (tmp_path / "r").mkdir()
    assert is_within(tmp_path / "r", tmp_path / "r")
    assert is_within(tmp_path / "r", tmp_path / "r" / "a" / "b")
    assert not is_within(tmp_path / "r", tmp_path / "r" / ".." / "x")
    assert not is_within(tmp_path / "r", tmp_path / "rx")          # prefix is not containment
    assert not is_within(tmp_path / "r", tmp_path)


def test_is_within_resolves_symlink(tmp_path: Path) -> None:
    root = tmp_path / "r"
    root.mkdir()
    outside = tmp_path / "out"
    outside.mkdir()
    (root / "link").symlink_to(outside)
    assert not is_within(root, root / "link" / "f.txt")
    with pytest.raises(PathBoundsError):
        resolve_within(root, root / "link")


def test_is_within_windows_case_and_unc(monkeypatch: pytest.MonkeyPatch) -> None:
    import ntpath
    import topdown_agent.path_bounds as pb
    monkeypatch.setattr(pb.os.path, "normcase", ntpath.normcase)
    monkeypatch.setattr(pb.os, "sep", "\\")
    # normcase on ntpath lower-cases and flips '/' to '\\'; Path stays posix here, so
    # feed the comparison the way _key sees it.
    assert pb._key(Path("/Data/Run")) == ntpath.normcase(str(Path("/Data/Run")))
    assert pb._is_unc(Path("//server/share/x")) and not pb._is_unc(Path("/data/x"))


# ── SEC-3: loader ───────────────────────────────────────────────────────────


def _data(step_id: str) -> dict:
    return {"id": "t", "label": "L", "description": "d",
            "steps": [{"step_id": step_id, "tool": "msconvert"}], "edges": []}


@pytest.mark.parametrize("bad", ["../../x", "..", "/abs", "a/b", "a\\b", "", "a b"])
def test_loader_rejects_unsafe_step_id(bad: str) -> None:
    with pytest.raises(TemplateValidationError):
        validate(_data(bad))


def test_loader_accepts_normal_step_ids() -> None:
    assert validate(_data("search-2_x")).steps[0].step_id == "search-2_x"


def test_loader_does_not_block_fanout_keys_in_map_over_runs() -> None:
    # ``rescore[pxd000001]`` is a node key built at run time, never a template step_id.
    assert validate(_data("rescore")).steps[0].step_id == "rescore"


# ── SEC-3: dag_runner backstop ──────────────────────────────────────────────


@dataclass
class _Step:
    step_id: str
    tool: str
    params: dict = field(default_factory=dict)
    inputs: tuple = ()
    map_over: str | None = None


@dataclass
class _Template:
    id: str
    steps: list
    edges: list = field(default_factory=list)


@pytest.mark.asyncio
async def test_submit_workflow_refuses_escaping_step_id(tmp_path: Path) -> None:
    from topdown_agent.runtime.dag_runner import submit_workflow

    class _JM:
        def __getattr__(self, name):  # any use means a step was going to run
            raise AssertionError(f"job manager touched: {name}")

    out = tmp_path / "sb" / "out"
    out.mkdir(parents=True)
    tpl = _Template("t", [_Step("../../escape", "msconvert")])
    with pytest.raises(PathBoundsError):
        await submit_workflow(_JM(), template=tpl, raw_files=["/d/a.raw"],
                              fasta_path=None, output_root=out)
    assert not (tmp_path / "escape").exists()
    assert list(out.iterdir()) == []
