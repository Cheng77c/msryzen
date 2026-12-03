"""L9-F6: the eight hand-written containment checks that I11 found, pinned before and after the switch to
``path_bounds``. Each site is attacked with: a symlink that leaves the root, a sibling root that shares the
prefix (``ws`` vs ``ws2``), a ``..`` segment, and the root itself. Cases marked TIGHTENED were open in the
old code; the new code refuses them (reason in the test). Everything else must judge the same before and after.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from topdown_agent.agent.tools.sweep import _rel_as_log
from topdown_agent.agent.tools.task import _persist_transcript
from topdown_agent.agent.tools.task_integrate import _no_symlink_in_tail
from topdown_agent.repos.artifacts import has_symlink_component
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.runtime.verify_step import _resolve_allowed_file
from topdown_agent.service.execution.staging_io import staged_name_clashes
from topdown_agent.workspace.disk import _relative_dir
from topdown_agent.workspace.layout import subagents_dir

pytestmark = pytest.mark.skipif(os.name == "nt", reason="symlink creation needs privileges on Windows")


@pytest.fixture
def world(tmp_path: Path):
    """tmp/ws (root), tmp/ws2 (shares the prefix), tmp/outside; ws/esc -> outside; ws/real/ok.txt."""
    ws, ws2, out = tmp_path / "ws", tmp_path / "ws2", tmp_path / "outside"
    for d in (ws / "real", ws2 / "d", out):
        d.mkdir(parents=True)
    (ws / "real" / "ok.txt").write_text("x")
    (ws2 / "d" / "f.txt").write_text("x")
    (out / "secret.txt").write_text("x")
    (ws / "esc").symlink_to(out, target_is_directory=True)
    (ws2 / "lnk").symlink_to(out, target_is_directory=True)
    return ws, ws2, out


# ---- 1. task.py _persist_transcript ------------------------------------------------------------------------

def _persist(ws: Path, task_id: str, tid: str = "t1") -> str:
    return asyncio.run(_persist_transcript([], task_id=task_id, workspace_root=str(ws), thread_id=tid))


def test_transcript_inside_returns_relative_name(world):
    ws, _, _ = world
    rel = _persist(ws, "job1")
    assert rel == Path(os.path.relpath(subagents_dir(ws, "t1") / "job1.jsonl", ws)).as_posix()
    assert (ws / rel).is_file()


def test_transcript_symlinked_thread_dir_is_refused(world):
    """TIGHTENED: the old lexical relative_to wrote through a link that leaves the workspace."""
    ws, _, out = world
    from topdown_agent.workspace.layout import thread_state_dir
    tdir = thread_state_dir(ws, "t2")
    tdir.parent.mkdir(parents=True)
    tdir.symlink_to(out, target_is_directory=True)
    assert _persist(ws, "job", "t2") == ""
    assert not list(out.rglob("job.jsonl"))


def test_transcript_dotdot_task_id_into_sibling_root_is_refused(world):
    """TIGHTENED: ``..`` segments are kept by the lexical test, so a task id could climb into ws2."""
    ws, ws2, _ = world
    assert _persist(ws, "../../../../../../ws2/esc") == ""
    assert not (ws2 / "esc.jsonl").exists()


# ---- 2. repos/artifacts.py has_symlink_component -----------------------------------------------------------

def test_artifacts_clean_path_is_false(world):
    ws, _, _ = world
    assert has_symlink_component(ws, ws / "real" / "ok.txt") is False


def test_artifacts_link_component_is_true(world):
    ws, _, _ = world
    assert has_symlink_component(ws, ws / "esc" / "secret.txt") is True
    assert has_symlink_component(ws, ws / "esc") is True


def test_artifacts_sibling_prefix_root_is_not_under_ws(world):
    ws, ws2, _ = world
    assert has_symlink_component(ws, ws2 / "lnk" / "secret.txt") is False
    assert has_symlink_component(ws, ws2 / "d" / "f.txt") is False


def test_artifacts_dotdot_collapses_before_the_walk(world):
    ws, _, _ = world
    assert has_symlink_component(ws, ws / "real" / ".." / "esc" / "secret.txt") is True
    assert has_symlink_component(ws, ws / "real" / ".." / "real" / "ok.txt") is False


def test_artifacts_root_itself_and_linked_root(world, tmp_path):
    ws, _, _ = world
    assert has_symlink_component(ws, ws) is False
    ln = tmp_path / "ws_link"
    ln.symlink_to(ws, target_is_directory=True)
    assert has_symlink_component(ln, ln / "real" / "ok.txt") is False   # the root's own link is not a component


# ---- 3. workspace/disk.py _relative_dir (pure string rule) -------------------------------------------------

def test_disk_relative_dir():
    assert _relative_dir("/x/ws", "/x/ws") == ""                       # root itself
    assert _relative_dir("/x/ws/a/b", "/x/ws") == "a/b"
    assert _relative_dir("/x/ws2/a", "/x/ws") == "../ws2/a"             # prefix sibling is NOT under ws
    assert _relative_dir("/x/ws/../o", "/x/ws") == "../o"               # '..' segment stays visible
    assert _relative_dir("/a/b", "/") == "a/b"                          # base with a trailing separator
    assert _relative_dir("/x/ws/a", "/x/ws/") == "a"


# ---- 4. agent/tools/task_integrate.py _no_symlink_in_tail --------------------------------------------------

def test_tail_symlink_inside_is_false(world):
    ws, _, _ = world
    assert _no_symlink_in_tail(ws, ws / "esc" / "secret.txt") is False
    assert _no_symlink_in_tail(ws, ws / "real" / ".." / "esc" / "x") is False   # '..' does not hide the link
    assert _no_symlink_in_tail(ws, ws / "esc") is False


def test_tail_clean_outside_and_root(world, tmp_path):
    ws, ws2, _ = world
    assert _no_symlink_in_tail(ws, ws / "real" / "ok.txt") is True
    assert _no_symlink_in_tail(ws, ws2 / "lnk" / "secret.txt") is True   # not under ws: nothing to walk
    assert _no_symlink_in_tail(ws, ws) is True
    ln = tmp_path / "ws_link"
    ln.symlink_to(ws, target_is_directory=True)
    assert _no_symlink_in_tail(ln, ln / "real" / "ok.txt") is True       # only the tail is walked


# ---- 5. agent/tools/sweep.py _rel_as_log -------------------------------------------------------------------

def test_sweep_rel_as_log(world, tmp_path):
    ws, ws2, out = world
    assert _rel_as_log(ws / "real" / "ok.txt", ws) == "real/ok.txt"
    assert _rel_as_log(ws, ws) == "."                                     # root itself
    assert _rel_as_log(ws / "real" / ".." / "real" / "ok.txt", ws) == "real/ok.txt"
    assert _rel_as_log(str(ws2 / "d" / "f.txt"), ws) == str(ws2 / "d" / "f.txt")      # ws2 is not under ws
    assert _rel_as_log(str(ws / "esc" / "secret.txt"), ws) == str(ws / "esc" / "secret.txt")   # link leaves ws
    assert _rel_as_log(str(ws / ".." / "ws2" / "d"), ws) == str(ws / ".." / "ws2" / "d")
    assert _rel_as_log("x.log", None) == "x.log"
    ln = tmp_path / "ws_link"
    ln.symlink_to(ws, target_is_directory=True)
    assert _rel_as_log(ws / "real" / "ok.txt", ln) == "real/ok.txt"


# ---- 6. service/execution/staging_io.py staged_name_clashes ------------------------------------------------

def _spec():
    from tests.service.test_input_protection import _spec as spec
    return spec(copy_reason="writes_beside_inputs")


def _inp(path: Path, staged_as: str) -> InputSpec:
    return InputSpec(path=str(path), input_type=InputType.PRIMARY, name=path.name, staged_as=staged_as)


def test_staging_clash_under_subdir_is_reported_with_relative_name(world, tmp_path):
    ws, _, _ = world
    a, b = tmp_path / "a" / "f.txt", tmp_path / "b" / "f.txt"
    for p in (a, b):
        p.parent.mkdir()
        p.write_text(p.parent.name)
    out = ws / "node"
    out.mkdir()
    lines = staged_name_clashes(_spec(), (_inp(a, "sub/n.txt"), _inp(b, "sub/n.txt")), out)
    assert len(lines) == 1 and "'sub/n.txt'" in lines[0]


def test_staging_target_through_a_link_that_leaves_the_root_is_skipped(world, tmp_path):
    ws, _, out_dir = world
    a, b = tmp_path / "a" / "f.txt", tmp_path / "b" / "f.txt"
    for p in (a, b):
        p.parent.mkdir()
        p.write_text(p.parent.name)
    out = ws / "node"
    out.mkdir()
    (out / "sub").symlink_to(out_dir, target_is_directory=True)
    assert staged_name_clashes(_spec(), (_inp(a, "sub/n.txt"), _inp(b, "sub/n.txt")), out) == []


def test_staging_dotdot_or_sibling_root_target_is_skipped(world, tmp_path):
    ws, ws2, _ = world
    a, b = tmp_path / "a" / "f.txt", tmp_path / "b" / "f.txt"
    for p in (a, b):
        p.parent.mkdir()
        p.write_text(p.parent.name)
    out = ws / "node"
    out.mkdir()
    try:
        got = staged_name_clashes(_spec(), (_inp(a, "../../ws2/n.txt"), _inp(b, "../../ws2/n.txt")), out)
    except (ValueError, OSError):       # preview refuses the name outright: also not a clash line
        got = []
    assert got == []


# ---- 7. runtime/verify_step.py _resolve_allowed_file -------------------------------------------------------

def test_verify_allowed_file(world, tmp_path):
    ws, ws2, out = world
    ok = ws / "real" / "ok.txt"
    got, err = _resolve_allowed_file(str(ok), [ws])
    assert err is None and got == ok.resolve()
    for bad in (ws2 / "d" / "f.txt",                      # sibling root sharing the prefix
                ws / "esc" / "secret.txt",                # link that leaves the root
                ws / "real" / ".." / ".." / "ws2" / "d" / "f.txt"):
        assert _resolve_allowed_file(str(bad), [ws]) == (None, f"path escapes allowed root: {bad}")
    assert _resolve_allowed_file(str(ws), [ws])[1].startswith("missing file")   # root itself passes the bound
    assert _resolve_allowed_file(str(ws / "nope"), [ws])[1].startswith("missing file")
    assert _resolve_allowed_file(str(ws2 / "d" / "f.txt"), [])[1] is None       # no roots: no bound
    ln = tmp_path / "ws_link"
    ln.symlink_to(ws, target_is_directory=True)
    assert _resolve_allowed_file(str(ok), [ln])[1] is None                      # a linked root is resolved
    assert _resolve_allowed_file(str(ok), [ws, ws2])[1] is None                 # any root will do
