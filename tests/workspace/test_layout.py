"""The product's own state lives under `.msryzen/` in the workspace (L9 §2.1, CLAUDE D14)."""
from pathlib import Path, PurePath

import pytest

from topdown_agent.workspace import layout


@pytest.mark.parametrize("rel", [layout.REGISTRY_DIR, layout.THREADS_DIR])
def test_product_state_lives_under_msryzen_state(rel):
    assert PurePath(rel).parts[:2] == (".msryzen", "state")


def test_mount_table_and_ensure_layout(tmp_path):
    assert layout.Mount.RO.value == "ro"
    assert layout.Mount.RW.value == "rw"
    assert layout.Mount.TMP.value == "tmp"
    assert set(layout.bash_deny_write()) == {
        ".msryzen/state/registry", ".msryzen/state/threads",
        ".msryzen/memory", ".msryzen/presets", ".msryzen/artifacts",
    }
    assert set(layout.bash_rw_dirs()) == {
        ".msryzen/toolpacks", ".msryzen/integrations", ".msryzen/runs",
    }
    assert layout.bash_tmp_dirs() == (".msryzen/scratch",)
    ws = tmp_path / "ws"
    ws.mkdir()
    layout.ensure_layout(ws)
    assert sorted(p.name for p in ws.iterdir()) == [".msryzen"]
    for entry in layout.DIRS:
        assert (ws / layout.PRODUCT_DIR / entry.rel).is_dir()

    escaped = tmp_path / "escaped"
    escaped.mkdir()
    ws_bad = tmp_path / "ws_bad"
    ws_bad.mkdir()
    (ws_bad / ".msryzen").symlink_to(escaped, target_is_directory=True)
    with pytest.raises((ValueError, OSError)):
        layout.ensure_layout(ws_bad)
    assert list(escaped.iterdir()) == []


def test_interactive_exploration_skill_uses_thread_archive_path():
    repo = Path(__file__).resolve().parents[2]
    skill = repo / "topdown_agent/skills/interactive-exploration/SKILL.md"
    assert ".msryzen/state/threads/<thread_id>/tool-results/" in skill.read_text()


@pytest.mark.parametrize("path, expected", [
    ("/ws/.msryzen/state/registry/mcp-servers.json", True),
    ("/ws/.msryzen/state/registry", True),
    ("/ws/copy/.msryzen/state/registry/hooks.json", True),
    ("/ws/.msryzen/state/registry-notes/x.json", False),
    ("/ws/registry/mcp-servers.json", False),
    ("/ws/.msryzen/state", False),
])
def test_has_dir_matches_whole_components(path, expected):
    assert layout.has_dir(PurePath(path).parts, layout.REGISTRY_DIR) is expected


def test_session_directories_live_under_thread_state_and_scratch(tmp_path):
    assert layout.bash_output_dir(tmp_path, "t1") == tmp_path / ".msryzen/state/threads/t1/bash-output"
    assert layout.subagents_dir(tmp_path, "t1") == tmp_path / ".msryzen/state/threads/t1/subagents"
    assert layout.scratch_dir(tmp_path, "t1") == tmp_path / ".msryzen/scratch/t1"
    assert layout.session_scratch_dir(tmp_path, None) is None
    assert layout.scratch_tmp_path(tmp_path, "t1", "/tmp/sub/job.log") == (
        tmp_path / ".msryzen/scratch/t1/sub/job.log"
    )
    from topdown_agent.path_bounds import PathBoundsError
    for bad in ("", "../escape", "a/b"):
        with pytest.raises(PathBoundsError):
            layout.scratch_dir(tmp_path, bad)
        with pytest.raises(PathBoundsError):
            layout.bash_output_dir(tmp_path, bad)
        with pytest.raises(PathBoundsError):
            layout.subagents_dir(tmp_path, bad)


def test_existing_thread_cleanup_dirs_returns_state_and_scratch_kinds(tmp_path, monkeypatch):
    from dataclasses import replace

    ws = tmp_path / "ws"
    state = ws / ".msryzen/state/threads/t1"
    scratch = ws / ".msryzen/scratch/t1"
    state.mkdir(parents=True)
    scratch.mkdir(parents=True)

    assert layout.existing_thread_cleanup_dirs(ws, "t1") == [
        ("thread_state", state),
        ("thread_scratch", scratch),
    ]
    assert layout.existing_thread_cleanup_dirs(ws, "../escape") == []

    monkeypatch.setattr(
        layout,
        "DIRS",
        tuple(replace(d, deleted_with_session=False) if d.rel == "scratch" else d for d in layout.DIRS),
    )
    assert layout.existing_thread_cleanup_dirs(ws, "t1") == [("thread_state", state)]


def _assert_ro_refused(paths, ctx, candidate: str, expected_code: str) -> None:
    target = (ctx.root / candidate).resolve()
    for purpose in ("write", "create"):
        with pytest.raises(paths.PathResolutionError) as exc_info:
            paths.classify(candidate, ctx, purpose=purpose)
        assert exc_info.value.code == expected_code
        with pytest.raises(paths.PathResolutionError) as direct_exc:
            paths._write_access(ctx, target, target, purpose)
        assert direct_exc.value.code == expected_code


async def test_all_mount_ro_layout_dirs_are_refused_by_paths_write_access(tmp_path: Path) -> None:
    from tests.helpers.state import make_thread_store, seed_thread
    from topdown_agent.workspace import paths

    store = await make_thread_store(tmp_path)
    try:
        await seed_thread(store, "t-ro")
        ctx = await paths.path_context("t-ro", store.database)
        ro_entries = [entry for entry in layout.DIRS if entry.bash is layout.Mount.RO]
        assert ro_entries
        for entry in ro_entries:
            rel_dir = f"{layout.PRODUCT_DIR}/{entry.rel}"
            expected_code = {
                "memory": "USE_MEMORY_TOOL",
                "presets": "USE_PRESET_WORKFLOW",
            }.get(entry.rel, "PATH_OUT_OF_SCOPE")
            _assert_ro_refused(paths, ctx, rel_dir, expected_code)
            _assert_ro_refused(paths, ctx, f"{rel_dir}/probe.txt", expected_code)
    finally:
        await store.close()


def test_settings_drops_windows_default_workspace_branch() -> None:
    from topdown_agent.config import settings

    assert not hasattr(settings, "IS_WINDOWS")
    assert not hasattr(settings, "tempfile")
    assert Path(layout.DEFAULT_WORKSPACE_ROOT) == settings.DEFAULT_WORKSPACE_ROOT


async def test_tool_run_and_integration_paths_derive_from_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from topdown_agent.agent.tools import run_workflow, task_subagent_job, toolpack_check

    monkeypatch.setattr(layout, "PRODUCT_RUNS_DIR", ".custom/runs")
    monkeypatch.setattr(layout, "INTEGRATIONS_DIR", ".custom/integ")

    assert run_workflow._rel_run_log("job-1", "", None) == ".custom/runs/job-1.log"
    assert task_subagent_job._run_rel("run-1", "output.log") == ".custom/runs/run-1/output.log"

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(
        toolpack_check.user_packs,
        "smoke",
        AsyncMock(return_value=SimpleNamespace(ok=True, facts={})),
    )
    example, smoke_ok, err = await toolpack_check._run_example_step(
        SimpleNamespace(_svc=object()), ws.resolve(), SimpleNamespace(spec=SimpleNamespace(name="demo")), ws, "draft"
    )
    assert smoke_ok is True and err is None
    assert example["record_dir"] == ".custom/integ/demo/check-1/"
    assert (ws.resolve() / ".custom/integ/demo/check-1").is_dir()
