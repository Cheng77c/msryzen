"""The approval describes the files resolved for each workflow run."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.agent.test_run_workflow import TID, _edit, _tab, adapter  # noqa: F401
from tests.agent.test_run_workflow_multitab import _variants
from topdown_agent.agent.approval import build_run_workflow_approval
from topdown_agent.path_bounds import path_key
from topdown_agent.runtime import sample_manifest as sm


@pytest.mark.asyncio
async def test_card_reports_workspace_relative_inputs(adapter, tmp_path: Path):
    folder = tmp_path / "inputs"
    folder.mkdir()
    raw, fasta, annotation = (folder / "sample.raw", folder / "db.fasta", folder / "labels.csv")
    for path in (raw, fasta, annotation):
        path.write_text("example\n")
    tab = await _tab(adapter)
    card, error = await build_run_workflow_approval(
        adapter, {"action": "start", "tab_id": tab,
                  "datasets": [str(raw), str(fasta)], "annotation_path": str(annotation)}, TID, "tc")
    assert error is None, error
    inputs = card["runner"]["inputs"]
    assert inputs == {
        "data": {"paths": ["inputs/sample.raw"], "count": 1},
        "fasta": {"paths": ["inputs/db.fasta"], "count": 1},
        "annotation": {"paths": ["inputs/labels.csv"], "count": 1},
    }
    assert str(tmp_path) not in str(inputs)


@pytest.mark.asyncio
async def test_batch_uses_each_tabs_selected_manifest_and_library(adapter, tmp_path: Path):
    a, b = tmp_path / "a.raw", tmp_path / "b.raw"
    db_a, db_b = tmp_path / "a.fasta", tmp_path / "b.fasta"
    for path in (a, b):
        path.write_text("raw\n")
    for path in (db_a, db_b):
        path.write_text(">protein\nPEPTIDEK\n")
    manifest = await sm.propose(
        adapter._jm._store, project_key=path_key(tmp_path.resolve()), name="samples",
        rows=[{"sample_key": "A", "file": str(a)}, {"sample_key": "B", "file": str(b)}])
    await sm.decide(adapter._jm._store, manifest["manifest_id"], manifest["version"],
                    to=sm.CONFIRMED, actor="user")
    tabs = await _variants(adapter, 2)
    for tab, excluded, fasta in zip(tabs, ("B", "A"), (db_a, db_b)):
        await adapter.set_tab_raw_paths(thread_id=TID, panel="bottom-up", tab_id=tab,
                                        fasta_path=str(fasta))
        result = await _edit(adapter, [{"op": "set_samples", "manifest_id": manifest["manifest_id"],
                                        "version": manifest["version"], "excluded": [excluded]}], tab_id=tab)
        assert result["ok"], result
    card, error = await build_run_workflow_approval(
        adapter, {"action": "start", "tab_ids": tabs}, TID, "tc")
    assert error is None, error
    first, second = [p["inputs"] for p in card["runner"]["plans"]]
    assert first["data"] == {"paths": ["a.raw"], "count": 1}
    assert second["data"] == {"paths": ["b.raw"], "count": 1}
    assert first["fasta"] == {"paths": ["a.fasta"], "count": 1}
    assert second["fasta"] == {"paths": ["b.fasta"], "count": 1}


@pytest.mark.asyncio
async def test_desktop_outside_and_symlinked_paths_show_resolved_locations(adapter, tmp_path: Path, monkeypatch):
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    outside = tmp_path.parent / "elsewhere.raw"
    outside.write_text("raw\n")
    linked = tmp_path / "linked.raw"
    linked.symlink_to(outside)
    inside = tmp_path / "inside.raw"
    inside.write_text("raw\n")
    annotation = tmp_path.parent / "private.csv"
    annotation.write_text("sample,group\n")
    tab = await _tab(adapter)
    card, error = await build_run_workflow_approval(
        adapter, {"action": "start", "tab_id": tab,
                  "datasets": [str(inside), str(outside), str(linked)],
                  "annotation_path": str(annotation)}, TID, "tc")
    assert error is None, error
    inputs = card["runner"]["inputs"]
    assert inputs["data"] == {"paths": ["inside.raw"], "count": 3, "locations": [
        {"kind": "local", "path": str(outside.resolve())},
        {"kind": "local", "path": str(outside.resolve())},
    ]}
    assert inputs["annotation"] == {"paths": [], "count": 1, "locations": [
        {"kind": "local", "path": str(tmp_path.parent / "private.csv")}]}


@pytest.mark.asyncio
async def test_relative_path_is_displayed_from_the_selected_workspace(adapter, tmp_path: Path, monkeypatch):
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    outside = tmp_path.parent / "legacy-input.raw"
    outside.write_text("outside\n")
    (tmp_path / "legacy-input.raw").write_text("different file\n")
    monkeypatch.chdir(tmp_path.parent)
    tab = await _tab(adapter)
    card, error = await build_run_workflow_approval(
        adapter, {"action": "start", "tab_id": tab, "datasets": ["legacy-input.raw"]}, TID, "tc")
    assert error is None, error
    assert card["runner"]["inputs"]["data"] == {"paths": ["legacy-input.raw"], "count": 1}


@pytest.mark.asyncio
async def test_demo_inputs_identify_shared_and_unknown_locations(adapter, tmp_path: Path, monkeypatch):
    from topdown_agent.workspace import read_roots

    shared = tmp_path.parent / "shared-data"
    shared.mkdir()
    (shared / "refs").mkdir()
    database = shared / "refs" / "library.fasta"
    database.write_text(">protein\nPEPTIDEK\n")
    unknown = tmp_path.parent / "private.raw"
    unknown.write_text("raw\n")
    (shared / "link.raw").symlink_to(unknown)
    other_workspace = shared / "other-session"
    other_workspace.mkdir()
    (other_workspace / "other.raw").write_text("raw\n")
    (tmp_path / "sample.raw").write_text("raw\n")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", "enabled")

    async def roots(_thread_id, _setting):
        return [shared.resolve(), tmp_path.resolve()], [other_workspace.resolve()]

    monkeypatch.setattr(read_roots, "demo_read_roots", roots)
    tab = await _tab(adapter)
    card, error = await build_run_workflow_approval(
        adapter, {"action": "start", "tab_id": tab,
                  "datasets": [str(tmp_path / "sample.raw"), str(unknown), str(shared / "link.raw"),
                               str(other_workspace / "other.raw"), str(database)]}, TID, "tc")
    assert error is None, error
    inputs = card["runner"]["inputs"]
    assert inputs["data"]["paths"] == ["sample.raw"]
    assert inputs["data"]["locations"] == [
        {"kind": "unknown", "path": "private.raw"},
        {"kind": "unknown", "path": "private.raw"},
        {"kind": "unknown", "path": "other.raw"},
    ]
    assert inputs["fasta"]["locations"] == [{"kind": "shared", "path": "refs/library.fasta"}]
    assert str(tmp_path.parent) not in str(inputs)


@pytest.mark.asyncio
async def test_desktop_outside_input_shows_local_path(adapter, tmp_path: Path, monkeypatch):
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    outside = tmp_path.parent / "local.raw"
    outside.write_text("raw\n")
    tab = await _tab(adapter)
    card, error = await build_run_workflow_approval(
        adapter, {"action": "start", "tab_id": tab, "datasets": [str(outside)]}, TID, "tc")
    assert error is None, error
    assert card["runner"]["inputs"]["data"]["locations"] == [
        {"kind": "local", "path": str(outside.resolve())}]


@pytest.mark.asyncio
async def test_demo_uses_browse_roots_and_falls_back_when_they_are_unavailable(adapter, tmp_path: Path, monkeypatch):
    from topdown_agent.api import deps
    from topdown_agent.runtime import demo_presets
    from topdown_agent.workspace import read_roots

    shared = tmp_path.parent / "browse-data"
    shared.mkdir()
    database = shared / "library.fasta"
    database.write_text(">protein\nPEPTIDEK\n")
    tab = await _tab(adapter)

    class Store:
        async def initialize(self):
            pass

        async def get_thread(self, thread_id):
            return SimpleNamespace(workspace_root=str(tmp_path)) if thread_id == TID else None

    deployment = tmp_path.parent / "deployment"
    config = demo_presets.DemoConfig(deployment, 1, ())

    async def roots():
        return deployment, {TID: str(tmp_path)}, []

    monkeypatch.setattr(read_roots, "get_thread_store", lambda: Store())
    monkeypatch.setattr(read_roots, "read_root_sources", roots)
    monkeypatch.setattr(deps, "studio_db_path", lambda: str(tmp_path.parent / "state" / "jobs.db"))
    monkeypatch.setattr(demo_presets, "load_config", lambda: config)
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(tmp_path.parent / "settings" / "presets.json"))
    monkeypatch.setenv("TOPDOWN_BROWSE_DEFAULT", str(shared))
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(tmp_path.parent / "memory"))
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    monkeypatch.delenv("TOPDOWN_TEMPLATES_DIR", raising=False)

    async def make_card():
        card, error = await build_run_workflow_approval(
            adapter, {"action": "start", "tab_id": tab, "datasets": [str(database)]}, TID, "tc")
        assert error is None, error
        return card["runner"]["inputs"]["fasta"]

    assert (await make_card())["locations"] == [{"kind": "shared", "path": "library.fasta"}]

    async def unavailable():
        raise RuntimeError("root lookup unavailable")

    monkeypatch.setattr(read_roots, "read_root_sources", unavailable)
    inputs = await make_card()
    assert inputs["locations"] == [{"kind": "unknown", "path": "library.fasta"}]
    assert str(tmp_path.parent) not in str(inputs)
