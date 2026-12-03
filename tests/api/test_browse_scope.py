"""Directory browsing respects the demo session and shared roots."""
from __future__ import annotations

import ntpath
from pathlib import Path

import pytest

from tests.api import test_demo_examples as _demo_examples
from tests.api.conftest import api_client
from tests.api.test_demo_examples import DEMO, EXAMPLE, ORDINARY

globals()["examples"] = _demo_examples.examples


def _browse(client, path: Path | str, thread_id: str = ORDINARY, **extra):
    return client.post("/list-dir", json={"path": str(path), "thread_id": thread_id, **extra})


def test_demo_refuses_other_session_and_unshared_paths(examples, tmp_path):
    client, config, _, _ = examples
    other = config.parent / "live-workspace"
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.mkdir()
    (other / "other.txt").write_text("other", encoding="utf-8")
    (outside / "outside.txt").write_text("outside", encoding="utf-8")

    for path in (other, config.parent, outside, outside / "missing"):
        response = _browse(client, path)
        assert response.status_code == 403, (path, response.status_code, response.text)
    assert _browse(client, outside).json() == _browse(client, outside / "missing").json()


def test_demo_lists_own_example_and_registered_data_roots(examples, tmp_path):
    from topdown_agent.api.deps import get_thread_store

    client, config, _, _ = examples
    own = config.parent / "ordinary-workspace"
    example = config.parent / "example-workspace"
    data = tmp_path.parent / (tmp_path.name + "-data")
    data.mkdir()
    for root, name in ((own, "own.txt"), (example, "example.txt"), (data, "data.txt")):
        (root / name).write_text("ok", encoding="utf-8")
    client.portal.call(get_thread_store().add_project, str(data))

    for root, name in ((own, "own.txt"), (example, "example.txt"), (data, "data.txt")):
        response = _browse(client, root, stat=True)
        assert response.status_code == 200, (root, response.status_code, response.text)
        assert response.json()["path"] == str(root.resolve())
        entry = next(item for item in response.json()["entries"] if item["name"] == name)
        assert entry["is_dir"] is False and entry["size"] == 2


def test_registered_parent_does_not_open_other_session(examples):
    from topdown_agent.api.deps import get_thread_store

    client, config, _, _ = examples
    client.portal.call(get_thread_store().add_project, str(config.parent))
    assert _browse(client, config.parent).status_code == 403
    assert _browse(client, config.parent / "live-workspace").status_code == 403
    assert _browse(client, config.parent / "ordinary-workspace").status_code == 200


@pytest.mark.parametrize("thread_id", [ORDINARY, "new-session"])
def test_demo_cannot_register_an_unshared_workspace(examples, tmp_path, thread_id):
    client, _, _, _ = examples
    outside = tmp_path.parent / (tmp_path.name + "-unshared")
    outside.mkdir()
    (outside / "outside.txt").write_text("outside", encoding="utf-8")
    response = client.put(f"/threads/{thread_id}/workspace", json={"path": str(outside)})
    assert response.status_code == 403, response.text
    assert _browse(client, outside, thread_id).status_code in (403, 503)


def test_demo_can_keep_its_existing_workspace(examples):
    client, config, _, _ = examples
    own = config.parent / "ordinary-workspace"
    response = client.put(f"/threads/{ORDINARY}/workspace", json={"path": str(own)})
    assert response.status_code == 200, response.text
    assert _browse(client, own).status_code == 200


@pytest.mark.parametrize("form", ["dotdot", "trailing_slash", "symlink", "symlink_dotdot"])
def test_demo_path_forms_stay_in_allowed_roots(examples, form):
    client, config, _, _ = examples
    own = config.parent / "ordinary-workspace"
    other = config.parent / "live-workspace"
    (other / "nested").mkdir()
    if form == "dotdot":
        path = str(own / ".." / other.name)
    elif form == "trailing_slash":
        path = str(other) + "///"
    else:
        link = own / "link"
        link.symlink_to(other / "nested" if form == "symlink_dotdot" else other,
                        target_is_directory=True)
        path = str(link / "..") if form == "symlink_dotdot" else str(link)
    response = _browse(client, path)
    assert response.status_code == 403, (form, response.status_code, response.text)


@pytest.mark.parametrize("thread_id", [None, "", "no-such-session"])
def test_demo_requires_a_known_session(examples, thread_id):
    client, config, _, _ = examples
    body = {"path": str(config.parent / "example-workspace")}
    if thread_id is not None:
        body["thread_id"] = thread_id
    response = client.post("/list-dir", json=body)
    assert response.status_code == 503, response.text


def test_demo_unavailable_session_store_is_refused(examples, monkeypatch):
    from topdown_agent.api.deps import get_thread_store

    client, config, _, _ = examples

    async def unavailable(*args, **kwargs):
        raise RuntimeError("session store unavailable")

    monkeypatch.setattr(get_thread_store(), "get_thread", unavailable)
    response = _browse(client, config.parent / "ordinary-workspace")
    assert response.status_code == 503, response.text


def test_demo_unavailable_configuration_is_refused(examples):
    client, config, _, _ = examples
    config.write_text("invalid", encoding="utf-8")
    response = _browse(client, config.parent / "ordinary-workspace")
    assert response.status_code == 503, response.text


def test_ordinary_browsing_remains_unrestricted(api_client, tmp_path, monkeypatch):
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    outside = tmp_path.parent / (tmp_path.name + "-ordinary")
    outside.mkdir()
    (outside / "visible.txt").write_text("normal", encoding="utf-8")
    assert api_client.put(f"/threads/{ORDINARY}/workspace", json={"path": str(outside)}).status_code == 200
    response = api_client.post("/list-dir", json={"path": str(outside), "stat": True})
    assert response.status_code == 200
    assert [(entry["name"], entry["size"]) for entry in response.json()["entries"]] == [
        ("visible.txt", 6),
    ]


@pytest.mark.parametrize("root,target,expected", [
    (r"C:\Data\Project", r"c:\data\PROJECT\Sub", True),
    (r"C:\Data\Project", r"C:/DATA/Project/", True),
    (r"C:\Data\Project", r"C:\Data\Project\..\Other", False),
    (r"C:\Data\Project", r"D:\Data\Project\Sub", False),
    (r"C:\Data\Project", r"C:\Data\ProjectSibling", False),
    (r"\\server\share\Data", r"\\SERVER\SHARE\data\sub", True),
    (r"\\server\share\Data", r"\\server\other\data\sub", False),
])
def test_windows_resolved_path_comparison(root, target, expected):
    from topdown_agent.api.browse import _strip_slashed_drive
    from topdown_agent.path_bounds import str_within

    assert _strip_slashed_drive("/C:\\Data\\Project") == r"C:\Data\Project"
    assert str_within(ntpath.normpath(root), ntpath.normpath(target), windows=True) is expected


def test_app_data_under_deployment_workspace(examples, tmp_path, monkeypatch):
    from topdown_agent.api.deps import get_thread_store
    from topdown_agent.db.bootstrap import data_dir_of
    from topdown_agent.runtime.state_db import studio_db_path

    client, config, data, _ = examples
    app_root = tmp_path / "deployment-workspace"
    app_root.mkdir()
    config_dir = app_root / "app-config"
    config_dir.mkdir()
    (config_dir / "synthetic-setting.txt").write_text("synthetic", encoding="utf-8")
    (app_root / "jobs.db").write_text("synthetic", encoding="utf-8")
    library = app_root / "db"
    library.mkdir()
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(app_root))
    monkeypatch.setenv("TOPDOWN_BROWSE_DEFAULT", str(library))
    assert Path(studio_db_path()) == data_dir_of(app_root) / "jobs.db"
    for path in (app_root, config_dir, Path(data["workspace_root"]), config.parent):
        assert _browse(client, path).status_code == 403, str(path)
    for path in (library, config.parent / "example-workspace"):
        assert _browse(client, path).status_code == 200, str(path)
    private_data = tmp_path.parent / (tmp_path.name + "-app-data")
    private_subdir = private_data / "settings"
    private_subdir.mkdir(parents=True)
    (private_subdir / "setting.json").write_text("synthetic", encoding="utf-8")
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(private_data))
    client.portal.call(get_thread_store().add_project, str(private_subdir))
    assert _browse(client, private_subdir).status_code == 403


def test_existing_log_entry_scope(examples, monkeypatch):
    from topdown_agent.api import logs
    from topdown_agent.api.deps import get_job_store
    from topdown_agent.runtime.models import NodeFact

    client, config, _, _ = examples
    other = config.parent / "live-workspace"
    own = config.parent / "ordinary-workspace"
    for root in (other, own):
        (root / "synthetic_stdout.log").write_text(f"{root.name} log\n", encoding="utf-8")
    monkeypatch.setattr(logs, "_handle_path", lambda fd: current_log.resolve())
    current_log = other / "synthetic_stdout.log"
    assert _browse(client, other).status_code == 403
    response = client.get("/log-content", params={"output_dir": str(other), "thread_id": ORDINARY})
    assert response.status_code == 403, response.text
    store = get_job_store()

    async def register_other_output():
        await store.ensure_lineage_root("other-root", "/synthetic/input.mzML", thread_id=DEMO)
        await store.insert_node(NodeFact(node_id="other-output", root_id="other-root", parent_node_id=None,
                                         job_group_id=None, tool="synthetic", params={}, status="DRAFT",
                                         output_dir=str(other)))

    client.portal.call(register_other_output)
    response = client.get("/log-content", params={"output_dir": str(other), "thread_id": ORDINARY})
    assert response.status_code == 403, response.text
    assert client.get("/log-content", params={"output_dir": str(other)}).status_code == 403
    current_log = own / "synthetic_stdout.log"
    response = client.get("/log-content", params={"output_dir": str(own), "thread_id": ORDINARY})
    assert response.status_code == 200 and response.json()["lines"] == ["ordinary-workspace log"]


def test_new_session_first_workspace(examples, tmp_path, monkeypatch):
    client, config, data, _ = examples
    new_workspace = tmp_path / "new-session-workspace"
    new_workspace.mkdir()
    new_id = "44444444-4444-4444-4444-444444444444"
    response = client.put(f"/threads/{new_id}/workspace", json={"path": str(new_workspace)})
    assert response.status_code == 200, response.text
    assert Path(response.json()["workspace"]).resolve() == new_workspace.resolve()
    assert _browse(client, new_workspace, new_id).status_code == 200
    app_root = tmp_path / "deployment-workspace"
    app_root.mkdir()
    (app_root / "jobs.db").write_text("synthetic", encoding="utf-8")
    config_dir = app_root / "app-config"
    config_dir.mkdir()
    (config_dir / "setting.json").write_text("synthetic", encoding="utf-8")
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(app_root))
    private = config.parent / "live-workspace"
    for index, path in enumerate((private, private / "child", config.parent, app_root,
                                  config_dir, Path(data["workspace_root"]))):
        if path == private / "child":
            path.mkdir()
        new_id = f"55555555-5555-5555-5555-{index:012d}"
        response = client.put(f"/threads/{new_id}/workspace", json={"path": str(path)})
        assert response.status_code == 403, (path, response.text)

    from topdown_agent.api.deps import get_thread_store
    project = tmp_path.parent / (tmp_path.name + "-registered-data")
    project.mkdir()
    (project / "data.txt").write_text("synthetic", encoding="utf-8")
    client.portal.call(get_thread_store().add_project, str(project))
    project_id = "66666666-6666-6666-6666-666666666666"
    response = client.put(f"/threads/{project_id}/workspace", json={"path": str(project)})
    assert response.status_code == 200, response.text
    assert Path(response.json()["workspace"]).resolve() == project.resolve()


def test_ordinary_browsing_with_deleted_thread(api_client, tmp_path, monkeypatch):
    from topdown_agent.runtime import deletion_gate

    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    deletion_gate.clear()
    deletion_gate.mark_deleted(ORDINARY)
    try:
        assert api_client.post("/list-dir", json={"path": str(tmp_path)}).status_code == 200
        assert _browse(api_client, tmp_path).status_code == 200
        response = api_client.post("/list-dir/", json={"path": str(tmp_path), "thread_id": ORDINARY})
        assert response.status_code == 200, response.text
    finally:
        deletion_gate.clear()


def test_new_session_concurrent_workspace_claims(examples, tmp_path, monkeypatch):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from topdown_agent.api.deps import get_thread_store

    client, _, _, _ = examples
    workspace = tmp_path / "concurrent-workspace"
    workspace.mkdir()
    store = get_thread_store()
    original = store.list_workspaces

    async def slow_listing():
        result = await original()
        await asyncio.sleep(0.2)
        return result

    monkeypatch.setattr(store, "list_workspaces", slow_listing)
    start = Barrier(2)

    def claim(thread_id):
        start.wait(timeout=5)
        return client.put(f"/threads/{thread_id}/workspace", json={"path": str(workspace)}).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(claim, ("77777777-7777-7777-7777-777777777777",
                                         "88888888-8888-8888-8888-888888888888")))
    assert sorted(statuses) == [200, 403]


@pytest.mark.parametrize("name", ["memory/user", "secrets", "config"])
def test_new_session_cannot_claim_default_application_data(examples, tmp_path, monkeypatch, name):
    client, _, _, _ = examples
    monkeypatch.delenv("STUDIO_MEMORY_DIR", raising=False)
    memory = tmp_path / name
    memory.mkdir(parents=True)
    thread_id = "99999999-9999-9999-9999-999999999999"
    response = client.put(f"/threads/{thread_id}/workspace", json={"path": str(memory)})
    assert response.status_code == 403, response.text


def test_demo_hides_and_refuses_model_secrets_and_config_even_when_registered(examples, tmp_path, monkeypatch):
    client, _, _, _ = examples
    # Colocated state == deployment so `state` itself is excluded from private roots;
    # TOPDOWN_BROWSE_DEFAULT bypasses the deployment project filter so `_private_directories`
    # enforces secrets/models and config/models.yaml, and empty dirs reach threads.py directly.
    app_root = tmp_path / "colocated-app"
    secrets_dir = app_root / "secrets" / "models"
    config_dir = app_root / "config"
    secrets_dir.mkdir(parents=True)
    config_dir.mkdir(parents=True)
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(app_root))

    for index, protected in enumerate((secrets_dir, config_dir)):
        monkeypatch.setenv("TOPDOWN_BROWSE_DEFAULT", str(protected))
        assert _browse(client, protected).status_code == 403, str(protected)
        claim = client.put(
            f"/threads/bbbbbbbb-bbbb-bbbb-bbbb-{index:012d}/workspace",
            json={"path": str(protected)},
        )
        assert claim.status_code == 403, (protected, claim.text)

    (secrets_dir / "anthropic-main").write_text("sk-secret", encoding="utf-8")
    (config_dir / "models.yaml").write_text("version: 1\n", encoding="utf-8")
    for protected in (app_root / "secrets", secrets_dir, config_dir):
        monkeypatch.setenv("TOPDOWN_BROWSE_DEFAULT", str(protected))
        assert _browse(client, protected).status_code == 403, str(protected)


@pytest.mark.parametrize("operation", ["browse", "register"])
def test_default_tool_configuration_is_not_shared(examples, tmp_path, monkeypatch, operation):
    from topdown_agent.api.deps import get_thread_store

    client, _, _, _ = examples
    home = tmp_path.parent / (tmp_path.name + "-home")
    config_dir = home / ".config" / "tool_service"
    config_dir.mkdir(parents=True)
    (config_dir / "config.toml").write_text("synthetic = true\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    client.portal.call(get_thread_store().add_project, str(config_dir))
    if operation == "browse":
        response = _browse(client, config_dir)
    else:
        response = client.put("/threads/aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa/workspace",
                              json={"path": str(config_dir)})
    assert response.status_code == 403, response.text
