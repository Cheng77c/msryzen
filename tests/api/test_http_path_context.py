"""Read endpoints use the workspace of the supplied thread."""

import pytest


@pytest.mark.parametrize("spelling", ["relative", "absolute", "dot-segments", "alias"])
def test_thread_reads_resolve_workspace_paths(api_client, tmp_path, monkeypatch, spelling):
    workspace = tmp_path / "selected"
    run = workspace / "runs"
    run.mkdir(parents=True)
    (workspace / "sub").mkdir()
    (workspace / "alias").symlink_to(run, target_is_directory=True)
    log = run / "tool_stdout.log"
    log.write_text("completed\n", encoding="utf-8")
    assert api_client.put("/threads/reader/workspace", json={"path": str(workspace)}).status_code == 200

    monkeypatch.chdir(tmp_path)
    directory = {"relative": "runs", "absolute": str(run), "dot-segments": "sub/../runs", "alias": "alias"}[spelling]
    preview = api_client.get("/workspace-file", params={"thread_id": "reader", "path": f"{directory}/{log.name}"})
    logs = api_client.get("/log-content", params={"thread_id": "reader", "output_dir": directory})
    browse = api_client.post("/list-dir", json={"path": str(workspace / directory)})

    assert preview.status_code == logs.status_code == browse.status_code == 200
    assert preview.json()["text"] == "completed"
    assert logs.json()["lines"] == ["completed"]
    assert browse.json()["path"] == str(run)


def test_registered_data_root_reads_leave_roots_unchanged(api_client, tmp_path):
    workspace = tmp_path / "selected"
    workspace.mkdir()
    external = tmp_path.with_name(f"{tmp_path.name}-data")
    external.mkdir()
    log = external / "tool_stdout.log"
    log.write_text("completed\n", encoding="utf-8")
    assert api_client.put("/threads/reader/workspace", json={"path": str(workspace)}).status_code == 200
    registered = api_client.post("/threads/reader/data-roots", json={"paths": [str(external)]})
    assert registered.status_code == 201
    assert registered.json()["data_roots"] == [str(external)]

    for _ in range(2):
        preview = api_client.get("/workspace-file", params={"thread_id": "reader", "path": str(log)})
        logs = api_client.get("/log-content", params={"thread_id": "reader", "output_dir": str(external)})
        assert preview.status_code == logs.status_code == 200
        assert preview.json()["text"] == "completed"
        assert logs.json()["lines"] == ["completed"]
    assert api_client.get("/threads/reader").json()["data_roots"] == [str(external)]
