from tests.api.conftest import api_client
from tests.api.test_demo_examples import examples


def test_demo_project_registration_cannot_change_shared_read_roots(examples, tmp_path, monkeypatch):
    from topdown_agent.api import logs
    from topdown_agent.api.deps import allowed_read_roots

    client, _, _, _ = examples
    external = tmp_path.parent / (tmp_path.name + "-external")
    external.mkdir()
    log = external / "synthetic_stdout.log"
    log.write_text("synthetic review data\n", encoding="utf-8")
    monkeypatch.setattr(logs, "_handle_path", lambda fd: log.resolve())
    before_roots = client.portal.call(allowed_read_roots)
    before = client.get("/log-content", params={"output_dir": str(external)})
    added = client.post("/projects", json={"path": str(external)})
    after_roots = client.portal.call(allowed_read_roots)
    after = client.get("/log-content", params={"output_dir": str(external)})
    removed = client.delete("/projects", params={"path": str(external)})
    final_roots = client.portal.call(allowed_read_roots)
    print("before:", before.status_code, "added:", added.status_code,
          "after:", after.status_code, "lines:", after.json().get("lines"),
          "removed:", removed.status_code,
          "roots:", external in before_roots, external in after_roots, external in final_roots)
    assert before.status_code == 403
    assert added.status_code == 403 and removed.status_code == 403
