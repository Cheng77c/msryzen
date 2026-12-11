"""/api/tools contract for P5e: awaiting_user tasks, stable i18n key names, and the case-③ guided flow."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from topdown_agent.agent.tools.toolpack_catalog import AWAITING_USER
from topdown_agent.db.bootstrap import open_state
from topdown_agent.runtime import state_db
from topdown_agent.runtime.tool_tasks import reset_tool_task_manager
from topdown_agent.service import tool_settings

_TERMINAL = {"completed", "failed", "cancelled"}
_I18N_KEYS = {
    "status_awaiting_user": "setup.task.stage.awaiting_user",
    "task_awaiting_user": "setup.task.awaitingUser",
    "task_interrupted_recoverable": "setup.task.interruptedRecoverable",
    "task_interrupted_dirty": "setup.task.interruptedDirty",
    "guided_batch_title": "setup.guided.title",
    "guided_step_download": "setup.guided.stepDownload",
    "guided_step_link": "setup.guided.stepLink",
}
_TOOL_SETUP_DICT = Path(__file__).resolve().parents[2] / "agent-chat-ui" / "src" / "i18n" / "tool-setup.ts"


def _manual_suite(suite_id: str, version: str = "1.0.0") -> None:
    suite_dir = tool_settings.user_packs_dir() / suite_id / version
    tool_dir = suite_dir / "tools" / suite_id
    tool_dir.mkdir(parents=True)
    terms = f"https://vendor.example.org/{suite_id}/license"
    (suite_dir / "suite.yml").write_text(yaml.safe_dump({
        "pack_schema": 1, "id": suite_id, "version": version, "pack_rev": 1,
        "license": {"spdx": "proprietary", "redistributable": False, "terms_url": terms},
        "platforms": {"linux-64": {"source": "manual"}, "win-64": {"source": "manual"}},
        "probe": {"files": [suite_id]},
        "acquire": {"file": f"{suite_id}-{version}.zip", "url": f"https://vendor.example.org/{suite_id}",
                    "instructions": f"Download {suite_id} after accepting the license.", "terms_url": terms},
    }), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump({
        "id": suite_id, "label": f"Guided {suite_id}", "summary": "Manual license tool", "family": ["utility"],
        "binary": {"program": suite_id}, "supported_input_extensions": [".fasta"],
        "inputs": [{"role": "database", "extensions": [".fasta"], "required": True}],
        "outputs": [{"pattern": "*.tsv", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "description": "Threads"}],
        "run": {"kind": "steps", "steps": {"inputs": {"database": {"suffixes": [".fasta"], "required": True}},
                                           "steps": [{"args": ["binary", "input:database", "output_dir"]}]}},
    }), encoding="utf-8")


def _program(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture(autouse=True)
def _fresh_tasks() -> Any:
    reset_tool_task_manager()
    yield
    reset_tool_task_manager()


@pytest.fixture
def client(api_client: TestClient) -> TestClient:
    """The API with its state database open, as after a normal backend start."""
    from topdown_agent.db.bootstrap import ensure_open

    api_client.portal.call(ensure_open, state_db._shared_database())
    return api_client


def _poll(client: TestClient, task_id: str, statuses: set[str]) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for _ in range(500):
        body = client.get(f"/api/tools/tasks/{task_id}").json()
        if body.get("status") in statuses:
            break
    return body


def _start(client: TestClient, suites: list[str]) -> dict[str, Any]:
    resp = client.post("/api/tools/guided/batch", json={"suites": suites})
    assert resp.status_code == 202, resp.text
    assert resp.json()["state"] == AWAITING_USER
    return _poll(client, resp.json()["task_id"], {AWAITING_USER, *_TERMINAL})


def test_catalog_lists_waiting_tasks_and_stable_i18n_key_names(client: TestClient) -> None:
    body = client.get("/api/tools/catalog").json()
    assert body["awaiting_user_tasks"] == []
    assert body["i18n_keys"] == _I18N_KEYS


def test_guided_batch_waits_for_the_user_then_ends_by_linking(client: TestClient, tmp_path: Path) -> None:
    _manual_suite("academic-a")
    _manual_suite("academic-b", "2.0.0")
    task = _start(client, ["academic-a", "academic-b"])
    assert (task["status"], task["stage"], task["awaiting_reason"]) == (
        AWAITING_USER, AWAITING_USER, "manual_download_and_license")
    steps = task["awaiting_payload"]["suites"]
    assert [s["suite_id"] for s in steps] == ["academic-a", "academic-b"]
    assert all(s["download_url"] and s["license_url"] and s["instructions"] for s in steps)
    assert task["awaiting_payload"]["i18n_keys"] == _I18N_KEYS
    waiting = client.get("/api/tools/catalog").json()["awaiting_user_tasks"]
    assert [t["task_id"] for t in waiting] == [task["task_id"]]

    prog_a, prog_b = _program(tmp_path / "dl" / "academic-a"), _program(tmp_path / "dl2" / "academic-b")
    resumed = client.post(f"/api/tools/tasks/{task['task_id']}/resume", json={
        "paths_by_suite": {"academic-a": str(prog_a), "academic-b": str(prog_b)}, "accepted_license": True})
    assert resumed.status_code == 202, resumed.text
    done = _poll(client, task["task_id"], _TERMINAL)
    assert done["status"] == "completed", done
    assert done["result"]["linked_suites"] == ["academic-a", "academic-b"]
    assert {k: v for k, v in tool_settings.read_paths().items() if k.startswith("academic")} == {
        "academic-a": str(prog_a), "academic-b": str(prog_b)}


def test_guided_resume_refuses_traversal_and_cancelled_tasks(client: TestClient, tmp_path: Path) -> None:
    _manual_suite("academic-c")
    task_id = _start(client, ["academic-c"])["task_id"]
    real = _program(tmp_path / "bin" / "academic-c")
    (tmp_path / "alias").symlink_to(real)
    for bad in ("/tmp/../etc/passwd", str(tmp_path / "alias"), "academic-c"):
        resp = client.post(f"/api/tools/tasks/{task_id}/resume", json={"paths_by_suite": {"academic-c": bad},
                                                                              "accepted_license": True})
        assert (resp.status_code, resp.json()["error_code"]) == (422, "INVALID_PATH"), (bad, resp.text)
    assert client.get(f"/api/tools/tasks/{task_id}").json()["status"] == AWAITING_USER

    cancelled = client.post(f"/api/tools/tasks/{task_id}/cancel")
    assert cancelled.json()["status"] == "cancelled"
    after = client.post(f"/api/tools/tasks/{task_id}/resume", json={"paths_by_suite": {"academic-c": str(real)},
                                                                                "accepted_license": True})
    assert (after.status_code, after.json()["error_code"]) == (409, "TASK_NOT_RESUMABLE")
    assert "academic-c" not in tool_settings.read_paths()


def test_every_advertised_i18n_key_is_in_both_frontend_dictionaries() -> None:
    from topdown_agent.agent.tools.toolpack_catalog import I18N_KEYS
    from topdown_agent.repos import tool_tasks as tool_tasks_repo

    src = _TOOL_SETUP_DICT.read_text(encoding="utf-8")
    zh_part, en_part = src.split("\nconst en", 1)
    advertised = {*I18N_KEYS.values(), tool_tasks_repo.PLACEHOLDER_AWAITING_USER_MESSAGE,
                  tool_tasks_repo.PLACEHOLDER_CRASH_RECOVERABLE_MESSAGE,
                  tool_tasks_repo.PLACEHOLDER_CRASH_DIRTY_MESSAGE}
    for key in sorted(advertised):
        for lang, part in (("zh", zh_part), ("en", en_part)):
            m = re.search(rf'^\s*"{re.escape(key)}":\s*"([^"]+)"', part, re.M)
            assert m and m.group(1).strip(), (lang, key)


def test_a_second_guided_flow_for_a_suite_already_in_flight_is_refused(client: TestClient) -> None:
    _manual_suite("academic-e")
    first = _start(client, ["academic-e"])
    again = client.post("/api/tools/guided/batch", json={"suites": ["academic-e"]})
    assert (again.status_code, again.json()["error_code"]) == (409, "ACQUIRE_IN_PROGRESS"), again.text
    assert again.json()["task_id"] == first["task_id"]
    assert [t["task_id"] for t in client.get("/api/tools/tasks").json()["tasks"]] == [first["task_id"]]


def test_old_verification_code_route_and_mode_are_gone(client: TestClient) -> None:
    assert client.post("/api/tools/restricted/nesvilab/request-codes", json={"tools": ["x"]}).status_code in (404, 405)
    resp = client.post("/api/tools/restricted/some-tool/acquire", json={"mode": "nesvilab_upgrader"})
    assert resp.status_code == 422, resp.text
    assert "nesvilab_upgrader" not in client.app.openapi()["components"]["schemas"]["RestrictedAcquireBody"][
        "properties"]["mode"]["enum"]


def test_guided_resume_without_license_acceptance_is_refused(client: TestClient, tmp_path: Path) -> None:
    _manual_suite("academic-f")
    task_id = _start(client, ["academic-f"])["task_id"]
    prog = _program(tmp_path / "bin" / "academic-f")
    resp = client.post(f"/api/tools/tasks/{task_id}/resume",
                       json={"paths_by_suite": {"academic-f": str(prog)}, "accepted_license": False})
    assert (resp.status_code, resp.json()["error_code"]) == (422, "LICENSE_NOT_ACCEPTED"), resp.text
    assert client.get(f"/api/tools/tasks/{task_id}").json()["status"] == AWAITING_USER
    assert "academic-f" not in tool_settings.read_paths()


def test_academic_profile_routes_are_gone(client: TestClient) -> None:
    assert client.get("/api/tools/academic-profile").status_code in (404, 405)
    assert client.put("/api/tools/academic-profile", json={}).status_code in (404, 405)


def test_unknown_suite_opens_no_task(client: TestClient) -> None:
    resp = client.post("/api/tools/guided/batch", json={"suites": ["no-such-suite"]})
    assert (resp.status_code, resp.json()["error_code"]) == (404, "TOOLPACK_NOT_FOUND")
    assert client.get("/api/tools/tasks").json()["tasks"] == []


@pytest.mark.asyncio
async def test_waiting_guided_task_survives_a_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from topdown_agent.api import tools_setup
    from topdown_agent.api.tools_setup_guided import GuidedBatchBody, start_guided_batch
    from topdown_agent.runtime.tool_tasks import get_tool_task_manager

    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    _manual_suite("academic-d")
    async with await open_state(tmp_path / "state") as db:
        monkeypatch.setattr(state_db, "_database", db)
        resp = await start_guided_batch(GuidedBatchBody(suites=["academic-d"]))
        task_id = json.loads(resp.body)["task_id"]
        mgr = get_tool_task_manager()
        for _ in range(500):
            if (snap := await mgr.get_async(task_id)) is not None and snap.status == AWAITING_USER:
                break
            await asyncio.sleep(0.01)
        reset_tool_task_manager()  # the process restarts: memory is gone, the database stays
        assert await mgr.reconcile_on_startup(db) == []
        listed = await tools_setup.list_tool_tasks()
        assert [(t["task_id"], t["status"]) for t in listed["tasks"]] == [(task_id, AWAITING_USER)]
        assert (await tools_setup.cancel_tool_task(task_id))["status"] == "cancelled"
