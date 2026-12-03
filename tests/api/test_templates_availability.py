"""P0-7 A3: the template list says which templates cannot run here, and why."""
from __future__ import annotations

from fastapi.testclient import TestClient

from topdown_agent.api.deps import get_job_manager
from topdown_agent.service import tool_settings
from topdown_agent.templates import load_all
from topdown_agent.api.templates import _resolve_root


def _templates_using(tool: str) -> list[str]:
    index, _ = load_all(_resolve_root())
    return sorted(t.id for t in index.values() if any(s.tool == tool for s in t.steps))


def _by_id(client: TestClient) -> dict[str, dict]:
    return {t["id"]: t for t in client.get("/api/templates").json()["templates"]}


def test_every_template_carries_the_fields_and_all_run_when_all_tools_are_there(
        api_client: TestClient) -> None:
    listed = _by_id(api_client)
    assert listed
    for t in listed.values():
        assert t["unavailable_tools"] == [] and t["runnable"] is True, t["id"]


def test_a_missing_tool_greys_exactly_the_templates_that_use_it(api_client: TestClient) -> None:
    gone = "ptmprophet"
    using = _templates_using(gone)
    assert using, "fixture assumption: some template uses ptmprophet"
    get_job_manager()._service.locate = lambda spec: (
        ("/nonexistent/ptmprophet", None) if spec.name == gone else ("/bin/true", None))
    listed = _by_id(api_client)
    for tid, t in listed.items():
        if tid in using:
            assert t["runnable"] is False, tid
            assert [u["tool"] for u in t["unavailable_tools"]] == [gone]
            assert t["unavailable_tools"][0]["state"] == "missing"
            assert "/nonexistent/ptmprophet" in t["unavailable_tools"][0]["reason"]
        else:
            assert t["runnable"] is True and t["unavailable_tools"] == [], tid


def test_instantiating_a_template_that_cannot_run_is_a_409_naming_the_tool(
        api_client: TestClient) -> None:
    gone = "ptmprophet"
    tid = _templates_using(gone)[0]
    get_job_manager()._service.locate = lambda spec: (
        ("/nonexistent/ptmprophet", None) if spec.name == gone else ("/bin/true", None))
    r = api_client.post(f"/api/templates/{tid}/instantiate",
                        json={"parent_node_id": "whatever", "thread_id": ""})
    assert r.status_code == 409, r.text
    assert gone in r.json()["detail"] and "missing" in r.json()["detail"]


def test_a_template_that_can_run_is_not_a_409(api_client: TestClient) -> None:
    r = api_client.post("/api/templates/topdown-topfd/instantiate",
                        json={"parent_node_id": "no-such-node", "thread_id": ""})
    assert r.status_code != 409, r.text


def test_a_greyed_template_can_still_be_viewed(api_client: TestClient) -> None:
    """D20: viewable, not runnable."""
    tid = _templates_using("ptmprophet")[0]
    get_job_manager()._service.locate = lambda spec: ("/nonexistent/x", None)
    r = api_client.get(f"/api/templates/{tid}")
    assert r.status_code == 200 and r.json()["steps"]


def test_a_switched_off_tool_greys_the_template_too(api_client: TestClient) -> None:
    tool_settings.set_enabled("ptmprophet", False)
    tid = _templates_using("ptmprophet")[0]
    t = _by_id(api_client)[tid]
    assert t["runnable"] is False
    assert [(u["tool"], u["state"]) for u in t["unavailable_tools"]] == [("ptmprophet", "disabled")]
    assert "已在设置中停用" in t["unavailable_tools"][0]["reason"]
    assert api_client.post(f"/api/templates/{tid}/instantiate",
                           json={"parent_node_id": "x", "thread_id": ""}).status_code == 409


def test_an_unverified_tool_is_listed_but_does_not_grey_the_template(api_client: TestClient) -> None:
    using = _templates_using("ptmprophet")
    get_job_manager()._service.locate = lambda spec: (
        ("/bin/bash", None) if spec.name == "ptmprophet" else ("/bin/true", None))
    t = _by_id(api_client)[using[0]]
    assert t["runnable"] is True
    assert [(u["tool"], u["state"]) for u in t["unavailable_tools"]] == [("ptmprophet", "unverified")]
