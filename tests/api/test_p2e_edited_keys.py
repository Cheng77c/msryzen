"""P2-E: a whole-document PUT carries ``edited_keys`` — the parameter keys the user edited in this
write, per tab and step (DEC-079 supplement). They are labelled ``user`` even when the value is the
stored one; keys not listed keep their stored label."""
from __future__ import annotations

from fastapi.testclient import TestClient

from topdown_agent.api.deps import get_job_store
from tests.api.test_graph_docs import _doc


def _stored_with_agent_labels(client: TestClient, tid: str) -> dict:
    """A document whose two parameters were last written by the agent."""
    doc = _doc("t1")
    doc["tabs"][0]["steps"] = [{"step_id": "s", "tool": "topfd", "params": {"a": 1, "b": 2},
                                "param_by": {"a": "agent", "b": "agent"}}]
    other = {"step_id": "o", "tool": "topfd", "params": {"a": 1}, "param_by": {"a": "agent"}}
    doc["tabs"][0]["steps"].append(other)

    async def go():
        await get_job_store().save_graph_doc(tid, doc)
    client.portal.call(go)
    stored = client.get("/graph-docs", params={"thread_id": tid}).json()
    assert stored["doc"]["tabs"][0]["steps"][0]["param_by"] == {"a": "agent", "b": "agent"}
    return stored


def _labels(client: TestClient, tid: str) -> dict:
    steps = client.get("/graph-docs", params={"thread_id": tid}).json()["doc"]["tabs"][0]["steps"]
    return {s["step_id"]: s.get("param_by") for s in steps}


def _put(client: TestClient, tid: str, stored: dict, **extra):
    return client.put("/graph-docs", json={"thread_id": tid, "doc": stored["doc"],
                                           "base_version": stored["version"], **extra})


def test_a_listed_key_is_the_users_even_when_its_value_is_the_stored_one(api_client: TestClient) -> None:
    tid = "t-ek-same"
    stored = _stored_with_agent_labels(api_client, tid)
    r = _put(api_client, tid, stored, edited_keys={"t1": {"s": ["a"]}})
    assert r.status_code == 200, r.text
    assert _labels(api_client, tid) == {"s": {"a": "user", "b": "agent"}, "o": {"a": "agent"}}


def test_without_the_list_the_same_value_keeps_the_stored_label(api_client: TestClient) -> None:
    tid = "t-ek-none"
    stored = _stored_with_agent_labels(api_client, tid)
    assert _put(api_client, tid, stored).status_code == 200
    assert _labels(api_client, tid) == {"s": {"a": "agent", "b": "agent"}, "o": {"a": "agent"}}


def test_the_list_is_per_tab_and_step_and_junk_in_it_is_ignored(api_client: TestClient) -> None:
    tid = "t-ek-junk"
    stored = _stored_with_agent_labels(api_client, tid)
    for junk in ({"other-tab": {"s": ["a"]}},                  # another tab
                 {"t1": {"nope": ["a"]}},                       # a step that is not there
                 {"t1": {"s": ["not_a_param"]}},                # a key the step does not have
                 {"t1": {"s": "a"}}, {"t1": ["s"]}, ["t1"], "x", {"t1": {"s": [1, None, ["a"]]}}):
        r = _put(api_client, tid, stored, edited_keys=junk)
        assert r.status_code == 200, (junk, r.text)
        assert _labels(api_client, tid) == {"s": {"a": "agent", "b": "agent"}, "o": {"a": "agent"}}, junk
        stored = api_client.get("/graph-docs", params={"thread_id": tid}).json()


def test_a_listed_key_with_a_changed_value_is_the_users_and_the_rest_are_untouched(
        api_client: TestClient) -> None:
    tid = "t-ek-changed"
    stored = _stored_with_agent_labels(api_client, tid)
    stored["doc"]["tabs"][0]["steps"][0]["params"]["b"] = 5
    assert _put(api_client, tid, stored, edited_keys={"t1": {"s": ["b"]}}).status_code == 200
    assert _labels(api_client, tid) == {"s": {"a": "agent", "b": "user"}, "o": {"a": "agent"}}
