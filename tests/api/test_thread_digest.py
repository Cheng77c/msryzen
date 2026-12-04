"""GET /thread-digest — endpoint behaviour; rule-by-rule parity with the
frontend is in ``test_thread_digest_parity.py``."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from tests.api.test_thread_messages import _seed
from topdown_agent.api import thread_digest as td


def _turn(state: dict) -> dict:
    n = len(state["messages"])
    return {"messages": [
        AIMessage(content="", tool_calls=[{"name": "terminal", "args": {}, "id": f"c{n}"}],
                  usage_metadata={"input_tokens": 100 + n, "output_tokens": 5, "total_tokens": 105 + n,
                                  "input_token_details": {"cache_read": 40}}),
        ToolMessage(content=json.dumps({"kind": "submission", "status": "queued",
                                        "job_ref": {"node_id": f"n{n}", "tool": "toppic"},
                                        "data": {"output_dir": "/o"}}),
                    name="terminal", tool_call_id=f"c{n}"),
    ]}


def test_no_checkpoints_db_is_501(api_client: TestClient) -> None:
    r = api_client.get("/thread-digest?thread_id=t-1")
    assert r.status_code == 501 and r.json() == {"error": "unsupported"}


def test_unknown_thread_is_an_empty_digest(api_client: TestClient) -> None:
    _seed(api_client, "seeded", 1)
    body = api_client.get("/thread-digest?thread_id=never").json()
    assert body["tip"] is None and body["total"] == 0 and body["title"] == ""
    assert body["last_message_id"] is None
    assert body["token"]["latest"] is None and body["token"]["recent"] == []
    assert body["token"]["cache_supported"] is None


def test_digest_of_a_seeded_thread_and_cache(api_client: TestClient) -> None:
    _seed(api_client, "t-d", 3, node=_turn)
    first = api_client.get("/thread-digest?thread_id=t-d")
    body = first.json()
    assert body["total"] == 9 and body["title"] == "ask 0"
    last = api_client.get("/thread-messages?thread_id=t-d&limit=1").json()["messages"][0]
    assert body["last_message_id"] == last["id"], "digest covers exactly up to the last message"
    assert body["tip"]
    assert [j["node_id"] for j in body["job_submissions"]] == ["n1", "n4", "n7"]
    assert body["token"]["calls"] == 3 and len(body["token"]["recent"]) == 3
    assert body["token"]["cache_supported"] is True
    assert body["token"]["totals"] == {"input": 101 + 104 + 107, "cached": 120, "output": 15, "calls": 3}
    assert body["has_terminal"] is True and body["has_plan_result"] is False
    assert body["registrations"] == 0 and body["artifacts"] == []
    assert 'cache;desc="miss"' in first.headers["server-timing"]
    second = api_client.get("/thread-digest?thread_id=t-d")
    assert 'cache;desc="hit"' in second.headers["server-timing"]
    assert second.json() == body


def test_digest_shares_the_replay_cache_with_thread_messages(api_client: TestClient) -> None:
    _seed(api_client, "t-shared", 2)
    api_client.get("/thread-messages?thread_id=t-shared&limit=5")
    r = api_client.get("/thread-digest?thread_id=t-shared")
    assert 'cache;desc="hit"' in r.headers["server-timing"]


def test_a_new_checkpoint_changes_the_tip(api_client: TestClient) -> None:
    _seed(api_client, "t-tip", 1)
    tip1 = api_client.get("/thread-digest?thread_id=t-tip").json()["tip"]
    _seed(api_client, "t-tip", 1)  # one more turn on the same thread
    body = api_client.get("/thread-digest?thread_id=t-tip").json()
    assert body["tip"] != tip1 and body["total"] == 4


def test_title_is_utf16_sliced_without_a_half_character() -> None:
    assert td.title_of([{"type": "human", "content": "😀" * 40}]) == "😀" * 30
    assert td.title_of([{"type": "human", "content": "a" * 59 + "😀"}]) == "a" * 59
    assert td.title_of([{"type": "ai", "content": "x"}]) == ""


def test_title_of_prefers_display_text_and_skips_platform_messages() -> None:
    msgs = [
        {
            "type": "human",
            "id": "sys-run_wake-1",
            "content": "wake body",
            "additional_kwargs": {"system_event": {"v": 1, "kind": "run_wake"}},
        },
        {
            "type": "human",
            "id": "skill-1",
            "content": "# TopPIC skill",
            "additional_kwargs": {"skill_invocation": "toppic"},
        },
        {
            "type": "human",
            "id": "do-not-render-goal-1",
            "content": "goal notice",
            "additional_kwargs": {},
        },
        {
            "type": "human",
            "id": "u-1",
            "content": "[context: user selected node n1 (toppic, COMPLETED)]\nAnalyze this\nsecond line",
            "additional_kwargs": {
                "node_context": {"node_id": "n1", "tool": "toppic", "status": "COMPLETED"},
                "display_text": "Analyze this\nsecond line",
            },
        },
    ]
    assert td.title_of(msgs) == "Analyze this"

    upload_only = [
        {
            "type": "human",
            "id": "u-upload",
            "content": [{
                "type": "text",
                "text": "Uploaded mass spectrometry file available on the server.\nFilename: a.mzML",
            }],
            "additional_kwargs": {
                "upload_refs": [{"filename": "a.mzML", "rel_path": "a.mzML"}],
                "display_text": "",
            },
        },
        {"type": "human", "id": "u-2", "content": "later message"},
    ]
    assert td.title_of(upload_only) == ""


def test_digest_marks_cache_unsupported_when_details_lack_cache_read() -> None:
    msgs = [
        {"type": "human", "id": "h1", "content": "hi"},
        {"type": "ai", "id": "a1", "content": "ok", "usage_metadata": {"input_tokens": 20, "output_tokens": 5}},
    ]
    got = td.digest_of(msgs)
    assert got["token"]["cache_supported"] is False


def test_digest_supports_cache_when_turn1_lacks_cache_read_and_turn2_hits() -> None:
    turn1_creation_only = [
        {
            "type": "ai",
            "id": "a1",
            "usage_metadata": {
                "input_tokens": 1000,
                "output_tokens": 10,
                "input_token_details": {"cache_creation": 800},
            },
        },
        {
            "type": "ai",
            "id": "a2",
            "usage_metadata": {
                "input_tokens": 1000,
                "output_tokens": 10,
                "input_token_details": {"cache_read": 800},
            },
        },
    ]
    got1 = td.digest_of(turn1_creation_only)["token"]
    assert got1["cache_supported"] is True
    assert got1["totals"] == {"input": 2000, "cached": 800, "output": 20, "calls": 2}

    turn1_no_details = [
        {"type": "ai", "id": "a1", "usage_metadata": {"input_tokens": 1000, "output_tokens": 10}},
        {
            "type": "ai",
            "id": "a2",
            "usage_metadata": {
                "input_tokens": 1000,
                "output_tokens": 10,
                "input_token_details": {"cache_read": 600},
            },
        },
    ]
    got2 = td.digest_of(turn1_no_details)["token"]
    assert got2["cache_supported"] is True
    assert got2["totals"] == {"input": 2000, "cached": 600, "output": 20, "calls": 2}


def test_digest_normalizes_external_cache_and_reads_response_metadata() -> None:
    msgs = [
        {
            "type": "ai",
            "id": "ext-1",
            "usage_metadata": {
                "input_tokens": 500,
                "output_tokens": 20,
                "input_token_details": {"cache_read": 4000, "cache_creation": 1000},
            },
        },
        {
            "type": "ai",
            "id": "ds-1",
            "response_metadata": {
                "token_usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 10,
                    "prompt_cache_hit_tokens": 700,
                }
            },
        },
        {
            "type": "ai",
            "id": "oa-1",
            "response_metadata": {
                "token_usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 500},
                }
            },
        },
        {
            "type": "ai",
            "id": "anth-1",
            "response_metadata": {
                "usage": {
                    "input_tokens": 200,
                    "output_tokens": 15,
                    "cache_read_input_tokens": 800,
                    "cache_creation_input_tokens": 100,
                }
            },
        },
    ]
    tok = td.digest_of(msgs)["token"]
    assert tok["cache_supported"] is True
    assert tok["recent"] == [
        {"input": 5500, "cached": 4000, "output": 20},
        {"input": 1000, "cached": 700, "output": 10},
        {"input": 1000, "cached": 500, "output": 10},
        {"input": 1100, "cached": 800, "output": 15},
    ]
    assert tok["totals"] == {"input": 8600, "cached": 6000, "output": 55, "calls": 4}


def test_digest_of_extracts_analyzed_nodes_from_platform_action() -> None:
    assert td.digest_of([])["analyzed_nodes"] == []

    msgs = [
        {
            "type": "human",
            "id": "pa-1",
            "content": "[User action] Analyze button on node n1 (toppic, COMPLETED).",
            "additional_kwargs": {
                "platform_action": {
                    "kind": "analyze_node",
                    "node_id": "n1",
                    "tool": "toppic",
                    "status": "COMPLETED",
                },
                "display_text": "分析节点结果",
                "origin": "user_action",
            },
        },
        {
            "type": "human",
            "id": "pa-other",
            "content": "[User action] Other action",
            "additional_kwargs": {
                "platform_action": {"kind": "other_action", "node_id": "n99"},
                "origin": "user_action",
            },
        },
        {
            "type": "human",
            "id": "pa-dup",
            "content": "[User action] Analyze button on node n1 (toppic, COMPLETED).",
            "additional_kwargs": {
                "platform_action": {"kind": "analyze_node", "node_id": "n1"},
                "origin": "user_action",
            },
        },
        {
            "type": "human",
            "id": "pa-2",
            "content": "[User action] Analyze button on node n2 (msfragger, COMPLETED).",
            "additional_kwargs": {
                "platform_action": {"kind": "analyze_node", "node_id": "n2"},
                "origin": "user_action",
            },
        },
    ]
    assert td.digest_of(msgs)["analyzed_nodes"] == ["n1", "n2"]
    assert td.title_of(msgs) == "分析节点结果"


def test_title_of_skips_platform_context_dict_while_digest_keeps_count_and_anchor() -> None:
    msgs = [
        {
            "type": "human",
            "id": "ctx-1",
            "content": "[平台上下文，非用户输入]\nTurn block one",
            "additional_kwargs": {"platform_context": {"v": 1, "items": ["goal"]}},
        },
        {
            "type": "human",
            "id": "ctx-empty",
            "content": "[平台上下文，非用户输入]\nEmpty dict turn block",
            "additional_kwargs": {"platform_context": {}},
        },
        {
            "type": "human",
            "id": "u-1",
            "content": "Actual user title",
            "additional_kwargs": {},
        },
        {
            "type": "human",
            "id": "ctx-tail",
            "content": "[平台上下文，非用户输入]\nTrailing block",
            "additional_kwargs": {"platform_context": {"v": 1, "items": ["workspace"]}},
        },
    ]
    digest = td.digest_of(msgs)
    assert digest["title"] == "Actual user title"
    assert digest["total"] == 4
    assert digest["last_message_id"] == "ctx-tail"
    assert td.title_of(msgs[:2]) == ""

    for malformed in ([], "raw-string", None):
        bad_msgs = [
            {
                "type": "human",
                "id": "ctx-bad",
                "content": "Visible malformed platform_context",
                "additional_kwargs": {"platform_context": malformed},
            }
        ]
        assert td.title_of(bad_msgs) == "Visible malformed platform_context"


