"""The backend digest must agree with the frontend pure functions it ports.

``agent-chat-ui/src/lib/thread-digest-parity.test.ts`` runs the real frontend
functions over ``thread-digest.messages.json`` and records the answer in
``thread-digest.expected.json``; this runs ``digest_of`` over the same messages
and asserts the same file. Both sides equal to it means equal to each other.
Regenerate the expected file with ``UPDATE_PARITY=1 npx vitest run
src/lib/thread-digest-parity.test.ts`` when a frontend rule changes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.api.thread_digest import digest_of

FIXTURES = Path(__file__).resolve().parents[2] / "agent-chat-ui/src/lib/__tests__/__fixtures__"


@pytest.fixture(scope="module")
def messages() -> list[dict]:
    return json.loads((FIXTURES / "thread-digest.messages.json").read_text("utf-8"))["messages"]


@pytest.fixture(scope="module")
def expected() -> dict:
    return json.loads((FIXTURES / "thread-digest.expected.json").read_text("utf-8"))


def test_digest_matches_the_frontend_answer(messages, expected) -> None:
    got = digest_of(messages)
    assert got["total"] == expected["total"]
    assert got["last_message_id"] == messages[-1]["id"]
    assert got["title"] == expected["title"]
    assert got["job_submissions"] == expected["job_submissions"]
    assert got["artifacts"] == expected["artifacts"]
    assert got["analyzed_nodes"] == expected["analyzed_nodes"]
    assert got["registrations"] == expected["registrations"]
    assert got["has_terminal"] == expected["has_terminal"]
    assert got["has_plan_result"] == expected["has_plan_result"]

    token = got["token"]
    assert token["latest"] == expected["token"]["latest"]
    assert token["totals"] == expected["token"]["totals"]
    assert token["calls"] == expected["token"]["totals"]["calls"]
    assert token["cache_supported"] == expected["token"]["cache_supported"]
    # The frontend only exposes the ratio over its last 20 calls; derive it
    # from `recent` the same way and compare.
    recent = token["recent"]
    assert len(recent) == 20
    ratio = sum(c["cached"] for c in recent) / sum(c["input"] for c in recent)
    assert ratio == pytest.approx(expected["token"]["cache_hit_recent"])


def test_fixture_is_not_vacuous(messages) -> None:
    got = digest_of(messages)
    assert [a["artifact_id"] for a in got["artifacts"]] == ["a1", "a2", "a3"]
    assert len(got["analyzed_nodes"]) >= 2
    assert len(got["job_submissions"]) == 3 and got["registrations"] == 2
    assert any(
        m.get("type") == "human"
        and isinstance((m.get("additional_kwargs") or {}).get("platform_context"), dict)
        for m in messages
    )


def test_batch_workflow_job_submissions_expand_per_tab_group_ids() -> None:
    batch_messages = [
        {"id": "h1", "type": "human", "content": "run two tabs"},
        {
            "id": "t1",
            "type": "tool",
            "name": "run_workflow",
            "content": json.dumps({
                "ok": True,
                "kind": "submission",
                "status": "PENDING",
                "job_ref": {"kind": "workflow", "job_id": "batch_abc", "node_id": "jg-1", "root_id": "", "tool": None},
                "data": {
                    "batch_id": "abc",
                    "job_group_ids": ["jg-1", "jg-2"],
                    "job_refs": [
                        {"kind": "workflow", "job_id": "jg-1", "node_id": "jg-1", "root_id": "", "tool": None},
                        {"kind": "workflow", "job_id": "jg-2", "node_id": "jg-2", "root_id": "", "tool": None},
                    ],
                },
            }),
        },
    ]
    subs = digest_of(batch_messages)["job_submissions"]
    assert [(s["node_id"], s["job_group_id"], s["status"]) for s in subs] == [
        ("jg-1", "jg-1", "PENDING"),
        ("jg-2", "jg-2", "PENDING"),
    ]


def test_malformed_list_system_event_matches_frontend_title() -> None:
    malformed = [
        {
            "id": "sys-arr-0",
            "type": "human",
            "content": "Visible when system_event is an array",
            "additional_kwargs": {"system_event": []},
        }
    ]
    assert digest_of(malformed)["title"] == "Visible when system_event is an array"


@pytest.mark.parametrize("payload", [{"v": 1, "items": ["goal"]}, {}])
def test_platform_context_dict_excluded_from_title_parity(payload: dict) -> None:
    msgs = [
        {
            "id": "ctx-0",
            "type": "human",
            "content": "[平台上下文，非用户输入]\nTurn context",
            "additional_kwargs": {"platform_context": payload},
        },
        {"id": "h-1", "type": "human", "content": "Visible title", "additional_kwargs": {}},
    ]
    got = digest_of(msgs)
    assert got["total"] == 2
    assert got["title"] == "Visible title"


@pytest.mark.parametrize("malformed", [[], "raw", None])
def test_malformed_platform_context_stays_visible_in_title_parity(malformed: object) -> None:
    msgs = [
        {
            "id": "ctx-bad",
            "type": "human",
            "content": "Visible when platform_context is malformed",
            "additional_kwargs": {"platform_context": malformed},
        }
    ]
    assert digest_of(msgs)["title"] == "Visible when platform_context is malformed"


def test_multi_provider_cache_and_external_denominator_parity() -> None:
    provider_messages = [
        {
            "id": "m-ext",
            "type": "ai",
            "usage_metadata": {
                "input_tokens": 500,
                "output_tokens": 20,
                "input_token_details": {"cache_read": 4000, "cache_creation": 1000},
            },
        },
        {
            "id": "m-ds",
            "type": "ai",
            "response_metadata": {
                "token_usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 10,
                    "prompt_cache_hit_tokens": 700,
                }
            },
        },
        {
            "id": "m-oa",
            "type": "ai",
            "response_metadata": {
                "token_usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 500},
                }
            },
        },
        {
            "id": "m-anth",
            "type": "ai",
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
    tok = digest_of(provider_messages)["token"]
    assert tok["cache_supported"] is True
    assert tok["latest"] == {"input": 1100, "cached": 800, "output": 15}
    assert tok["totals"] == {"input": 8600, "cached": 6000, "output": 55, "calls": 4}
    ratio = sum(c["cached"] for c in tok["recent"]) / sum(c["input"] for c in tok["recent"])
    assert ratio == pytest.approx(6000 / 8600)


@pytest.mark.parametrize(
    "prompt_tokens_details",
    [{}, {"audio_tokens": 0}, {"cached_tokens": None}],
    ids=["empty", "audio-only", "null-cached-tokens"],
)
def test_non_cache_prompt_tokens_details_stays_unsupported_parity(prompt_tokens_details: dict) -> None:
    msgs = [
        {
            "id": "oa-nocache",
            "type": "ai",
            "response_metadata": {
                "token_usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 10,
                    "prompt_tokens_details": prompt_tokens_details,
                }
            },
        }
    ]
    tok = digest_of(msgs)["token"]
    assert tok["cache_supported"] is False
    assert tok["latest"] == {"input": 500, "cached": 0, "output": 10}


def test_raw_anthropic_usage_adds_cache_even_when_input_ge_cache_parity() -> None:
    msgs = [
        {
            "id": "anth-large-uncached",
            "type": "ai",
            "response_metadata": {
                "usage": {
                    "input_tokens": 5000,
                    "output_tokens": 25,
                    "cache_read_input_tokens": 3000,
                    "cache_creation_input_tokens": 1000,
                }
            },
        }
    ]
    tok = digest_of(msgs)["token"]
    assert tok["cache_supported"] is True
    assert tok["latest"] == {"input": 9000, "cached": 3000, "output": 25}
    assert tok["totals"] == {"input": 9000, "cached": 3000, "output": 25, "calls": 1}
