"""A format adaptation case reports back to the conversation, and the user's answer goes back to it."""
from __future__ import annotations

import pytest

from topdown_agent.service import viewer_client as vc

CASE = "c-1"


class FakeCases:
    def __init__(self, case: dict, messages: list[dict] | None = None, *, post_status: int = 200):
        self.case = case
        self.messages = messages or []
        self.post_status = post_status
        self.posts: list[dict | None] = []

    def __call__(self, method: str, url: str, payload: dict | None = None, timeout: float = 30.0):
        if method == "GET" and url.endswith(f"/agent-import-cases/{CASE}"):
            return 200, self.case
        if method == "GET" and url.endswith(f"/agent-import-cases/{CASE}/messages"):
            return 200, self.messages
        if method == "POST" and url.endswith(f"/agent-import-cases/{CASE}/messages"):
            self.posts.append(payload)
            if self.post_status != 200:
                return self.post_status, {"detail": "conflict"}
            return 200, {**self.case, "status": "ANALYZING"}
        return 404, {"detail": "not found"}


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")


def _use(monkeypatch, fake: FakeCases) -> FakeCases:
    monkeypatch.setattr(vc, "_request", fake)
    return fake


def test_a_waiting_case_hands_back_its_latest_question(monkeypatch, env) -> None:
    _use(
        monkeypatch,
        FakeCases(
            {"status": "NEEDS_USER", "version": 4},
            [
                {"sender_type": "AGENT_1", "content": "Which column holds the q-value?"},
                {"sender_type": "USER", "content": "q"},
                {"sender_type": "AGENT_2", "content": "What unit does RT use?"},
                {"sender_type": "SYSTEM", "content": "  "},
            ],
        ),
    )
    info = vc.adaptation_case_status(CASE)
    assert info["status"] == "NEEDS_USER" and info["settled"] is True
    assert info["question"] == "What unit does RT use?"
    assert info["url"] == f"https://viewer.example.org:443/agent-import-cases/{CASE}"


def test_a_finished_case_gives_the_dataset_link(monkeypatch, env) -> None:
    _use(monkeypatch, FakeCases({"status": "SUCCESS", "dataset_slug": "sage-1"}))
    info = vc.adaptation_case_status(CASE)
    assert info["dataset_url"] == "https://viewer.example.org:443/datasets/sage-1"


def test_a_ready_for_review_case_gives_review_url(monkeypatch, env) -> None:
    _use(monkeypatch, FakeCases({"status": "READY_FOR_REVIEW"}))
    info = vc.adaptation_case_status(CASE)
    assert info["settled"] is True
    assert info["review_url"] == f"https://viewer.example.org:443/agent-import-cases/{CASE}"


def test_a_failed_case_says_why(monkeypatch, env) -> None:
    _use(monkeypatch, FakeCases({"status": "FAILED", "verification": {"summary": "SOURCE_MISSING: gone"}}))
    assert vc.adaptation_case_status(CASE)["failure"] == "SOURCE_MISSING: gone"


def test_a_running_case_is_not_settled(monkeypatch, env) -> None:
    _use(monkeypatch, FakeCases({"status": "BUILDING"}))
    info = vc.adaptation_case_status(CASE)
    assert info["status"] == "BUILDING" and info["settled"] is False


def test_an_unknown_case_is_not_found(monkeypatch, env) -> None:
    _use(monkeypatch, FakeCases({}))
    with pytest.raises(vc.ViewerError) as exc:
        vc.adaptation_case_status("other")
    assert exc.value.code == "NOT_FOUND" and not exc.value.retryable


def test_the_answer_is_passed_to_a_waiting_case(monkeypatch, env) -> None:
    fake = _use(monkeypatch, FakeCases({"status": "NEEDS_USER", "version": 4}))
    assert vc.reply_to_adaptation_case(CASE, "  RT is in minutes ")["status"] == "ANALYZING"
    assert fake.posts == [{"content": "RT is in minutes"}]


def test_an_empty_answer_is_refused(monkeypatch, env) -> None:
    with pytest.raises(vc.ViewerError) as exc:
        vc.reply_to_adaptation_case(CASE, "   ")
    assert exc.value.code == "INVALID_ARGUMENT" and not exc.value.retryable


def test_an_answer_to_a_case_that_is_not_waiting_is_refused(monkeypatch, env) -> None:
    fake = _use(monkeypatch, FakeCases({"status": "BUILDING", "version": 4}))
    with pytest.raises(vc.ViewerError) as exc:
        vc.reply_to_adaptation_case(CASE, "minutes")
    assert exc.value.code == "CASE_NOT_WAITING" and fake.posts == []


def test_a_version_conflict_on_reply_is_retryable(monkeypatch, env) -> None:
    _use(monkeypatch, FakeCases({"status": "NEEDS_USER", "version": 4}, post_status=409))
    with pytest.raises(vc.ViewerError) as exc:
        vc.reply_to_adaptation_case(CASE, "minutes")
    assert exc.value.code == "CASE_CHANGED" and exc.value.retryable


def test_whitespace_case_id_is_rejected_without_request(monkeypatch, env) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(vc, "_request", lambda method, url, *_a, **_kw: calls.append((method, url)) or (200, {}))
    with pytest.raises(vc.ViewerError) as exc_status:
        vc.adaptation_case_status("   ")
    with pytest.raises(vc.ViewerError) as exc_reply:
        vc.reply_to_adaptation_case(" \t ", "minutes")
    assert exc_status.value.code == "INVALID_ARGUMENT" and not exc_status.value.retryable
    assert exc_reply.value.code == "INVALID_ARGUMENT" and not exc_reply.value.retryable
    assert calls == []
