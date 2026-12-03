from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from tests.helpers.state import state_db_file, state_env


class FakeThreads:
    def __init__(self):
        self.records = {}

    async def create(self, *, thread_id=None, metadata=None, **kwargs):
        thread_id = thread_id or str(uuid4())
        record = {"thread_id": thread_id, "metadata": metadata or {}, "status": "idle"}
        self.records[thread_id] = record
        return record

    async def get(self, thread_id):
        return self.records[thread_id]

    async def update(self, thread_id, *, metadata=None, **kwargs):
        self.records[thread_id]["metadata"].update(metadata or {})
        return self.records[thread_id]

    async def delete(self, thread_id):
        self.records.pop(thread_id, None)


class FakeRuns:
    def __init__(self, threads):
        self.threads = threads
        self.calls = []
        self.events = {}
        self.run_ids = {}

    async def create(self, thread_id, assistant_id, *, input=None, config=None, **kwargs):
        run_id = str(uuid4())
        self.run_ids[thread_id] = run_id
        self.calls.append({"thread_id": thread_id, "input": input, "config": config})
        self.events[thread_id] = asyncio.Event()
        self.threads.records[thread_id]["status"] = "busy"
        return {"run_id": run_id, "status": "running"}

    async def join(self, thread_id, run_id):
        await self.events[thread_id].wait()
        self.threads.records[thread_id]["status"] = "idle"
        return {}

    async def list(self, thread_id, **kwargs):
        status = self.threads.records[thread_id]["status"]
        return [{"run_id": self.run_ids[thread_id], "status": "running"}] if status == "busy" else []


class FakeClient:
    def __init__(self):
        self.threads = FakeThreads()
        self.runs = FakeRuns(self.threads)


@pytest.fixture
def demo_setup(tmp_path, monkeypatch, api_client):
    source = tmp_path / "source"
    source.mkdir()
    (source / "sample.txt").write_text("original\n", encoding="utf-8")
    prompt = tmp_path / "prompt.txt"
    prompt.write_bytes(b"Summarize the synthetic file.\r\nSecond line.\n")
    root = tmp_path / "demo-copies"
    config = tmp_path / "presets.json"
    config.write_text(json.dumps({
        "workspace_root": str(root),
        "max_concurrent": 1,
        "presets": [{
            "id": "synthetic",
            "title": {"zh": "合成示例", "en": "Synthetic example"},
            "description": {"zh": "一份小型数据", "en": "A small synthetic dataset"},
            "duration_minutes": 3,
            "prompt_file": str(prompt),
            "workspace": str(source),
        }],
    }), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(config))
    fake = FakeClient()
    from topdown_agent.agent import goal, run_wake
    monkeypatch.setattr(run_wake, "_client", lambda: fake)
    monkeypatch.setattr(run_wake, "pending_for", lambda thread_id: False)
    monkeypatch.setattr(goal, "is_active", lambda thread_id: False)
    yield api_client, fake, source, prompt, root, config
    for event in fake.runs.events.values():
        api_client.portal.call(event.set)


def _wait(client, ticket, wanted, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/demo-presets/requests/{ticket}")
        assert response.status_code == 200, response.text
        body = response.json()
        if body["status"] in wanted:
            return body
        time.sleep(0.02)
    pytest.fail(f"request did not reach {wanted}")


def _start(client):
    response = client.post("/demo-presets/synthetic/start", json={"language": "en"})
    assert response.status_code == 202, response.text
    return response.json()["ticket_id"]


def test_no_configuration_keeps_the_list_empty(api_client, monkeypatch):
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    response = api_client.get("/demo-presets")
    assert response.status_code == 200
    assert response.json() == {"presets": []}


def test_only_one_scheduler_serves_a_demo_root(tmp_path):
    from topdown_agent.api.demo_presets import DemoScheduler

    first = DemoScheduler()
    second = DemoScheduler()
    first.claim(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="already active"):
            second.claim(tmp_path)
    finally:
        first.release()
    second.claim(tmp_path)
    second.release()


@pytest.mark.asyncio
async def test_restore_initializes_a_new_state_directory(tmp_path, monkeypatch):
    from topdown_agent.api.demo_presets import DemoScheduler
    from topdown_agent.runtime import state_db

    database = state_db_file(tmp_path)
    state_env(monkeypatch, tmp_path)
    state_db.get_job_store.cache_clear()
    state_db.get_thread_store.cache_clear()
    scheduler = DemoScheduler()
    try:
        await scheduler.restore()
        assert database.is_file()
    finally:
        await scheduler.shutdown()
        await state_db.aclose_stores()


def test_listing_hides_paths(demo_setup):
    client, _, source, prompt, root, config = demo_setup
    response = client.get("/demo-presets")
    assert response.status_code == 200
    [preset] = response.json()["presets"]
    assert preset["id"] == "synthetic"
    assert preset["title"] == {"zh": "合成示例", "en": "Synthetic example"}
    assert preset["duration_minutes"] == 3
    for path in (source, prompt, root, config):
        assert str(path) not in response.text


def test_group_and_step_are_optional_and_listed(demo_setup):
    client, _, _, _, _, config = demo_setup
    [plain] = client.get("/demo-presets").json()["presets"]
    assert "group" not in plain and "step" not in plain
    data = json.loads(config.read_text(encoding="utf-8"))
    data["presets"][0].update(group={"zh": "研究", "en": "Study"}, step=2)
    config.write_text(json.dumps(data), encoding="utf-8")
    [grouped] = client.get("/demo-presets").json()["presets"]
    assert grouped["group"] == {"zh": "研究", "en": "Study"} and grouped["step"] == 2


@pytest.mark.parametrize("update", [{"step": 0}, {"step": True}, {"step": "1"}, {"group": {"en": "Study"}}])
def test_invalid_group_or_step_is_rejected(demo_setup, update):
    client, _, _, _, _, config = demo_setup
    data = json.loads(config.read_text(encoding="utf-8"))
    data["presets"][0].update(update)
    config.write_text(json.dumps(data), encoding="utf-8")
    assert client.get("/demo-presets").status_code == 503


@pytest.mark.parametrize("language,configured,expected_language", [
    ("zh", ("zh", "en"), "zh"),
    ("en", ("zh", "en"), "en"),
    ("zh", ("en",), "en"),
    ("en", ("zh",), "zh"),
])
def test_localized_preset_prompt_and_reply_language(demo_setup, language, configured, expected_language):
    client, fake, _, _, _, config = demo_setup
    data = json.loads(config.read_text(encoding="utf-8"))
    preset = data["presets"][0]
    preset.pop("prompt_file")
    preset["prompt_files"] = {}
    for lang in configured:
        path = config.parent / f"prompt-{lang}.txt"
        path.write_text(f"Prompt in {lang}", encoding="utf-8")
        preset["prompt_files"][lang] = str(path)
    config.write_text(json.dumps(data), encoding="utf-8")
    listing = client.get("/demo-presets")
    assert listing.status_code == 200
    assert listing.json()["presets"][0]["prompt_languages"][language] == expected_language
    assert str(config.parent) not in listing.text
    response = client.post("/demo-presets/synthetic/start", json={"language": language})
    assert response.status_code == 202
    result = _wait(client, response.json()["ticket_id"], {"started", "failed"})
    assert result["status"] == "started", result
    call = fake.runs.calls[0]
    assert call["config"]["configurable"]["ui_lang"] == language
    assert call["input"]["messages"][0]["content"][0]["text"] == f"Prompt in {expected_language}"


def test_legacy_english_prompt_is_marked_when_chinese_selected(demo_setup):
    client, fake, _, prompt, _, _ = demo_setup
    listing = client.get("/demo-presets").json()["presets"][0]
    response = client.post("/demo-presets/synthetic/start", json={"language": "zh"})
    result = _wait(client, response.json()["ticket_id"], {"started", "failed"})
    assert result["status"] == "started", result
    assert fake.runs.calls[0]["config"]["configurable"]["ui_lang"] == "zh"
    assert fake.runs.calls[0]["input"]["messages"][0]["content"][0]["text"] == prompt.read_bytes().decode("utf-8")
    assert listing["prompt_languages"] == {"zh": "en", "en": "en"}


def test_missing_localized_prompt_falls_back_to_an_existing_file(demo_setup):
    client, fake, _, prompt, _, config = demo_setup
    data = json.loads(config.read_text(encoding="utf-8"))
    data["presets"][0]["prompt_files"] = {"zh": str(config.parent / "missing-zh.txt")}
    config.write_text(json.dumps(data), encoding="utf-8")
    listing = client.get("/demo-presets").json()["presets"][0]
    assert listing["prompt_languages"]["zh"] == "en"
    response = client.post("/demo-presets/synthetic/start", json={"language": "zh"})
    result = _wait(client, response.json()["ticket_id"], {"started", "failed"})
    assert result["status"] == "started", result
    assert fake.runs.calls[0]["input"]["messages"][0]["content"][0]["text"] == prompt.read_bytes().decode("utf-8")
    assert fake.runs.calls[0]["config"]["configurable"]["ui_lang"] == "zh"


def test_configuration_rejects_a_source_as_the_destination_root(demo_setup):
    client, _, source, _, _, config = demo_setup
    data = json.loads(config.read_text(encoding="utf-8"))
    data["workspace_root"] = str(source)
    config.write_text(json.dumps(data), encoding="utf-8")
    assert client.get("/demo-presets").status_code == 503
    assert not (source / ".studio-demo-scheduler.lock").exists()


def test_destination_root_changes_require_a_scheduler_restart(demo_setup):
    client, _, _, _, root, config = demo_setup
    scheduler = client.app.state.demo_scheduler
    scheduler.claim(root)
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
        data["workspace_root"] = str(root.parent / "different-copies")
        config.write_text(json.dumps(data), encoding="utf-8")
        assert client.post("/demo-presets/synthetic/start").status_code == 503
    finally:
        scheduler.release()


def test_concurrency_limit_changes_require_a_scheduler_restart(demo_setup):
    client, _, _, _, root, config = demo_setup
    scheduler = client.app.state.demo_scheduler
    scheduler.claim(root, 1)
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
        data["max_concurrent"] = 2
        config.write_text(json.dumps(data), encoding="utf-8")
        assert client.post("/demo-presets/synthetic/start").status_code == 503
    finally:
        scheduler.release()


def test_start_copies_data_and_sends_the_exact_prompt(demo_setup):
    client, fake, source, prompt, root, _ = demo_setup
    ticket = _start(client)
    result = _wait(client, ticket, {"started", "failed"})
    assert result["status"] == "started", result
    thread_id = result["thread_id"]
    assert str(source) not in json.dumps(result)
    assert str(prompt) not in json.dumps(result)
    assert str(root) not in json.dumps(result)
    assert len(fake.runs.calls) == 1
    assert fake.threads.records[thread_id]["metadata"]["title"] == "Synthetic example"
    message = fake.runs.calls[0]["input"]["messages"][0]
    assert message["type"] == "human"
    assert message["content"] == [{"type": "text", "text": prompt.read_bytes().decode("utf-8")}]
    from topdown_agent.api.deps import get_thread_store
    record = client.portal.call(get_thread_store().get_thread, thread_id)
    copied = Path(record.workspace_root) / "sample.txt"
    assert copied.read_text(encoding="utf-8") == "original\n"
    assert os.stat(copied).st_ino != os.stat(source / "sample.txt").st_ino
    assert copied.stat().st_mode & stat.S_IWUSR
    copied.write_text("changed\n", encoding="utf-8")
    assert (source / "sample.txt").read_text(encoding="utf-8") == "original\n"


def test_demo_starts_with_expected_run_parameters(demo_setup, monkeypatch):
    client, fake, _, prompt, _, _ = demo_setup
    calls = []
    create = fake.runs.create

    async def capture(thread_id, assistant_id, **kwargs):
        calls.append((thread_id, assistant_id, kwargs))
        return await create(thread_id, assistant_id, **kwargs)

    monkeypatch.setattr(fake.runs, "create", capture)
    result = _wait(client, _start(client), {"started", "failed"})
    assert result["status"] == "started"
    assert calls == [(result["thread_id"], "topdown_agent", {
        "input": {
            "messages": [{"type": "human", "content": [{
                "type": "text", "text": prompt.read_bytes().decode("utf-8"),
            }]}],
            "approval_mode": "auto",
        },
        "config": {"configurable": {"ui_lang": "en"}},
        "stream_mode": ["values", "messages-tuple", "updates", "custom"],
        "stream_subgraphs": True,
    })]


def test_demo_run_uses_live_stream_without_resumption(demo_setup, monkeypatch):
    client, fake, *_ = demo_setup
    calls = []
    create = fake.runs.create

    async def capture(thread_id, assistant_id, **kwargs):
        calls.append(kwargs)
        return await create(thread_id, assistant_id, **kwargs)

    monkeypatch.setattr(fake.runs, "create", capture)
    result = _wait(client, _start(client), {"started", "failed"})
    assert result["status"] == "started"
    assert len(calls) == 1
    assert calls[0]["stream_mode"] == ["values", "messages-tuple", "updates", "custom"]
    assert calls[0]["stream_subgraphs"] is True
    assert "stream_resumable" not in calls[0]


def test_demo_run_language_matches_a_chinese_display(demo_setup):
    client, fake, _, _, _, _ = demo_setup
    response = client.post("/demo-presets/synthetic/start", json={"language": "zh"})
    assert response.status_code == 202
    result = _wait(client, response.json()["ticket_id"], {"started", "failed"})
    assert result["status"] == "started"
    assert fake.threads.records[result["thread_id"]]["metadata"]["title"] == "合成示例"
    assert fake.runs.calls[0]["config"] == {"configurable": {"ui_lang": "zh"}}


def test_a_card_starts_ordinary_chat_unless_marked_as_a_goal(demo_setup, monkeypatch):
    from topdown_agent.agent import goal

    client, fake, *_ = demo_setup
    goal_calls = []
    monkeypatch.setattr(goal, "create", lambda *args, **kwargs: goal_calls.append("create"))
    result = _wait(client, _start(client), {"started", "failed"})
    assert result["status"] == "started"
    assert goal_calls == []
    assert "goal_objective" not in fake.runs.calls[0]["config"]["configurable"]


def test_a_card_marked_as_a_goal_starts_in_goal_mode(demo_setup):
    client, fake, _, prompt, _, config = demo_setup
    data = json.loads(config.read_text(encoding="utf-8"))
    data["presets"][0]["goal"] = True
    config.write_text(json.dumps(data), encoding="utf-8")
    result = _wait(client, _start(client), {"started", "failed"})
    assert result["status"] == "started"
    configurable = fake.runs.calls[0]["config"]["configurable"]
    assert configurable["goal_objective"] == prompt.read_bytes().decode("utf-8")
    assert configurable["ui_lang"] == "en"


def test_a_goal_flag_must_be_a_boolean(tmp_path, monkeypatch):
    from topdown_agent.runtime import demo_presets as dp

    source = tmp_path / "source"
    source.mkdir()
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Go.", encoding="utf-8")
    config = tmp_path / "presets.json"
    config.write_text(json.dumps({"workspace_root": str(tmp_path / "copies"), "presets": [{
        "id": "x", "title": {"zh": "例", "en": "X"}, "description": {"zh": "例", "en": "X"},
        "duration_minutes": 3, "prompt_file": str(prompt), "workspace": str(source), "goal": "yes"}]}),
        encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(config))
    with pytest.raises(dp.DemoConfigError):
        dp.load_config()


def test_start_returns_the_reserved_thread_id(demo_setup):
    client, *_ = demo_setup
    response = client.post("/demo-presets/synthetic/start", json={"language": "en"})
    assert response.status_code == 202
    request = response.json()
    assert request["thread_id"] == request["ticket_id"]
    started = _wait(client, request["ticket_id"], {"started", "failed"})
    assert started["status"] == "started"
    assert started["thread_id"] == request["thread_id"]


def test_capacity_queues_and_starts_when_a_slot_opens(demo_setup):
    client, fake, *_ = demo_setup
    first = _wait(client, _start(client), {"started", "failed"})
    assert first["status"] == "started", first
    second_ticket = _start(client)
    second = _wait(client, second_ticket, {"queued", "started", "failed"})
    assert second["status"] == "queued", second
    assert second["ahead"] == 1
    assert len(fake.runs.calls) == 1
    client.portal.call(fake.runs.events[first["thread_id"]].set)
    second = _wait(client, second_ticket, {"started", "failed"})
    assert second["status"] == "started", second
    assert second["thread_id"] != first["thread_id"]
    assert len(fake.runs.calls) == 2


def test_deleted_running_thread_releases_capacity_while_join_waits(demo_setup, monkeypatch):
    client, fake, *_ = demo_setup
    list_runs = fake.runs.list

    async def list_or_not_found(thread_id, **kwargs):
        if thread_id not in fake.threads.records:
            request = httpx.Request("GET", "http://synthetic/threads")
            response = httpx.Response(404, request=request)
            raise httpx.HTTPStatusError("thread missing", request=request, response=response)
        return await list_runs(thread_id, **kwargs)

    monkeypatch.setattr(fake.runs, "list", list_or_not_found)
    first = _wait(client, _start(client), {"started", "failed"})
    assert first["status"] == "started"
    second = _start(client)
    assert _wait(client, second, {"queued", "started"})["status"] == "queued"
    client.portal.call(fake.threads.delete, first["thread_id"])
    assert _wait(client, second, {"started", "failed"}, timeout=4)["status"] == "started"


def test_unmarked_running_thread_releases_capacity(demo_setup, monkeypatch):
    from topdown_agent.api.deps import get_thread_store

    client, _, *_ = demo_setup
    first = _wait(client, _start(client), {"started", "failed"})
    assert first["status"] == "started"
    second = _start(client)
    assert _wait(client, second, {"queued", "started"})["status"] == "queued"
    store = get_thread_store()
    is_demo = store.is_demo

    async def unmark_first(thread_id):
        return thread_id != first["thread_id"] and await is_demo(thread_id)

    monkeypatch.setattr(store, "is_demo", unmark_first)
    assert _wait(client, second, {"started", "failed"}, timeout=4)["status"] == "started"


def test_restart_skips_a_missing_demo_thread(demo_setup, monkeypatch):
    from topdown_agent.api.demo_presets import DemoScheduler

    client, fake, *_ = demo_setup
    first = _wait(client, _start(client), {"started", "failed"})
    assert first["status"] == "started"
    client.portal.call(client.app.state.demo_scheduler.shutdown)
    client.portal.call(fake.threads.delete, first["thread_id"])
    get_thread = fake.threads.get

    async def get_or_not_found(thread_id):
        if thread_id not in fake.threads.records:
            request = httpx.Request("GET", "http://synthetic/threads")
            response = httpx.Response(404, request=request)
            raise httpx.HTTPStatusError("thread missing", request=request, response=response)
        return await get_thread(thread_id)

    monkeypatch.setattr(fake.threads, "get", get_or_not_found)
    scheduler = DemoScheduler()
    client.portal.call(scheduler.restore)
    client.app.state.demo_scheduler = scheduler
    assert first["thread_id"] not in scheduler.active
    assert _wait(client, _start(client), {"started", "failed"}, timeout=4)["status"] == "started"


def test_start_rejects_a_full_queue(demo_setup):
    client, _, _, _, _, config = demo_setup
    data = json.loads(config.read_text(encoding="utf-8"))
    data.update(max_queue=2, max_queue_per_address=10)
    config.write_text(json.dumps(data), encoding="utf-8")
    assert _wait(client, _start(client), {"started", "failed"})["status"] == "started"
    assert _wait(client, _start(client), {"queued", "started"})["status"] == "queued"
    assert _wait(client, _start(client), {"queued", "started"})["status"] == "queued"
    response = client.post("/demo-presets/synthetic/start")
    assert response.status_code == 429
    assert "queue" in response.json()["error"].lower()


def test_start_restricts_each_source_address(demo_setup, monkeypatch):
    client, _, _, _, _, config = demo_setup
    data = json.loads(config.read_text(encoding="utf-8"))
    data.update(max_queue=3, max_queue_per_address=1)
    config.write_text(json.dumps(data), encoding="utf-8")
    assert _wait(client, _start(client), {"started", "failed"})["status"] == "started"
    assert _wait(client, _start(client), {"queued", "started"})["status"] == "queued"
    response = client.post("/demo-presets/synthetic/start", headers={"x-forwarded-for": "198.51.100.9"})
    assert response.status_code == 429
    monkeypatch.setattr(client._transport, "client", ("198.51.100.10", 50000))
    assert client.post("/demo-presets/synthetic/start").status_code == 202


def test_finished_request_records_expire_without_further_requests(demo_setup, monkeypatch):
    client, fake, _, _, _, config = demo_setup
    data = json.loads(config.read_text(encoding="utf-8"))
    data["request_ttl_seconds"] = 0.5
    config.write_text(json.dumps(data), encoding="utf-8")
    started_ticket = _start(client)
    first = _wait(client, started_ticket, {"started", "failed"})
    assert first["status"] == "started"

    async def fail_create(**kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(fake.threads, "create", fail_create)
    client.portal.call(fake.runs.events[first["thread_id"]].set)
    failed_ticket = _start(client)
    assert _wait(client, failed_ticket, {"started", "failed"})["status"] == "failed"
    time.sleep(0.8)
    assert started_ticket not in client.app.state.demo_scheduler.requests
    assert failed_ticket not in client.app.state.demo_scheduler.requests
    assert client.get(f"/demo-presets/requests/{failed_ticket}").status_code == 404


@pytest.mark.parametrize(("field", "value"), [
    ("max_queue", 0), ("max_queue_per_address", -1), ("max_queue_per_address", True),
    ("request_ttl_seconds", 0),
])
def test_queue_configuration_rejects_invalid_values(demo_setup, field, value):
    client, _, _, _, _, config = demo_setup
    data = json.loads(config.read_text(encoding="utf-8"))
    data[field] = value
    config.write_text(json.dumps(data), encoding="utf-8")
    assert client.get("/demo-presets").status_code == 503


@pytest.mark.parametrize("failure_stage", ["prompt", "thread", "workspace", "mark"])
def test_pre_marker_failures_remove_only_the_new_copy(demo_setup, monkeypatch, failure_stage):
    from topdown_agent.api.deps import get_thread_store

    client, fake, _, prompt, root, config = demo_setup
    existing = root / ".studio-demo-workspaces" / str(uuid4())
    existing.mkdir(parents=True)
    (existing / "keep.txt").write_text("keep", encoding="utf-8")
    store = get_thread_store()

    async def fail(**kwargs):
        raise RuntimeError("synthetic failure")

    async def fail_store(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    if failure_stage == "prompt":
        data = json.loads(config.read_text(encoding="utf-8"))
        data["presets"][0]["prompt_file"] = str(prompt.parent / "missing-prompt.txt")
        config.write_text(json.dumps(data), encoding="utf-8")
    elif failure_stage == "thread":
        monkeypatch.setattr(fake.threads, "create", fail)
    elif failure_stage == "workspace":
        monkeypatch.setattr(store, "register_demo_workspace", fail_store)
    else:
        async def add_fail_trigger() -> None:
            await store.initialize()
            async with store.database.write() as tx:
                await tx.execute(
                    "CREATE TRIGGER fail_demo_insert BEFORE INSERT ON demo_sessions "
                    "BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END;"
                )

        client.portal.call(add_fail_trigger)

    ticket = _start(client)
    assert _wait(client, ticket, {"started", "failed"})["status"] == "failed"
    assert not (root / ".studio-demo-workspaces" / ticket).exists()
    assert (existing / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert client.portal.call(store.get_thread, ticket) is None
    assert not client.portal.call(store.is_demo, ticket)

    if failure_stage == "mark":
        async def drop_trigger() -> None:
            async with store.database.write() as tx:
                await tx.execute("DROP TRIGGER IF EXISTS fail_demo_insert")

        client.portal.call(drop_trigger)

    if failure_stage == "prompt":
        data["presets"][0]["prompt_file"] = str(prompt)
        config.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setattr(fake.runs, "create", fail_store)
        marked_ticket = _start(client)
        assert _wait(client, marked_ticket, {"started", "failed"})["status"] == "failed"
        assert (root / ".studio-demo-workspaces" / marked_ticket).is_dir()
        assert client.portal.call(store.is_demo, marked_ticket)


def test_copy_does_not_remove_a_preexisting_destination(demo_setup):
    from topdown_agent.runtime import demo_presets

    _, _, _, _, root, _ = demo_setup
    config = demo_presets.load_config()
    thread_id = str(uuid4())
    existing = root / ".studio-demo-workspaces" / thread_id
    existing.mkdir(parents=True)
    (existing / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        demo_presets.copy_workspace(config, config.presets[0], thread_id)
    assert (existing / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_cancel_during_copy_removes_the_new_copy(demo_setup, monkeypatch):
    from topdown_agent.runtime import demo_presets

    client, _, _, _, _, _ = demo_setup
    original_copy = demo_presets.copy_workspace
    copy_ready = threading.Event()
    release_copy = threading.Event()
    copied = []

    def paused_copy(*args):
        workspace = original_copy(*args)
        copied.append(workspace)
        copy_ready.set()
        assert release_copy.wait(6)
        return workspace

    monkeypatch.setattr(demo_presets, "copy_workspace", paused_copy)
    scheduler = client.app.state.demo_scheduler
    try:
        ticket = _start(client)
        assert copy_ready.wait(4)
        client.portal.call(lambda: scheduler.active[ticket].cancel())
    finally:
        release_copy.set()
    deadline = time.monotonic() + 5
    while ticket in scheduler.active and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ticket not in scheduler.active
    assert not copied[0].exists()


@pytest.mark.parametrize("lookup", ["empty", "stalled"])
def test_interrupted_start_times_out_and_releases_capacity(demo_setup, monkeypatch, lookup):
    from topdown_agent.api.deps import get_thread_store

    client, fake, _, _, _, config = demo_setup
    data = json.loads(config.read_text(encoding="utf-8"))
    data["start_recovery_timeout_seconds"] = 0.8
    config.write_text(json.dumps(data), encoding="utf-8")
    original_create = fake.runs.create
    original_list = fake.runs.list
    interrupted = []

    async def create_with_interrupted_response(thread_id, *args, **kwargs):
        if not interrupted:
            interrupted.append(thread_id)
            raise httpx.ReadTimeout("synthetic interruption")
        return await original_create(thread_id, *args, **kwargs)

    async def list_without_start(thread_id, **kwargs):
        if thread_id in interrupted:
            if lookup == "stalled":
                await asyncio.sleep(30)
            return []
        return await original_list(thread_id, **kwargs)

    monkeypatch.setattr(fake.runs, "create", create_with_interrupted_response)
    monkeypatch.setattr(fake.runs, "list", list_without_start)
    first = _start(client)
    second = _start(client)
    assert _wait(client, second, {"queued", "started"})["status"] == "queued"
    assert _wait(client, first, {"failed"}, timeout=4)["status"] == "failed"
    assert _wait(client, second, {"started", "failed"}, timeout=4)["status"] == "started"
    assert client.portal.call(get_thread_store().is_demo, first)


@pytest.mark.parametrize("value", [0, -1, True, "later"])
def test_start_recovery_timeout_rejects_invalid_values(demo_setup, value):
    client, _, _, _, _, config = demo_setup
    data = json.loads(config.read_text(encoding="utf-8"))
    data["start_recovery_timeout_seconds"] = value
    config.write_text(json.dumps(data), encoding="utf-8")
    assert client.get("/demo-presets").status_code == 503


def test_a_lost_join_does_not_release_a_running_sessions_slot(demo_setup, monkeypatch):
    client, fake, *_ = demo_setup

    async def disconnected(thread_id, run_id):
        raise ConnectionError("temporary disconnect")

    monkeypatch.setattr(fake.runs, "join", disconnected)
    first = _wait(client, _start(client), {"started", "failed"})
    assert first["status"] == "started", first
    second_ticket = _start(client)
    second = _wait(client, second_ticket, {"queued", "started", "failed"})
    assert second["status"] == "queued", second
    fake.threads.records[first["thread_id"]]["status"] = "idle"
    second = _wait(client, second_ticket, {"started", "failed"})
    assert second["status"] == "started", second


def test_restart_keeps_running_demo_in_capacity_count(demo_setup):
    client, fake, *_ = demo_setup
    first = _wait(client, _start(client), {"started", "failed"})
    assert first["status"] == "started", first
    from topdown_agent.api.demo_presets import DemoScheduler
    client.portal.call(client.app.state.demo_scheduler.shutdown)
    scheduler = DemoScheduler()
    client.portal.call(scheduler.restore)
    client.app.state.demo_scheduler = scheduler
    second_ticket = _start(client)
    second = _wait(client, second_ticket, {"queued", "started", "failed"})
    assert second["status"] == "queued", second
    fake.threads.records[first["thread_id"]]["status"] = "idle"
    second = _wait(client, second_ticket, {"started", "failed"})
    assert second["status"] == "started", second


@pytest.mark.parametrize("error_type", [ConnectionError, httpx.ReadTimeout])
def test_lost_start_response_keeps_the_running_session_slot(demo_setup, monkeypatch, error_type):
    client, fake, *_ = demo_setup
    create = fake.runs.create

    async def disconnected_after_start(*args, **kwargs):
        await create(*args, **kwargs)
        raise error_type("temporary disconnect")

    monkeypatch.setattr(fake.runs, "create", disconnected_after_start)
    first = _wait(client, _start(client), {"started", "failed"})
    assert first["status"] == "started", first
    second_ticket = _start(client)
    second = _wait(client, second_ticket, {"queued", "started", "failed"})
    assert second["status"] == "queued", second
    client.portal.call(fake.runs.events[first["thread_id"]].set)
    second = _wait(client, second_ticket, {"started", "failed"})
    assert second["status"] == "started", second


def test_source_symlinks_are_refused(demo_setup):
    client, _, source, _, _, _ = demo_setup
    (source / "alias.txt").symlink_to(source / "sample.txt")
    result = _wait(client, _start(client), {"started", "failed"})
    assert result["status"] == "failed"


def test_read_only_source_produces_a_writable_copy(demo_setup):
    client, _, source, _, _, _ = demo_setup
    from topdown_agent.service.tool_settings import REGISTRY_DIRNAME
    os.chmod(source / "sample.txt", 0o400)
    os.chmod(source, 0o500)
    result = _wait(client, _start(client), {"started", "failed"})
    assert result["status"] == "started", result
    from topdown_agent.api.deps import get_thread_store
    record = client.portal.call(get_thread_store().get_thread, result["thread_id"])
    copied = Path(record.workspace_root)
    assert copied.stat().st_mode & stat.S_IWUSR
    assert (copied / REGISTRY_DIRNAME).stat().st_mode & stat.S_IWUSR
    assert (copied / "sample.txt").stat().st_mode & stat.S_IWUSR
    assert not ((source / "sample.txt").stat().st_mode & stat.S_IWUSR)


def test_deleting_a_demo_removes_only_its_copy(demo_setup, monkeypatch):
    client, fake, source, _, _, _ = demo_setup
    started = _wait(client, _start(client), {"started", "failed"})
    assert started["status"] == "started", started
    thread_id = started["thread_id"]
    from topdown_agent.api import thread_delete
    from topdown_agent.api.deps import get_job_store, get_thread_store
    from topdown_agent.runtime.session_delete import Services
    record = client.portal.call(get_thread_store().get_thread, thread_id)
    copied = Path(record.workspace_root)
    client.portal.call(fake.runs.events[thread_id].set)
    deadline = time.monotonic() + 5
    while fake.threads.records[thread_id]["status"] != "idle" and time.monotonic() < deadline:
        time.sleep(0.02)
    monkeypatch.setattr(thread_delete, "get_services", lambda: Services(get_job_store(), client=fake))
    response = client.post(f"/threads/{thread_id}/delete", json={"confirmed": True})
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "deleted"
    assert not copied.exists()
    assert (source / "sample.txt").read_text(encoding="utf-8") == "original\n"


def test_management_lists_old_workspaces_without_removing_them(demo_setup):
    client, fake, _, _, _, config = demo_setup
    started = _wait(client, _start(client), {"started", "failed"})
    assert started["status"] == "started", started
    from topdown_agent.api.deps import get_thread_store
    record = client.portal.call(get_thread_store().get_thread, started["thread_id"])
    copied = Path(record.workspace_root)
    old = time.time() - 3 * 86400
    os.utime(copied, (old, old))
    env = dict(os.environ, STUDIO_DEMO_PRESETS=str(config))
    result = subprocess.run([sys.executable, "-m", "topdown_agent.cli.demo_workspaces", "--older-than-days", "2"],
                            env=env, capture_output=True, text=True, check=True)
    assert str(copied) in result.stdout
    assert copied.is_dir()


def test_copied_preset_inputs_are_writable_without_readonly_manifest(tmp_path, monkeypatch):
    from topdown_agent.runtime import demo_presets
    from topdown_agent.service import sandbox
    from topdown_agent.service.tool_settings import REGISTRY_DIRNAME

    source = tmp_path / "preset_src"
    (source / "ref").mkdir(parents=True)
    (source / "sample.txt").write_text("original\n", encoding="utf-8")
    (source / "ref" / "db.fasta").write_text(">p1\nMSEQ\n", encoding="utf-8")
    (source / REGISTRY_DIRNAME).mkdir(parents=True)
    reg_file = source / REGISTRY_DIRNAME / "keep.json"
    reg_file.write_text('{"ok": true}\n', encoding="utf-8")
    os.chmod(reg_file, 0o444)

    cfg_path = tmp_path / "presets.json"
    root = tmp_path / "demo_sessions"
    cfg_path.write_text(json.dumps({
        "workspace_root": str(root),
        "max_concurrent": 1,
        "presets": [{
            "id": "ro",
            "title": {"zh": "测试", "en": "Test"},
            "description": {"zh": "测试", "en": "Test"},
            "duration_minutes": 1,
            "workspace": str(source),
            "prompt_file": str(source / "sample.txt"),
        }],
    }), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(cfg_path))
    cfg = demo_presets.load_config()
    tid = str(uuid4())
    copied = demo_presets.copy_workspace(cfg, cfg.presets[0], tid)

    assert not (copied / ".preset-readonly.json").exists()
    assert not hasattr(sandbox, "has_readonly_extra")
    assert sandbox._readonly_extra_mounts([str(copied)]) == []
    for path in (copied, copied / "sample.txt", copied / "ref", copied / "ref" / "db.fasta",
                 copied / REGISTRY_DIRNAME, copied / REGISTRY_DIRNAME / "keep.json"):
        assert path.stat().st_mode & stat.S_IWUSR
    (copied / "sample.txt").write_text("edited\n", encoding="utf-8")
    assert (source / "sample.txt").read_text(encoding="utf-8") == "original\n"

    (copied / "jobs").mkdir()
    (copied / "jobs" / "out.txt").write_text("ok\n", encoding="utf-8")
    demo_presets.remove_created_workspace(copied, copied.lstat())
    assert not copied.exists()


def test_empty_preset_source_equivalence(tmp_path, monkeypatch):
    from topdown_agent.runtime import demo_presets
    from topdown_agent.service import sandbox
    from topdown_agent.service.tool_settings import REGISTRY_DIRNAME

    source = tmp_path / "empty_src"
    source.mkdir()
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("hi\n", encoding="utf-8")
    cfg_path = tmp_path / "presets.json"
    root = tmp_path / "demo_sessions"
    cfg_path.write_text(json.dumps({
        "workspace_root": str(root),
        "max_concurrent": 1,
        "presets": [{
            "id": "empty",
            "title": {"zh": "空", "en": "Empty"},
            "description": {"zh": "空", "en": "Empty"},
            "duration_minutes": 1,
            "workspace": str(source),
            "prompt_file": str(prompt),
        }],
    }), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(cfg_path))
    cfg = demo_presets.load_config()
    copied = demo_presets.copy_workspace(cfg, cfg.presets[0], str(uuid4()))

    assert copied.stat().st_mode & stat.S_IWUSR
    assert (copied / REGISTRY_DIRNAME).is_dir()
    assert sandbox._readonly_extra_mounts([str(copied)]) == []
    assert not (copied / ".preset-readonly.json").exists()
    demo_presets.remove_created_workspace(copied, copied.lstat())
    assert not copied.exists()


def _set_limit(config, *, drop=False, value=None):
    data = json.loads(config.read_text(encoding="utf-8"))
    data.pop("max_concurrent", None)
    if not drop:
        data["max_concurrent"] = value
    config.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("setting", ["absent", None, 0])
def test_unconfigured_session_limit_means_unlimited(demo_setup, setting):
    from topdown_agent.runtime import demo_presets

    *_, config = demo_setup
    _set_limit(config, drop=setting == "absent", value=setting)
    assert demo_presets.load_config().max_concurrent is None


@pytest.mark.parametrize("value", [-1, True, "4", 1.5])
def test_invalid_session_limit_is_still_rejected(demo_setup, value):
    client, *_, config = demo_setup
    _set_limit(config, value=value)
    assert client.get("/demo-presets").status_code == 503


def test_positive_session_limit_is_kept(demo_setup):
    from topdown_agent.runtime import demo_presets

    *_, config = demo_setup
    _set_limit(config, value=3)
    assert demo_presets.load_config().max_concurrent == 3


@pytest.mark.parametrize("setting", ["absent", None, 0])
def test_unlimited_starts_many_demo_sessions_at_once(demo_setup, setting):
    client, fake, *_, config = demo_setup
    _set_limit(config, drop=setting == "absent", value=setting)
    data = json.loads(config.read_text(encoding="utf-8"))
    data["max_queue"], data["max_queue_per_address"] = 1, 1
    config.write_text(json.dumps(data), encoding="utf-8")
    tickets = []
    for _ in range(8):
        response = client.post("/demo-presets/synthetic/start", json={"language": "en"})
        assert response.status_code == 202, response.text
        assert response.json()["status"] != "queued"
        assert "ahead" not in response.json()
        tickets.append(response.json()["ticket_id"])
    results = [_wait(client, ticket, {"queued", "started", "failed"}, timeout=5) for ticket in tickets]
    assert [item["status"] for item in results] == ["started"] * 8, results
    assert len(fake.runs.calls) == 8
    assert all("ahead" not in item for item in results)
    queue = client.get(f"/demo-presets/queue/{results[0]['thread_id']}")
    assert queue.status_code == 200
    assert queue.json()["status"] in ("idle", "ordinary")


def test_unlimited_still_releases_a_finished_session(demo_setup):
    client, fake, *_, config = demo_setup
    _set_limit(config, drop=True)
    first = _wait(client, _start(client), {"started", "failed"})
    scheduler = client.app.state.demo_scheduler
    assert first["thread_id"] in scheduler.active
    client.portal.call(fake.runs.events[first["thread_id"]].set)
    deadline = time.monotonic() + 8
    while first["thread_id"] in scheduler.active and time.monotonic() < deadline:
        time.sleep(0.05)
    assert first["thread_id"] not in scheduler.active
