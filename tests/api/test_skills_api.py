"""/api/skills feeds the chat box's skill picker."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from topdown_agent.api import skills as skills_api
from topdown_agent.runtime import skills


def _write(d: Path, frontmatter: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\n{frontmatter}---\n\nbody\n", encoding="utf-8")


@pytest.fixture
def client(tmp_path: Path, monkeypatch) -> TestClient:
    seed = tmp_path / "seed"
    _write(seed / "toppic", "name: toppic\ndescription: TopPIC metrics.\n"
                            "metadata:\n  pack: topdown\n")
    _write(seed / "manual", "name: manual\ndescription: Runbook.\n"
                            "metadata:\n  allow-implicit-invocation: \"false\"\n")
    monkeypatch.setattr(skills, "_DEFAULT_DIR", seed)
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(tmp_path / "memory"))
    skills.reset_cache_for_tests()
    app = FastAPI()
    app.include_router(skills_api.router)
    yield TestClient(app)
    skills.reset_cache_for_tests()


def test_lists_every_shared_skill_with_its_scope(client: TestClient) -> None:
    body = client.get("/api/skills").json()
    assert body["skills"] == [
        {"name": "manual", "description": "Runbook.", "scope": "seed", "implicit": False},
        {"name": "toppic", "description": "TopPIC metrics.", "scope": "seed", "implicit": True},
    ]


def test_a_card_that_failed_to_load_is_listed_with_its_reason(
    client: TestClient, tmp_path: Path
) -> None:
    """discover() 把坏卡记一条日志就跳过了——设置页不能跟着一起藏起来。"""
    _write(tmp_path / "seed" / "broken", "name: mismatched\ndescription: d.\n")
    body = client.get("/api/skills").json()

    assert "broken" not in {s["name"] for s in body["skills"]}
    assert len(body["invalid"]) == 1
    bad = body["invalid"][0]
    assert bad["name"] == "broken"
    assert bad["scope"] == "seed"
    assert "must match directory name" in bad["reason"]


def test_every_card_loading_leaves_the_invalid_list_empty(client: TestClient) -> None:
    assert client.get("/api/skills").json()["invalid"] == []


def test_the_detail_route_returns_one_card_body(client: TestClient) -> None:
    body = client.get("/api/skills/toppic").json()

    assert body["name"] == "toppic"
    assert body["description"] == "TopPIC metrics."
    assert body["scope"] == "seed"
    assert body["implicit"] is True
    assert body["body"].strip() == "body"
    assert body["problems"] == []
    assert "updates" not in body


def test_a_card_that_loads_but_breaks_the_spec_says_so(
    client: TestClient, tmp_path: Path
) -> None:
    """宽松加载与合规是两件事：能用的卡也可能不合规，页面照实说。"""
    _write(tmp_path / "seed" / "legacy", "name: legacy\ndescription: d.\ntool: toppic\n")
    listed = {s["name"] for s in client.get("/api/skills").json()["skills"]}
    assert "legacy" in listed

    problems = client.get("/api/skills/legacy").json()["problems"]
    assert any("tool" in p for p in problems)


def test_an_unknown_card_is_404(client: TestClient) -> None:
    assert client.get("/api/skills/nope").status_code == 404
