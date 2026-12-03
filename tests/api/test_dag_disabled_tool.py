"""Preflight and submit name a disabled tool as disabled — not as unknown (tool management §2.3)."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from topdown_agent.api.deps import get_job_manager
from topdown_agent.service import tool_settings

DISABLED = "工具「MSBooster」已在设置中停用，启用后才能运行"
STEPS = [{"step_id": "s1", "tool": "msbooster", "params": {}}]


def test_preflight_of_a_graph_with_a_disabled_tool_is_400_with_the_reason(
        api_client: TestClient, tmp_path: Path) -> None:
    """Acceptance 3."""
    tool_settings.set_enabled("msbooster", False)  # api_client points STUDIO_WORKSPACE at tmp_path
    resp = api_client.post("/dag/preflight", json={"steps": STEPS, "edges": []})
    assert resp.status_code == 400
    assert resp.json()["errors"][0]["message"] == DISABLED
    assert "unknown tool" not in resp.text


def test_submit_of_a_graph_with_a_disabled_tool_is_400_and_runs_nothing(
        api_client: TestClient, tmp_path: Path) -> None:
    tool_settings.set_enabled("msbooster", False)
    resp = api_client.post("/dag/submit", json={"thread_id": "11111111-1111-1111-1111-111111111111", "steps": STEPS, "edges": []})
    assert resp.status_code == 400
    # The same structured issue the preflight gives (DEC-028 §3), inside the preflight sentence.
    assert DISABLED in resp.json()["message"] and "steps.s1.tool" in resp.json()["message"]
    assert "unknown tool" not in resp.text
    assert get_job_manager()._service.calls == []


def test_an_enabled_tool_is_not_refused(api_client: TestClient, tmp_path: Path) -> None:
    tool_settings.set_enabled("msbooster", False)
    tool_settings.set_enabled("msbooster", True)
    resp = api_client.post("/dag/preflight", json={"steps": STEPS, "edges": []})
    assert "已在设置中停用" not in resp.text
