"""The frontend and the agent learn about tools at runtime, not at build time."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from tests import _trust_doubles
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.api.deps import get_thread_store

# A program that exists here. Windows has no /bin/true; the tests only need *a*
# real binary, and the interpreter running them is one.
_TRUE = sys.executable if sys.platform == "win32" else "/bin/true"

PACK = {
    "schema_version": 1,
    "name": "ws-demo",
    "version": "1.0",
    "default_binary": _TRUE,
    "supported_input_extensions": [".fasta"],
    "expected_output_patterns": ["*_out.fasta"],
    "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                "description": "threads"}],
    "command": {
        "param_style": "openms",
        "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
        "output": {"flag": "-out", "name": "{stem}_out.fasta"},
    },
}


@pytest.fixture(autouse=True)
def _confirmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pack's program exists and is confirmed, as on a user's Windows machine
    (§5.1 rule 1; tests/_trust_doubles.py). The matrix itself stays on there."""
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _TRUE)


def _thread_with_pack(api_client: TestClient, tmp_path: Path, pack: dict = PACK) -> str:
    ws = tmp_path / "ws"
    d = ws / ".msryzen" / "toolpacks" / "ws-demo"
    d.mkdir(parents=True)
    write_tool_yaml(d, yaml.safe_dump(pack, sort_keys=False))

    async def _seed() -> None:
        store = get_thread_store()
        await store.initialize()
        await store.set_workspace("t-tools", str(ws))

    api_client.portal.call(_seed)
    return "t-tools"


def test_the_list_carries_catalogue_fields(api_client: TestClient) -> None:
    body = api_client.get("/api/tools").json()
    sage = next(t for t in body["tools"] if t["name"] == "sage")
    assert sage["label"] == "Sage" and "bottom-up" in sage["family"]
    assert sage["summary"] and body["rev"]


def test_a_thread_sees_its_own_workspace_pack(api_client: TestClient, tmp_path: Path) -> None:
    tid = _thread_with_pack(api_client, tmp_path)
    tools = api_client.get("/api/tools", params={"thread_id": tid}).json()["tools"]
    ws = next(t for t in tools if t["name"] == "ws-demo")
    assert ws["origin"] == "workspace" and ws["available"] is True
    assert "ws-demo" not in {t["name"] for t in api_client.get("/api/tools").json()["tools"]}


def test_a_broken_pack_is_listed_with_its_reason(api_client: TestClient, tmp_path: Path) -> None:
    tid = _thread_with_pack(api_client, tmp_path, {**PACK, "bogus": 1})
    body = api_client.get("/api/tools", params={"thread_id": tid}).json()
    assert body["invalid"][0]["name"] == "ws-demo"
    assert "unknown keys" in body["invalid"][0]["reason"]
    # Where it sits, so settings knows it is not one it may delete.
    assert body["invalid"][0]["origin"] == "workspace"


def test_one_tool_carries_its_param_schema(api_client: TestClient) -> None:
    body = api_client.get("/api/tools/sage").json()
    assert "precursor_tol_lo" in body["params_schema"]["properties"]
    assert "precursor_tol_lo" in body["core_params"]
    assert api_client.get("/api/tools/no-such-tool").status_code == 404


def test_artifact_types_are_served(api_client: TestClient) -> None:
    types = {t["id"]: t for t in api_client.get("/api/artifact-types").json()["types"]}
    assert types["fasta.target_decoy"]["parent"] == "fasta"
