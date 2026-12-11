"""Cross-stack schema contract: live registry API + remaining frontend sync artifacts.

Tool parameter schemas are served directly from the live backend registry via
``GET /api/tools/{name}`` (no static ``schemas/tool-params/`` copies exist).
``sync-tool-schemas.mjs`` continues to mirror ``data-kinds.json`` and
``contracts/`` and fails if a stale ``src/generated/tool-params/`` directory
reappears.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.service.specs import TOOL_SPECS, build_json_schema

REPO = Path(__file__).resolve().parent.parent.parent
SYNC_SCRIPT = REPO / "agent-chat-ui" / "scripts" / "sync-tool-schemas.mjs"


def test_static_tool_params_directory_is_absent() -> None:
    assert not (REPO / "topdown_agent" / "schemas" / "tool-params").exists()


def test_api_tools_list_exposes_labels_and_typed_slots_for_frontend(api_client: TestClient) -> None:
    resp = api_client.get("/api/tools")
    assert resp.status_code == 200, resp.text
    by_name = {row["name"]: row for row in resp.json()["tools"]}
    assert set(TOOL_SPECS).issubset(by_name)

    for name, spec in TOOL_SPECS.items():
        row = by_name[name]
        assert row["label"] == (spec.label or spec.name)
        assert isinstance(row["summary"], str)
        assert row.get("declared_inputs"), f"{name} missing declared_inputs for frontend slot derivation"
        for slot in row["declared_inputs"]:
            assert {"role", "type", "extensions", "required", "from", "as"} <= slot.keys()

    # Param-stored FASTA and annotation slots plus upstream FASTA producers are projected directly.
    msfragger_db = next(
        s for s in by_name["msfragger-closed"]["declared_inputs"] if s["type"] == "fasta"
    )
    assert msfragger_db["as"] == "param:database_path"
    maxquant_db = next(s for s in by_name["maxquant"]["declared_inputs"] if s["type"] == "fasta")
    assert maxquant_db["as"] == "param:fasta_path"
    assert any(
        o["type"] == "fasta.target_decoy"
        for o in by_name["philosopher-database"].get("declared_outputs", [])
    )


def test_api_tools_labels_preserve_legacy_frontend_display_names(api_client: TestClient) -> None:
    legacy_labels = {
        "msconvert": "MSConvert",
        "topfd": "TopFD",
        "toppic": "TopPIC",
        "flashdeconv": "FlashDeconv",
        "pbfgen": "PbfGen",
        "promex": "ProMex",
        "mspathfindert": "MSPathFinderT",
    }
    resp = api_client.get("/api/tools")
    assert resp.status_code == 200, resp.text
    by_name = {row["name"]: row["label"] for row in resp.json()["tools"]}
    for tool_id, expected in legacy_labels.items():
        assert by_name.get(tool_id) == expected, f"{tool_id}: {by_name.get(tool_id)!r} != {expected!r}"


def test_api_tools_detail_serves_live_schema_core_and_escape_hatches(api_client: TestClient) -> None:
    resp = api_client.get("/api/tools/percolator")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    spec = TOOL_SPECS["percolator"]
    expected_schema = build_json_schema(spec.param_defs)
    Draft202012Validator.check_schema(body["params_schema"])
    assert body["params_schema"]["properties"].keys() == expected_schema["properties"].keys()
    assert body["core_params"] == [n for n, p in spec.param_defs.items() if p.primary]
    assert body["escape_hatches"] == [{"param": "extra_cmdline", "style": "argv"}]

    # Tool without escape hatches exposes an empty list.
    msconvert = api_client.get("/api/tools/msconvert")
    assert msconvert.status_code == 200
    assert msconvert.json()["escape_hatches"] == []


def test_api_tools_detail_serves_user_pack_schema(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    write_pack_from_legacy(tmp_path / ".msryzen/state/registry/toolpacks", {
        "schema_version": 1,
        "name": "api-user-demo",
        "version": "0.1.0",
        "default_binary": "true",
        "supported_input_extensions": [".mzML"],
        "expected_output_patterns": ["*.tsv"],
        "params": [
            {"name": "threads", "type": "int", "default": 2, "min": 1, "max": 16,
             "primary": True, "description": "worker threads"},
            {"name": "threshold", "type": "float", "default": 0.05, "min": 0.0,
             "exclusive_min": True, "max": 1.0, "description": "cutoff"},
            {"name": "extra_cmdline", "type": "str", "default": "",
             "description": "extra native flags"},
        ],
        "escape_hatch": {"param": "extra_cmdline", "style": "argv"},
        "adapter": {
            "kind": "steps",
            "inputs": {"spectra": {"suffixes": [".mzml"]}},
            "steps": [{"args": ["binary", "input:spectra", "extra:extra_cmdline"]}],
        },
    })

    resp = api_client.get("/api/tools/api-user-demo")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    props = body["params_schema"]["properties"]
    assert props["threads"]["minimum"] == 1 and props["threads"]["maximum"] == 16
    assert props["threshold"]["exclusiveMinimum"] == 0.0 and props["threshold"]["maximum"] == 1.0
    assert body["core_params"] == ["threads"]
    assert body["escape_hatches"] == [{"param": "extra_cmdline", "style": "argv"}]


def test_api_check_passthrough_rejects_protected_option(api_client: TestClient) -> None:
    bad = api_client.get(
        "/api/tools/percolator/check-passthrough",
        params={"param": "extra_cmdline", "value": "--testFDR 0.05"},
    )
    assert bad.status_code == 200, bad.text
    body = bad.json()
    assert body["valid"] is False
    assert body["errors"] and "--testFDR" in body["errors"][0]["message"]

    ok = api_client.get(
        "/api/tools/percolator/check-passthrough",
        params={"param": "extra_cmdline", "value": "--Cpos 1.0"},
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["valid"] is True
    assert ok.json()["errors"] == []


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node on PATH")
@pytest.mark.parametrize("mutation", ["changed", "orphan", "missing", "stale_tool_params"])
def test_check_detects_drift_without_repairing(tmp_path: Path, mutation: str) -> None:
    repo = tmp_path / "repo"
    script = repo / "agent-chat-ui/scripts/sync-tool-schemas.mjs"
    script.parent.mkdir(parents=True)
    shutil.copyfile(SYNC_SCRIPT, script)
    shutil.copytree(REPO / "topdown_agent/schemas", repo / "topdown_agent/schemas")
    subprocess.run(["node", str(script)], check=True, capture_output=True, timeout=30)
    assert not (repo / "agent-chat-ui/src/generated/tool-params").exists()

    generated = repo / "agent-chat-ui/src/generated/contracts"
    if mutation == "stale_tool_params":
        stale_dir = repo / "agent-chat-ui/src/generated/tool-params"
        stale_dir.mkdir(parents=True)
        target = stale_dir / "legacy.json"
        target.write_text("{}", encoding="utf-8")
    else:
        target = generated / ("orphan.txt" if mutation == "orphan" else "api-tools.json")
        if mutation == "missing":
            assert target.resolve().is_relative_to(tmp_path.resolve())
            target.unlink()
        else:
            target.write_text("manual change", encoding="utf-8")

    result = subprocess.run(["node", str(script), "--check"], capture_output=True, text=True, timeout=30)
    assert result.returncode != 0, "--check silently repaired drift"
    expected_name = "tool-params" if mutation == "stale_tool_params" else target.name
    assert expected_name in result.stderr
    if mutation == "missing":
        assert not target.exists()
    elif mutation == "stale_tool_params":
        assert target.exists()
    else:
        assert target.read_text("utf-8") == "manual change"
