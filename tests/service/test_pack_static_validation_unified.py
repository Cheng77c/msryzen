"""Fix 2 red/green tests: unified bounded static validation for draft viewing & inspection."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from tests import _trust_doubles
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent.tools.find_tools import build_find_tools
from topdown_agent.agent.tools.toolpack import check_draft
from topdown_agent.service import declarative, registry, user_packs
from topdown_agent.service.specs import ToolSpec
from topdown_agent.workspace import Workspace

_FIXTURE_SRC = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "pack_static_multi_error"
    / "xml-engine-demo"
)


@pytest.fixture(autouse=True)
def _studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", "/bin/true")


def _locate(spec: ToolSpec) -> tuple[str, str | None]:
    return spec.default_binary, getattr(spec, "launcher", None)


def _agent_adapter(ws_root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        _workspace_root=ws_root,
        _svc=SimpleNamespace(locate=_locate),
        get_workspace_for_thread=AsyncMock(return_value=Workspace(workspace_root=str(ws_root))),
        list_workflow_templates=lambda **kw: [],
    )


def _write_pack(root: Path, name: str, manifest: dict, files: dict[str, str] | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    for rel, content in (files or {}).items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    write_tool_yaml(d, yaml.safe_dump(manifest, sort_keys=False))
    return d


@pytest.mark.asyncio
async def test_multi_error_draft_reports_all_manifest_template_and_carrier_errors_in_one_pass(
    tmp_path: Path,
) -> None:
    """Draft view (find_tools) and pre-register inspection (check_draft / inspect) must agree
    and expose all errors at once instead of peeling one error per edit cycle."""
    ws = tmp_path / "ws"
    pack_dir = ws / ".msryzen" / "toolpacks" / "xml-engine-demo"
    shutil.copytree(_FIXTURE_SRC, pack_dir)

    # First verify view() marks the pack invalid on its own pre-check (_check_types / misplaced .py);
    # draft_view() MUST still expand that invalid entry with ALL static declaration/template errors.
    base_view = registry.view(ws)
    assert "xml-engine-demo" in base_view.invalid

    adapter = _agent_adapter(ws)
    (find_tools,) = build_find_tools(adapter)
    cfg = {"configurable": {"thread_id": "t-fix2"}}

    described = json.loads(await find_tools.ainvoke({"op": "describe", "tool": "xml-engine-demo"}, cfg))
    assert described["ok"] is False
    assert described["error_code"] == "TOOL_INVALID"
    draft_reason = described["data"]["reason"]

    searched = json.loads(await find_tools.ainvoke({"op": "search", "query": "xml-engine-demo"}, cfg))
    invalid_map = {item["name"]: item["reason"] for item in searched["data"].get("invalid", [])}
    assert invalid_map.get("xml-engine-demo") == draft_reason

    refused = await check_draft(adapter, cfg, ".msryzen/toolpacks/xml-engine-demo")
    assert isinstance(refused, dict) and refused["ok"] is False
    inspect_errors = "\n".join(refused["data"]["errors"])

    for combined in (draft_reason, inspect_errors):
        assert "scripts/" in combined
        assert "const:<literal>" in combined
        assert "spectrum, path" in combined and "[A-Za-z_][A-Za-z0-9_]*" in combined
        assert "{{output_dir}}" in combined
        assert "{{bad-placeholder}}" in combined
        assert "unknown artifact type 'txt'" in combined


@pytest.mark.asyncio
async def test_view_invalid_type_still_expands_config_and_template_errors_in_draft_view(
    tmp_path: Path,
) -> None:
    """Even without misplaced .py files, a view()-time failure (_check_types) must not mask
    config/template errors in draft_view or inspect."""
    ws = tmp_path / "ws"
    pack_dir = ws / ".msryzen" / "toolpacks" / "xml-engine-demo"
    shutil.copytree(_FIXTURE_SRC, pack_dir)
    (pack_dir / "bad_helper.py").unlink()

    assert "xml-engine-demo" in registry.view(ws).invalid
    draft = registry.draft_view(ws)
    reason = draft.invalid["xml-engine-demo"]
    inspected = user_packs.inspect(str(pack_dir), _locate)
    inspect_msg = "\n".join(inspected.errors_en)
    for combined in (reason, inspect_msg):
        assert "unknown artifact type 'txt'" in combined
        assert "const:<literal>" in combined
        assert "spectrum, path" in combined
        assert "{{output_dir}}" in combined
        assert "{{bad-placeholder}}" in combined


def test_field_const_and_placeholder_hints_are_actionable(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    base_manifest = {
        "schema_version": 1,
        "name": "hint-demo",
        "version": "1.0",
        "label": "Hint Demo",
        "summary": "checks actionable hints",
        "family": ["utility"],
        "default_binary": "/bin/true",
        "supported_input_extensions": [".dat"],
        "expected_output_patterns": ["*.out"],
        "params": [
            {"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"},
        ],
        "command": {
            "param_style": "gnu",
            "inputs": [{"role": "spectra", "extensions": [".dat"], "config_only": True}],
            "output": {"name": "{stem}.out", "flag": "-o"},
            "config": {
                "filename": "cfg.xml",
                "format": "xml",
                "template": "cfg.xml",
                "fields": [
                    {"key": "bad key", "from": "input:spectra"},
                    {"key": "mode", "default": "auto"},
                    {"key": "threads", "from": "param:threads"},
                ],
            },
        },
    }
    pack_dir = _write_pack(
        ws / ".msryzen" / "toolpacks",
        "hint-demo",
        base_manifest,
        {"cfg.xml": '<root m="std"><t>{{threads}}</t></root>\n'},
    )
    draft = registry.draft_view(ws)
    assert "hint-demo" in draft.invalid
    draft_err = draft.invalid["hint-demo"]
    inspected = user_packs.inspect(str(pack_dir), _locate)
    inspect_err = "\n".join(inspected.errors_en)

    for msg in (draft_err, inspect_err):
        assert "bad key" in msg and "[A-Za-z_][A-Za-z0-9_]*" in msg
        assert "const:<literal>" in msg


def test_aggregated_static_errors_are_strictly_bounded(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    fields = [{"key": f"bad key {i}", "const": f"val_{i}"} for i in range(20)]
    fields.append({"key": "spectra", "from": "input:spectra"})
    placeholders = "".join(f"<p{i}>{{{{ph_{i}}}}}</p{i}>" for i in range(25))
    manifest = {
        "schema_version": 1,
        "name": "overflow-demo",
        "version": "1.0",
        "label": "Overflow Demo",
        "summary": "stress bounded static error reporting",
        "family": ["utility"],
        "default_binary": "/bin/true",
        "supported_input_extensions": [".dat"],
        "expected_output_patterns": ["*.bad1", "*.bad2"],
        "outputs": [
            {"pattern": "*.bad1", "type": "unknown_type_one", "required": True},
            {"pattern": "*.bad2", "type": "unknown_type_two", "required": False},
        ],
        "params": [
            {"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"},
        ],
        "command": {
            "param_style": "gnu",
            "inputs": [{"role": "spectra", "extensions": [".dat"], "config_only": True}],
            "output": {"name": "{stem}.bad1", "flag": "-o"},
            "argv_params": ["threads"],
            "config": {
                "filename": "cfg.xml",
                "format": "xml",
                "template": "cfg.xml",
                "fields": fields,
            },
        },
    }
    pack_dir = _write_pack(
        ws / ".msryzen" / "toolpacks",
        "overflow-demo",
        manifest,
        {"cfg.xml": f"<root>{placeholders}</root>\n"},
    )
    inspected = user_packs.inspect(str(pack_dir), _locate)
    assert inspected.report["ok"] is False
    assert len(inspected.report["errors"]) <= declarative.MAX_STATIC_ERRORS
    assert len(inspected.errors_en) <= declarative.MAX_STATIC_ERRORS
    assert len(inspected.report["errors"]) == len(inspected.errors_en)
    assert sum(len(e) for e in inspected.errors_en) <= declarative.MAX_STATIC_ERROR_CHARS
    assert sum(len(e) for e in inspected.report["errors"]) <= declarative.MAX_STATIC_ERROR_CHARS
    assert any("omitted" in e or "truncated" in e for e in inspected.errors_en)

    draft = registry.draft_view(ws)
    assert "overflow-demo" in draft.invalid
    draft_err = draft.invalid["overflow-demo"]
    assert len(draft_err) <= declarative.MAX_STATIC_ERROR_CHARS
    assert "omitted" in draft_err or "truncated" in draft_err

    # Even when inner MultiDeclarationError/MultiToolpackError already hit ceiling and outer
    # validate_draft_pack adds one more error for workspace paths of ~54-56 chars, overflow
    # counts MUST propagate cleanly instead of silently reading overflow=0.
    ws_boundary = ws / ("pad_" * 6)
    _write_pack(
        ws_boundary / ".msryzen" / "toolpacks",
        "overflow-demo",
        manifest,
        {"cfg.xml": f"<root>{placeholders}</root>\n"},
    )
    boundary_err = registry.draft_view(ws_boundary).invalid["overflow-demo"]
    assert len(boundary_err) <= declarative.MAX_STATIC_ERROR_CHARS
    assert "omitted" in boundary_err or "truncated" in boundary_err


def test_single_error_shape_is_preserved_for_existing_single_violations(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    manifest = {
        "schema_version": 1,
        "name": "single-err-demo",
        "version": "1.0",
        "label": "Single Error",
        "summary": "checks single error backwards compatibility",
        "family": ["utility"],
        "default_binary": "/bin/true",
        "supported_input_extensions": [".dat"],
        "expected_output_patterns": ["*.bad"],
        "outputs": [{"pattern": "*.bad", "type": "nonexistent_fmt", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"},
        ],
        "command": {
            "param_style": "gnu",
            "inputs": [{"role": "spectra", "extensions": [".dat"], "config_only": False}],
            "output": {"name": "{stem}.bad", "flag": "-o"},
        },
    }
    pack_dir = _write_pack(ws / ".msryzen" / "toolpacks", "single-err-demo", manifest)
    inspected = user_packs.inspect(str(pack_dir), _locate)
    assert inspected.report["ok"] is False
    assert len(inspected.report["errors"]) == 1
    assert len(inspected.errors_en) == 1
    assert "outputs[*.bad] names unknown artifact type 'nonexistent_fmt'" in inspected.errors_en[0]

    with pytest.raises(declarative.DeclarationError, match="missing_cfg.xml"):
        declarative.validate_config_declaration(
            {"filename": "a.xml", "format": "xml", "template": "missing_cfg.xml"},
            pack_dir,
        )
