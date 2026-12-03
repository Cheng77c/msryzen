"""Tests for the merged `ptm_lookup` agent tool (op='by_mass' and op='protocol')."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from topdown_agent.agent.tool_registry import OP_POLICY, TOOL_POLICY, ToolPolicy
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.agent.tools.task import TASK_TOOL_ALLOWLIST, _gate_investigate_call
from topdown_agent.runtime import ptm_loader as pl


def _make_minimal_adapter() -> Mock:
    adapter = Mock()
    adapter._workspace_root = ""
    adapter.submit_single = AsyncMock()
    adapter.submit_pipeline_start = AsyncMock()
    adapter.cancel = AsyncMock()
    adapter.query_job = AsyncMock()
    adapter.get_lineage = AsyncMock()
    adapter.export_context = AsyncMock()
    return adapter


def _get_tool(adapter, name: str):
    return next(t for t in build_agent_tools(adapter) if t.name == name)


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    pl.reset_cache_for_tests()
    yield
    pl.reset_cache_for_tests()


# ── Registration, policy, and sub-agent allowlist ────────────────────────────

def test_ptm_lookup_registered_and_old_tools_removed() -> None:
    names = {t.name for t in build_agent_tools(_make_minimal_adapter())}
    assert "ptm_lookup" in names
    assert "lookup_ptm_by_mass" not in names
    assert "suggest_ptm_protocol" not in names


def test_ptm_lookup_policy_and_op_policy() -> None:
    expected = ToolPolicy(risk="low", read_only=True)
    assert TOOL_POLICY["ptm_lookup"] == expected
    assert OP_POLICY["ptm_lookup.by_mass"] == expected
    assert OP_POLICY["ptm_lookup.protocol"] == expected
    assert "lookup_ptm_by_mass" not in TOOL_POLICY
    assert "suggest_ptm_protocol" not in TOOL_POLICY


def test_ptm_lookup_in_subagent_allowlist_and_blocks_output_path(tmp_path: Path) -> None:
    assert "ptm_lookup" in TASK_TOOL_ALLOWLIST
    assert "lookup_ptm_by_mass" not in TASK_TOOL_ALLOWLIST
    state = {"approval_mode": "interactive"}
    refusal_mass, _ = _gate_investigate_call(
        "ptm_lookup", {"op": "by_mass", "delta_mass": 79.9663}, state, str(tmp_path),
    )
    assert refusal_mass is None
    refusal_proto, _ = _gate_investigate_call(
        "ptm_lookup", {"op": "protocol", "scenario": "histone"}, state, str(tmp_path),
    )
    assert refusal_proto is None
    refusal_write, _ = _gate_investigate_call(
        "ptm_lookup",
        {"op": "protocol", "scenario": "histone", "output_path": "mods.txt"},
        state,
        str(tmp_path),
    )
    assert refusal_write is not None
    assert json.loads(refusal_write)["error_code"] == "APPROVAL_REQUIRED_IN_SUBAGENT"


def test_ptm_lookup_has_args_schema_and_trigger_descriptions() -> None:
    tool = _get_tool(_make_minimal_adapter(), "ptm_lookup")
    assert tool.args_schema is not None
    ptm_skill = (
        Path(__file__).resolve().parents[2] / "topdown_agent/skills/ptm/SKILL.md"
    ).read_text(encoding="utf-8")
    schema_desc = tool.args_schema.model_fields["scenario"].description or ""
    assert "不是 ID 证据" in tool.description
    assert "返回的是推荐，不是默认值改写" in tool.description
    assert "by_mass" in tool.description and "protocol" in tool.description
    assert "后置触发" in ptm_skill and "纪律（强制）" in ptm_skill
    assert "前置触发" in ptm_skill and "未声明场景" in ptm_skill
    for scenario in (
        "histone", "phospho", "antibody_biopharma",
        "bacteria_archaea_standard", "eukaryote_standard", "disease_state",
    ):
        assert scenario in schema_desc and scenario in ptm_skill


# ── op='by_mass' success & error paths ───────────────────────────────────────

@pytest.mark.asyncio
async def test_lookup_phospho_returns_envelope() -> None:
    tool = _get_tool(_make_minimal_adapter(), "ptm_lookup")
    out = await tool.coroutine(op="by_mass", delta_mass=79.9663)
    env = json.loads(out)
    assert env["ok"] is True
    assert env["kind"] == "ptm_candidates"
    assert env["data"]["query"]["delta_mass"] == 79.9663
    cand_ids = [c["id"] for c in env["data"]["candidates"]]
    assert "phospho_STY" in cand_ids


@pytest.mark.asyncio
async def test_lookup_with_residue_filter_narrows() -> None:
    tool = _get_tool(_make_minimal_adapter(), "ptm_lookup")
    out = await tool.coroutine(op="by_mass", delta_mass=42.0106, tolerance_ppm=10, residue="K")
    env = json.loads(out)
    ids = {c["id"] for c in env["data"]["candidates"]}
    assert "acetyl_K" in ids
    assert "acetyl_nterm" not in ids


@pytest.mark.asyncio
async def test_lookup_empty_when_outside_range_returns_ok() -> None:
    tool = _get_tool(_make_minimal_adapter(), "ptm_lookup")
    out = await tool.coroutine(op="by_mass", delta_mass=12345.67, tolerance_ppm=1)
    env = json.loads(out)
    assert env["ok"] is True
    assert env["data"]["candidates"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected_code", "expected_field"),
    [
        ({"op": "by_mass", "delta_mass": 80.0, "tolerance_ppm": -1.0}, "INVALID_TOLERANCE", "tolerance_ppm"),
        ({"op": "by_mass"}, "INVALID_ARGUMENT", "delta_mass"),
        ({"op": "protocol", "scenario": "nope"}, "UNKNOWN_SCENARIO", "scenario"),
        ({"op": "protocol"}, "INVALID_ARGUMENT", "scenario"),
        ({"op": "unknown_op"}, "INVALID_ARGUMENT", "op"),
    ],
    ids=["invalid-tol", "missing-mass", "unknown-scenario", "missing-scenario", "invalid-op"],
)
async def test_ptm_lookup_error_envelopes(
    kwargs: dict, expected_code: str, expected_field: str,
) -> None:
    tool = _get_tool(_make_minimal_adapter(), "ptm_lookup")
    env = json.loads(await tool.coroutine(**kwargs))
    assert env["ok"] is False
    assert env["error_code"] == expected_code
    assert env.get("field") == expected_field


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", [None, "", "   "], ids=["omitted", "empty", "blank"])
async def test_missing_scenario_message_lists_all_allowed_scenarios(scenario: str | None) -> None:
    tool = _get_tool(_make_minimal_adapter(), "ptm_lookup")
    kwargs: dict = {"op": "protocol"} if scenario is None else {"op": "protocol", "scenario": scenario}
    env = json.loads(await tool.coroutine(**kwargs))
    assert env["ok"] is False
    assert env["error_code"] == "INVALID_ARGUMENT"
    assert env.get("field") == "scenario"
    for name in sorted(pl.load_dictionary()["scenarios"]):
        assert name in env["message"]


# ── op='protocol' success paths ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_suggest_histone_returns_envelope() -> None:
    tool = _get_tool(_make_minimal_adapter(), "ptm_lookup")
    out = await tool.coroutine(op="protocol", scenario="histone")
    env = json.loads(out)
    assert env["ok"] is True
    assert env["kind"] == "ptm_protocol"
    assert env["data"]["scenario"] == "histone"
    assert env["data"]["num_shift"] == 2
    assert env["data"]["fixed_mod"] is None
    assert "acetyl_K" in env["data"]["variable_ptm_ids"]
    assert "trimethyl_K" in env["data"]["variable_ptm_ids"]
    assert env["data"]["caveats"]


@pytest.mark.asyncio
async def test_suggest_phospho_includes_STY_lines() -> None:
    tool = _get_tool(_make_minimal_adapter(), "ptm_lookup")
    out = await tool.coroutine(op="protocol", scenario="phospho")
    env = json.loads(out)
    content = env["data"]["variable_ptm_file_content"]
    sty_lines = [ln for ln in content.split("\n") if "Phosphorylation" in ln]
    residues = {ln.split(",")[2] for ln in sty_lines}
    assert residues == {"STY"}


# ── Card reachable via load_skill ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_ptm_card_reachable_via_load_skill() -> None:
    tool = _get_tool(_make_minimal_adapter(), "load_skill")
    out = await tool.coroutine(name="ptm")
    assert "SKILL_NOT_FOUND" not in out
    assert "PTM 知识卡" in out
