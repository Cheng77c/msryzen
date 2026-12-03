"""find_tools: search the catalogue, describe one tool, list templates (design §13.1)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent.tools._shared import exception_to_error
from topdown_agent.agent.tools.find_tools import build_find_tools
from topdown_agent.service import tool_settings
from topdown_agent.workspace import Workspace

PACK = {
    "schema_version": 1,
    "name": "ws-demo",
    "version": "1.0",
    "default_binary": "/bin/true",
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
CFG = {"configurable": {"thread_id": "t-1"}}


def _locate(spec):
    """In-tree tools count as installed here; a workspace pack is probed for real."""
    if spec.origin == "workspace":
        return spec.default_binary, spec.launcher
    return "/bin/true", None


def _adapter(tmp_path: Path, pack: dict | None = None, templates: list | None = None):
    thread_ws = None
    if pack is not None:
        ws = tmp_path / "ws"
        d = ws / ".msryzen" / "toolpacks" / "ws-demo"
        d.mkdir(parents=True)
        write_tool_yaml(d, yaml.safe_dump(pack, sort_keys=False))
        thread_ws = Workspace(workspace_root=str(ws))
    calls: list[dict] = []

    def list_workflow_templates(**kw):
        calls.append(kw)
        return list(templates or [])

    return SimpleNamespace(
        _workspace_root=tmp_path / "default",
        _svc=SimpleNamespace(locate=_locate),
        get_workspace_for_thread=AsyncMock(return_value=thread_ws),
        list_workflow_templates=list_workflow_templates,
        template_calls=calls,
    )


async def _call(adapter, **kw) -> dict:
    (tool,) = build_find_tools(adapter)
    assert tool.name == "find_tools"
    return json.loads(await tool.coroutine(config=CFG, **kw))


async def test_find_tools_rejects_choice_operation(tmp_path: Path) -> None:
    (tool,) = build_find_tools(_adapter(tmp_path))
    with pytest.raises(ValidationError, match="op"):
        await tool.ainvoke({"op": "choose", "decision": "new_code", "why": "No match"}, CFG)
    assert {"decision", "why", "integrate"}.isdisjoint(tool.args)


@pytest.mark.asyncio
async def test_search_finds_a_tool_by_keyword(tmp_path: Path) -> None:
    out = await _call(_adapter(tmp_path), op="search", query="sage", response_format="detailed")
    assert out["ok"] is True
    top = out["data"]["tools"][0]
    assert top["name"] == "sage"
    expected_keys = {"name", "label", "summary", "family", "available", "verified",
                     "unavailable_reason", "state", "source", "verification", "input_compatibility"}
    assert expected_keys <= set(top) <= (expected_keys | {"knowledge"})
    compatibility = top["input_compatibility"]
    assert compatibility["adapter_version"] and compatibility["program_version"]
    assert ".mzML" in compatibility["spectra_extensions"]
    assert "input" in compatibility["availability_scope"]
    assert top["verification"]["kind"] == "unassessed"
    assert "state" not in top["verification"]
    assert len(out["data"]["tools"]) <= 8


@pytest.mark.asyncio
async def test_a_pack_whose_dependencies_cannot_be_confirmed_is_still_listed(
    tmp_path: Path,
) -> None:
    """Three states are listed as candidates with state and reason.

    "The check found a problem" and "The check could not tell" are both listed,
    because hiding either repeats the defect one layer down: an unverified pack
    may still run, and a missing/broken pack tells the model why it cannot run.
    Listed means candidate, and `available` is still False so nothing reads it
    as ready.
    """
    pack = dict(PACK, default_binary="/bin/bash")
    out = await _call(_adapter(tmp_path, pack), op="search", query="ws-demo", response_format="detailed")
    hit = next((t for t in out["data"]["tools"] if t["name"] == "ws-demo"), None)
    assert hit is not None, "存疑的包被默认过滤掉了，那句改法就再也到不了 agent 眼前"
    assert hit["available"] is False and hit["verified"] is False
    assert "无法确认依赖" in (hit["unavailable_reason"] or "")


@pytest.mark.asyncio
async def test_a_pack_whose_program_is_missing_is_listed_with_its_state(tmp_path: Path) -> None:
    """Checked negatives are listed too — absent is not nonexistent.

    Without listing unavailable tools, "not installed here" and "no such tool"
    collapsed into the same answer for the model.
    """
    # One adapter, two calls: `_adapter` mkdirs the pack directory without
    # exist_ok, and reusing it also makes both halves speak about the same
    # pack rather than two look-alikes.
    adapter = _adapter(tmp_path, dict(PACK, default_binary=str(tmp_path / "no-such-program")))
    out = await _call(adapter, op="search", query="ws-demo", response_format="detailed")
    hit = next(t for t in out["data"]["tools"] if t["name"] == "ws-demo")
    assert hit["available"] is False and hit["verified"] is True
    assert hit["state"] == "missing" and hit["unavailable_reason"]


@pytest.mark.asyncio
async def test_family_filter_keeps_only_that_family(tmp_path: Path) -> None:
    out = await _call(_adapter(tmp_path), op="search", family="bottom-up", response_format="detailed")
    tools = out["data"]["tools"]
    assert tools and all("bottom-up" in t["family"] for t in tools)


@pytest.mark.asyncio
async def test_describe_carries_the_param_schema(tmp_path: Path) -> None:
    out = await _call(_adapter(tmp_path), op="describe", tool="sage", response_format="detailed")
    assert out["ok"] is True
    assert "precursor_tol_lo" in out["data"]["params_schema"]["properties"]
    assert "precursor_tol_lo" in out["data"]["core_params"]


@pytest.mark.asyncio
async def test_describe_an_unknown_tool_says_so(tmp_path: Path) -> None:
    out = await _call(_adapter(tmp_path), op="describe", tool="no-such-tool")
    assert out["ok"] is False
    assert "no-such-tool" in out["message"] and "未知工具" in out["message"]


@pytest.mark.asyncio
async def test_a_pack_in_the_thread_workspace_is_found(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path, PACK)
    out = await _call(adapter, op="search", query="ws-demo")
    assert out["data"]["tools"][0]["name"] == "ws-demo"
    adapter.get_workspace_for_thread.assert_awaited_with("t-1")
    by_ext = await _call(adapter, op="search", input_extension="fasta")
    assert "ws-demo" in {t["name"] for t in by_ext["data"]["tools"]} or by_ext["data"]["total"] > 8


@pytest.mark.asyncio
async def test_unavailable_tools_are_always_listed_and_include_unavailable_is_rejected(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path, {**PACK, "default_binary": "/nonexistent/ws-demo"})
    plain = await _call(adapter, op="search", query="ws-demo", response_format="detailed")
    hit = next(t for t in plain["data"]["tools"] if t["name"] == "ws-demo")
    assert hit["available"] is False and "/nonexistent/ws-demo" in hit["unavailable_reason"]

    (tool,) = build_find_tools(adapter)
    params = convert_to_openai_tool(tool)["function"]["parameters"]
    assert "include_unavailable" not in params["properties"]
    assert params.get("additionalProperties") is False
    assert "include_unavailable" not in tool.args
    args = {"op": "search", "query": "ws-demo", "include_unavailable": True}
    with pytest.raises(ValidationError) as caught:
        await tool.ainvoke(args, CFG)
    receipt = json.loads(exception_to_error(caught.value, "find_tools", args))
    assert receipt["ok"] is False
    assert receipt["error_code"] == "INVALID_ARGUMENT"
    assert receipt["field"] == "include_unavailable"


@pytest.mark.asyncio
async def test_templates_come_from_the_workflow_template_list(tmp_path: Path) -> None:
    tpl = {"id": "bottomup-lfq", "label": "LFQ", "description": "d", "origin": "official",
           "raw_types": [".raw"]}
    adapter = _adapter(tmp_path, templates=[tpl])
    out = await _call(adapter, op="templates", query="lfq", input_extension=".raw")
    assert out["ok"] is True
    assert out["data"]["templates"] == [tpl] and out["data"]["count"] == 1
    assert adapter.template_calls == [{"raw_type": ".raw", "origin": None, "name_contains": "lfq",
                                       "match_any_word": True}]


@pytest.mark.asyncio
async def test_search_leaves_out_a_tool_disabled_in_settings(tmp_path: Path, monkeypatch) -> None:
    """Acceptance 8 (tool management design §3)."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    adapter = _adapter(tmp_path)
    before = await _call(adapter, op="search", query="msbooster")
    assert "msbooster" in {t["name"] for t in before["data"]["tools"]}
    tool_settings.set_enabled("msbooster", False)
    after = await _call(adapter, op="search", query="msbooster")
    assert "msbooster" not in {t["name"] for t in after["data"]["tools"]}


@pytest.mark.asyncio
async def test_describe_a_disabled_tool_says_it_is_disabled(tmp_path: Path, monkeypatch) -> None:
    """Acceptance 8: not "unknown" — the agent should tell the user to switch it back on."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    tool_settings.set_enabled("msbooster", False)
    out = await _call(_adapter(tmp_path), op="describe", tool="msbooster")
    assert out["ok"] is False and out["error_code"] == "TOOL_DISABLED"
    assert "工具「MSBooster」已在设置中停用，启用后才能运行" in out["message"]
    assert "未知工具" not in out["message"]


@pytest.mark.asyncio
async def test_filtered_out_tools_are_named_so_filtered_is_not_read_as_missing(
    tmp_path: Path,
) -> None:
    """FIX-G6: a name-matched tool dropped by input_extension is reported, not silently absent."""
    adapter = _adapter(tmp_path)
    plain = await _call(adapter, op="search", query="toppic")
    assert any(t["name"] == "toppic" for t in plain["data"]["tools"])
    assert "filtered_out" not in plain["data"]
    out = await _call(adapter, op="search", query="toppic", input_extension=".mzML")
    assert out["ok"] is True
    names = [t["name"] for t in out["data"]["tools"]]
    assert "toppic" not in names
    assert "toppic" in out["data"]["filtered_out"], out
    assert "因" in out["message"] and "过滤" in out["message"] and "toppic" in out["message"], out
    assert "不等于" in out["message"], out


@pytest.mark.asyncio
async def test_filtered_out_lists_only_name_matched_tools(tmp_path: Path) -> None:
    """FIX-G6 (arrow 17): a filter alone must not dump every tool into filtered_out."""
    adapter = _adapter(tmp_path)
    none = await _call(adapter, op="search", query="no-such-tool-zzq", input_extension=".mzML")
    assert "filtered_out" not in none["data"], none
    out = await _call(adapter, op="search", query="toppic", input_extension=".mzML")
    hidden = out["data"]["filtered_out"]
    assert "toppic" in hidden and "sage" not in hidden, hidden
    assert len(hidden) < 10, hidden


@pytest.mark.parametrize("args", [{}, {"query": "sage"}, {"tool": "sage", "query": "search"}])
async def test_missing_op_defaults_to_search_unless_only_tool_is_given(tmp_path, args):
    tool = build_find_tools(_adapter(tmp_path))[0]
    out = json.loads(await tool.ainvoke(args, CFG))
    assert out["ok"] and out["kind"] == "tool_search", out


@pytest.mark.parametrize("args,kind", [
    ({"tool": "sage"}, "tool_detail"),
    ({"op": "search", "tool": "sage"}, "tool_search"),
])
async def test_tool_without_query_preserves_explicit_op_or_infers_describe(tmp_path, args, kind):
    tool = build_find_tools(_adapter(tmp_path))[0]
    out = json.loads(await tool.ainvoke(args, CFG))
    assert out["ok"] and out["kind"] == kind, out


# Knowledge cards returned by describe


def _card(tmp_path: Path, monkeypatch, name: str, body: str, tool: str | None = None) -> None:
    from topdown_agent.runtime import skills
    monkeypatch.setattr(skills, "_DEFAULT_DIR", tmp_path / "seed")
    skills.reset_cache_for_tests()
    d = tmp_path / "seed" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: 约束说明 {name}\nmetadata:\n"
        f"  tool: {tool or name}\n---\n\n{body}", encoding="utf-8")


FILLED = "# ws-demo 知识卡\n\n## 使用原则\n\n必须先建库再搜索。\n\n## 诊断建议\n\n_无（待补充）_\n"
EMPTY = "# ws-demo 知识卡\n\n## 使用原则\n\n_无（待补充）_\n\n## 诊断建议\n\n_无（待补充）_\n"


@pytest.mark.asyncio
async def test_describe_points_at_a_non_empty_card(tmp_path: Path, monkeypatch) -> None:
    _card(tmp_path, monkeypatch, "ws-demo-notes", FILLED, tool="ws-demo")
    out = await _call(_adapter(tmp_path, PACK), op="describe", tool="ws-demo", response_format="detailed")
    assert out["data"]["knowledge"] == {
        "skill": "ws-demo-notes", "summary": "约束说明 ws-demo-notes",
        "load_with": "load_skill('ws-demo-notes')"}
    assert "必须先建库" not in json.dumps(out, ensure_ascii=False)


@pytest.mark.asyncio
async def test_a_card_of_only_placeholders_gives_no_pointer(tmp_path: Path, monkeypatch) -> None:
    _card(tmp_path, monkeypatch, "ws-demo", EMPTY)
    out = await _call(_adapter(tmp_path, PACK), op="describe", tool="ws-demo", response_format="detailed")
    assert out["ok"] is True and "knowledge" not in out["data"]


@pytest.mark.asyncio
async def test_a_tool_without_a_card_gets_an_unchanged_response(tmp_path: Path, monkeypatch) -> None:
    _card(tmp_path, monkeypatch, "other-tool", FILLED)
    out = await _call(_adapter(tmp_path, PACK), op="describe", tool="ws-demo", response_format="detailed")
    assert out["ok"] is True and "knowledge" not in out["data"]
    plain = await _call(
        _adapter(tmp_path / "plain", PACK), op="describe", tool="ws-demo", response_format="detailed")
    assert out["data"].keys() == plain["data"].keys()


@pytest.mark.parametrize('demo', [True, False])
@pytest.mark.asyncio
async def test_invalid_named_draft_search_explains_what_happened(tmp_path, monkeypatch, demo):
    from topdown_agent.agent import goal

    bad = dict(PACK, command={**PACK['command'], 'output': {
        'flag': '-O', 'name': '{stem}', 'tool_appends_suffix': '.result.xml'}})
    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: demo)
    result = await _call(_adapter(tmp_path, bad), op='search', query='ws-demo')
    assert result['data']['total'] == 0
    assert 'tool_appends_suffix' in result['data']['invalid'][0]['reason']
    if demo:
        assert '未通过装载' in result['message'] and 'invalid' in result['message']
        assert '换个关键词' not in result['message']
    else:
        assert '换个关键词' in result['message']


@pytest.mark.asyncio
async def test_demo_invalid_search_keeps_existing_message_for_non_workspace_pack(tmp_path, monkeypatch):
    """The workspace-draft hint must not change other catalogue failures."""
    from topdown_agent.agent import goal
    from topdown_agent.service import registry

    view = registry.RegistryView(tools={}, invalid={'external-tool': 'cannot load'}, disabled={},
                                 invalid_roots={'external-tool': str(tmp_path / 'elsewhere' / 'external-tool')})
    monkeypatch.setattr(registry, 'view', lambda workspace: view)
    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: True)
    result = await _call(_adapter(tmp_path), op='search', query='external-tool')
    assert result['data']['invalid'][0]['name'] == 'external-tool'
    assert '换个关键词' in result['message']
    assert '未通过装载' not in result['message']


def _issue_sample_param_presets(ws: Path, global_dir: Path) -> None:
    from topdown_agent.runtime.presets import evidence as pe
    from topdown_agent.runtime.presets import store as ps

    ev_fdr = pe.PresetEvidence(
        source="autosearch", run_id="as-run-1", thread_id="t-1",
        verified_at="2026-11-26T00:00:00Z", validation="holdout",
        metrics=(pe.PresetMetric("proteoform_pass_count", 1420, {"fdr": 0.01, "level": "proteoform"}),),
        heldout_paired={"gained": 40, "lost": 5, "p_gain": 0.001},
    )
    ev_unc = pe.PresetEvidence(
        source="workflow_run", run_id="wf-run-2", thread_id="t-1",
        verified_at="2026-11-26T00:01:00Z", validation="workflow_completed",
        metrics=(pe.PresetMetric("features", 88, None),),
    )
    ps.issue_preset(ps.PresetIssueInput(
        kind="param_preset", preset_id="ws-topfd", scope="workspace", label="WS TopFD",
        description="Workspace verified TopFD preset", evidence=ev_fdr,
        tool_configs={"topfd": {"max_charge": 40}},
    ), workspace_root=ws)
    ps.issue_preset(ps.PresetIssueInput(
        kind="param_preset", preset_id="gl-topfd", scope="global", label="Global TopFD",
        description="Global unconstrained TopFD preset", evidence=ev_unc,
        tool_configs={"topfd": {"max_charge": 35}},
    ), workspace_root=ws)
    ps.issue_preset(ps.PresetIssueInput(
        kind="param_preset", preset_id="disabled-topfd", scope="workspace", label="Disabled",
        description="Should stay hidden when disabled", evidence=ev_fdr,
        tool_configs={"topfd": {"max_charge": 28}},
    ), workspace_root=ws)
    ps.set_enabled("workspace", "disabled-topfd", False, workspace_root=ws)
    ps.issue_preset(ps.PresetIssueInput(
        kind="param_preset", preset_id="stale-topfd", scope="workspace", label="Stale",
        description="Will become stale after fingerprint drift", evidence=ev_fdr,
        tool_configs={"topfd": {"max_charge": 29}},
    ), workspace_root=ws)
    stale_path = ws / ".msryzen" / "presets" / "stale-topfd.yaml"
    raw = yaml.safe_load(stale_path.read_text(encoding="utf-8"))
    raw["tool_schema_fingerprints"]["topfd"] = "0000000000000000"
    stale_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


@pytest.mark.asyncio
async def test_describe_returns_verified_presets_capped_at_500_chars_and_filters_stale_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """X18: describe recalls active param_presets (<=3, <=500 chars), excluding stale and disabled."""
    ws = tmp_path / "ws"
    ws.mkdir()
    global_dir = tmp_path / "global-presets"
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(global_dir))
    _issue_sample_param_presets(ws, global_dir)

    adapter = _adapter(tmp_path)
    adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(workspace_root=str(ws)))
    out = await _call(adapter, op="describe", tool="topfd")
    assert out["ok"] is True
    vp = out["data"]["verified_presets"]
    assert [item["id"] for item in vp] == ["ws-topfd", "gl-topfd"]
    assert len(json.dumps(vp, ensure_ascii=False)) <= 500
    assert "无约束口径" in vp[1]["evidence"]


@pytest.mark.asyncio
async def test_templates_merges_active_user_presets_with_evidence_and_excludes_stale_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """X18: op='templates' merges active user workflow templates with evidence_summary."""
    from topdown_agent.runtime.presets import evidence as pe
    from topdown_agent.runtime.presets import store as ps

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    ev = pe.PresetEvidence(
        source="workflow_run", run_id="wf-9", thread_id="t-1",
        verified_at="2026-11-26T00:00:00Z", validation="workflow_completed",
        metrics=(pe.PresetMetric("spectra", 120, None),),
    )
    tab = {
        "steps": [{"step_id": "conv", "tool": "msconvert", "params": {}}],
        "edges": [], "raw_paths": ["a.raw"],
    }
    ps.issue_preset(ps.PresetIssueInput(
        kind="workflow_template", preset_id="ws-active-wf", scope="workspace",
        label="Active WF", description="Verified conversion template", evidence=ev, tab=tab,
    ), workspace_root=ws)
    ps.issue_preset(ps.PresetIssueInput(
        kind="workflow_template", preset_id="ws-off-wf", scope="workspace",
        label="Off WF", description="Disabled conversion template", evidence=ev, tab=tab,
    ), workspace_root=ws)
    ps.set_enabled("workspace", "ws-off-wf", False, workspace_root=ws)

    official = {"id": "official-conv", "label": "Official", "description": "conversion", "origin": "official"}
    adapter = _adapter(tmp_path, templates=[official])
    adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(workspace_root=str(ws)))
    out = await _call(adapter, op="templates", query="conversion")
    assert out["ok"] is True
    ids = [t["id"] for t in out["data"]["templates"]]
    assert "ws-active-wf" in ids and "official-conv" in ids and "ws-off-wf" not in ids
    user_row = next(t for t in out["data"]["templates"] if t["id"] == "ws-active-wf")
    assert user_row["scope"] == "workspace"
    assert user_row["evidence_summary"]["run_id"] == "wf-9"
    assert "无约束口径" in user_row["evidence_summary"]["summary"]


@pytest.mark.asyncio
async def test_templates_empty_query_compacts_and_caps_user_templates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2: empty-query op='templates' compacts user_templates and caps row count."""
    from topdown_agent.runtime.presets import evidence as pe
    from topdown_agent.runtime.presets import store as ps

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    ev = pe.PresetEvidence(
        source="workflow_run", run_id="wf-cap", thread_id="t-1",
        verified_at="2026-11-26T00:00:00Z", validation="workflow_completed",
        metrics=(pe.PresetMetric("spectra", 12, None),),
    )
    tab = {"steps": [{"step_id": "conv", "tool": "msconvert", "params": {}}], "edges": [], "raw_paths": ["a.raw"]}
    for idx in range(14):
        ps.issue_preset(ps.PresetIssueInput(
            kind="workflow_template", preset_id=f"wf-cap-{idx:02d}", scope="workspace",
            label=f"WF {idx}", description="Verified template", evidence=ev, tab=tab,
        ), workspace_root=ws)

    adapter = _adapter(tmp_path, templates=[{"id": "off-1", "origin": "official"}])
    adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(workspace_root=str(ws)))
    out = await _call(adapter, op="templates")
    assert out["ok"] is True
    rows = out["data"]["user_templates"]
    assert len(rows) <= 12
    assert all("steps" not in r and "tools" in r and "evidence_summary" in r for r in rows)


@pytest.mark.asyncio
async def test_describe_preserves_unconstrained_label_when_truncating_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2: trimming long evidence within the 500-char cap retains the unconstrained marker."""
    from topdown_agent.runtime.presets import evidence as pe
    from topdown_agent.runtime.presets import store as ps

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    ev = pe.PresetEvidence(
        source="workflow_run", run_id="wf-long", thread_id="t-1",
        verified_at="2026-11-26T00:00:00Z", validation="workflow_completed",
        metrics=(pe.PresetMetric("very_long_metric_identifier_" + "x" * 420, 999, None),),
    )
    ps.issue_preset(ps.PresetIssueInput(
        kind="param_preset", preset_id="long-ev-topfd", scope="workspace", label="Long Ev",
        description="Unconstrained long metric id", evidence=ev,
        tool_configs={"topfd": {"max_charge": 42, "mz_error": 0.03, "ms_one_sn_ratio": 4.0,
                                "ms_two_sn_ratio": 2.0, "precursor_window": 4.0, "max_mass": 80000.0}},
    ), workspace_root=ws)
    adapter = _adapter(tmp_path)
    adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(workspace_root=str(ws)))
    out = await _call(adapter, op="describe", tool="topfd")
    vp = out["data"]["verified_presets"]
    assert len(vp) == 1
    assert len(json.dumps(vp, ensure_ascii=False)) <= 500
    assert "无约束口径" in vp[0]["evidence"]
