"""Fix 5: surface matching official multi-step workflow templates when input_extension hides downstream tools."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.find_tools import _compact_template, build_find_tools
from topdown_agent.workspace import Workspace

CFG = {"configurable": {"thread_id": "t-find-tpl"}}


def _locate(spec):
    return "/bin/true", None


def _real_template_adapter(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    real = AgentAdapter(job_manager=None, tool_service=None, workspace_root=ws)
    calls: list[dict] = []

    def list_workflow_templates(**kw):
        calls.append(dict(kw))
        return real.list_workflow_templates(**kw)

    return SimpleNamespace(
        _workspace_root=ws,
        _svc=SimpleNamespace(locate=_locate),
        get_workspace_for_thread=AsyncMock(return_value=Workspace(workspace_root=str(ws))),
        list_workflow_templates=list_workflow_templates,
        template_calls=calls,
        real_adapter=real,
    )


async def _search(adapter, **kw) -> dict:
    (tool,) = build_find_tools(adapter)
    return json.loads(await tool.ainvoke({"op": "search", **kw}, CFG))


@pytest.mark.asyncio
async def test_074_search_with_mzml_and_hidden_toppic_surfaces_official_templates(tmp_path: Path) -> None:
    """Reproduce trace #074: filtered_out TopPIC + .mzML suggests topdown-topfd / topdown-flashdeconv."""
    adapter = _real_template_adapter(tmp_path)
    out = await _search(
        adapter,
        query="TopPIC top-down proteoform identification mzML msalign convert pbfgen",
        input_extension=".mzML",
        family="top-down",
    )
    assert out["ok"] is True
    data = out["data"]
    assert "toppic" in data.get("filtered_out", [])
    matches = data.get("matching_templates")
    assert matches and 1 <= len(matches) <= 3
    ids = [m["id"] for m in matches]
    assert "topdown-topfd" in ids
    first = next(m for m in matches if m["id"] == "topdown-topfd")
    assert first["label"] and first["description"]
    assert "load_template" in out["message"]
    assert "edit_workflow" in out["message"]
    assert "topdown-topfd" in out["message"]
    # Also verify dotless extension works symmetrically.
    out_dotless = await _search(adapter, query="toppic", input_extension="mzML")
    assert "topdown-topfd" in [m["id"] for m in out_dotless["data"]["matching_templates"]]


@pytest.mark.asyncio
async def test_equivalence_without_extension_or_without_hidden_tools(tmp_path: Path) -> None:
    """Rule 1 equivalence: no input_extension or no filtered_out tools does not touch templates."""
    adapter = _real_template_adapter(tmp_path)

    # Hidden by family only (empty input_extension) -> no template lookup, original payload/message.
    family_only = await _search(adapter, query="toppic", family="bottom-up")
    assert "toppic" in family_only["data"]["filtered_out"]
    assert "matching_templates" not in family_only["data"]
    assert "load_template" not in family_only["message"]
    assert all(c == {"origin": "official"} for c in adapter.template_calls)  # only the unfiltered route scan; no keyword/extension lookup

    # input_extension given, but matched tool (msconvert) already accepts .mzML -> hidden == [].
    not_hidden = await _search(adapter, query="msconvert", input_extension=".mzML")
    assert "filtered_out" not in not_hidden["data"]
    assert "matching_templates" not in not_hidden["data"]
    assert all(c == {"origin": "official"} for c in adapter.template_calls)  # only the unfiltered route scan; no keyword/extension lookup

    # Unsupported extension -> filtered_out non-empty, 0 templates -> no matching_templates key.
    no_tpl = await _search(adapter, query="toppic", input_extension=".unknownext")
    assert "toppic" in no_tpl["data"]["filtered_out"]
    assert "matching_templates" not in no_tpl["data"]
    assert "load_template" not in no_tpl["message"]


@pytest.mark.asyncio
async def test_matching_templates_bounded_to_three_and_filters_single_step(tmp_path: Path) -> None:
    """Rule 5 boundedness: >3 matching templates caps at 3; 1-step templates are excluded."""
    ws = tmp_path / "ws"
    ws.mkdir()
    stub_templates = [
        {
            "id": "single-step-skip",
            "label": "Single",
            "description": "single step only",
            "origin": "official",
            "raw_types": [".mzML"],
            "steps": [{"step_id": "s1", "tool": "msconvert"}],
        },
        *[
            {
                "id": f"multi-{i}",
                "label": f"Multi {i}",
                "description": f"Step pipeline {i}.",
                "origin": "official",
                "raw_types": [".mzML"],
                "steps": [{"step_id": "a", "tool": "msconvert"}, {"step_id": "b", "tool": "toppic"}],
            }
            for i in range(7)
        ],
    ]
    adapter = SimpleNamespace(
        _workspace_root=ws,
        _svc=SimpleNamespace(locate=_locate),
        get_workspace_for_thread=AsyncMock(return_value=Workspace(workspace_root=str(ws))),
        list_workflow_templates=lambda **kw: list(stub_templates),
    )
    out = await _search(adapter, query="toppic", input_extension=".mzML")
    matches = out["data"]["matching_templates"]
    assert len(matches) == 3
    assert all(m["id"] != "single-step-skip" for m in matches)


@pytest.mark.asyncio
async def test_rule4_all_official_templates_compact_and_search_cleanly(tmp_path: Path) -> None:
    """Rule 4 asset scan: all official templates compact without error and non-matching ext returns 0."""
    adapter = _real_template_adapter(tmp_path)
    official = adapter.real_adapter.list_workflow_templates(origin="official")
    assert len(official) >= 50
    for tpl in official:
        row = _compact_template(tpl)
        assert row["id"] == tpl["id"] and len(tpl.get("steps") or ()) > 1
    assert adapter.real_adapter.list_workflow_templates(
        raw_type=".invalid_ext_zz", origin="official", name_contains="toppic", match_any_word=True,
    ) == []


@pytest.mark.asyncio
async def test_family_filtered_search_does_not_recommend_cross_family_templates(tmp_path: Path) -> None:
    """P1-3: template recommendations must respect `family` and only fire when `input_extension` hides in-family tools."""
    adapter = _real_template_adapter(tmp_path)

    # Trigger 1: query misses `topdown-topfd` keywords unless `ext_hidden` (`toppic`) is included,
    # and without family filtering `bottomup-lfq` used to win as the sole match.
    td_quant = await _search(
        adapter,
        query="proteoform quantification mzML",
        family="top-down",
        input_extension=".mzML",
    )
    matches = td_quant["data"].get("matching_templates") or []
    ids = [m["id"] for m in matches]
    assert "bottomup-lfq" not in ids
    assert all(not tid.startswith(("bottomup-", "fp-")) for tid in ids)
    assert "topdown-topfd" in ids or "topdown-flashdeconv" in ids

    # Trigger 2: `flashdeconv` & `topfd` already accept `.mzML`; only bottom-up tools are in `filtered_out`.
    # No top-down tool was hidden by `.mzML`, so no template lookup or hint should happen.
    adapter.template_calls.clear()
    deconv = await _search(
        adapter,
        query="deconvolution quantification",
        family="top-down",
        input_extension=".mzML",
    )
    assert deconv["data"].get("filtered_out")
    assert "matching_templates" not in deconv["data"]
    assert "load_template" not in deconv["message"]
    assert all(c == {"origin": "official"} for c in adapter.template_calls)  # only the unfiltered route scan; no keyword/extension lookup

    # Trigger 3: generic EIC/MS1 query must not spuriously recommend templates whose tools were not extension-hidden.
    eic = await _search(adapter, query="mzML MS1 targeted EIC", input_extension=".mzML")
    assert "bottomup-lfq" not in [m["id"] for m in (eic["data"].get("matching_templates") or ())]


@pytest.mark.asyncio
async def test_all_official_templates_respect_family_partition_without_msconvert_bleed(tmp_path: Path) -> None:
    """Asset scan: converter-shared msconvert must not leak bottom-up/FragPipe templates into top-down."""
    from topdown_agent.agent.tools.find_tools import _template_matches_family
    from topdown_agent.service import registry

    adapter = _real_template_adapter(tmp_path)
    view = registry.draft_view(tmp_path / "ws")
    official = adapter.real_adapter.list_workflow_templates(origin="official")

    td_ids = {t["id"] for t in official if _template_matches_family(t, view, "top-down")}
    bu_ids = {t["id"] for t in official if _template_matches_family(t, view, "bottom-up")}
    assert td_ids == {"topdown-topfd", "topdown-informed", "topdown-flashdeconv"}
    assert td_ids.isdisjoint(bu_ids)
    assert all(not tid.startswith(("fp-", "bottomup-")) for tid in td_ids)
