"""`show_result`: the backend half of the `ui_block` channel.

The cross-end half — that this catalogue and the frontend's are the same nine
components with the same schemas — is asserted from the other side, in
`blocks/contract.test.ts`, which reads **this tool's** description and
`describe` / `show` responses. Asserting it here as well would only compare the
catalogue file with itself.

What is asserted here is this side's own behaviour: that the component list in
the description matches `UNKNOWN_COMPONENT`, that a wrong call comes back with
enough to fix it, and that a right one produces exactly the envelope the
renderer keys on.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from topdown_agent.agent import permissions
from topdown_agent.agent import ui_blocks as catalogue
from topdown_agent.agent.tools import ui_blocks as mod
from topdown_agent.agent.tools._shared import exception_to_error

CJK = re.compile(r"[　-〿一-鿿＀-￯]")

#: Domain-neutral components plus `viewer_link` and `tool_setup_card`.
#: Written out rather than counted from the catalogue: a length taken from the
#: thing under test passes whatever the thing contains.
DESIGN_IDS = {
    "key_values", "metric_grid", "table", "bar_chart", "line_chart",
    "comparison", "file_list", "callout", "viewer_link", "tool_setup_card",
}


@pytest.fixture
def tool():
    return mod.build_ui_block_tools(MagicMock())[0]


async def call(tool, **kwargs) -> dict:
    return json.loads(await tool.coroutine(**kwargs))


# ── component list & schema rejection ────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_description_lists_every_component_and_matches_unknown_component_receipt(tool):
    """find_tools' `search` caps at SEARCH_LIMIT = 8 results. Nine components
    behind an eight-result cap means the ninth is simply invisible to the
    agent, so all nine components live in the description and UNKNOWN_COMPONENT."""
    described_ids = re.findall(r"^- ([a-z_]+): ", tool.description, re.MULTILINE)
    assert set(described_ids) == DESIGN_IDS
    assert len(described_ids) == len(DESIGN_IDS) == 10
    env = await call(tool, op="describe", component="__nonexistent__")
    assert env["error_code"] == "UI_BLOCK_UNKNOWN_COMPONENT"
    assert set(env["data"]["components"]) == DESIGN_IDS


@pytest.mark.asyncio
async def test_every_id_in_unknown_component_receipt_is_in_the_description(tool):
    """The description is the only place the agent sees the list without
    spending a call, so it must match UNKNOWN_COMPONENT data.components."""
    env = await call(tool, op="describe", component="__nonexistent__")
    assert env["error_code"] == "UI_BLOCK_UNKNOWN_COMPONENT"
    described_ids = set(re.findall(r"^- ([a-z_]+): ", tool.description, re.MULTILINE))
    assert described_ids == set(env["data"]["components"])
    for component_id in env["data"]["components"]:
        assert f"- {component_id}:" in tool.description


# ── describe ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_describe_hands_over_the_whole_schema_not_a_sample(tool):
    env = await call(tool, op="describe", component="metric_grid")
    assert env["ok"] and env["data"]["id"] == "metric_grid"
    assert env["data"]["schema"]["required"] == ["metrics"]
    assert env["data"]["example"]["metrics"]
    assert "metrics[].delta" in env["data"]["fields"]


@pytest.mark.asyncio
async def test_table_column_shape_is_explicit_before_the_first_show(tool):
    """Object columns caused an avoidable retry; advertise the renderer's
    string-array contract in the initial tool description and field help."""
    described = await call(tool, op="describe", component="table")
    columns = [{"key": "sample", "label": "Sample"},
               {"key": "count", "label": "Count"}]
    bad = await call(tool, op="show", component="table",
                     props={"columns": columns, "rows": [["example", 3]]},
                     message="Sample counts")
    assert bad["error_code"] == "UI_BLOCK_INVALID_PROPS"
    assert {e["path"] for e in bad["data"]["errors"]} == {"/columns/0", "/columns/1"}

    props = {"columns": ["Sample", "Count"], "rows": [["example", 3]]}
    good = await call(tool, op="show", component="table",
                      props=props, message="Sample counts")
    assert good["kind"] == "ui_block"
    assert good["data"]["props"] == props

    for guidance in (tool.description, described["data"]["fields"]["columns"]):
        assert "array of strings" in guidance
        assert "not {key,label} objects" in guidance


@pytest.mark.asyncio
async def test_an_unknown_component_is_answered_with_the_ones_that_exist(tool):
    env = await call(tool, op="describe", component="volcano_plot_3d")
    assert env["ok"] is False
    assert env["error_code"] == "UI_BLOCK_UNKNOWN_COMPONENT"
    assert set(env["data"]["components"]) == DESIGN_IDS
    assert "metric_grid" in env["message"]


# ── show ─────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_valid_call_produces_the_envelope_the_renderer_keys_on(tool):
    env = await call(
        tool, op="show", component="metric_grid",
        props={"metrics": [{"label": "target PSM", "value": 12483}]},
        message="q<=0.01 target PSMs: 12,483",
    )
    assert env["ok"] is True
    assert env["kind"] == "ui_block"          # tool-calls.tsx dispatches on this
    assert env["message"] == "q<=0.01 target PSMs: 12,483"
    assert env["data"] == {
        "block_version": 1,
        "component": "metric_grid",
        "props": {"metrics": [{"label": "target PSM", "value": 12483}]},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", catalogue.entries(), ids=catalogue.component_ids())
async def test_the_example_in_the_catalog_really_renders(tool, entry):
    """Each component's documented minimal example, put straight through the
    tool. An example that no longer validates is worse than no example: the
    agent copies it and gets an error back for following the documentation."""
    env = await call(tool, op="show", component=entry["id"],
                     props=entry["example"], message="example")
    assert env["kind"] == "ui_block", env


@pytest.mark.asyncio
async def test_bad_props_come_back_with_the_field_the_reason_and_the_fix(tool):
    """The frontend validates too, but its verdict is a card in the browser;
    the agent is never told. This is the only feedback it gets."""
    env = await call(tool, op="show", component="callout",
                     props={"title": 42}, message="whatever")
    assert env["ok"] is False and env["error_code"] == "UI_BLOCK_INVALID_PROPS"
    paths = {e["path"] for e in env["data"]["errors"]}
    assert "/title" in paths and "/" in paths          # wrong type, and missing intent
    assert "intent" in env["message"] and "/title" in env["message"]
    assert env["data"]["schema"]["required"] == ["intent", "title"]
    assert env["data"]["example"]["intent"] in {"info", "warn", "error", "success"}


@pytest.mark.asyncio
async def test_the_fix_named_in_the_error_is_enough_to_get_it_rendered(tool):
    """The correction loop, using nothing but what the failed call returned."""
    bad = await call(tool, op="show", component="callout",
                     props={"title": 42}, message="17% of PrSMs are above the cut")
    fixed = dict(bad["data"]["example"])                # the example it handed back
    good = await call(tool, op="show", component=bad["data"]["component"],
                      props=fixed, message="17% of PrSMs are above the cut")
    assert good["kind"] == "ui_block"


@pytest.mark.asyncio
async def test_a_block_with_no_message_is_refused(tool):
    """`message` is the plain-text fallback (design §5.2 rule 2): without it a
    component that fails to render leaves the user with an empty card."""
    env = await call(tool, op="show", component="callout",
                     props={"intent": "info", "title": "t"}, message="  ")
    assert env["ok"] is False and env["error_code"] == "INVALID_ARGUMENT"


@pytest.mark.asyncio
async def test_props_written_as_a_json_string_are_accepted(tool):
    """Models nest an object or stringify it about equally often; the string
    form is not an error about the component."""
    args = mod.ShowResultSchema(
        op="show", component="callout",
        props='{"intent": "info", "title": "t"}', message="m")
    assert args.props == {"intent": "info", "title": "t"}


@pytest.mark.asyncio
async def test_a_block_too_large_to_survive_the_trip_is_refused(tool):
    """Over the spill threshold the whole tool result is replaced by a
    `<persisted-tool-result …>` handle before the frontend sees it
    (graph.py `_apply_l0_to_tool_messages`), so the block renders as nothing."""
    rows = [[f"scan-{i}", i] for i in range(4000)]
    env = await call(tool, op="show", component="table",
                     props={"columns": ["scan", "count"], "rows": rows},
                     message="everything")
    assert env["ok"] is False and env["error_code"] == "UI_BLOCK_TOO_LARGE"


@pytest.mark.asyncio
async def test_an_unknown_op_names_the_ones_there_are(tool):
    env = await call(tool, op="render")
    assert env["ok"] is False and env["error_code"] == "INVALID_ARGUMENT"
    assert "describe" in env["message"] and "show" in env["message"]
    assert "catalog" not in env["message"]


@pytest.mark.asyncio
async def test_catalog_op_is_removed_from_schema_and_rejected(tool):
    op_schema = convert_to_openai_tool(tool)["function"]["parameters"]["properties"]["op"]
    assert op_schema.get("enum") == ["describe", "show"]
    assert "op='catalog'" not in tool.description
    with pytest.raises(ValidationError) as caught:
        await tool.ainvoke({"op": "catalog"})
    receipt = json.loads(exception_to_error(caught.value, "show_result", {"op": "catalog"}))
    assert receipt["ok"] is False
    assert receipt["error_code"] == "INVALID_ARGUMENT"
    assert receipt["field"] == "op"


# ── 两条与 visualize 同形的横向要求 ──────────────────────────────────────────

def test_the_tool_says_everything_to_the_model_in_english() -> None:
    """Same rule as `visualize` (B30): argument descriptions, refusals, the
    tool description and now the catalogue file are all read by the model, and
    Chinese in an English conversation pulls the whole reply off language.
    Comments and docstrings are exempt — the model never sees them."""
    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    docstrings = {
        id(n.body[0].value) for n in ast.walk(tree)
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and n.body and isinstance(n.body[0], ast.Expr)
        and isinstance(n.body[0].value, ast.Constant)
    }
    offenders = [
        f"{mod.__name__}:{n.lineno}  {n.value[:60]}" for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
        and id(n) not in docstrings and CJK.search(n.value)
    ]
    raw = Path(catalogue._CATALOG_PATH).read_text(encoding="utf-8")
    offenders += [f"catalog.json:{i}" for i, line in enumerate(raw.splitlines(), 1)
                  if CJK.search(line)]
    assert offenders == []


@pytest.mark.asyncio
async def test_tool_setup_card_describe_and_validation(tool):
    """tool_setup_card exposes optional tools/modules/context fields and rejects invalid shapes."""
    described = await call(tool, op="describe", component="tool_setup_card")
    assert described["ok"] is True
    assert described["data"]["id"] == "tool_setup_card"
    assert set(described["data"]["fields"]) >= {"tools", "modules", "context"}
    assert set(described["data"]["schema"]["properties"]) == {"tools", "modules", "context"}

    empty_ok = await call(
        tool, op="show", component="tool_setup_card",
        props={}, message="Configure missing analysis tools",
    )
    assert empty_ok["ok"] is True
    assert empty_ok["kind"] == "ui_block"
    assert empty_ok["data"] == {
        "block_version": 1,
        "component": "tool_setup_card",
        "props": {},
    }

    full_props = {
        "tools": ["msfragger", "toppic"],
        "modules": ["bottomup-open"],
        "context": "Required for peptide identification.",
    }
    full_ok = await call(
        tool, op="show", component="tool_setup_card",
        props=full_props, message="Install required analysis tools",
    )
    assert full_ok["ok"] is True
    assert full_ok["kind"] == "ui_block"
    assert full_ok["data"]["props"] == full_props

    for bad_props, expected_path in (
        ({"tools": "msfragger"}, "/tools"),
        ({"tools": [123]}, "/tools/0"),
        ({"modules": "bottomup-open"}, "/modules"),
        ({"context": 42}, "/context"),
    ):
        bad = await call(
            tool, op="show", component="tool_setup_card",
            props=bad_props, message="Invalid setup card",
        )
        assert bad["ok"] is False
        assert bad["error_code"] == "UI_BLOCK_INVALID_PROPS"
        assert expected_path in {e["path"] for e in bad["data"]["errors"]}


def test_showing_a_result_never_interrupts_the_user_in_either_mode(tmp_path):
    """It arranges data already in hand: no network, no workspace file, no run
    state. An approval card for that is pure interruption."""
    for mode in ("auto", "interactive"):
        for op in ("describe", "show"):
            decision = permissions.decide(
                "show_result", {"op": op}, {"approval_mode": mode},
                workspace_root=str(tmp_path))
            assert decision.behavior == "allow", (mode, op, decision)
