"""Tests for inspect_autosearch report summary and start_autosearch input error codes."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools, sweep
from topdown_agent.api import sweeps as sweeps_api
from topdown_agent.runtime import plan_run
from topdown_agent.runtime.experimentalist import agent_bridge, budget_estimate
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.workspace.paths import PathContext, RootRef

_DIRECTIVE_MARKERS = ("please", "should", "must", "do not", "re-run", "rerun", "call ", "use ")


async def _seed_report(
    tmp_path: Path,
    *,
    run_id: str,
    state: str,
    results: dict | None,
    comparability_uncertain: bool = False,
):
    js = await make_job_store(tmp_path)
    try:
        await seed_thread(js, "t-summary", tmp_path)
        store = ExperimentalistStore(js)
        out_dir = tmp_path / "autosearch_runs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        if results is not None:
            (out_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")
        await store.insert_run(
            run_id,
            config_json="{}",
            state=state,
            thread_id="t-summary",
            outputs_dir=str(out_dir),
        )
        if comparability_uncertain:
            await store.update_run_flags(run_id, comparability_uncertain=True)
    except Exception:
        await js.close()
        raise
    jm = MagicMock()
    jm._store = js
    adapter = MagicMock(spec=AgentAdapter)
    adapter._jm = jm
    adapter._workspace_root = tmp_path
    return adapter, js


def _tool(adapter: AgentAdapter, name: str):
    return next(t for t in sweep.build_sweep_tools(adapter) if t.name == name)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_decision", "results_payload", "expected"),
    [
        (
            "tuned",
            {
                "stop_reason": "finish_requested",
                "best_metric_values": {"proteoform_pass_count": 78.0},
                "verification": {
                    "validation": "holdout",
                    "decision": "tuned",
                    "baseline_selection": 75.0,
                    "incumbent_selection": 78.0,
                    "baseline_heldout": 93.0,
                    "incumbent_heldout": 100.0,
                    "heldout_paired": {"gained": 11, "lost": 4, "delta": 7, "p_gain": 0.0592},
                    "heldout_resolvable": False,
                    "final_full_pfm": 176.0,
                },
                "final": {"status": "ok", "pfm": 176.0, "split": "full"},
            },
            {
                "decision": "tuned",
                "final_full_pfm": 176.0,
                "heldout": {
                    "baseline": 93.0,
                    "incumbent": 100.0,
                    "paired": {"gained": 11, "lost": 4, "delta": 7, "p_gain": 0.0592},
                    "resolvable": False,
                },
                "comparable_to_full": True,
                "caveat_substrings": [],
            },
        ),
        (
            "default",
            {
                "stop_reason": "cycle_cap_hit",
                "best_metric_values": {"proteoform_pass_count": 62.0},
                "verification": {
                    "validation": "holdout",
                    "decision": "default",
                    "reason": "held-out gain not resolved",
                    "baseline_selection": 55.0,
                    "incumbent_selection": 62.0,
                    "baseline_heldout": 80.0,
                    "incumbent_heldout": 81.0,
                    "heldout_paired": {"gained": 2, "lost": 1, "delta": 1, "p_gain": 0.5},
                    "heldout_resolvable": False,
                    "final_full_pfm": 160.0,
                },
                "final": {"status": "ok", "pfm": 160.0, "split": "full"},
            },
            {
                "decision": "default",
                "final_full_pfm": 160.0,
                "heldout": {
                    "baseline": 80.0,
                    "incumbent": 81.0,
                    "paired": {"gained": 2, "lost": 1, "delta": 1, "p_gain": 0.5},
                    "resolvable": False,
                },
                "comparable_to_full": True,
                "caveat_substrings": [],
            },
        ),
        (
            "unverified",
            {
                "stop_reason": "budget_exhausted",
                "best_metric_values": {"proteoform_pass_count": 65.0},
                "verification": {
                    "validation": "holdout",
                    "decision": "unverified",
                    "reason": "wall-clock budget exhausted during verification",
                    "baseline_selection": 50.0,
                    "incumbent_selection": 65.0,
                    "final_skipped": "verification was incomplete",
                },
                "final": None,
            },
            {
                "decision": "unverified",
                "final_full_pfm": None,
                "heldout": {"baseline": None, "incumbent": None, "paired": None, "resolvable": None},
                "comparable_to_full": False,
                "caveat_substrings": ["wall-clock budget exhausted during verification"],
            },
        ),
        (
            "none",
            {
                "stop_reason": "baseline_failed",
                "verification": {
                    "decision": "none",
                    "reason": "no baseline was measured",
                },
                "final": None,
            },
            {
                "decision": "none",
                "final_full_pfm": None,
                "heldout": {"baseline": None, "incumbent": None, "paired": None, "resolvable": None},
                "comparable_to_full": False,
                "caveat_substrings": ["no baseline was measured"],
            },
        ),
        (
            "error",
            {
                "stop_reason": "baseline_failed",
                "verification": {
                    "decision": "error",
                    "reason": "baseline: topfd failed with exit code 1",
                },
                "final": None,
            },
            {
                "decision": "unverified",
                "final_full_pfm": None,
                "heldout": {"baseline": None, "incumbent": None, "paired": None, "resolvable": None},
                "comparable_to_full": False,
                "caveat_substrings": ["error", "topfd failed with exit code 1"],
            },
        ),
    ],
)
async def test_inspect_report_summary_covers_all_five_decisions(
    tmp_path: Path,
    raw_decision: str,
    results_payload: dict,
    expected: dict,
) -> None:
    state = "COMPLETED" if raw_decision in ("tuned", "default") else "ABORTED"
    adapter, js = await _seed_report(
        tmp_path,
        run_id=f"run-{raw_decision}",
        state=state,
        results=results_payload,
    )
    try:
        env = json.loads(
            await _tool(adapter, "inspect_autosearch").coroutine(
                view="report",
                run_id=f"run-{raw_decision}",
            )
        )
        assert env["ok"] is True
        summary = env["data"]["summary"]
        assert summary["decision"] == expected["decision"]
        assert summary["final_full_pfm"] == expected["final_full_pfm"]
        assert summary["heldout"] == expected["heldout"]
        assert summary["comparable_to_full"] is expected["comparable_to_full"]
        assert "best_metric_values" not in summary
        assert not any(k.endswith("_selection") for k in summary)
        caveats_text = " ".join(summary["caveats"])
        for needle in expected["caveat_substrings"]:
            assert needle in caveats_text
        if not expected["caveat_substrings"]:
            assert summary["caveats"] == []
        low_caveats = caveats_text.lower()
        assert not any(marker in low_caveats for marker in _DIRECTIVE_MARKERS)
    finally:
        await js.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_name", "state", "results_payload", "comparability_uncertain", "comparable", "caveat_needle"),
    [
        ("not_finalized", "RUNNING", None, False, False, "finalized"),
        (
            "default_final_skipped",
            "COMPLETED",
            {
                "stop_reason": "budget_exhausted",
                "verification": {
                    "validation": "holdout",
                    "decision": "default",
                    "reason": "held-out gain not resolved",
                    "final_skipped": "wall-clock budget left too little time for the full-data run",
                },
                "final": None,
            },
            False,
            False,
            "skipped",
        ),
        (
            "final_status_failed",
            "COMPLETED",
            {
                "stop_reason": "cycle_cap_hit",
                "verification": {"validation": "holdout", "decision": "tuned", "final_full_pfm": 99.0},
                "final": {"status": "failed", "pfm": None, "split": "full"},
            },
            False,
            False,
            "failed",
        ),
        (
            "comparability_uncertain",
            "COMPLETED",
            {
                "stop_reason": "cycle_cap_hit",
                "verification": {"validation": "holdout", "decision": "default", "final_full_pfm": 80.0},
                "final": {"status": "ok", "pfm": 80.0, "split": "full"},
            },
            True,
            False,
            "comparability_uncertain",
        ),
        (
            "validation_none",
            "COMPLETED",
            {
                "stop_reason": "cycle_cap_hit",
                "verification": {
                    "validation": "none",
                    "decision": "tuned",
                    "final_full_pfm": 42.0,
                    "reason": "validation=none: selected and reported on all spectra",
                },
                "final": {"status": "ok", "pfm": 42.0, "split": "full"},
            },
            False,
            True,
            "validation=none",
        ),
    ],
)
async def test_inspect_report_summary_edge_cases_are_factual(
    tmp_path: Path,
    case_name: str,
    state: str,
    results_payload: dict | None,
    comparability_uncertain: bool,
    comparable: bool,
    caveat_needle: str,
) -> None:
    adapter, js = await _seed_report(
        tmp_path,
        run_id=f"run-{case_name}",
        state=state,
        results=results_payload,
        comparability_uncertain=comparability_uncertain,
    )
    try:
        env = json.loads(
            await _tool(adapter, "inspect_autosearch").coroutine(
                view="report",
                run_id=f"run-{case_name}",
            )
        )
        summary = env["data"]["summary"]
        assert summary["comparable_to_full"] is comparable
        if not comparable:
            assert summary["final_full_pfm"] is None or case_name == "comparability_uncertain"
        joined = " ".join(summary["caveats"]).lower()
        assert caveat_needle in joined
        assert not any(marker in joined for marker in _DIRECTIVE_MARKERS)
    finally:
        await js.close()


def _make_start_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = SimpleNamespace(list_runs=AsyncMock(return_value=[]), get_run=AsyncMock(return_value={}))
    manager = agent_bridge.SweepManager(store, tmp_path / "jobs.db", tmp_path / "runs")
    monkeypatch.setattr(manager, "_store_args", lambda: [])
    monkeypatch.setattr(agent_bridge, "_spawn_runner", AsyncMock(return_value=123))
    monkeypatch.setattr(agent_bridge, "SweepManager", lambda **kw: manager)
    monkeypatch.setattr(sweep, "compute_launch_refusal", AsyncMock(return_value=None))
    monkeypatch.setattr(plan_run, "pending_sample_lists", AsyncMock(return_value=[]))
    monkeypatch.setattr(budget_estimate, "estimate_first_round", lambda *a, **k: None)
    ctx = PathContext("t", RootRef("ws", tmp_path), {"ws": tmp_path}, None)
    adapter = SimpleNamespace(
        _workspace_root=tmp_path,
        path_context=AsyncMock(return_value=ctx),
        _jm=SimpleNamespace(_store=SimpleNamespace(_db_path=tmp_path / "jobs.db")),
    )
    return next(t for t in sweep.build_sweep_tools(adapter) if t.name == "start_autosearch")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs_factory", "expected_code", "expected_msg_substr"),
    [
        (
            lambda _p: {"mzml_path": "one.raw", "fasta_path": "ok.fasta"},
            "INPUT_NEEDS_CONVERSION",
            "msconvert",
        ),
        (
            lambda _p: {"mzml_path": "one.d", "fasta_path": "ok.fasta"},
            "INPUT_NEEDS_CONVERSION",
            "msconvert",
        ),
        (
            lambda _p: {"mzml_path": "ok.mzML", "fasta_path": "not_fasta.txt"},
            "FASTA_PATH_NOT_FASTA",
            "fasta",
        ),
        (
            lambda _p: {"mzml_path": "ok.mzML", "fasta_path": "bad_content.fasta"},
            "FASTA_PATH_NOT_FASTA",
            "fasta",
        ),
        (
            lambda _p: {"mzml_path": "ok.mzML", "fasta_path": "empty.fa"},
            "FASTA_PATH_NOT_FASTA",
            "fasta",
        ),
    ],
)
async def test_start_autosearch_maps_input_validation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kwargs_factory,
    expected_code: str,
    expected_msg_substr: str,
) -> None:
    (tmp_path / "one.raw").write_bytes(b"raw")
    (tmp_path / "one.d").mkdir()
    (tmp_path / "ok.mzML").write_text("<mzML/>", encoding="utf-8")
    (tmp_path / "ok.fasta").write_text(">sp|P1|ONE\nACDE\n", encoding="utf-8")
    (tmp_path / "not_fasta.txt").write_text(">not_fasta_ext\nACDE\n", encoding="utf-8")
    (tmp_path / "bad_content.fasta").write_text("plain text without header\n", encoding="utf-8")
    (tmp_path / "empty.fa").write_bytes(b"")

    tool = _make_start_tool(tmp_path, monkeypatch)
    result = json.loads(await tool.ainvoke(kwargs_factory(tmp_path), {"configurable": {"thread_id": "t"}}))
    assert result["ok"] is False
    assert result["error_code"] == expected_code
    assert expected_msg_substr in result["message"].lower()


@pytest.mark.asyncio
async def test_config_error_preserves_value_error_and_rest_400(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        RunConfig.from_dict(
            {
                "mode": "joint",
                "mzml_path": "/tmp/sample.raw",
                "fasta_path": "/tmp/db.fasta",
                "budget": {"max_cpu_hours": 1, "max_wall_clock_hours": 1, "max_disk_gb": 1},
            }
        )
    assert getattr(exc_info.value, "error_code", None) == "INPUT_NEEDS_CONVERSION"

    store = SimpleNamespace(list_runs=AsyncMock(return_value=[]), get_run=AsyncMock(return_value={}))
    manager = agent_bridge.SweepManager(store, tmp_path / "jobs.db", tmp_path / "runs")
    monkeypatch.setattr(sweeps_api, "get_sweep_manager", AsyncMock(return_value=manager))
    monkeypatch.setattr(sweeps_api, "resolve_sweep_outputs_root", AsyncMock(return_value=tmp_path / "runs"))

    body = sweeps_api.StartSweepBody(
        mode="joint",
        mzml_path="/tmp/sample.raw",
        fasta_path="/tmp/db.fasta",
        goal_value=10,
    )
    with pytest.raises(HTTPException) as http_exc:
        await sweeps_api.create_sweep(body)
    assert http_exc.value.status_code == 400
    assert "msconvert" in str(http_exc.value.detail).lower()


_ROOT = Path(__file__).resolve().parents[2]
_CARD_PATH = _ROOT / "topdown_agent/skills/autosearch/SKILL.md"
_SWEEP_PATH = _ROOT / "topdown_agent/agent/tools/sweep.py"
_CONFIG_PATH = _ROOT / "topdown_agent/runtime/experimentalist/config.py"
_BRIDGE_PATH = _ROOT / "topdown_agent/runtime/experimentalist/agent_bridge.py"
_WORKFLOW_TOOLS = frozenset({"msconvert"})


def _card_section(text: str, heading: str) -> str:
    marker = f"## {heading}"
    assert marker in text, f"missing section {marker}"
    body = text.split(marker, 1)[1]
    return re.split(r"\n## ", body, maxsplit=1)[0]


def _extract_card_tool_param_mismatches(card_text: str, tools: dict[str, object]) -> list[str]:
    mismatches: list[str] = []
    sec = _card_section(card_text, "调用哪个脚本")
    for line in sec.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or cells[0].startswith("---") or cells[0] == "动作":
            continue
        row_tools = [name for name in re.findall(r"`([a-z][a-z0-9_]*)`", cells[1]) if name in tools]
        if not row_tools:
            continue
        allowed = set().union(*(tools[name].args_schema.model_fields for name in row_tools))
        no_quotes = re.sub(r"'[^']*'|\"[^\"]*\"", "", cells[2])
        params = re.findall(r"\b([a-z][a-z0-9_]*)\s*=", no_quotes)
        for token in re.findall(r"`([a-z][a-z0-9_]*)`", cells[2]):
            if token not in tools and token not in _WORKFLOW_TOOLS:
                params.append(token)
        for param in params:
            if param not in allowed:
                mismatches.append(f"row {row_tools}: {param}")

    body = card_text.split("\n---", 1)[1] if "\n---" in card_text else card_text
    for fn, args_text in re.findall(r"\b([a-z][a-z0-9_]*)\(([^()\n]*)\)", body):
        if fn not in tools:
            continue
        allowed = set(tools[fn].args_schema.model_fields)
        no_quotes = re.sub(r"'[^']*'|\"[^\"]*\"", "", args_text)
        for param in re.findall(r"\b([a-z][a-z0-9_]*)\s*=", no_quotes):
            if param not in allowed:
                mismatches.append(f"call {fn}: {param}")
    return mismatches


def test_autosearch_card_tool_parameters_exist_in_schemas() -> None:
    tools = {t.name: t for t in build_agent_tools(SimpleNamespace(_workspace_root="/tmp"))}
    card_text = _CARD_PATH.read_text(encoding="utf-8")
    assert _extract_card_tool_param_mismatches(card_text, tools) == []

    broken = card_text.replace("`directive`", "`instruction`")
    assert any("instruction" in item for item in _extract_card_tool_param_mismatches(broken, tools))


def test_autosearch_card_keeps_holdout_goal_and_split_disclosure_rules() -> None:
    card_text = _CARD_PATH.read_text(encoding="utf-8")
    goal_lines = [ln for ln in card_text.splitlines() if "goal_value" in ln]
    assert goal_lines and any("holdout" in ln and "选参半区" in ln for ln in goal_lines)

    reading_sec = _card_section(card_text, "结果怎么解读")
    split_lines = [ln for ln in reading_sec.splitlines() if "过滤口径" in ln]
    assert split_lines and any(
        all(tok in ln for tok in ("标明", "selection", "heldout", "full")) for ln in split_lines
    )


def _extract_card_error_rows(card_text: str) -> dict[str, tuple[str, str]]:
    sec = _card_section(card_text, "失败码含义")
    rows: dict[str, tuple[str, str]] = {}
    for line in sec.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and re.fullmatch(r"`[A-Z][A-Z0-9_]+`", cells[0]):
            rows[cells[0].strip("`")] = (cells[1], cells[2])
    return rows


def _string_values(node: ast.AST | None) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.IfExp):
        return _string_values(node.body) | _string_values(node.orelse)
    return set()


def _extract_sweep_error_codes() -> set[str]:
    codes: set[str] = set()
    for node in ast.walk(ast.parse(_SWEEP_PATH.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tool_error":
            arg = next((kw.value for kw in node.keywords if kw.arg == "code"), None)
            codes.update(_string_values(arg or (node.args[0] if node.args else None)))
    for path in (_CONFIG_PATH, _BRIDGE_PATH):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name == "ConfigInputError":
                arg = next((kw.value for kw in node.keywords if kw.arg == "error_code"), None)
                codes.update(_string_values(arg or (node.args[1] if len(node.args) > 1 else None)))
            elif name == "tool_error":
                arg = next((kw.value for kw in node.keywords if kw.arg == "code"), None)
                codes.update(_string_values(arg or (node.args[0] if node.args else None)))
    return codes


def _error_table_diff(card_rows: dict[str, tuple[str, str]], code_codes: set[str]) -> tuple[set[str], set[str]]:
    card_codes = set(card_rows)
    return code_codes - card_codes, card_codes - code_codes


def test_autosearch_card_error_table_and_sweep_codes_match_bidirectionally() -> None:
    card_text = _CARD_PATH.read_text(encoding="utf-8")
    rows = _extract_card_error_rows(card_text)
    code_codes = _extract_sweep_error_codes()
    missing_from_card, extra_in_card = _error_table_diff(rows, code_codes)
    assert missing_from_card == set()
    assert extra_in_card == set()
    assert "finish" in rows["RUN_ALREADY_ENDED"][0]
    assert "finish" not in rows["INVALID_ARGUMENT"][0]

    broken_missing = _error_table_diff({k: v for k, v in rows.items() if k != "BUDGET_TOO_SHORT"}, code_codes)
    assert broken_missing[0] == {"BUDGET_TOO_SHORT"}
    broken_extra = _error_table_diff({**rows, "GHOST_ERROR": ("x", "y")}, code_codes)
    assert broken_extra[1] == {"GHOST_ERROR"}


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["COMPLETED", "ABORTED"])
async def test_control_finish_on_terminal_run_returns_run_already_ended(tmp_path: Path, state: str) -> None:
    adapter, js = await _seed_report(tmp_path, run_id=f"run-fin-{state.lower()}", state=state, results={})
    try:
        env = json.loads(
            await _tool(adapter, "control_autosearch").coroutine(run_id=f"run-fin-{state.lower()}", action="finish")
        )
        assert env["ok"] is False
        assert env["error_code"] == "RUN_ALREADY_ENDED"
    finally:
        await js.close()


def test_autosearch_card_documents_manage_delete_and_full_schema_disclosure() -> None:
    card_text = _CARD_PATH.read_text(encoding="utf-8")
    sec = _card_section(card_text, "调用哪个脚本")
    manage_lines = [ln for ln in sec.splitlines() if "`manage_autosearch`" in ln]
    assert manage_lines
    row = manage_lines[0]
    assert "action='delete'" in row and "软删" in row and "产物保留" in row and "删除会经审批确认" in row
    assert "完整列出 schema 中的全部字段" in card_text


def test_autosearch_card_explains_comparable_to_full_and_not_applicable_cases() -> None:
    card_text = _CARD_PATH.read_text(encoding="utf-8")
    when_sec = _card_section(card_text, "何时使用")
    assert "不适用" in when_sec

    comp_lines = [ln for ln in card_text.splitlines() if "comparable_to_full" in ln and "comparability_uncertain" in ln]
    assert comp_lines and any("全量" in ln for ln in comp_lines)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("replace_p", "expected_substr", "forbidden_substr"),
    [
        (0.35, "0.35", "0.50"),
        (0.50, "0.50", None),
        (None, "low_depth_exploratory", "0.50"),
    ],
)
async def test_low_depth_exploratory_caveat_uses_recorded_replace_p(
    tmp_path: Path,
    replace_p: float | None,
    expected_substr: str,
    forbidden_substr: str | None,
) -> None:
    verification: dict[str, object] = {
        "validation": "none",
        "decision": "tuned",
        "low_depth_exploratory": True,
        "final_full_pfm": 8.0,
    }
    if replace_p is not None:
        verification["replace_p"] = replace_p
    payload = {"stop_reason": "cycle_cap_hit", "verification": verification, "final": {"status": "ok", "pfm": 8.0}}
    adapter, js = await _seed_report(tmp_path, run_id="run-low-p", state="COMPLETED", results=payload)
    try:
        env = json.loads(await _tool(adapter, "inspect_autosearch").coroutine(view="report", run_id="run-low-p"))
        caveats_text = " ".join(env["data"]["summary"]["caveats"])
        assert expected_substr in caveats_text
        if forbidden_substr is not None:
            assert forbidden_substr not in caveats_text
    finally:
        await js.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "expected_field", "expected_format"),
    [
        ({"mzml_path": "one_ms2.msalign", "fasta_path": "ok.fasta"}, "mzml_path", ".mzml"),
        ({"mzml_path": "bad.txt", "fasta_path": "ok.fasta"}, "mzml_path", ".mzml"),
        ({"mode": "toppic", "dataset_path": "ok.mzML", "fasta_path": "ok.fasta"}, "dataset_path", ".msalign"),
    ],
)
async def test_start_autosearch_rejects_non_raw_wrong_suffixes_as_invalid_argument(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: dict[str, str],
    expected_field: str,
    expected_format: str,
) -> None:
    (tmp_path / "one_ms2.msalign").write_text("BEGIN IONS\n", encoding="utf-8")
    (tmp_path / "bad.txt").write_text("x", encoding="utf-8")
    (tmp_path / "ok.mzML").write_text("<mzML/>", encoding="utf-8")
    (tmp_path / "ok.fasta").write_text(">sp|P1|ONE\nACDE\n", encoding="utf-8")

    tool = _make_start_tool(tmp_path, monkeypatch)
    result = json.loads(await tool.ainvoke(args, {"configurable": {"thread_id": "t"}}))
    assert result["ok"] is False
    assert result["error_code"] == "INVALID_ARGUMENT"
    assert result["field"] == expected_field
    combined = f"{result['message']} {result['next_step']}".lower()
    assert expected_field in combined and expected_format in combined


@pytest.mark.asyncio
async def test_start_autosearch_toppic_raw_next_step_explains_conversion_and_mode_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "one.raw").write_bytes(b"raw")
    (tmp_path / "ok.fasta").write_text(">sp|P1|ONE\nACDE\n", encoding="utf-8")
    tool = _make_start_tool(tmp_path, monkeypatch)
    result = json.loads(
        await tool.ainvoke(
            {"mode": "toppic", "dataset_path": "one.raw", "fasta_path": "ok.fasta"},
            {"configurable": {"thread_id": "t"}},
        )
    )
    assert result["ok"] is False
    assert result["error_code"] == "INPUT_NEEDS_CONVERSION"
    assert result["field"] == "dataset_path"
    nxt = result["next_step"].lower()
    assert "msconvert" in nxt and ".mzml" in nxt
    assert "dataset_path" in nxt and ".msalign" in nxt and "mzml_path" in nxt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body_kwargs", "expected_detail"),
    [
        (
            {"mode": "toppic", "dataset_path": "/tmp/sample.raw", "fasta_path": "/tmp/db.fasta"},
            "mode=toppic requires a .msalign dataset",
        ),
        (
            {"mode": "toppic", "dataset_path": "/tmp/sample.mzML", "fasta_path": "/tmp/db.fasta"},
            "mode=toppic requires a .msalign dataset",
        ),
        (
            {"mode": "joint", "mzml_path": "/tmp/sample.raw", "fasta_path": "/tmp/db.fasta"},
            "Spectrum input must be .mzML or .mzXML; convert raw files with the msconvert workflow "
            "to .mzML and confirm its output before starting AutoSearch",
        ),
        (
            {"mode": "joint", "mzml_path": "/tmp/sample.msalign", "fasta_path": "/tmp/db.fasta"},
            "Spectrum input must be .mzML or .mzXML; convert raw files with the msconvert workflow "
            "to .mzML and confirm its output before starting AutoSearch",
        ),
    ],
)
async def test_rest_create_sweep_preserves_exact_validation_detail_and_400(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    body_kwargs: dict[str, str],
    expected_detail: str,
) -> None:
    store = SimpleNamespace(list_runs=AsyncMock(return_value=[]), get_run=AsyncMock(return_value={}))
    manager = agent_bridge.SweepManager(store, tmp_path / "jobs.db", tmp_path / "runs")
    monkeypatch.setattr(sweeps_api, "get_sweep_manager", AsyncMock(return_value=manager))
    monkeypatch.setattr(sweeps_api, "resolve_sweep_outputs_root", AsyncMock(return_value=tmp_path / "runs"))

    body = sweeps_api.StartSweepBody(goal_value=10, **body_kwargs)
    with pytest.raises(HTTPException) as http_exc:
        await sweeps_api.create_sweep(body)
    assert http_exc.value.status_code == 400
    assert http_exc.value.detail == expected_detail


@pytest.mark.asyncio
async def test_inspect_report_summary_present_and_relativized_in_concise_and_detailed(tmp_path: Path) -> None:
    tsv_path = tmp_path / "autosearch_runs" / "run-fmt" / "t1.tsv"
    payload = {
        "stop_reason": "budget_exhausted",
        "verification": {
            "decision": "unverified",
            "reason": f"failed reading {tsv_path}",
        },
        "final": None,
    }
    adapter, js = await _seed_report(tmp_path, run_id="run-fmt", state="ABORTED", results=payload)
    try:
        tool = _tool(adapter, "inspect_autosearch")
        concise = json.loads(await tool.coroutine(view="report", run_id="run-fmt", response_format="concise"))
        detailed = json.loads(await tool.coroutine(view="report", run_id="run-fmt", response_format="detailed"))
        assert "hypotheses_summary" not in concise["data"]
        assert "hypotheses_summary" in detailed["data"]
        assert concise["data"]["summary"] == detailed["data"]["summary"]
        summary = detailed["data"]["summary"]
        assert summary["decision"] == "unverified"
        caveats_text = " ".join(summary["caveats"])
        assert str(tmp_path) not in caveats_text
        assert str(tmp_path.resolve()) not in caveats_text
        assert "autosearch_runs/run-fmt/t1.tsv" in caveats_text
    finally:
        await js.close()
