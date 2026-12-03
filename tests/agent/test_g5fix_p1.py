"""G5FIX-P1: product receipts and facts that disagreed with the disk or with each other."""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from topdown_agent.agent import bash_rules
from topdown_agent.agent.tools import run_workflow as run_workflow_tool
from topdown_agent.runtime import run_records
from topdown_agent.runtime.run_naming import group_dirname
from topdown_agent.service import stepplan


# ① the receipt points at the file the runner really writes
def test_the_receipt_run_json_is_where_the_runner_writes_it(tmp_path: Path) -> None:
    job_id = "397f0199ea70"
    output_root = tmp_path / "bu" / "261010-045031-3d7855"      # a receipt's `output_dir`
    # the runner: base = output_root / group_dirname(template.id, job_group_id)
    run_records.write_run_manifest(output_root / group_dirname("oneshot-ab12cd34", job_id), {"steps": []})
    pointed = run_workflow_tool._run_json_path(job_id, str(output_root))
    assert pointed is not None and Path(pointed).is_file(), pointed
    nxt = run_workflow_tool._next_pointer(job_id, str(output_root), ws_root=tmp_path)
    assert nxt["read"] == str(Path(pointed).relative_to(tmp_path))
    assert nxt["with"] == "bash" and nxt["step_status"] == ".run/status.json"
    assert not hasattr(run_workflow_tool, "_record_hint")
    assert run_workflow_tool._run_json_path(job_id, "") is None


# ④ a wrong call is described in terms of the call
def test_invalid_arguments_do_not_name_the_internal_schema() -> None:
    from pydantic import ValidationError

    from topdown_agent.agent.tools._shared import describe_invalid_arguments
    from topdown_agent.agent.tools.find_tools import FindToolsSchema

    with pytest.raises(ValidationError) as caught:
        FindToolsSchema(op="invalid", decision="reuse", tool="x")
    text = describe_invalid_arguments("find_tools", caught.value)
    assert text and "FindToolsSchema" not in text and "pydantic" not in text
    assert "`op`" in text and "find_tools" in text
    assert describe_invalid_arguments("find_tools", RuntimeError("x")) is None


# ⑧ the rejection carries the example
def test_a_show_result_rejection_carries_the_valid_example_as_a_corrected_call() -> None:
    from topdown_agent.agent.tools.ui_blocks import _show

    env = json.loads(_show("table", {"columns": [{"key": "a"}], "rows": [{"a": 1}]}, "m"))
    assert env["error_code"] == "UI_BLOCK_INVALID_PROPS" and "show again" in env["next_step"]
    assert env["example"]["component"] == "table" and env["example"]["op"] == "show"
    assert '"columns": ["scan"' in json.dumps(env["example"]["props"]), env["example"]
    assert "retryable" not in env


# ③ a draft naming a tool that cannot run here is not "ready to run"
@pytest.mark.asyncio
async def test_a_draft_with_an_unavailable_tool_is_not_ready_to_run() -> None:
    from tests.agent.test_r1_prod_refusal_and_edit import _call  # noqa: F401
    from topdown_agent.agent.tools import edit_workflow as ew

    pre = {"valid": True, "warnings": [{"code": "TOOL_UNAVAILABLE", "field": "steps.search.tool",
                                        "message": "找不到程序"}]}
    assert ew._unrunnable_tools(pre) == ["steps.search.tool"]
    assert ew._unrunnable_tools({"valid": True, "warnings": []}) == []


# ② the PSM fact says what rows and target_at_q count
def test_psm_fact_names_the_smallest_q_and_what_rows_counts(tmp_path: Path) -> None:
    from tests.service.test_facts import _outputs
    from topdown_agent.service.facts import compute_facts
    from topdown_agent.service.specs import TOOL_SPECS

    head = "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\n"
    (tmp_path / "target_psms.tsv").write_text(head + "".join(
        f"s.{i}\t0\t{0.0204 + i / 1000}\t0.03\tK.PEP{i}.R\tP{i}\n" for i in range(5)))
    conf = {"kind": "psm", "output_type": "percolator_tsv", "pattern": "target_psms.tsv",
            "q_column": "q-value", "protein_column": "proteinIds", "q_threshold": 0.01,
            "decoy": {"by": "none"}, "scope": "fdr_filtered", "method": "percolator"}
    spec = replace(TOOL_SPECS["percolator"], facts={"psm_fdr": conf})
    p = compute_facts(spec, output_files=_outputs("percolator", tmp_path), input_paths=(),
                      params={})["psm_fdr"]
    assert (p["rows"], p["target_at_q"]) == (5, 0)
    assert p["min_q"] == pytest.approx(0.0204)
    assert "未按 q 过滤" in p["basis"] and "target_at_q" in p["basis"]


# ⑤ / ⑥
def test_the_unparseable_reason_is_the_one_the_gate_looks_for(monkeypatch) -> None:
    v = bash_rules.evaluate("rm 'unclosed")
    assert v.decision == "ask" and bash_rules.UNPARSEABLE in v.reason
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    dv = bash_rules.evaluate("echo 'unclosed")
    assert dv.decision == "ask" and bash_rules.UNPARSEABLE in dv.reason


# ⑦ Philosopher is never handed a path it will mangle
def test_peptideprophet_and_report_are_not_handed_a_non_ascii_database(tmp_path: Path) -> None:
    from topdown_agent.service import specs

    folder = tmp_path / "库"
    folder.mkdir()
    fasta = folder / "human_decoy.fasta"
    fasta.write_text(">rev_a\nPEPTIDEK\n>a\nPEPTIDEK\n")
    pep = tmp_path / "x.pepXML"
    pep.write_text("<x/>")
    out = tmp_path / "out"
    out.mkdir()
    plan = specs.TOOL_SPECS["peptideprophet"].build_command({}, (pep, fasta), out)
    runs = [s for s in plan.steps if isinstance(s, stepplan.Run)]
    assert runs and all(a.isascii() for r in runs for a in r.argv), [r.argv for r in runs]
    links = [s for s in plan.steps if isinstance(s, stepplan.Link)]
    assert any(l.src == str(fasta) for l in links)


# bash guard: a plain function is not a fork bomb; a function that calls one still is
@pytest.mark.parametrize("command", [
    ":(){ :|:& };:", "f(){ f|f& }; f", "a(){ b|b& }; b(){ a|a& }; a",
    "f(){ f | f & }; f",
    "f(){ 'f'|'f'& }; f", 'f(){ "f" & "f"; }; f', "f(){ \\f|\\f& }; f",
    "f(){ command f|command f& }; f", 'f(){ $0 | $0 & }; f', "f(){ eval 'f|f&'; }; f",
])
def test_fork_bomb_shapes_are_still_denied(command: str) -> None:
    assert bash_rules.evaluate(command).decision == "deny", command


@pytest.mark.parametrize("command", [
    "key(){ awk -F'\\t' '{print $1}' \"$1\" | sort -u; }; key a.tsv > /tmp/a.k",
    "key(){ awk '{print $1}' \"$1\"; }; key a b",
])
def test_a_function_that_only_runs_ordinary_commands_is_allowed(command: str) -> None:
    v = bash_rules.evaluate(command, workspace_root="/tmp")
    assert v.decision != "deny", v.reason


def test_a_function_body_is_still_judged() -> None:
    assert bash_rules.evaluate("key(){ rm -rf x; }; key").decision != "allow"
    # a name the rule table knows is that command, whatever the text defines
    assert bash_rules.evaluate("if false; then rm(){ :; }; fi; rm -rf x").decision != "allow"


@pytest.mark.parametrize("command,decision", [
    ("find . -path '*/.run/facts.json' -print -exec cat {} \\;", "allow"),
    ("find . -name '*.tsv' -exec head -3 {} +", "allow"),
    ("find . -name x -exec rm {} \\;", "ask"),
    ("find . -name x -delete", "ask"),
    ("find . -exec cat {} \\; -delete", "ask"),
    ("find . -exec sh -c 'rm x' \\;", "ask"),
    ("find . -fprint /tmp/x", "ask"),
    ("find . -exec cat {}", "ask"),                    # no terminator: not a form we vouch for
    ("find . -exec cat {} \\; -exec rm {} \\;", "ask"),
])
def test_find_exec_of_a_reader_is_a_read_and_anything_else_still_asks(command: str, decision: str) -> None:
    assert bash_rules.evaluate(command).decision == decision, command


@pytest.mark.parametrize("command", [
    "mytool --x; mytool(){ cat a; }",                      # called before it is defined
    "false && mytool(){ cat a; }; mytool --x",             # defined only on a branch
    "{ mytool(){ cat a; }; }; mytool --x",                 # not at the top level
])
def test_only_an_unconditional_earlier_top_level_definition_makes_a_local_function(
        command: str, monkeypatch) -> None:
    assert next(c for c in bash_rules.evaluate(command).commands if c.argv[0] == "mytool").rule_id == "default"
    defined = bash_rules.evaluate("mytool(){ cat a; }; mytool --x")
    assert next(c for c in defined.commands if c.argv[0] == "mytool").rule_id == "local-function"
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    assert bash_rules.evaluate(command).decision == bash_rules.evaluate("unknownprog --x").decision == "ask"


@pytest.mark.parametrize("command,decision", [
    ("find . -exec ./cat {} \\;", "ask"), ("find . -exec /tmp/cat {} \\;", "ask"),
    ("find . -exec file -C {} \\;", "ask"), ("find . -exec file -bC {} \\;", "ask"),
    ("find . -exec file --compile {} \\;", "ask"), ("find . -exec file -b {} \\;", "allow"),
    ("find . -fprintf /x %p", "ask"), ("find . -fprint0 /x", "ask"), ("find . -fls /x", "ask"),
])
def test_find_exec_needs_a_bare_reader_and_no_write_options(command: str, decision: str) -> None:
    assert bash_rules.evaluate(command).decision == decision, command


# the sandbox: a mask over a file that vanished before bwrap got there is planned again, once,
# and only when bwrap itself failed (it reported no started command)
MESSAGE = "bwrap: Can't create file at /x/jobs.db-journal: Read-only file system"


@pytest.mark.parametrize("started,runs", [(False, 2), (True, 1)])
@pytest.mark.asyncio
async def test_a_vanished_mask_target_is_retried_only_when_the_command_never_started(
        monkeypatch, tmp_path, started: bool, runs: int) -> None:
    from topdown_agent.agent.tools import bash_ops

    calls = []

    async def fake_execute(argv, mount_points, *, workspace, timeout_s, outcome=None):
        calls.append(argv)
        bash_ops._close_status(outcome)
        if outcome is not None:
            outcome["started"] = started if len(calls) == 1 else True
        return (MESSAGE + "\n\n[Command failed with exit code 1]") if len(calls) == 1 else "fine"

    monkeypatch.setattr(bash_ops, "_execute", fake_execute)
    await bash_ops.run_sandboxed("echo hi", workspace=str(tmp_path), timeout_s=10)
    assert len(calls) == runs


@pytest.mark.asyncio
async def test_a_command_that_prints_the_bwrap_error_itself_is_not_run_twice(tmp_path) -> None:
    import shutil

    from topdown_agent.agent.tools import bash_ops

    if shutil.which("bwrap") is None:
        pytest.skip("no bwrap")
    command = f'echo x >> count.txt; echo "{MESSAGE}"; exit 1'
    out = await bash_ops.run_sandboxed(command, workspace=str(tmp_path), timeout_s=20)
    if "Operation not permitted" in out or "setting up uid map" in out:
        pytest.skip("bwrap cannot run here")
    assert (tmp_path / "count.txt").read_text().count("x") == 1, out


# ④ through the graph: the model's wrong call is answered without the internal class name
@pytest.mark.asyncio
async def test_a_wrong_call_through_the_graph_does_not_name_the_schema(tmp_path, monkeypatch) -> None:
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from tests.agent.test_permission_gating import _build_graph, _tool_call_response

    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    call = _tool_call_response("find_tools", {"op": "invalid"})
    graph = _build_graph(tmp_path, [call, AIMessage(content="Done.")])
    out = await graph.ainvoke(
        {"messages": [HumanMessage(content="Look up a tool.")]},
        {"configurable": {"thread_id": "t-invalid-find-tools"}},
    )
    env = next(json.loads(m.content) for m in out["messages"] if isinstance(m, ToolMessage))
    assert env["ok"] is False and env["error_code"] == "INVALID_ARGUMENT" and env["field"] == "op"
    assert "FindToolsSchema" not in env["message"] and "`op`" in env["message"], env["message"]


# ③ through the tool: the envelope's own field and hint
from tests.agent.test_r1_prod_refusal_and_edit import _call, adapter  # noqa: E402,F401


@pytest.mark.asyncio
async def test_edit_workflow_envelope_is_not_ready_when_a_tool_is_unavailable(adapter, monkeypatch) -> None:  # noqa: F811
    real = adapter.preview_dag_execution

    async def with_warning(*a, **kw):
        report = await real(*a, **kw)
        report.setdefault("warnings", []).append({
            "code": "TOOL_UNAVAILABLE", "field": "steps.convert.tool", "severity": "warning",
            "message": "找不到程序 /opt/x.exe"})
        return report

    monkeypatch.setattr(adapter, "preview_dag_execution", with_warning)
    env = await _call(adapter, "edit_workflow", ops=[
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"}])
    assert env["data"]["preflight"]["valid"] is True
    assert env["data"]["ready_to_run"] is False
    assert "Not ready to run" in env["message"] and "this turn" not in env["message"]


# ── round 3 ──
@pytest.mark.parametrize("command", [
    "alias g=f; f(){ g & g; }; f",                    # recursion through an alias
    "f(){ ?|?& }; f", "f(){ ./f* | ./f* & }; f",      # a name only the shell can resolve
])
def test_fork_bombs_through_aliases_and_globbed_names_are_denied(command: str) -> None:
    assert bash_rules.evaluate(command).decision == "deny", command


def test_a_test_command_in_a_function_body_is_not_a_dynamic_name() -> None:
    assert bash_rules.evaluate('chk(){ [ -f "$1" ] && cat "$1"; }; chk a').decision != "deny"


@pytest.mark.parametrize("command", [
    "mytool(){ :; }; unset -f mytool; mytool --x", "mytool(){ :; }; unset mytool; mytool --x",
    "mytool(){ :; }; builtin unset -f mytool; mytool --x",
])
def test_an_unset_function_is_no_longer_a_local_function(command: str, monkeypatch) -> None:
    assert next(c for c in bash_rules.evaluate(command).commands if c.argv[0] == "mytool").rule_id == "default"
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    assert bash_rules.evaluate(command).decision == bash_rules.evaluate("unknownprog --x").decision == "ask"


@pytest.mark.parametrize("flag", ["--c", "--co", "--comp", "--compil", "--compile"])
def test_file_compile_in_any_long_prefix_is_not_a_read(flag: str) -> None:
    assert bash_rules.evaluate(f"find . -exec file {flag} {{}} \;").decision == "ask"


def test_the_status_pipe_never_takes_a_descriptor_at_or_below_the_seccomp_one(monkeypatch) -> None:
    from topdown_agent.agent.tools import bash_ops
    from topdown_agent.service import seccomp

    probe_r, probe_w = os.pipe()
    os.close(probe_r)
    os.close(probe_w)
    # pretend the pinned descriptor sits above whatever the kernel hands out next
    monkeypatch.setattr(seccomp, "SECCOMP_FD", probe_w + 5)
    r, w = bash_ops._status_pipe()
    try:
        assert w > seccomp.SECCOMP_FD
    finally:
        os.close(r)
        os.close(w)


@pytest.mark.asyncio
async def test_the_status_write_end_handed_to_bwrap_is_above_the_seccomp_descriptor(monkeypatch, tmp_path) -> None:
    import shutil

    from topdown_agent.agent.tools import bash_ops
    from topdown_agent.service import seccomp

    if shutil.which("bwrap") is None:
        pytest.skip("no bwrap")
    seen = []
    real = bash_ops._with_status_fd
    monkeypatch.setattr(bash_ops, "_with_status_fd", lambda argv, fd: (seen.append(fd), real(argv, fd))[1])
    out = await asyncio.wait_for(
        bash_ops.run_sandboxed("echo hello", workspace=str(tmp_path), timeout_s=20), 40)
    if "Operation not permitted" in out or "setting up uid map" in out:
        pytest.skip("bwrap cannot run here")
    assert "hello" in out and seen and all(fd > seccomp.SECCOMP_FD for fd in seen), (seen, out)
