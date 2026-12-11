"""G5-AP (DEC-144): guidance for the agent that must change what its NEXT call does.

Every test here follows the advice a message gives and checks the next call succeeds (or, for
the circuit breaker, is let through / stopped), rather than scanning for a phrase."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from tests.agent.test_edit_workflow import TID, _edit, _tab, adapter  # noqa: F401  (fixture)
from tests.helpers.state import seed_thread
from topdown_agent.runtime import sample_manifest as sm

HEAD = (b'<?xml version="1.0"?>\n<mzML><run id="r"><spectrumList count="2">'
        b'<spectrum index="0" id="scan=1"><binary>AAAA</binary></spectrum>\n')
TAIL = b'</spectrumList></run></mzML>\n'


async def _plan(adapter, tab_id: str):
    from topdown_agent.runtime.plan_run import RunRequest, plan_run
    return await plan_run(adapter, RunRequest(thread_id=TID, tab_id=tab_id), submitting=True)


async def _confirmed_list_with_a_cut_file(adapter, tmp_path: Path) -> str:
    for name, data in (("A.mzML", HEAD + TAIL), ("B.mzML", HEAD + TAIL), ("C.mzML", HEAD)):
        (tmp_path / name).write_bytes(data)
    from topdown_agent.path_bounds import path_key
    rec = await sm.propose(
        adapter._jm._store, project_key=path_key(Path(adapter._workspace_root).resolve()),
        name="cohort", rows=[{"sample_key": k, "file": f"{k}.mzML"} for k in "ABC"])
    await sm.decide(adapter._jm._store, rec["manifest_id"], rec["version"], to=sm.CONFIRMED, actor="user")
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "set_samples", "manifest_id": rec["manifest_id"], "version": rec["version"]}])
    assert env["ok"] is True, env
    return env["data"]["tab_id"]


@pytest.mark.asyncio
async def test_t4_a_refused_input_on_a_sample_list_is_cured_by_the_advice_given(adapter, tmp_path) -> None:  # noqa: F811
    tab_id = await _confirmed_list_with_a_cut_file(adapter, tmp_path)
    plan = await _plan(adapter, tab_id)
    with pytest.raises(Exception) as ei:
        plan.raise_for_errors()
    text = str(ei.value)
    assert "INPUT_TRUNCATED" in text and "set_samples" in text and "excluded" in text, text
    # the advice, followed: exclude the sample on the list the tab already uses; no new list
    env = await _edit(adapter, [{"op": "set_samples", "manifest_id": (await _tab(adapter, tab_id))["samples"]["manifest_id"],
                                 "version": 1, "excluded": ["C"]}], tab_id)
    assert env["ok"] is True, env
    again = await _plan(adapter, tab_id)
    again.raise_for_errors()
    assert len(await sm.list_manifests(adapter._jm._store, _pk(adapter))) == 1   # no new list


def _pk(adapter) -> str:
    from topdown_agent.path_bounds import path_key
    return path_key(Path(adapter._workspace_root).resolve())


@pytest.mark.asyncio
async def test_t4_without_a_sample_list_the_message_is_unchanged(adapter, tmp_path) -> None:  # noqa: F811
    from topdown_agent.runtime.plan_run import RunRequest, plan_run
    for name, data in (("A.mzML", HEAD + TAIL), ("C.mzML", HEAD)):
        (tmp_path / name).write_bytes(data)
    plan = await plan_run(adapter, RunRequest(
        steps=[{"step_id": "convert", "tool": "msconvert", "params": {}}], edges=[],
        thread_id=TID, raw_paths=[str(tmp_path / "A.mzML"), str(tmp_path / "C.mzML")]), submitting=True)
    with pytest.raises(Exception) as ei:
        plan.raise_for_errors()
    assert "set_samples" not in str(ei.value) and "去掉上面列出的文件" in str(ei.value)


# ── T7: the breaker counts a retry, not a new attempt ───────────────────────────────────────

from tests.agent.test_batch_invariants import (  # noqa: E402
    _ai, _answered, _graph, _register, _state, _tool, assert_no_orphans)

_SAME_REASON = {"ok": False, "kind": "error", "error_code": "INVALID_ARGUMENT", "retryable": False,
                "message": "ops[0] opens the new tab itself: leave tab_id and new_tab out"}


async def _three_calls(tmp_path, monkeypatch, tid: str, args: list[dict]) -> dict[str, str]:
    _register(monkeypatch, "w_edit", read_only=False)
    turns = [_ai([("w_edit", a, f"c{i + 1}")]) for i, a in enumerate(args)]
    turns.append(AIMessage(content="done"))
    compiled = _graph(tmp_path, monkeypatch, [_tool("w_edit", _SAME_REASON)], turns)
    cfg = {"configurable": {"thread_id": tid}}
    await compiled.ainvoke({**_state("clone the tab"), "request_id": f"req-{tid}"}, cfg)
    snap = await compiled.aget_state(cfg)
    assert_no_orphans(snap.values["messages"], tid)
    return _answered(snap.values["messages"])


@pytest.mark.asyncio
async def test_t7_a_third_call_with_changed_arguments_is_let_through(tmp_path, monkeypatch) -> None:
    """Two different bad inputs drew the same error; the corrected third call is not a retry."""
    got = await _three_calls(tmp_path, monkeypatch, "t7-changed", [
        {"tab_id": "t1", "ops": ["clone_tab"]}, {"new_tab": True, "ops": ["clone_tab"]},
        {"ops": ["clone_tab"]}])
    assert got == {"c1": "INVALID_ARGUMENT", "c2": "INVALID_ARGUMENT", "c3": "INVALID_ARGUMENT"}


@pytest.mark.asyncio
async def test_t7_an_identical_repeat_is_still_stopped(tmp_path, monkeypatch) -> None:
    got = await _three_calls(tmp_path, monkeypatch, "t7-same", [
        {"new_tab": True, "ops": ["clone_tab"]}, {"new_tab": True, "ops": ["clone_tab"]},
        {"ops": ["clone_tab"], "new_tab": True}])          # same arguments, keys in another order
    assert got["c3"] == "ESCALATED", got


@pytest.mark.asyncio
async def test_t7_the_clone_tab_message_names_what_was_passed_and_asks_for_all_of_it(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "add_step", "step_id": "s", "tool": "msconvert"}])
    tid = env["data"]["tab_id"]
    both = await _edit(adapter, [{"op": "clone_tab", "source_tab_id": tid}], tab_id=tid, new_tab=True)
    assert both["ok"] is False and "tab_id and new_tab" in both["message"], both
    # following it (dropping every field it names) makes the next call succeed
    fixed = await _edit(adapter, [{"op": "clone_tab", "source_tab_id": tid}])
    assert fixed["ok"] is True, fixed


# ── T5: which number is "at an error rate" ──────────────────────────────────────────────────

from types import SimpleNamespace  # noqa: E402



async def error_rate_scope_hint(nodes):
    from topdown_agent.agent.tools._shared import error_rate_scope_hint as real
    return await real(nodes)


def _facts_node(tmp_path: Path, name: str, tool: str, facts: dict) -> SimpleNamespace:
    d = tmp_path / name
    (d / ".run").mkdir(parents=True)
    (d / ".run" / "facts.json").write_text(json.dumps({**facts, "facts_status": "ok"}))
    return SimpleNamespace(node_id=name, tool=tool, status="COMPLETED", output_dir=str(d),
                           parent_node_ids=[])


_RAW = {"psm": {"count": 159, "scope": "all_hits"}}
_PERC = {"psm_fdr": {"file": "/w/run/target_psms.tsv", "target_at_q": 40, "q_threshold": 0.01}}
_REPORT = {"psm": {"count": 52, "scope": "fdr_filtered", "fdr": 0.01, "file": "/w/run/psm.tsv"}}


@pytest.mark.asyncio
async def test_t5_a_run_with_no_cut_says_it_stopped_at_the_unfiltered_result(tmp_path) -> None:
    hint = await error_rate_scope_hint([_facts_node(tmp_path, "s", "msfragger-closed", _RAW)])
    assert "unfiltered" in hint and "filtering step" in hint


@pytest.mark.asyncio
async def test_t5_after_the_filtering_step_is_added_the_notice_names_the_filtered_source(tmp_path) -> None:
    """The state change the advice asks for: add the cut, run again, and the note moves from
    'unfiltered' to naming the file the error-rate count is read from."""
    nodes = [_facts_node(tmp_path, "s", "msfragger-closed", _RAW),
             _facts_node(tmp_path, "p", "percolator", _PERC)]
    hint = await error_rate_scope_hint(nodes)
    assert "unfiltered" not in hint and "percolator (target_psms.tsv)" in hint
    assert "name the route" not in hint            # one route: nothing to disambiguate


@pytest.mark.asyncio
async def test_t5_two_routes_are_told_apart(tmp_path) -> None:
    nodes = [_facts_node(tmp_path, "p", "percolator", _PERC),
             _facts_node(tmp_path, "r", "philosopher-report", _REPORT)]
    hint = await error_rate_scope_hint(nodes)
    assert "percolator (target_psms.tsv)" in hint and "philosopher-report (psm.tsv)" in hint
    assert "name the route" in hint


@pytest.mark.asyncio
async def test_t5_silent_where_it_has_nothing_true_to_say(tmp_path) -> None:
    assert await error_rate_scope_hint([_facts_node(tmp_path, "c", "msconvert", {})]) == ""
    evalue = {"proteoforms": {"count": 23, "scope": "evalue_cutoff", "evalue": 0.01}}
    assert await error_rate_scope_hint([_facts_node(tmp_path, "t", "toppic", evalue)]) == ""
    assert await error_rate_scope_hint([SimpleNamespace(node_id="x", tool="t", status="COMPLETED",
                                                        output_dir=str(tmp_path / "none"))]) == ""


# ── T8: datasets in a multi-tab start ─────────────────────────────────────────────────────

from tests.agent.test_run_workflow_multitab import _Submits, _variants  # noqa: E402,F401
from tests.agent.test_run_workflow import CFG as _RCFG, _run, _tool as _rtool  # noqa: E402


@pytest.mark.asyncio
async def test_t8_a_multi_tab_start_says_how_many_files_each_tab_reads_and_that_datasets_is_shared(
        adapter, monkeypatch, tmp_path) -> None:  # noqa: F811
    await seed_thread(adapter._jm._store, _RCFG["configurable"]["thread_id"], tmp_path)
    files = []
    for n in ("one.raw", "two.raw"):
        (tmp_path / n).write_text("x")
        files.append(str(tmp_path / n))
    ids = await _variants(adapter, 2)
    subs = _Submits(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_ids=ids, datasets=files)
    assert env["ok"] is True, env
    msg = env["message"]
    assert all(f"{t} 2" in msg for t in ids), msg                 # the count each tab reads
    assert "applies to every tab alike" in msg, msg
    # and that is what happened: both tabs were handed both files, not a share of them each
    assert [c["raw_paths"] for c in subs.calls] == [files, files]


@pytest.mark.asyncio
async def test_t8_the_advised_way_gives_each_tab_its_own_files(adapter, monkeypatch, tmp_path) -> None:  # noqa: F811
    """Bind the data inside each tab (one sample list, a different exclusion per tab), omit
    datasets: the receipt then shows each tab reading its own share, and no shared-datasets remark."""
    from topdown_agent.path_bounds import path_key
    await seed_thread(adapter._jm._store, _RCFG["configurable"]["thread_id"], tmp_path)
    for n in "AB":
        (tmp_path / f"{n}.mzML").write_bytes(HEAD + TAIL)
    rec = await sm.propose(
        adapter._jm._store, project_key=path_key(Path(adapter._workspace_root).resolve()),
        name="cohort", rows=[{"sample_key": k, "file": f"{k}.mzML"} for k in "AB"])
    await sm.decide(adapter._jm._store, rec["manifest_id"], rec["version"], to=sm.CONFIRMED, actor="user")
    ref = {"manifest_id": rec["manifest_id"], "version": rec["version"]}
    ids = []
    for excl, extra in ((["B"], {}), (["A"], {"new_tab": True})):
        env = json.loads(await _rtool(adapter, "edit_workflow").ainvoke({
            "ops": [{"op": "add_step", "step_id": "convert", "tool": "msconvert"},
                    {"op": "set_samples", **ref, "excluded": excl}], **extra}, _RCFG))
        assert env["ok"] is True, env
        ids.append(env["data"]["tab_id"])
    subs = _Submits(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_ids=ids)
    assert env["ok"] is True, env
    assert all(f"{t} 1" in env["message"] for t in ids), env["message"]
    assert "applies to every tab alike" not in env["message"]
    assert [[Path(x).name for x in c["raw_paths"]] for c in subs.calls] == [[], []]   # nothing shared was passed


@pytest.mark.asyncio
async def test_t8_a_finished_single_run_names_the_other_tabs_that_have_results(  # noqa: F811
        adapter, monkeypatch) -> None:
    from tests.agent.test_run_workflow import _submit_returning, _workflow_ref
    a, b = await _variants(adapter, 2)
    store = adapter._jm._store
    states = {a: "COMPLETED", b: "COMPLETED"}

    async def _latest(*, thread_id, panel, tab_id):
        return {"job_group_id": "g", "state": states[tab_id]} if tab_id in states else None

    async def _get_run(**kw):
        return {"run_id": kw.get("job_group_id") or "g", "thread_id": TID_RW, "state": "COMPLETED"}

    from tests.agent.test_run_workflow import TID as TID_RW
    monkeypatch.setattr(store, "latest_run_for_tab", _latest)
    monkeypatch.setattr(store, "get_run", _get_run)
    _submit_returning(adapter, monkeypatch, _workflow_ref())
    env = await _run(adapter, action="start", tab_id=a, scope="all", wait=True)
    assert env["status"] == "COMPLETED", env
    assert b in env["message"] and "own tab's result table" in env["message"], env["message"]
    assert f"finished run: {a}" not in env["message"]
    # no other tab with a result: no line
    states[b] = "FAILED"
    _submit_returning(adapter, monkeypatch, _workflow_ref())
    env = await _run(adapter, action="start", tab_id=a, scope="all", wait=True)
    assert "Other tab(s)" not in env["message"], env["message"]


# ── T9: fork_step is one step; a full variant is clone_tab ───────────────────────────────────

_CHAIN = [
    {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
    {"op": "add_step", "step_id": "search", "tool": "msfragger-closed"},
    {"op": "add_step", "step_id": "rescore", "tool": "percolator"},
    {"op": "connect", "from": "convert", "to": "search"},
    {"op": "connect", "from": "search", "to": "rescore"},
]


@pytest.mark.asyncio
async def test_t9_forking_a_step_that_has_downstream_says_so_and_clone_tab_does_what_was_wanted(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, _CHAIN)
    tid = env["data"]["tab_id"]
    forked = await _edit(adapter, [{"op": "fork_step", "step_id": "search"}], tid)
    assert forked["ok"] is True, forked
    rec = forked["data"]["applied"][0]
    assert "clone_tab" in rec["note"], rec
    tab = await _tab(adapter, tid)
    fork_id = rec["step_id"]
    assert not [e for e in tab["edges"] if (e.get("from") or e.get("source")) == fork_id]   # nothing downstream
    # the advice, followed: a copy of the tab carries the downstream step too
    full = await _edit(adapter, [{"op": "clone_tab", "source_tab_id": tid}])
    assert full["ok"] is True, full
    clone = await _tab(adapter, full["data"]["tab_id"])
    assert "rescore" in {s["step_id"] for s in clone["steps"]}


@pytest.mark.asyncio
async def test_t9_wiring_a_fork_into_the_downstream_carries_the_pointer(adapter) -> None:  # noqa: F811
    """fork_step + connect in one batch is the attempt at a full variant: the connect's record
    carries the pointer (a plain connect does not), and clone_tab does what was wanted."""
    env = await _edit(adapter, _CHAIN)
    tid = env["data"]["tab_id"]
    got = await _edit(adapter, [{"op": "fork_step", "step_id": "search"},
                                {"op": "connect", "from": "msfragger-closed", "to": "rescore"}], tid)
    assert "clone_tab" in got["data"]["applied"][1]["note"], got["data"]["applied"]
    plain = await _edit(adapter, [{"op": "disconnect", "from": "msfragger-closed", "to": "rescore"},
                                  {"op": "connect", "from": "msfragger-closed", "to": "rescore"}], tid)
    assert "note" not in plain["data"]["applied"][1]
    good = await _edit(adapter, [{"op": "clone_tab", "source_tab_id": tid},
                                 {"op": "set_params", "step_id": "search", "params": {"output_report_topN": 3}}])
    assert good["ok"] is True, good


@pytest.mark.asyncio
async def test_t9_a_single_step_fork_gets_no_remark(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, _CHAIN)
    tid = env["data"]["tab_id"]
    got = await _edit(adapter, [{"op": "fork_step", "step_id": "rescore"}], tid)
    assert got["ok"] is True and "note" not in got["data"]["applied"][0], got


# ── T6: a doubt about the library is a hypothesis; the run goes ahead where the tool allows ─────

async def _closed_search_plan(adapter, tmp_path: Path, fasta_bytes: bytes):
    from topdown_agent.runtime.plan_run import RunRequest, plan_run
    (tmp_path / "s.mzML").write_bytes(HEAD + TAIL)
    (tmp_path / "lib.fasta").write_bytes(fasta_bytes)
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "db", "tool": "philosopher-database"},
        {"op": "add_step", "step_id": "search", "tool": "msfragger-closed"},
        {"op": "connect", "from": "db", "to": "search"},
        {"op": "bind_input", "step_id": "search", "role": "spectra", "source": "workflow.raw"}],
        new_tab=True)
    assert env["ok"] is True, env
    return await plan_run(adapter, RunRequest(
        thread_id=TID, tab_id=env["data"]["tab_id"], raw_paths=[str(tmp_path / "s.mzML")],
        fasta_path=str(tmp_path / "lib.fasta")), submitting=True)


def _blocking(plan) -> list[str]:
    return [e["code"] + ": " + e["message"] for e in plan.errors]


@pytest.mark.asyncio
async def test_t6_a_target_only_library_with_a_decoy_step_is_not_a_prerequisite(adapter, tmp_path) -> None:  # noqa: F811
    """The claim the guidance makes, held against the product: no decoys in the library is not
    an error when the workflow builds them, so the run need not wait for the user."""
    plan = await _closed_search_plan(adapter, tmp_path, b">sp|P1|HUMAN_X\nMKVLAAGIVG\n>sp|P2|HUMAN_Y\nMKTAYIAKQR\n")
    assert not [e for e in _blocking(plan) if "decoy" in e.lower() or "FASTA" in e], _blocking(plan)


@pytest.mark.asyncio
async def test_t6_a_damaged_library_is_still_refused_before_any_run(adapter, tmp_path) -> None:  # noqa: F811
    """The reverse side: the guidance must not turn a library that cannot be read into a run."""
    for broken in (b"", b"not a fasta at all\n", b">only_a_header\n"):
        plan = await _closed_search_plan(adapter, tmp_path, broken)
        assert any("FASTA_INVALID" in e for e in _blocking(plan)), (broken, _blocking(plan))


# ── guard: the guidance carries mechanisms, not task material; the system prompt gained nothing ──

def _task_material() -> set[str]:
    """File stems, data-set ids and thresholds of the frozen list and of the development list,
    plus the species words the tasks are phrased with."""
    import re
    import yaml
    root = Path(__file__).resolve().parents[2] / "scripts/e2e/agent_driver/tasks"
    out = {"人源", "大肠杆菌", "欧文氏菌", "erwinia", "PXD0"}
    for f in ("baseline_frozen.yaml", "g5ap_dev.yaml"):
        for t in yaml.safe_load((root / f).read_text(encoding="utf-8"))["tasks"]:
            for d in t.get("data") or ():
                out.update({Path(d["dest"]).stem, Path(d["dest"]).name})
            out.update(re.findall(r"\d+(?:\.\d+)?\s*(?:%|ppm)", json.dumps(t.get("turns") or t.get("ask") or "", ensure_ascii=False)))
    generic = {"sample", "samples", "annotation", "proteins", "library", "psm.tsv"}   # plain words and a product output name
    return {v for v in out if (len(v) >= 4 or "%" in v or "ppm" in v or v in {"人源"}) and v.lower() not in generic}


def _visible_guidance(adapter) -> list[str]:
    from topdown_agent.agent.tools import _shared, edit_workflow, run_workflow
    from topdown_agent.service import submit_guard
    texts = [_shared._UNFILTERED_NOTE, edit_workflow._FORK_ONE_STEP, submit_guard.SAMPLES_RESUBMIT_NOTE]
    from topdown_agent.service.specs import TOOL_SPECS, build_json_schema
    for name in ("percolator", "philosopher-report"):
        texts.append(json.dumps(build_json_schema(TOOL_SPECS[name].param_defs), ensure_ascii=False))
    texts.append(_rtool(adapter, "run_workflow").description)
    texts.append(_rtool(adapter, "edit_workflow").description)
    return texts


def test_the_added_guidance_carries_no_task_material(adapter) -> None:  # noqa: F811
    material = _task_material()
    assert {"human_lfq", "20 ppm"} <= material            # the vocabulary is really read from the lists
    for text in _visible_guidance(adapter):
        low = text.lower()
        assert [m for m in material if m.lower() in low] == [], text[:120]


def test_the_guard_does_catch_a_planted_task_term(adapter) -> None:  # noqa: F811
    """Rule 17: a poisoned note must be reported."""
    material = _task_material()
    for planted in ("human_lfq", "20 ppm", "人源"):
        low = (_visible_guidance(adapter)[0] + f" see {planted}").lower()
        assert planted.lower() in [m.lower() for m in material if m.lower() in low], planted


def test_none_of_it_was_put_in_the_system_prompt() -> None:
    from topdown_agent.agent.prompts import SYSTEM_PROMPT
    for phrase in ("fork_step copies one step", "unfiltered search result", "applies to every tab alike",
                   "只是假设", "set_samples 的 excluded"):
        assert phrase not in SYSTEM_PROMPT, phrase
