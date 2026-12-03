"""g6fixX1 (DEC-374 P1/P2): a delivered directory counts as delivered, a failure that a later
execution superseded is not a direct cause, and a registered artifact that differs from the
workspace file is flagged in the completion facts."""
from __future__ import annotations

import hashlib
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from topdown_agent.agent import continuation
from tests.agent.test_continuation_review_a2 import CFG, call, decision, setup_graph, state  # noqa: F401


# -- P1: directory deliverables ----------------------------------------------------------


async def test_a_complete_review_stands_when_a_deliverable_directory_is_filled(setup_graph, tmp_path):
    (tmp_path / "analysis/run-records").mkdir(parents=True)
    (tmp_path / "analysis/run-records/r1.json").write_text("{}")
    graph, model = setup_graph([
        call("write_file", {"file_path": "analysis/result.txt", "text": "done\n"}, "w"),
        AIMessage(content="Wrote the summary."),
    ], decision("complete", remaining=[], next_step="",
                deliverables=["analysis/result.txt", "analysis/run-records/"]))
    result = await graph.ainvoke(state(), CFG)
    assert len(model.calls) == 2, "a filled deliverable directory reopened the task"
    assert "Create and verify" not in json.dumps([str(m.content) for m in result["messages"]])


# -- P2: superseded failures -------------------------------------------------------------

def _bash_turn(*pairs):
    msgs = [HumanMessage(content="Build the bundle.", id="request")]
    for i, (command, ok) in enumerate(pairs):
        msgs.append(AIMessage(content="", tool_calls=[{"name": "bash", "args": {"commands": command}, "id": f"c{i}"}]))
        receipt = "[Command succeeded with exit code 0]" if ok else "[Command failed with exit code 1]"
        msgs.append(ToolMessage(content=receipt, name="bash", tool_call_id=f"c{i}"))
    return msgs


A = "cd pkg && zip -qr ../bundle.zip ."


# -- registered artifact vs workspace file ------------------------------------------------

def _registered(path, content):
    body = {"ok": True, "kind": "artifact", "data": {"artifact_id": "art-1", "title": "R", "version": 1,
                                                      "sha256": hashlib.sha256(content).hexdigest()}}
    return [HumanMessage(content="r", id="request"),
            AIMessage(content="", tool_calls=[{"name": "create_artifact", "args": {"path": path, "title": "R"}, "id": "c0"}]),
            ToolMessage(content=json.dumps(body), name="create_artifact", tool_call_id="c0")]


# -- rvX13 round 1 -----------------------------------------------------------------------


# -- rvX13 round 2 -----------------------------------------------------------------------


async def _seed_gap_env(store: object, *, extra_proven: bool = False) -> object:
    from datetime import UTC, datetime, timedelta

    from tests.helpers.state import seed_thread
    from topdown_agent.agent import goal_state
    from topdown_agent.common.timeutil import isoformat_z
    from topdown_agent.repos import goals as goals_repo

    ws = await seed_thread(store, "t-gap")  # type: ignore[arg-type] -- test helper dynamic store
    now_str = isoformat_z(datetime.now(UTC) - timedelta(seconds=30))
    async with store.database.write() as tx:  # type: ignore[attr-defined] -- JobStore database handle
        await goals_repo.create(tx, {
            "goal_id": "g-gap", "thread_id": "t-gap", "objective": "ProMex feature detection",
            "status": goal_state.ACTIVE, "active_since": now_str,
            "ledger_state": "frozen", "ledger_confirmed_by_user": 1,
        })
        await tx.execute("UPDATE goal SET created_at = ? WHERE goal_id = 'g-gap'", (now_str,))
        await goals_repo.add_requirement(tx, {
            "goal_id": "g-gap", "req_id": "R1", "ordinal": 1, "excerpt": "Detect features",
            "source": "objective", "check_kind": "run", "acceptance": "features detected", "added_by": "agent",
        })
        if extra_proven:
            await goals_repo.add_requirement(tx, {
                "goal_id": "g-gap", "req_id": "R0", "ordinal": 0, "excerpt": "Convert raw",
                "source": "objective", "check_kind": "run", "acceptance": "mzML produced", "added_by": "agent",
            })
    return ws


async def test_gap_operator_cancelled_single_run_surfaces_reason_and_distinguishes_agent_cancel(
    tmp_path: object,
) -> None:
    from datetime import UTC, datetime, timedelta
    from pathlib import Path

    from tests.helpers.state import make_job_store
    from topdown_agent.agent import goal_verify
    from topdown_agent.common.timeutil import isoformat_z
    from topdown_agent.repos import goals as goals_repo
    from topdown_agent.runtime import run_table

    assert isinstance(tmp_path, Path)
    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_gap_env(store, extra_proven=True)
        assert isinstance(ws, Path)
        sub = isoformat_z(datetime.now(UTC) - timedelta(seconds=15))
        async with store.database.write() as tx:
            await run_table.insert_run(
                tx, run_id="r-conv", job_group_id="jg-c", thread_id="t-gap", panel="bottom-up",
                kind="workflow", state=run_table.RUNNING, submitted_at=sub, plan={"tool": "msconvert", "params": {}},
            )
            await run_table.apply_transition(tx, "r-conv", run_table.COMPLETED)
            await run_table.insert_run(
                tx, run_id="r-uc", job_group_id="jg-u", thread_id="t-gap", panel="top-down",
                kind="workflow", state=run_table.RUNNING, submitted_at=sub, plan={"tool": "promex", "params": {}},
            )
            await run_table.apply_transition(
                tx, "r-uc", run_table.CANCELLED, reason="Beyond demo time budget", end_reason=run_table.USER_CANCELLED,
            )
            await run_table.insert_run(
                tx, run_id="r-ag", job_group_id="jg-a", thread_id="t-gap", panel="top-down",
                kind="workflow", state=run_table.RUNNING, submitted_at=sub, plan={"tool": "promex", "params": {}},
            )
            await run_table.apply_transition(tx, "r-ag", run_table.CANCELLED, reason="Agent timed out")

        # Agent-cancelled single run still fails gap_attempts_insufficient.
        ag_reqs = [
            {"id": "R0", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-conv"}]},
            {"id": "R1", "outcome": "gap", "evidence": [{"kind": "gap", "attempts": ["run:r-ag"], "why": "Stopped"}]},
        ]
        async with store.database.write() as tx:
            g = await goals_repo.get(tx, "g-gap")
            assert g is not None
            await goals_repo.insert_claim(tx, {
                "claim_id": "c-ag", "goal_id": "g-gap", "segment_run_id": "seg-ag",
                "ledger_version": int(g["ledger_version"]), "evidence_json": json.dumps(ag_reqs),
                "signatures_json": "{}", "note": None,
            }, expect_rev=int(g["rev"]))
        ag_res = await goal_verify.verify_and_apply_pending_claim(store.database, goal_id="g-gap", workspace=ws)
        assert ag_res is not None and ag_res.claim_state == "failed"
        assert "gap_attempts_insufficient" in {f.code for f in ag_res.failures}

        # Operator-cancelled single run satisfies gap attempt and carries cancel reason into closure note.
        uc_reqs = [
            {"id": "R0", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-conv"}]},
            {"id": "R1", "outcome": "gap", "evidence": [{
                "kind": "gap", "attempts": ["run:r-uc (ProMex cancelled by operator)"], "why": "Operator halted",
            }]},
        ]
        async with store.database.write() as tx:
            g2 = await goals_repo.get(tx, "g-gap")
            assert g2 is not None
            await goals_repo.insert_claim(tx, {
                "claim_id": "c-uc", "goal_id": "g-gap", "segment_run_id": "seg-uc",
                "ledger_version": int(g2["ledger_version"]), "evidence_json": json.dumps(uc_reqs),
                "signatures_json": "{}", "note": "Conversion complete, ProMex skipped",
            }, expect_rev=int(g2["rev"]))
        uc_res = await goal_verify.verify_and_apply_pending_claim(store.database, goal_id="g-gap", workspace=ws)
        assert uc_res is not None
        assert (uc_res.claim_state, uc_res.proposed_label) == ("needs_user", "complete_with_gaps")
        assert "Beyond demo time budget" in (uc_res.agent_note or "")
        assert "Conversion complete, ProMex skipped" in (uc_res.agent_note or "")
        async with store.database.read() as conn:
            closed_g = await goals_repo.get(conn, "g-gap")
        assert closed_g is not None and "Beyond demo time budget" in (closed_g["agent_note"] or "")
    finally:
        await store.close()


