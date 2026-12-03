"""Tests for goal completion claim precheck, verification engine, and closure derivation."""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent import goal_state
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import integrity_marks, run_table
from topdown_agent.runtime.models import InputSpec, InputType, NodeFact
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolResult
from topdown_agent.workspace import ledger as ws_ledger

if TYPE_CHECKING:
    from topdown_agent.agent import goal_verify


def _ts(offset_s: float = 0.0) -> str:
    return isoformat_z(datetime.now(UTC) + timedelta(seconds=offset_s))


async def _seed_goal(
    store: JobStore,
    *,
    goal_id: str = "g1",
    thread_id: str = "t1",
    objective: str = "Analyze samples and summarize",
    reqs: list[dict[str, Any]] | None = None,
    confirmed: bool = True,
    created_at: str | None = None,
) -> Path:
    ws = await seed_thread(store, thread_id)
    now_str = created_at or _ts(-30.0)
    reqs = reqs or [{
        "req_id": "R1", "ordinal": 1, "excerpt": "Analyze samples",
        "source": "objective", "check_kind": "artifact", "acceptance": "tsv exists",
    }]
    async with store.database.write() as tx:
        await goals_repo.create(tx, {
            "goal_id": goal_id, "thread_id": thread_id, "objective": objective,
            "status": goal_state.ACTIVE, "active_since": now_str,
            "ledger_state": "frozen", "ledger_confirmed_by_user": 1 if confirmed else 0,
        })
        await tx.execute("UPDATE goal SET created_at = ? WHERE goal_id = ?", (now_str, goal_id))
        for item in reqs:
            await goals_repo.add_requirement(tx, {
                "goal_id": goal_id, "req_id": item["req_id"], "ordinal": item["ordinal"],
                "excerpt": item["excerpt"], "source": item.get("source", "objective"),
                "check_kind": item["check_kind"], "acceptance": item.get("acceptance", "ok"),
                "added_by": item.get("added_by", "agent"),
            })
    return ws


async def _seed_run(
    store: JobStore,
    ws: Path,
    *,
    run_id: str = "run-1",
    thread_id: str = "t1",
    kind: str = "workflow",
    state: str = run_table.COMPLETED,
    submitted_at: str | None = None,
    output_files: tuple[str, ...] = (),
    input_files: tuple[Path, ...] = (),
    error_code: str | None = None,
    tool: str = "topfd",
    params: dict[str, Any] | None = None,
) -> Path:
    out_dir = ws / ".msryzen" / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = submitted_at or _ts(-20.0)
    jg = f"jg-{run_id}" if kind == "workflow" else None
    async with store.database.write() as tx:
        await run_table.insert_run(
            tx, run_id=run_id, job_group_id=jg, thread_id=thread_id,
            panel="top-down" if kind == "workflow" else None,
            kind=kind, state=run_table.RUNNING, submitted_at=sub,
            plan={"tool": tool, "params": params or {}},
        )
        if state in (run_table.COMPLETED, run_table.FAILED, run_table.CANCELLED):
            await run_table.apply_transition(tx, run_id, state, error_code=error_code)
    if kind == "workflow":
        await _seed_workflow_node(store, ws, out_dir, run_id, jg, thread_id, output_files, input_files,
                                  state, tool, params or {}, error_code)
    return out_dir


async def _seed_workflow_node(
    store: JobStore,
    ws: Path,
    out_dir: Path,
    run_id: str,
    jg: str | None,
    thread_id: str,
    output_files: tuple[str, ...],
    input_files: tuple[Path, ...],
    state: str,
    tool: str,
    params: dict[str, Any],
    error_code: str | None,
) -> None:
    root_src = str(input_files[0]) if input_files else str(ws / "in.raw")
    Path(root_src).parent.mkdir(parents=True, exist_ok=True)
    if not Path(root_src).exists():
        Path(root_src).write_bytes(b"raw")
    root_id = f"root-{run_id}"
    node_id = f"node-{run_id}"
    await store.ensure_lineage_root(root_id, root_src, thread_id=thread_id)
    specs = [InputSpec(path=str(p), input_type=InputType.PRIMARY, name=f"in{i}") for i, p in enumerate(input_files)]
    await store.insert_node(NodeFact(
        node_id=node_id, root_id=root_id, parent_node_id=None,
        job_group_id=jg, tool=tool, inputs=specs, params=params, output_dir=str(out_dir),
    ))
    await store.update_node_running(node_id, run_id, started_at=_ts(-19.0))
    status_word = "completed"
    if state == run_table.FAILED:
        status_word = "failed"
    elif state == run_table.CANCELLED:
        status_word = "cancelled"
    await store.finalize_node(node_id, ToolResult(
        tool=tool, run_id=run_id, status=status_word, output_dir=str(out_dir),
        output_files=output_files, params_used=params, exit_code=0 if status_word == "completed" else 1,
        started_at=_ts(-19.0), finished_at=_ts(-10.0), duration_seconds=9.0, error_code=error_code,
    ))


async def _submit_claim(
    store: JobStore,
    ws: Path,
    claim: dict[str, Any],
    *,
    goal_id: str = "g1",
    claim_id: str = "claim-1",
    signatures: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sigs = signatures if signatures is not None else await _claim_sigs(store, goal_id, ws, claim)
    async with store.database.write() as tx:
        g = await goals_repo.get(tx, goal_id)
        assert g is not None
        row = await goals_repo.insert_claim(tx, {
            "claim_id": claim_id, "goal_id": goal_id, "segment_run_id": f"seg-{claim_id}",
            "ledger_version": int(g["ledger_version"]),
            "evidence_json": json.dumps(claim["requirements"]),
            "signatures_json": json.dumps(sigs),
            "note": claim.get("note"),
        }, expect_rev=int(g["rev"]))
        assert row is not None
        return dict(row)


async def _claim_sigs(store: JobStore, goal_id: str, ws: Path, claim: dict[str, Any]) -> dict[str, Any]:
    from topdown_agent.agent import goal_verify

    async with store.database.read() as conn:
        g = await goals_repo.get(conn, goal_id)
        assert g is not None
        pre = await goal_verify.precheck_claim(
            conn, goal_id=goal_id, thread_id=str(g["thread_id"]), workspace=ws, claim=claim,
        )
    return pre.signatures


async def _verify_once(store: JobStore, ws: Path, *, goal_id: str = "g1") -> goal_verify.ClaimVerifyResult:
    from topdown_agent.agent import goal_verify

    res = await goal_verify.verify_and_apply_pending_claim(store.database, goal_id=goal_id, workspace=ws)
    assert res is not None
    return res


def _codes(res: goal_verify.ClaimVerifyResult) -> set[str]:
    return {f.code for f in res.failures}


async def test_goal_claim_precheck_rejects_uncovered_and_limits(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
            {"req_id": "R2", "ordinal": 2, "excerpt": "summarize", "check_kind": "artifact"},
        ])
        await _seed_run(store, ws, run_id="r1")
        f = ws / "res.tsv"
        f.write_text("col\n1\n")
        ws_ledger.record_file_write(ws, "t1", f, "write_file")
        async with store.database.read() as conn:
            pre = await goal_verify.precheck_claim(
                conn, goal_id="g1", thread_id="t1", workspace=ws,
                claim={"requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r1"}]}]},
            )
            too_many = [{"kind": "run", "run_id": "r1"}] * (goal_verify.MAX_EVIDENCE_PER_REQ + 1)
            over_cap = await goal_verify.precheck_claim(
                conn, goal_id="g1", thread_id="t1", workspace=ws,
                claim={"requirements": [
                    {"id": "R1", "outcome": "met", "evidence": too_many},
                    {"id": "R2", "outcome": "met", "evidence": [{"kind": "file", "path": "res.tsv"}]},
                ]},
            )
            valid_pre = await goal_verify.precheck_claim(
                conn, goal_id="g1", thread_id="t1", workspace=ws,
                claim={"requirements": [
                    {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r1"}]},
                    {"id": "R2", "outcome": "met", "evidence": [{"kind": "file", "path": "res.tsv"}]},
                ]},
            )
            pending = await goals_repo.pending_claim(conn, "g1")
        assert not pre.ok and any(e["code"] == "requirement_uncovered" for e in pre.errors)
        assert not over_cap.ok and any(e["code"] == "evidence_limit_exceeded" for e in over_cap.errors)
        assert valid_pre.ok and valid_pre.ledger_version == 0
        assert len(valid_pre.normalized_requirements) == 2
        assert "not prove scientific correctness" in goal_verify.SCOPE_DECLARATION
        assert pending is None
    finally:
        await store.close()


async def test_goal_claim_precheck_and_audit_block_outside_and_symlink_escape(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store)
        outside = tmp_path / "secret.tsv"
        outside.write_text("k\t1\n")
        sym = ws / "leak.tsv"
        sym.symlink_to(outside)
        async with store.database.read() as conn:
            pre_rel = await goal_verify.precheck_claim(
                conn, goal_id="g1", thread_id="t1", workspace=ws,
                claim={"requirements": [{
                    "id": "R1", "outcome": "met", "evidence": [{"kind": "file", "path": "../secret.tsv"}],
                }]},
            )
            pre_sym = await goal_verify.precheck_claim(
                conn, goal_id="g1", thread_id="t1", workspace=ws,
                claim={"requirements": [{
                    "id": "R1", "outcome": "met", "evidence": [{"kind": "file", "path": "leak.tsv"}],
                }]},
            )
        assert not pre_rel.ok and any(e["code"] == "path_outside_workspace" for e in pre_rel.errors)
        assert not pre_sym.ok and any(e["code"] == "path_outside_workspace" for e in pre_sym.errors)
        # Swap a valid file to a symlink escape AFTER claim insertion to verify Step 2 catches it too.
        valid = ws / "swap.tsv"
        valid.write_text("a\n1\n")
        claim = {"requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "file", "path": "swap.tsv"}]}]}
        await _submit_claim(store, ws, claim)
        valid.unlink()
        valid.symlink_to(outside)
        res = await _verify_once(store, ws)
        assert res.claim_state == "failed" and "path_outside_workspace" in _codes(res)
    finally:
        await store.close()


async def test_goal_verify_run_checks_foreign_stale_nonterminal_failed_and_input_changed(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[{"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"}])
        await seed_thread(store, "other-thread", tmp_path / "ws_other")
        await _seed_run(store, tmp_path / "ws_other", run_id="r-foreign", thread_id="other-thread")
        await _seed_run(store, ws, run_id="r-stale", submitted_at=_ts(-120.0))
        await _seed_run(store, ws, run_id="r-running", state=run_table.RUNNING)
        await _seed_run(store, ws, run_id="r-failed", state=run_table.FAILED)
        await _seed_run(store, ws, run_id="r-mod", error_code="INPUT_MODIFIED")
        cases = [
            ("r-missing", "run_unknown"),
            ("r-foreign", "run_foreign"),
            ("r-stale", "stale_goal"),
            ("r-running", "run_not_terminal"),
            ("r-failed", "run_failed"),
            ("r-mod", "input_changed"),
        ]
        for idx, (rid, expected) in enumerate(cases, start=1):
            claim = {"requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": rid}]}]}
            await _submit_claim(store, ws, claim, claim_id=f"c-{idx}", signatures={})
            res = await _verify_once(store, ws)
            assert res.claim_state == "failed" and expected in _codes(res), f"{rid}: {res.failures}"
    finally:
        await store.close()


async def test_goal_verify_detects_toctou_changed_after_claim_and_large_stat_fallback(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store)
        out_dir = await _seed_run(store, ws, run_id="r1")
        tsv = out_dir / "summary.tsv"
        tsv.write_text("id\tval\na\t1\n")
        rel = str(tsv.relative_to(ws))
        claim = {"requirements": [{"id": "R1", "outcome": "met",
                                   "evidence": [{"kind": "file", "path": rel, "produced_by": "run:r1"}]}]}
        await _submit_claim(store, ws, claim, claim_id="c-toctou")
        tsv.write_text("id\tval\na\t999\n")
        res = await _verify_once(store, ws)
        assert res.claim_state == "failed"
        assert "changed_after_claim" in _codes(res)
        assert "changed_after_claim" in res.feedback_text
        # Stat fallback when file exceeds hash_max_bytes
        big_sig = goal_verify.compute_file_signature(tsv, hash_max_bytes=4)
        assert big_sig["kind"] == "stat"
    finally:
        await store.close()


async def test_goal_verify_fail_closed_missing_signature_and_symlink_repoint(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store)
        out_dir = await _seed_run(store, ws, run_id="r1")
        f_a = out_dir / "a.tsv"
        f_b = out_dir / "b.tsv"
        f_a.write_text("col\n1\n")
        f_b.write_text("col\n1\n")
        link = out_dir / "link.tsv"
        link.symlink_to(f_a)
        rel_link = str(link.relative_to(ws))
        claim = {"requirements": [{"id": "R1", "outcome": "met",
                                   "evidence": [{"kind": "file", "path": rel_link, "produced_by": "run:r1"}]}]}
        # 1. Missing signature in signatures_json -> fail-closed with changed_after_claim.
        await _submit_claim(store, ws, claim, claim_id="c-nosig", signatures={})
        res_nosig = await _verify_once(store, ws)
        assert res_nosig.claim_state == "failed" and "changed_after_claim" in _codes(res_nosig)
        # 2. Repoint symlink after claim to another valid workspace file -> changed_after_claim.
        await _submit_claim(store, ws, claim, claim_id="c-symlink")
        link.unlink()
        link.symlink_to(f_b)
        res_sym = await _verify_once(store, ws)
        assert res_sym.claim_state == "failed" and "changed_after_claim" in _codes(res_sym)
    finally:
        await store.close()


async def test_goal_verify_claim_superseded_ignores_bash_and_triggers_on_compute(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[{"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"}])
        await _seed_run(store, ws, run_id="r1", submitted_at=_ts(-20.0))
        claim = {"requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r1"}]}]}
        await _submit_claim(store, ws, claim, claim_id="c-bash")
        await _seed_run(store, ws, run_id="b-after", kind="bash", submitted_at=_ts(10.0))
        res_ok = await _verify_once(store, ws)
        assert res_ok.claim_state == "passed" and res_ok.proposed_label == "complete"
        # New goal + compute run submitted after claim -> superseded
        await _seed_goal(store, goal_id="g2", thread_id="t2")
        ws2 = await seed_thread(store, "t2")
        await _seed_run(store, ws2, run_id="r2-ok", thread_id="t2", submitted_at=_ts(-20.0))
        out2 = await _seed_run(store, ws2, run_id="r2-compute", thread_id="t2", submitted_at=_ts(10.0))
        out_f = out2 / "p.tsv"
        out_f.write_text("x\n1\n")
        claim2 = {"requirements": [{"id": "R1", "outcome": "met",
                                    "evidence": [{"kind": "file", "path": str(out_f.relative_to(ws2))}]}]}
        await _submit_claim(store, ws2, claim2, goal_id="g2", claim_id="c-sup")
        res_sup = await _verify_once(store, ws2, goal_id="g2")
        assert res_sup.claim_state == "superseded" and "claim_superseded" in _codes(res_sup)
    finally:
        await store.close()


async def test_goal_verify_rejects_non_compute_run_kinds_in_run_and_gap(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
        ])
        await _seed_run(store, ws, run_id="b-done", kind="bash", state=run_table.COMPLETED)
        await _seed_run(store, ws, run_id="sub-done", kind="subagent", state=run_table.COMPLETED)
        await _seed_run(store, ws, run_id="wf-done", kind="workflow", state=run_table.COMPLETED)

        for idx, rid in enumerate(("b-done", "sub-done"), start=1):
            claim = {"requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": rid}]}]}
            async with store.database.read() as conn:
                pre = await goal_verify.precheck_claim(conn, goal_id="g1", thread_id="t1", workspace=ws, claim=claim)
            assert not pre.ok and any(e["code"] == "not_compute_run" for e in pre.errors), pre
            await _submit_claim(store, ws, claim, claim_id=f"c-nc-{idx}", signatures={})
            res = await _verify_once(store, ws)
            assert res.claim_state == "failed" and "not_compute_run" in _codes(res), res.failures

        gap_claim = {"requirements": [{
            "id": "R1", "outcome": "gap",
            "evidence": [{"kind": "gap", "attempts": ["run:b-done", "run:wf-done"], "why": "bash tried"}],
        }]}
        async with store.database.read() as conn:
            gap_pre = await goal_verify.precheck_claim(
                conn, goal_id="g1", thread_id="t1", workspace=ws, claim=gap_claim,
            )
        assert not gap_pre.ok and any(e["code"] == "not_compute_run" for e in gap_pre.errors), gap_pre
        await _submit_claim(store, ws, gap_claim, claim_id="c-nc-gap", signatures={})
        res_gap = await _verify_once(store, ws)
        assert res_gap.claim_state == "failed" and "not_compute_run" in _codes(res_gap), res_gap.failures
    finally:
        await store.close()


async def test_goal_verify_bash_spoof_degrades_to_no_provenance_never_complete(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store)
        spoof = ws / "fake.tsv"
        spoof.write_text("col\n1\n")
        ws_ledger.record_file_write(ws, "t1", spoof, "bash")
        claim = {"requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "file", "path": "fake.tsv"}]}]}
        await _submit_claim(store, ws, claim)
        res = await _verify_once(store, ws)
        assert res.requirements[0].status == "needs_user"
        assert "no_provenance" in res.requirements[0].degraded_codes
        assert res.needs_user and res.claim_state == "needs_user"
        async with store.database.read() as conn:
            g = await goals_repo.get(conn, "g1")
        assert g is not None and g["status"] == goal_state.WAITING_USER and g["wait_kind"] == "confirm_closure"
    finally:
        await store.close()


async def test_goal_verify_bash_overwrite_after_platform_write_revokes_provenance(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store)
        spoof = ws / "overwritten.tsv"
        spoof.write_text("col\n1\n")
        ws_ledger.record_write(ws, "t1", spoof, "write_file")
        ws_ledger.record_write(ws, "t1", spoof, "bash")
        claim = {"requirements": [{
            "id": "R1", "outcome": "met", "evidence": [{"kind": "file", "path": "overwritten.tsv"}],
        }]}
        await _submit_claim(store, ws, claim, claim_id="c-bash-ow")
        res = await _verify_once(store, ws)
        assert res.requirements[0].status == "needs_user"
        assert "no_provenance" in res.requirements[0].degraded_codes
        assert res.claim_state == "needs_user"
    finally:
        await store.close()


async def test_goal_verify_total_evidence_limit_64_and_all_judgment_requires_user(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        reqs_spec = [
            {"req_id": f"R{i}", "ordinal": i, "excerpt": f"step {i}", "check_kind": "run"}
            for i in range(1, 10)
        ]
        ws = await _seed_goal(store, goal_id="g64", thread_id="t64",
                              objective=" ".join(f"step {i}" for i in range(1, 10)), reqs=reqs_spec)
        await _seed_run(store, ws, run_id="r64", thread_id="t64")
        # 9 requirements * 8 evidence each = 72 > MAX_EVIDENCE_TOTAL (64), each <= MAX_EVIDENCE_PER_REQ (8)
        big_claim = {"requirements": [
            {"id": f"R{i}", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r64"}] * 8}
            for i in range(1, 10)
        ]}
        async with store.database.read() as conn:
            pre = await goal_verify.precheck_claim(conn, goal_id="g64", thread_id="t64", workspace=ws, claim=big_claim)
        assert not pre.ok and any(e["code"] == "evidence_limit_exceeded" for e in pre.errors), pre
        await _submit_claim(store, ws, big_claim, goal_id="g64", claim_id="c-64", signatures={})
        res64 = await _verify_once(store, ws, goal_id="g64")
        assert res64.claim_state == "failed" and "evidence_limit_exceeded" in _codes(res64)

        # All requirements frozen as check_kind="judgment" never auto-complete.
        ws_j = await _seed_goal(store, goal_id="gj-all", thread_id="tj-all", reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "judgment"},
            {"req_id": "R2", "ordinal": 2, "excerpt": "summarize", "check_kind": "judgment"},
        ])
        await _seed_run(store, ws_j, run_id="rj-all", thread_id="tj-all")
        j_claim = {"requirements": [
            {"id": "R1", "outcome": "met", "evidence": [
                {"kind": "run", "run_id": "rj-all"},
                {"kind": "judgment", "text": "Interpreted run", "refs": ["R1#0"]},
            ]},
            {"id": "R2", "outcome": "met", "evidence": [
                {"kind": "judgment", "text": "Final conclusion", "refs": ["R1#0"]},
            ]},
        ]}
        await _submit_claim(store, ws_j, j_claim, goal_id="gj-all", claim_id="c-jall")
        res_j = await _verify_once(store, ws_j, goal_id="gj-all")
        assert res_j.claim_state == "needs_user" and res_j.proposed_label == "complete" and res_j.needs_user
    finally:
        await store.close()


async def test_verify_and_apply_pending_claim_opens_closed_database(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify
    from topdown_agent.db.connection import Database

    store = await make_job_store(tmp_path)
    fresh_db = Database(store.db_path)
    try:
        ws = await _seed_goal(store, reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
        ])
        await _seed_run(store, ws, run_id="r-open")
        await _submit_claim(store, ws, {
            "requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-open"}]}],
        }, claim_id="c-unopened", signatures={})
        assert not fresh_db.is_open
        res = await goal_verify.verify_and_apply_pending_claim(fresh_db, goal_id="g1", workspace=ws)
        assert res is not None and res.claim_state == "passed"
    finally:
        await fresh_db.close()
        await store.close()


async def test_verify_and_apply_pending_claim_writes_wrapup_and_publishes_once(
    tmp_path: Path, monkeypatch: Any,
) -> None:
    from topdown_agent.runtime import thread_events

    store = await make_job_store(tmp_path)
    published: list[tuple[str, str]] = []
    monkeypatch.setattr(thread_events, "publish", lambda tid, kind: published.append((tid, kind)))
    try:
        ws = await _seed_goal(store, reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
        ])
        await _seed_run(store, ws, run_id="r-wrap")
        await _submit_claim(store, ws, {
            "requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-wrap"}]}],
        }, claim_id="c-wrap", signatures={})
        res = await _verify_once(store, ws)
        assert res.claim_state == "passed"
        assert published == [("t1", "goal")]
        async with store.database.read() as conn:
            row = await goals_repo.get(conn, "g1")
            outbox_rows = list(await (await conn.execute(
                "SELECT notice_id, event FROM wake_outbox WHERE thread_id = 't1' AND delivered_at IS NULL",
            )).fetchall())
        assert row is not None
        ctrl = json.loads(row["controller_json"] or "{}")
        assert "wrapup" not in ctrl
        assert len(outbox_rows) == 1 and outbox_rows[0]["event"] == "goal_closing"
        assert str(outbox_rows[0]["notice_id"]) == "g1-1-goal_closing"
    finally:
        await store.close()


async def test_goal_verify_file_provenance_run_write_and_schema(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, confirmed=True)
        out_dir = await _seed_run(store, ws, run_id="r1")
        good = out_dir / "summary.tsv"
        good.write_text("gene\tfdr\nTP53\t0.01\n")
        rel = str(good.relative_to(ws))
        claim = {"requirements": [{"id": "R1", "outcome": "met", "evidence": [{
            "kind": "file", "path": rel, "produced_by": "run:r1",
            "structure": {"format": "tsv", "min_rows": 1, "columns": ["gene", "fdr"]},
        }]}]}
        await _submit_claim(store, ws, claim, claim_id="c-pass")
        res = await _verify_once(store, ws)
        assert res.requirements[0].status == "proven"
        assert res.claim_state == "passed" and not res.needs_user
        async with store.database.read() as conn:
            g = await goals_repo.get(conn, "g1")
        assert g is not None and g["status"] == goal_state.COMPLETE and g["usage_final_json"]
    finally:
        await store.close()


async def test_goal_verify_file_failures_empty_stale_schema_and_not_from_run(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store)
        await _seed_run(store, ws, run_id="r1")
        other = await _seed_run(store, ws, run_id="r2")
        empty_f = ws / "empty.tsv"
        empty_f.write_bytes(b"")
        ws_ledger.record_file_write(ws, "t1", empty_f, "write_file")
        stale_f = ws / "old.tsv"
        stale_f.write_text("a\n1\n")
        old_ts = (datetime.now(UTC) - timedelta(seconds=120)).timestamp()
        os.utime(stale_f, (old_ts, old_ts))
        bad_schema = other / "bad.tsv"
        bad_schema.write_text("wrong\n1\n")
        for idx, (ev, code) in enumerate([
            ({"kind": "file", "path": "empty.tsv"}, "empty"),
            ({"kind": "file", "path": "old.tsv"}, "stale_goal"),
            ({"kind": "file", "path": str(bad_schema.relative_to(ws)), "produced_by": "run:r2",
              "structure": {"format": "tsv", "min_rows": 2, "columns": ["gene"]}}, "schema_invalid"),
            ({"kind": "file", "path": str(bad_schema.relative_to(ws)), "produced_by": "run:r1"}, "not_from_run"),
        ], start=1):
            await _submit_claim(store, ws, {"requirements": [{"id": "R1", "outcome": "met", "evidence": [ev]}]},
                                claim_id=f"c-f{idx}")
            res = await _verify_once(store, ws)
            assert res.claim_state == "failed" and code in _codes(res), f"expected {code}, got {res.failures}"
    finally:
        await store.close()


async def test_goal_verify_closure_labels_judgment_gap_and_unconfirmed_implied(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        # 1. Judgment claim -> confirm_closure(complete), never auto-complete
        ws1 = await _seed_goal(store, goal_id="gj", thread_id="tj", reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
            {"req_id": "R2", "ordinal": 2, "excerpt": "summarize", "check_kind": "judgment"},
        ])
        await _seed_run(store, ws1, run_id="rj", thread_id="tj")
        await _submit_claim(store, ws1, {"requirements": [
            {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "rj"}]},
            {"id": "R2", "outcome": "met", "evidence": [{"kind": "judgment", "text": "Consistent", "refs": ["R1#0"]}]},
        ]}, goal_id="gj", claim_id="cj")
        res_j = await _verify_once(store, ws1, goal_id="gj")
        assert (res_j.claim_state, res_j.proposed_label, res_j.needs_user) == ("needs_user", "complete", True)
        # 2. All gap -> confirm_closure(impossible); mixed proven+gap -> complete_with_gaps
        ws2 = await _seed_goal(store, goal_id="gi", thread_id="ti", reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
        ])
        in_p = ws2 / "sample.raw"
        in_p.write_bytes(b"data")
        await _seed_run(store, ws2, run_id="ri1", thread_id="ti", state=run_table.FAILED,
                        input_files=(in_p,), params={"tol": 10})
        await _seed_run(store, ws2, run_id="ri2", thread_id="ti", state=run_table.FAILED,
                        input_files=(in_p,), params={"tol": 20})
        await _submit_claim(store, ws2, {"requirements": [{
            "id": "R1", "outcome": "gap",
            "evidence": [{"kind": "gap", "attempts": ["run:ri1", "run:ri2"], "why": "Both failed"}],
        }]}, goal_id="gi", claim_id="ci")
        res_i = await _verify_once(store, ws2, goal_id="gi")
        assert (res_i.claim_state, res_i.proposed_label) == ("needs_user", "impossible")
        # 3. Proven + gap -> complete_with_gaps; unconfirmed implied -> confirm_closure(complete)
        ws3 = await _seed_goal(store, goal_id="gm", thread_id="tm", reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
            {"req_id": "R2", "ordinal": 2, "excerpt": "summarize", "check_kind": "run"},
        ])
        await _seed_run(store, ws3, run_id="rm-ok", thread_id="tm")
        await _seed_run(store, ws3, run_id="rm-f1", thread_id="tm", state=run_table.FAILED, params={"a": 1})
        await _seed_run(store, ws3, run_id="rm-f2", thread_id="tm", state=run_table.FAILED, params={"a": 2})
        await _submit_claim(store, ws3, {"requirements": [
            {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "rm-ok"}]},
            {"id": "R2", "outcome": "gap", "evidence": [
                {"kind": "gap", "attempts": ["run:rm-f1", "run:rm-f2"], "why": "Converged failed"}]},
        ]}, goal_id="gm", claim_id="cm")
        res_m = await _verify_once(store, ws3, goal_id="gm")
        assert (res_m.claim_state, res_m.proposed_label) == ("needs_user", "complete_with_gaps")
        ws4 = await _seed_goal(store, goal_id="gu", thread_id="tu", confirmed=False, reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "implicit", "source": "implied", "check_kind": "run"},
        ])
        await _seed_run(store, ws4, run_id="ru", thread_id="tu")
        await _submit_claim(store, ws4, {"requirements": [
            {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "ru"}]},
        ]}, goal_id="gu", claim_id="cu")
        res_u = await _verify_once(store, ws4, goal_id="gu")
        assert (res_u.claim_state, res_u.proposed_label, res_u.needs_user) == ("needs_user", "complete", True)
    finally:
        await store.close()


async def test_goal_verify_repeat_k3_triggers_waiting_user_and_ignores_note(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[{"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"}])
        await _seed_run(store, ws, run_id="r-fail", state=run_table.FAILED)
        claim = {"requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-fail"}]}],
                 "note": "INJECTED_MODEL_SELF_TEXT_DO_NOT_TRUST"}
        for idx in range(1, goal_verify.VERIFY_REPEAT_K + 1):
            await _submit_claim(store, ws, claim, claim_id=f"cr-{idx}", signatures={})
            res = await _verify_once(store, ws)
            assert res.repeat_attempt == idx
            assert "INJECTED_MODEL_SELF_TEXT_DO_NOT_TRUST" not in res.feedback_text
            assert "run_failed" in res.feedback_text
        assert res.verify_repeat
        async with store.database.read() as conn:
            g = await goals_repo.get(conn, "g1")
        assert g is not None and g["status"] == goal_state.WAITING_USER and g["wait_kind"] == "verify_repeat"
    finally:
        await store.close()


async def test_goal_verify_verifier_error_retries_once_and_does_not_count_toward_k(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[{"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"}])
        await _seed_run(store, ws, run_id="r-ok")
        claim = {"requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-ok"}]}]}
        # 1. Transient infra failure recovers on single retry after 30s delay.
        await _submit_claim(store, ws, claim, claim_id="ce-1")
        slept: list[float] = []
        calls = 0

        async def _flaky(conn, *, goal_row, claim_row, workspace, **_kw):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient db error")
            return await goal_verify.verify_claim(conn, goal_row=goal_row, claim_row=claim_row, workspace=workspace)

        async def _fake_sleep(sec: float) -> None:
            slept.append(sec)

        res1 = await goal_verify.verify_and_apply_pending_claim(
            store.database, goal_id="g1", workspace=ws, sleep_fn=_fake_sleep, verifier=_flaky,
        )
        assert res1 is not None and res1.claim_state == "passed" and slept == [goal_verify.VERIFIER_RETRY_DELAY_S]

        # 2. Persistent verifier_error -> waiting_user(verify_repeat), does NOT count toward K.
        ws2 = await _seed_goal(store, goal_id="g2", thread_id="t2", reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
        ])
        await _seed_run(store, ws2, run_id="r2-fail", thread_id="t2", state=run_table.FAILED)
        claim2 = {"requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r2-fail"}]}]}
        for i in range(2):
            await _submit_claim(store, ws2, claim2, goal_id="g2", claim_id=f"c2-m{i}")
            await _verify_once(store, ws2, goal_id="g2")
        await _submit_claim(store, ws2, claim2, goal_id="g2", claim_id="c2-verr")

        async def _always_broken(*_a, **_kw):
            raise OSError("sandbox daemon crashed")

        res_err = await goal_verify.verify_and_apply_pending_claim(
            store.database, goal_id="g2", workspace=ws2, sleep_fn=_fake_sleep, verifier=_always_broken,
        )
        assert res_err is not None and "verifier_error" in _codes(res_err)
        async with store.database.read() as conn:
            claims_hist = await goals_repo.claims_for_goal(conn, "g2")
        streak, _ = goal_verify.count_consecutive_same_failures(
            claims_hist, [goal_verify.FailureRecord("R1", "run_failed", "failed")],
        )
        assert streak == 3  # 2 previous real fails + 1 current; verifier_error skipped without breaking or counting
    finally:
        await store.close()


async def test_goal_verify_ledger_changed_and_concurrent_user_pause_preserves_paused(
    tmp_path: Path, monkeypatch: Any,
) -> None:
    from topdown_agent.runtime import thread_events

    store = await make_job_store(tmp_path)
    published: list[tuple[str, str]] = []
    monkeypatch.setattr(thread_events, "publish", lambda tid, kind: published.append((tid, kind)))
    try:
        ws = await _seed_goal(store, reqs=[{"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"}])
        await _seed_run(store, ws, run_id="r-ok")
        claim = {"requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-ok"}]}]}
        await _submit_claim(store, ws, claim, claim_id="c-paused")
        # Pause goal concurrently before commit
        async with store.database.write() as tx:
            await goals_repo.save(tx, "g1", 0, {
                "status": goal_state.PAUSED, "cause": "user", "active_since": None,
            })
        res = await _verify_once(store, ws)
        assert res.claim_state == "passed"
        assert ("t1", "goal") in published
        async with store.database.read() as conn:
            g = await goals_repo.get(conn, "g1")
            hist = await goals_repo.claims_for_goal(conn, "g1")
        assert g is not None and g["status"] == goal_state.PAUSED
        assert hist[0]["state"] == "passed"
        # Ledger version mismatch fails verification with ledger_changed
        ws2 = await _seed_goal(store, goal_id="g2", thread_id="t2", reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
        ])
        await _seed_run(store, ws2, run_id="r2-ok", thread_id="t2")
        await _submit_claim(store, ws2, claim, goal_id="g2", claim_id="c-lc")
        async with store.database.write() as tx:
            await goals_repo.save(tx, "g2", 0, {"ledger_version": 1})
        res2 = await _verify_once(store, ws2, goal_id="g2")
        assert res2.claim_state == "failed" and "ledger_changed" in _codes(res2)
        # Missing requirement inserted directly without precheck derives status='missing'
        ws3 = await _seed_goal(store, goal_id="g3", thread_id="t3", reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
        ])
        await _submit_claim(store, ws3, {"requirements": []}, goal_id="g3", claim_id="c-miss", signatures={})
        res3 = await _verify_once(store, ws3, goal_id="g3")
        assert res3.claim_state == "failed" and res3.requirements[0].status == "missing"
    finally:
        await store.close()


async def test_goal_verify_judgment_refs_validation_and_integrity_stale_reasons(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
            {"req_id": "R2", "ordinal": 2, "excerpt": "summarize", "check_kind": "judgment"},
        ])
        out = await _seed_run(store, ws, run_id="r-stale-mark")
        async with store.database.write() as tx:
            await tx.execute(
                "UPDATE nodes SET metadata_json = ? WHERE job_group_id = ?",
                (json.dumps({"invalidated": {"reason": integrity_marks.MODIFIED}}), "jg-r-stale-mark"),
            )
        claim = {"requirements": [
            {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-stale-mark"}]},
            {"id": "R2", "outcome": "met", "evidence": [{"kind": "judgment", "text": "ok", "refs": ["R1#0"]}]},
        ]}
        await _submit_claim(store, ws, claim, claim_id="c-iref", signatures={})
        res = await _verify_once(store, ws)
        assert res.claim_state == "failed"
        assert {"input_changed", "judgment_ref_failed"} <= _codes(res)
        assert out.exists()
    finally:
        await store.close()


@pytest.mark.parametrize(
    "bad_ref",
    [
        "results/summary.tsv",
        "r-ok",
        "artifact:sum-1",
        "run:r-ok",
        "file:out.tsv",
        "ev-1",
        "R1#01",
        "R1#-1",
        " R1#0",
        123,
        "R9#0",
        "R1#1",
        "R2#0",
        "R3#0",
    ],
)
async def test_precheck_rejects_invalid_judgment_refs_and_lists_available_slots(
    tmp_path: Path, bad_ref: Any,
) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
            {"req_id": "R2", "ordinal": 2, "excerpt": "interpret", "check_kind": "judgment"},
            {"req_id": "R3", "ordinal": 3, "excerpt": "summarize", "check_kind": "judgment"},
        ])
        await _seed_run(store, ws, run_id="r-ok")
        claim = {"requirements": [
            {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-ok"}]},
            {"id": "R2", "outcome": "met", "evidence": [{"kind": "judgment", "text": "ok", "refs": ["R1#0"]}]},
            {"id": "R3", "outcome": "met", "evidence": [{"kind": "judgment", "text": "bad", "refs": [bad_ref]}]},
        ]}
        async with store.database.read() as conn:
            pre = await goal_verify.precheck_claim(conn, goal_id="g1", thread_id="t1", workspace=ws, claim=claim)
            pending = await goals_repo.pending_claim(conn, "g1")
        assert not pre.ok and pending is None
        ref_errs = [e for e in pre.errors if e["code"] == "judgment_ref_failed"]
        assert ref_errs and ref_errs[0]["field"] == "refs", pre.errors
        text = f"{ref_errs[0]['message']} {ref_errs[0]['hint']}"
        assert "<req_id>#<idx>" in text and "R1#0" in text
        assert "R2#0" not in ref_errs[0]["hint"]
    finally:
        await store.close()


async def test_precheck_allows_valid_judgment_slot_refs_and_verifies_to_needs_user(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
            {"req_id": "R2", "ordinal": 2, "excerpt": "save", "check_kind": "artifact"},
            {"req_id": "R3", "ordinal": 3, "excerpt": "summarize", "check_kind": "judgment"},
        ])
        out_dir = await _seed_run(store, ws, run_id="r-ok")
        out_file = out_dir / "summary.tsv"
        out_file.write_text("col\n1\n")
        rel = str(out_file.relative_to(ws))
        claim = {"requirements": [
            {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-ok"}]},
            {"id": "R2", "outcome": "met", "evidence": [{"kind": "file", "path": rel, "produced_by": "run:r-ok"}]},
            {"id": "R3", "outcome": "met", "evidence": [
                {"kind": "judgment", "text": "Consistent findings", "refs": ["R1#0", "R2#0"]},
            ]},
        ]}
        async with store.database.read() as conn:
            pre = await goal_verify.precheck_claim(conn, goal_id="g1", thread_id="t1", workspace=ws, claim=claim)
        assert pre.ok, pre.errors
        await _submit_claim(store, ws, claim, claim_id="c-slot-ok", signatures=pre.signatures)
        res = await _verify_once(store, ws)
        assert (res.claim_state, res.proposed_label, res.needs_user) == ("needs_user", "complete", True)
        async with store.database.read() as conn:
            goal_row = await goals_repo.get(conn, "g1")
        assert goal_row is not None
        assert goal_row["status"] == goal_state.WAITING_USER
        assert goal_row["wait_kind"] == "confirm_closure"
    finally:
        await store.close()


@pytest.mark.parametrize("bad_refs", [[], None, "R1#0"])
async def test_precheck_empty_or_string_judgment_refs_include_slots_and_example(
    tmp_path: Path, bad_refs: Any,
) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
            {"req_id": "R2", "ordinal": 2, "excerpt": "interpret", "check_kind": "judgment"},
            {"req_id": "R3", "ordinal": 3, "excerpt": "summarize", "check_kind": "judgment"},
        ])
        await _seed_run(store, ws, run_id="r-ok")
        claim = {"requirements": [
            {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-ok"}]},
            {"id": "R2", "outcome": "met", "evidence": [{"kind": "judgment", "text": "ok", "refs": ["R1#0"]}]},
            {"id": "R3", "outcome": "met", "evidence": [{"kind": "judgment", "text": "bad", "refs": bad_refs}]},
        ]}
        async with store.database.read() as conn:
            pre = await goal_verify.precheck_claim(conn, goal_id="g1", thread_id="t1", workspace=ws, claim=claim)
            pending = await goals_repo.pending_claim(conn, "g1")
        assert not pre.ok and pending is None
        ref_errs = [e for e in pre.errors if e["code"] == "judgment_unreferenced"]
        assert ref_errs and ref_errs[0]["field"] == "refs", pre.errors
        assert "<req_id>#<idx>" in ref_errs[0]["hint"]
        assert "R1#0" in ref_errs[0]["hint"] and "R2#0" not in ref_errs[0]["hint"]
        assert '"refs": ["R1#0"]' in ref_errs[0]["example"]
    finally:
        await store.close()


async def test_precheck_trailing_newline_judgment_ref_fails_with_format_error(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[
            {"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"},
            {"req_id": "R2", "ordinal": 2, "excerpt": "summarize", "check_kind": "judgment"},
        ])
        await _seed_run(store, ws, run_id="r-ok")
        claim = {"requirements": [
            {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-ok"}]},
            {"id": "R2", "outcome": "met", "evidence": [{"kind": "judgment", "text": "bad", "refs": ["R1#0\n"]}]},
        ]}
        async with store.database.read() as conn:
            pre = await goal_verify.precheck_claim(conn, goal_id="g1", thread_id="t1", workspace=ws, claim=claim)
        assert not pre.ok
        ref_errs = [e for e in pre.errors if e["code"] == "judgment_ref_failed"]
        assert ref_errs and "Invalid judgment ref" in ref_errs[0]["message"]
    finally:
        await store.close()


async def test_gap_verify_accepts_annotated_and_object_attempts_and_keeps_distinctness(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws = await _seed_goal(store, reqs=[{"req_id": "R1", "ordinal": 1, "excerpt": "Analyze", "check_kind": "run"}])
        in_p = ws / "raw.mzML"
        in_p.write_bytes(b"mz")
        await _seed_run(store, ws, run_id="ra1", state=run_table.FAILED, input_files=(in_p,), params={"tol": 10})
        await _seed_run(store, ws, run_id="ra2", state=run_table.FAILED, input_files=(in_p,), params={"tol": 20})
        await _seed_run(store, ws, run_id="ra3", state=run_table.FAILED, input_files=(in_p,), params={"tol": 10})
        claim_ok = {"requirements": [{"id": "R1", "outcome": "gap", "evidence": [{"kind": "gap", "why": "Tried both",
            "attempts": ["run:ra1 (first tolerance)", {"run_id": "ra2", "note": "wider tol"}, "Note without run:"],
        }]}]}
        await _submit_claim(store, ws, claim_ok, claim_id="c-gap-ok")
        res_ok = await _verify_once(store, ws)
        assert (res_ok.claim_state, res_ok.proposed_label) == ("needs_user", "impossible")
        async with store.database.write() as tx:
            await tx.execute(
                "UPDATE goal SET status = ?, active_since = ?, wait_kind = NULL, wait_params_json = NULL "
                "WHERE goal_id = 'g1'",
                (goal_state.ACTIVE, _ts(-30.0)),
            )
        claim_dup = {"requirements": [{"id": "R1", "outcome": "gap", "evidence": [{"kind": "gap", "why": "Same params",
            "attempts": ["run:ra1 (try 1)", "run:ra3 (exact retry)"],
        }]}]}
        await _submit_claim(store, ws, claim_dup, claim_id="c-gap-dup", signatures={})
        res_dup = await _verify_once(store, ws)
        assert res_dup.claim_state == "failed" and "gap_attempts_not_distinct" in _codes(res_dup)
    finally:
        await store.close()
