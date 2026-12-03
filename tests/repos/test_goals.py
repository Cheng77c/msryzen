"""Goal storage preserves revisions, ledger entries and claim evidence."""

from __future__ import annotations

import ast
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from topdown_agent.common.timeutil import utcnow
from topdown_agent.db.bootstrap import open_state
from topdown_agent.db.connection import Database, ReadConn


@pytest.fixture
async def database(tmp_path: Path) -> AsyncIterator[Database]:
    async with await open_state(tmp_path) as db:
        yield db


def _goal_values() -> dict[str, str]:
    return {
        "goal_id": "goal", "thread_id": "thread", "objective": "Compare results",
        "status": "active", "active_since": utcnow(),
    }


def _claim_values(claim_id: str = "claim") -> dict[str, str | int]:
    return {
        "claim_id": claim_id, "goal_id": "goal", "segment_run_id": "segment", "ledger_version": 0,
        "evidence_json": '[{"run_id":"job"}]', "signatures_json": '{"artifact":"signature"}',
    }


async def test_goal_cas_increments_rev(database: Database) -> None:
    from topdown_agent.repos import goals

    async with database.write() as tx:
        created = await goals.create(tx, _goal_values())
        assert created["rev"] == 0
        assert (await goals.open_for_thread(tx, "thread"))["goal_id"] == "goal"
        first = await goals.save(tx, "goal", 0, {"turns": 1})
        assert (first["rev"], first["turns"]) == (1, 1)
        assert await goals.save(tx, "goal", 0, {"turns": 99}) is None
        second = await goals.save(tx, "goal", 1, {"tokens": 128})
        assert (second["rev"], second["turns"], second["tokens"]) == (2, 1, 128)
        with pytest.raises(ValueError, match="rev"):
            await goals.save(tx, "goal", 2, {"rev": 0})
    async with database.read() as conn:
        assert (await goals.get(conn, "goal"))["rev"] == 2


@pytest.mark.parametrize("column", ["evidence_json", "signatures_json"])
async def test_goal_claim_frozen(database: Database, column: str) -> None:
    from topdown_agent.repos import goals

    values = _claim_values()
    async with database.write() as tx:
        await goals.create(tx, _goal_values())
        assert await goals.insert_claim(tx, values, expect_rev=0) is not None
        with pytest.raises(sqlite3.IntegrityError, match="goal_claim evidence is frozen"):
            await tx.execute(f"UPDATE goal_claim SET {column} = ? WHERE claim_id = ?", ("[]", "claim"))
        result = await goals.record_claim_result(tx, "claim", 0, state="passed", proposed_label="complete")
        assert result["state"] == "passed"
        assert result["proposed_label"] == "complete"
        assert result["verified_at"] is not None
        assert result["evidence_json"] == values["evidence_json"]
        assert result["signatures_json"] == values["signatures_json"]


async def test_second_pending_claim_rejected(database: Database) -> None:
    from topdown_agent.repos import goals

    async with database.write() as tx:
        await goals.create(tx, _goal_values())
        assert (await goals.insert_claim(tx, _claim_values(), expect_rev=0))["state"] == "pending"
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed: goal_claim.goal_id"):
            await goals.insert_claim(tx, _claim_values("second"), expect_rev=0)
        assert (await goals.pending_claim(tx, "goal"))["claim_id"] == "claim"
        assert await goals.record_claim_result(tx, "claim", 0, state="failed") is not None
        assert (await goals.insert_claim(tx, _claim_values("second"), expect_rev=0))["state"] == "pending"
        assert {row["claim_id"] for row in await goals.claims_for_goal(tx, "goal")} == {"claim", "second"}


async def test_claim_writes_require_current_goal_rev_and_pending_claim(database: Database) -> None:
    from topdown_agent.repos import goals

    async with database.write() as tx:
        await goals.create(tx, _goal_values())
        assert (await goals.save(tx, "goal", 0, {"turns": 1}))["rev"] == 1
        assert await goals.insert_claim(tx, _claim_values(), expect_rev=0) is None
        assert await goals.pending_claim(tx, "goal") is None
        assert await goals.insert_claim(tx, _claim_values(), expect_rev=1) is not None
        assert await goals.record_claim_result(tx, "claim", 0, state="failed") is None
        assert (await goals.pending_claim(tx, "goal"))["verified_at"] is None
        assert await goals.record_claim_result(tx, "claim", 1, state="failed", failures_json='["missing"]') is not None
        assert await goals.record_claim_result(tx, "claim", 1, state="passed") is None
        assert await goals.pending_claim(tx, "goal") is None
        (claim,) = await goals.claims_for_goal(tx, "goal")
        assert (claim["state"], claim["failures_json"]) == ("failed", '["missing"]')


async def test_requirements_are_ordered_and_only_verification_writes_status(database: Database) -> None:
    from topdown_agent.repos import goals

    async with database.write() as tx:
        await goals.create(tx, _goal_values())
        for ordinal in (2, 1):
            inserted = await goals.add_requirement(tx, {
                "goal_id": "goal", "req_id": f"R{ordinal}", "ordinal": ordinal, "excerpt": "Compare results",
                "source": "objective", "check_kind": "artifact", "acceptance": "A report", "added_by": "platform",
            })
            assert inserted["status"] == "open"
        with pytest.raises(ValueError, match="status"):
            await goals.add_requirement(tx, {"goal_id": "goal", "req_id": "R3", "status": "proven"})
        assert (await goals.set_requirement_status(tx, "goal", "R2", "proven", "[]"))["status"] == "proven"
    async with database.read() as conn:
        rows = await goals.requirements(conn, "goal")
    assert [(row["req_id"], row["status"]) for row in rows] == [("R1", "open"), ("R2", "proven")]


async def test_delete_closed_goal_removes_its_claims_and_requirements(database: Database) -> None:
    from topdown_agent.repos import goals

    async with database.write() as tx:
        await goals.create(tx, _goal_values())
        await goals.insert_claim(tx, _claim_values(), expect_rev=0)
        await goals.add_requirement(tx, {
            "goal_id": "goal", "req_id": "R1", "ordinal": 1, "excerpt": "Compare results",
            "source": "objective", "check_kind": "artifact", "acceptance": "A report", "added_by": "platform",
        })
        assert not await goals.delete_closed(tx, "goal", expect_rev=0)
        assert (await goals.save(tx, "goal", 0, {"status": "ended", "active_since": None}))["rev"] == 1
        assert await goals.open_for_thread(tx, "thread") is None
        assert (await goals.latest_for_thread(tx, "thread"))["status"] == "ended"
        assert not await goals.delete_closed(tx, "goal", expect_rev=0)
        assert await goals.pending_claim(tx, "goal") is not None
        assert len(await goals.requirements(tx, "goal")) == 1
        assert await goals.delete_closed(tx, "goal", expect_rev=1)
        assert await goals.get(tx, "goal") is None
        assert await goals.requirements(tx, "goal") == []
        assert await goals.claims_for_goal(tx, "goal") == []


async def test_freeze_append_and_edit_ledger_increment_version_and_void_pending_claim(
    database: Database,
) -> None:
    from topdown_agent.repos import goals

    async with database.write() as tx:
        created = await goals.create(tx, _goal_values())
        assert (created["ledger_state"], created["ledger_version"], created["ledger_confirmed_by_user"]) == (
            "draft", 0, 0,
        )
        items = [
            {
                "goal_id": "goal", "req_id": "R1", "ordinal": 1, "excerpt": "Compare results",
                "source": "objective", "check_kind": "artifact", "acceptance": "Report written",
                "added_by": "agent",
            },
        ]
        frozen = await goals.freeze_ledger(tx, "goal", created["rev"], items, confirmed_by_user=False)
        assert frozen is not None and frozen["ledger_state"] == "frozen"
        assert await goals.freeze_ledger(tx, "goal", frozen["rev"], items) is None

        appended = await goals.append_requirement(
            tx, "goal", frozen["rev"],
            {
                "goal_id": "goal", "req_id": "R2", "ordinal": 2, "excerpt": "Check stats",
                "source": "implied", "check_kind": "judgment", "acceptance": "Stats discussed",
                "reason": "Needed for complete answer", "added_by": "agent",
            },
        )
        assert appended is not None
        after_append, req2 = appended
        assert after_append["ledger_version"] == 1 and req2["req_id"] == "R2"

        await goals.insert_claim(tx, _claim_values("c-pending"), expect_rev=after_append["rev"])
        assert await goals.append_requirement(
            tx, "goal", after_append["rev"],
            {
                "goal_id": "goal", "req_id": "R3", "ordinal": 3, "excerpt": "Extra",
                "source": "implied", "check_kind": "run", "acceptance": "Extra run",
                "reason": "Extra check", "added_by": "agent",
            },
        ) is None

        edited = await goals.edit_ledger(
            tx, "goal", after_append["rev"],
            items=[
                {
                    "req_id": "R1", "excerpt": "Compare results updated",
                    "source": "objective", "check_kind": "run", "acceptance": "Workflow completes",
                },
            ],
            confirmed_by_user=True,
        )
        assert edited is not None
        assert edited["ledger_version"] == 2
        assert edited["ledger_confirmed_by_user"] == 1
        assert await goals.pending_claim(tx, "goal") is None
        (claim_row,) = await goals.claims_for_goal(tx, "goal")
        assert claim_row["state"] == "void" and claim_row["failures_json"] == '["ledger_changed"]'
        assert claim_row["verified_at"] is not None
        active = await goals.active_requirements(tx, "goal")
        assert [(r["req_id"], r["excerpt"]) for r in active] == [("R1", "Compare results updated")]


async def test_run_ro_reads_closed_database_and_blocks_writes(tmp_path: Path) -> None:
    from topdown_agent.repos import goals

    async with await open_state(tmp_path) as db:
        async with db.write() as tx:
            await goals.create(tx, _goal_values())
        db_path = db.db_path

    async def _read_and_check_ro(conn: ReadConn) -> str:
        cur = await conn.execute("SELECT objective FROM goal WHERE goal_id = ?", ("goal",))
        row = await cur.fetchone()
        assert row is not None
        with pytest.raises(sqlite3.OperationalError):
            await conn.execute("UPDATE goal SET objective = 'mutated' WHERE goal_id = ?", ("goal",))
        return str(row["objective"])

    assert await goals.run_ro(db_path, _read_and_check_ro) == "Compare results"


def _func_sql_writes(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        yield from ((node.name, n.value) for n in ast.walk(node)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str))


def test_only_set_requirement_status_writes_goal_requirement_status() -> None:
    import re
    from pathlib import Path

    pkg = Path(__file__).resolve().parents[2] / "topdown_agent"
    status_writers: list[tuple[str, str]] = []
    for path in sorted(pkg.rglob("*.py")):
        for fn_name, text in _func_sql_writes(path):
            if (
                re.search(r"UPDATE\s+goal_requirement\b.*\bSET\b.*\bstatus\s*=", text, re.I | re.S)
                or (re.search(r"INSERT\s+INTO\s+goal_requirement\b", text, re.I) and path.name != "goals.py")
            ):
                status_writers.append((path.relative_to(pkg).as_posix(), fn_name))
    assert status_writers == [("repos/goals.py", "set_requirement_status")]

