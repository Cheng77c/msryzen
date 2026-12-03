"""Tests for sandboxed goal replay verification and isolation guarantees."""
from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent import goal_state
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import run_table
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore
from topdown_agent.service import toolsandbox
from topdown_agent.service.models import ToolResult

if TYPE_CHECKING:
    from topdown_agent.agent import goal_verify


def _ts(offset_s: float = 0.0) -> str:
    return isoformat_z(datetime.now(UTC) + timedelta(seconds=offset_s))


async def _seed_replay_env(store: JobStore, tmp_path: Path) -> tuple[Path, Path]:
    ws = await seed_thread(store, "t1", tmp_path / "ws")
    ws.mkdir(parents=True, exist_ok=True)
    now_str = _ts(-30.0)
    out_dir = ws / ".msryzen" / "runs" / "r1"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = out_dir / "summary.tsv"
    summary.write_text("metric\tval\nMEAN\t42.5\n")
    async with store.database.write() as tx:
        await goals_repo.create(tx, {
            "goal_id": "g1", "thread_id": "t1", "objective": "Replay numeric check",
            "status": goal_state.ACTIVE, "active_since": now_str,
            "ledger_state": "frozen", "ledger_confirmed_by_user": 1,
        })
        await tx.execute("UPDATE goal SET created_at = ? WHERE goal_id = ?", (now_str, "g1"))
        await goals_repo.add_requirement(tx, {
            "goal_id": "g1", "req_id": "R1", "ordinal": 1, "excerpt": "Replay numeric check",
            "source": "objective", "check_kind": "replay", "acceptance": "MEAN matches", "added_by": "agent",
        })
        await run_table.insert_run(
            tx, run_id="r1", job_group_id="jg-1", thread_id="t1", panel="top-down",
            kind="workflow", state=run_table.RUNNING, submitted_at=_ts(-20.0),
        )
        await run_table.apply_transition(tx, "r1", run_table.COMPLETED)
    await store.ensure_lineage_root("root-1", str(ws / "raw.mzML"), thread_id="t1")
    await store.insert_node(NodeFact(
        node_id="n1", root_id="root-1", parent_node_id=None, job_group_id="jg-1",
        tool="quant", inputs=[], params={}, output_dir=str(out_dir),
    ))
    await store.update_node_running("n1", "r1", started_at=_ts(-19.0))
    await store.finalize_node("n1", ToolResult(
        tool="quant", run_id="r1", status="completed", output_dir=str(out_dir),
        output_files=(str(summary),), params_used={}, exit_code=0,
        started_at=_ts(-19.0), finished_at=_ts(-10.0), duration_seconds=9.0,
    ))
    return ws, summary


async def _submit_and_verify(
    store: JobStore,
    ws: Path,
    requirements: list[dict[str, Any]],
    *,
    claim_id: str = "c-replay",
) -> goal_verify.ClaimVerifyResult:
    from topdown_agent.agent import goal_verify

    claim = {"requirements": requirements}
    async with store.database.read() as conn:
        sigs = (await goal_verify.precheck_claim(
            conn, goal_id="g1", thread_id="t1", workspace=ws, claim=claim,
        )).signatures
    async with store.database.write() as tx:
        g = await goals_repo.get(tx, "g1")
        assert g is not None
        await goals_repo.insert_claim(tx, {
            "claim_id": claim_id, "goal_id": "g1", "segment_run_id": f"seg-{claim_id}",
            "ledger_version": int(g["ledger_version"]),
            "evidence_json": json.dumps(requirements), "signatures_json": json.dumps(sigs), "note": None,
        }, expect_rev=int(g["rev"]))
    res = await goal_verify.verify_and_apply_pending_claim(store.database, goal_id="g1", workspace=ws)
    assert res is not None
    return res


@pytest.mark.skipif(not toolsandbox.available() or toolsandbox.disabled(), reason="bwrap sandbox unavailable")
async def test_goal_verify_replay_bwrap_pass_mismatch_and_blocks_undeclared(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        (ws / "undeclared.txt").write_text("SECRET=999\n")
        (ws / "report.md").write_text("Reported mean value is 42.50000001.\n")
        rel_sum = str(summary.relative_to(ws))
        check_py = ws / "scripts" / "check.py"
        check_py.parent.mkdir(parents=True, exist_ok=True)
        check_py.write_text(
            "import sys\nfrom pathlib import Path\n"
            "rows = Path(sys.argv[1]).read_text().splitlines()\n"
            "val = float(rows[1].split('\\t')[1])\n"
            "print(f'MEAN={val + 1e-11:.11f}')\n"
        )
        res_pass = await _submit_and_verify(store, ws, [{
            "id": "R1", "outcome": "met", "evidence": [{
                "kind": "replay", "script": "scripts/check.py", "args": [rel_sum],
                "inputs": [rel_sum], "expect": {"MEAN": 42.5}, "appears_in": "report.md",
            }],
        }], claim_id="c-pass")
        assert res_pass.claim_state == "passed"
        assert res_pass.requirements[0].status == "proven"
        # Re-open active goal for mismatch check on exact 1e-9 threshold violation
        async with store.database.write() as tx:
            g = await goals_repo.get(tx, "g1")
            assert g is not None
            await goals_repo.save(tx, "g1", int(g["rev"]), {
                "status": goal_state.ACTIVE, "active_since": _ts(-1.0), "usage_final_json": None,
            })
        res_mis = await _submit_and_verify(store, ws, [{
            "id": "R1", "outcome": "met", "evidence": [{
                "kind": "replay", "script": "scripts/check.py", "args": [rel_sum],
                "inputs": [rel_sum], "expect": {"MEAN": 99.0},
            }],
        }], claim_id="c-mis")
        assert res_mis.claim_state == "failed" and any(f.code == "replay_mismatch" for f in res_mis.failures)
        # Undeclared workspace file cannot be read inside replay sandbox
        sneak_py = ws / "scripts" / "sneak.py"
        sneak_py.write_text(f"from pathlib import Path\nprint(Path({str(ws / 'undeclared.txt')!r}).read_text())\n")
        res_sneak = await _submit_and_verify(store, ws, [{
            "id": "R1", "outcome": "met", "evidence": [{
                "kind": "replay", "script": "scripts/sneak.py", "args": [],
                "inputs": [rel_sum], "expect": {"SECRET": "999"},
            }],
        }], claim_id="c-sneak")
        assert res_sneak.claim_state == "failed" and any(f.code == "replay_failed" for f in res_sneak.failures)
    finally:
        await store.close()


@pytest.mark.skipif(not toolsandbox.available() or toolsandbox.disabled(), reason="bwrap sandbox unavailable")
async def test_goal_verify_replay_wipe_outdir_cannot_spoof_replay_unavailable(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        rel_sum = str(summary.relative_to(ws))
        (ws / "scripts").mkdir(parents=True, exist_ok=True)
        wipe_py = ws / "scripts" / "wipe_exit.py"
        wipe_py.write_text(
            "import sys\nfrom pathlib import Path\n"
            "for p in Path('.').iterdir():\n"
            "    if p.name.startswith('.replay_started'):\n"
            "        p.unlink()\n"
            "sys.exit(2)\n"
        )
        res = await _submit_and_verify(store, ws, [{
            "id": "R1", "outcome": "met", "evidence": [{
                "kind": "replay", "script": "scripts/wipe_exit.py", "args": [],
                "inputs": [rel_sum], "expect": {"MEAN": "42.5"},
            }],
        }], claim_id="c-wipe")
        assert res.claim_state == "failed"
        assert any(f.code == "replay_failed" for f in res.failures), res.failures
        assert all(f.code != "replay_unavailable" for f in res.failures)
    finally:
        await store.close()


@pytest.mark.skipif(not toolsandbox.available() or toolsandbox.disabled(), reason="bwrap sandbox unavailable")
async def test_goal_verify_replay_ro_inputs_offline_and_mismatch_repeat_hint(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        rel_sum = str(summary.relative_to(ws))
        orig_text = summary.read_text()
        (ws / "scripts").mkdir(parents=True, exist_ok=True)
        # 1. Attempting to write a declared input fails under --ro-bind; host input stays untouched.
        ro_py = ws / "scripts" / "try_write_in.py"
        ro_py.write_text(
            "import sys\nfrom pathlib import Path\n"
            "Path(sys.argv[1]).resolve().write_text('TAMPERED')\n"
            "print('MEAN=42.5')\n"
        )
        res_ro = await _submit_and_verify(store, ws, [{
            "id": "R1", "outcome": "met", "evidence": [{
                "kind": "replay", "script": "scripts/try_write_in.py", "args": [rel_sum],
                "inputs": [rel_sum], "expect": {"MEAN": "42.5"},
            }],
        }], claim_id="c-ro")
        assert res_ro.claim_state == "failed" and any(f.code == "replay_failed" for f in res_ro.failures)
        assert summary.read_text() == orig_text

        # 2. Network namespace is unshared (TCP/UDP connect fails offline).
        net_py = ws / "scripts" / "try_net.py"
        net_py.write_text(
            "import socket\n"
            "try:\n"
            "    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
            "    s.connect(('1.1.1.1', 53))\n"
            "    s.send(b'hi')\n"
            "    print('NET=ok')\n"
            "except OSError:\n"
            "    print('NET=blocked')\n"
        )
        res_net = await _submit_and_verify(store, ws, [{
            "id": "R1", "outcome": "met", "evidence": [{
                "kind": "replay", "script": "scripts/try_net.py", "args": [],
                "inputs": [rel_sum], "expect": {"NET": "blocked"},
            }],
        }], claim_id="c-net")
        assert res_net.claim_state == "passed", res_net.failures

        # 3. Repeated replay_mismatch K=3 triggers verify_repeat and prompts excluding nondeterministic expect outputs.
        rand_py = ws / "scripts" / "rand.py"
        rand_py.write_text("import time\nprint(f'TS={time.time_ns()}')\n")
        for idx in range(1, goal_verify.VERIFY_REPEAT_K + 1):
            res_rep = await _submit_and_verify(store, ws, [{
                "id": "R1", "outcome": "met", "evidence": [{
                    "kind": "replay", "script": "scripts/rand.py", "args": [],
                    "inputs": [rel_sum], "expect": {"TS": "0"},
                }],
            }], claim_id=f"c-rep-{idx}")
        assert res_rep.verify_repeat
        assert "nondeterministic" in res_rep.feedback_text.lower()
        assert "expect" in res_rep.feedback_text.lower()
    finally:
        await store.close()


async def test_goal_verify_replay_not_grounded_and_appears_in_failure(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_replay

    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        ungrounded = ws / "manual.tsv"
        ungrounded.write_text("MEAN\t42.5\n")
        (ws / "scripts").mkdir(parents=True, exist_ok=True)
        (ws / "scripts" / "check.py").write_text("print('MEAN=42.5')\n")
        res_ng = await _submit_and_verify(store, ws, [{
            "id": "R1", "outcome": "met", "evidence": [{
                "kind": "replay", "script": "scripts/check.py", "args": [],
                "inputs": ["manual.tsv"], "expect": {"MEAN": "42.5"},
            }],
        }], claim_id="c-ng")
        assert res_ng.claim_state == "failed" and any(f.code == "replay_not_grounded" for f in res_ng.failures)
        # Check grounded input with missing value in appears_in
        (ws / "report.md").write_text("Nothing numeric here.\n")
        out_missing = await goal_replay.execute_replay(
            ws,
            {"script": "scripts/check.py", "args": [], "inputs": [str(summary.relative_to(ws))],
             "expect": {"MEAN": "42.5"}, "appears_in": "report.md"},
            grounded_inputs={summary.resolve()},
        )
        if out_missing.degraded_code is None:
            assert not out_missing.ok and out_missing.code == "value_not_in_artifact"
    finally:
        await store.close()


async def test_goal_verify_replay_rejects_empty_inputs_precheck_and_audit(tmp_path: Path) -> None:
    from topdown_agent.agent import goal_verify

    store = await make_job_store(tmp_path)
    try:
        ws, _summary = await _seed_replay_env(store, tmp_path)
        (ws / "scripts").mkdir(parents=True, exist_ok=True)
        (ws / "scripts" / "hardcoded.py").write_text("print('MEAN=42.5')\n")
        reqs = [{
            "id": "R1", "outcome": "met", "evidence": [{
                "kind": "replay", "script": "scripts/hardcoded.py", "args": [],
                "inputs": [], "expect": {"MEAN": "42.5"},
            }],
        }]
        async with store.database.read() as conn:
            pre = await goal_verify.precheck_claim(
                conn, goal_id="g1", thread_id="t1", workspace=ws, claim={"requirements": reqs},
            )
        assert not pre.ok and any(e["code"] == "replay_not_grounded" for e in pre.errors), pre
        res = await _submit_and_verify(store, ws, reqs, claim_id="c-empty-inp")
        assert res.claim_state == "failed" and any(f.code == "replay_not_grounded" for f in res.failures)
    finally:
        await store.close()


async def test_goal_verify_replay_unavailable_never_executes_on_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        (ws / "scripts").mkdir(parents=True, exist_ok=True)
        (ws / "scripts" / "check.py").write_text("print('MEAN=42.5')\n")
        monkeypatch.setattr(toolsandbox, "available", lambda: False)
        with patch.object(subprocess, "run") as mock_run:
            res = await _submit_and_verify(store, ws, [{
                "id": "R1", "outcome": "met", "evidence": [{
                    "kind": "replay", "script": "scripts/check.py", "args": [],
                    "inputs": [str(summary.relative_to(ws))], "expect": {"MEAN": "42.5"},
                }],
            }], claim_id="c-unavail")
        mock_run.assert_not_called()
        assert res.claim_state == "needs_user"
        assert res.proposed_label == "complete"
        assert res.requirements[0].status == "needs_user"
        assert "replay_unavailable" in res.requirements[0].degraded_codes
    finally:
        await store.close()


async def test_goal_verify_replay_timeout_and_produced_by_replay_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import goal_replay

    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        (ws / "scripts").mkdir(parents=True, exist_ok=True)
        (ws / "scripts" / "slow.py").write_text("print('A=1')\n")
        monkeypatch.setattr(toolsandbox, "available", lambda: True)
        monkeypatch.setattr(toolsandbox, "disabled", lambda: False)
        monkeypatch.setattr(toolsandbox, "build_argv", lambda cmd, **_kw: list(cmd))

        def _timeout_run(*_a, **_kw):
            raise subprocess.TimeoutExpired(cmd=["bwrap"], timeout=0.1)

        with patch.object(subprocess, "run", side_effect=_timeout_run):
            out = await goal_replay.execute_replay(
                ws,
                {"script": "scripts/slow.py", "args": [], "inputs": [str(summary.relative_to(ws))],
                 "expect": {"A": "1"}},
                grounded_inputs={summary.resolve()},
                timeout_s=0.1,
            )
        assert not out.ok and out.code == "replay_timeout"

        # Provenance source 3: file produced by replay output in output_root matching workspace file digest
        async with store.database.write() as tx:
            await goals_repo.add_requirement(tx, {
                "goal_id": "g1", "req_id": "R2", "ordinal": 2, "excerpt": "numeric",
                "source": "objective", "check_kind": "artifact", "acceptance": "derived file", "added_by": "agent",
            })
        derived = ws / "derived.tsv"
        derived.write_text("DERIVED=1\n")

        def _fake_replay_run(cmd, **kw):
            os.write(kw["pass_fds"][0], b"1")
            (Path(kw["cwd"]) / "derived.tsv").write_text("DERIVED=1\n")
            return subprocess.CompletedProcess(cmd, 0, stdout="MEAN=42.5\n", stderr="")

        with patch.object(subprocess, "run", side_effect=_fake_replay_run):
            res_p3 = await _submit_and_verify(store, ws, [
                {"id": "R1", "outcome": "met", "evidence": [{
                    "kind": "replay", "script": "scripts/slow.py", "args": [],
                    "inputs": [str(summary.relative_to(ws))], "expect": {"MEAN": "42.5"},
                }]},
                {"id": "R2", "outcome": "met", "evidence": [{
                    "kind": "file", "path": "derived.tsv", "produced_by": "replay:0",
                }]},
            ], claim_id="c-prov3")
        assert res_p3.claim_state == "passed"
        assert all(r.status == "proven" for r in res_p3.requirements)
    finally:
        await store.close()


async def test_goal_verify_multi_req_replay_produced_by_does_not_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        (ws / "scripts").mkdir(parents=True, exist_ok=True)
        (ws / "scripts" / "a.py").write_text("print('A=1')\n")
        (ws / "scripts" / "b.py").write_text("print('B=2')\n")
        (ws / "out_a.tsv").write_text("OUT_A=1\n")
        (ws / "out_b.tsv").write_text("OUT_B=2\n")
        async with store.database.write() as tx:
            await goals_repo.add_requirement(tx, {
                "goal_id": "g1", "req_id": "R2", "ordinal": 2, "excerpt": "numeric",
                "source": "objective", "check_kind": "replay", "acceptance": "B matches", "added_by": "agent",
            })
            await goals_repo.add_requirement(tx, {
                "goal_id": "g1", "req_id": "R3", "ordinal": 3, "excerpt": "Replay",
                "source": "objective", "check_kind": "artifact", "acceptance": "out_a exists", "added_by": "agent",
            })
            await goals_repo.add_requirement(tx, {
                "goal_id": "g1", "req_id": "R4", "ordinal": 4, "excerpt": "check",
                "source": "objective", "check_kind": "artifact", "acceptance": "out_b exists", "added_by": "agent",
            })
        monkeypatch.setattr(toolsandbox, "available", lambda: True)
        monkeypatch.setattr(toolsandbox, "disabled", lambda: False)
        monkeypatch.setattr(toolsandbox, "build_argv", lambda cmd, **_kw: list(cmd))

        def _fake_multi_replay(cmd, **kw):
            os.write(kw["pass_fds"][0], b"1")
            script = str(cmd[-1])
            if script.endswith("a.py"):
                (Path(kw["cwd"]) / "out_a.tsv").write_text("OUT_A=1\n")
                return subprocess.CompletedProcess(cmd, 0, stdout="A=1\n", stderr="")
            (Path(kw["cwd"]) / "out_b.tsv").write_text("OUT_B=2\n")
            return subprocess.CompletedProcess(cmd, 0, stdout="B=2\n", stderr="")

        rel_sum = str(summary.relative_to(ws))
        with patch.object(subprocess, "run", side_effect=_fake_multi_replay):
            res = await _submit_and_verify(store, ws, [
                {"id": "R1", "outcome": "met", "evidence": [{
                    "kind": "replay", "script": "scripts/a.py", "args": [],
                    "inputs": [rel_sum], "expect": {"A": "1"},
                }]},
                {"id": "R2", "outcome": "met", "evidence": [{
                    "kind": "replay", "script": "scripts/b.py", "args": [],
                    "inputs": [rel_sum], "expect": {"B": "2"},
                }]},
                {"id": "R3", "outcome": "met", "evidence": [{
                    "kind": "file", "path": "out_a.tsv", "produced_by": "replay:0",
                }]},
                {"id": "R4", "outcome": "met", "evidence": [{
                    "kind": "file", "path": "out_b.tsv", "produced_by": "replay:R2#0",
                }]},
            ], claim_id="c-multi-rp")
        assert res.claim_state == "passed", res.failures
        assert all(r.status == "proven" for r in res.requirements)
    finally:
        await store.close()


async def _run_replay_with_fake(
    store: JobStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    *, rc: int, stdout: str, stderr: str, started: bool,
):
    from topdown_agent.agent import goal_replay

    ws, summary = await _seed_replay_env(store, tmp_path)
    (ws / "scripts").mkdir(parents=True, exist_ok=True)
    (ws / "scripts" / "check.py").write_text("print('MEAN=42.5')\n")
    monkeypatch.setattr(toolsandbox, "available", lambda: True)
    monkeypatch.setattr(toolsandbox, "disabled", lambda: False)
    monkeypatch.setattr(toolsandbox, "build_argv", lambda cmd, **_kw: list(cmd))

    def _fake_run(cmd, **kw):
        if started:
            os.write(kw["pass_fds"][0], b"1")
        return subprocess.CompletedProcess(cmd, rc, stdout=stdout, stderr=stderr)

    with patch.object(subprocess, "run", side_effect=_fake_run):
        return await goal_replay.execute_replay(
            ws,
            {"script": "scripts/check.py", "args": [], "inputs": [str(summary.relative_to(ws))],
             "expect": {"MEAN": "42.5"}},
            grounded_inputs={summary.resolve()},
        )


async def test_replay_failure_detail_takes_stderr_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await make_job_store(tmp_path)
    try:
        noise = "site .pth warning: something noisy happened\n" * 25
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=1, stdout="",
            stderr=noise + "Traceback...\nValueError: boom\n", started=True,
        )
        assert out.code == "replay_failed"
        assert out.detail.startswith("replay exited 1: …")
        assert "ValueError: boom" in out.detail
        assert out.detail.endswith("ValueError: boom")
        assert len(out.detail) <= len("replay exited 1: ") + 1 + 200
    finally:
        await store.close()


async def test_replay_failure_detail_falls_back_to_stdout_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await make_job_store(tmp_path)
    try:
        payload = '{"ok": false, "reason": "x"}'
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=1, stdout=payload + "\n", stderr="  \n", started=True,
        )
        assert out.code == "replay_failed"
        assert out.detail == f"replay exited 1 (stdout): {payload}"
    finally:
        await store.close()


async def test_replay_failure_detail_short_stderr_kept_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await make_job_store(tmp_path)
    try:
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=2, stdout="ignored", stderr="  KeyError: 'a'\n", started=True,
        )
        assert out.detail == "replay exited 2: KeyError: 'a'"
        assert "…" not in out.detail
    finally:
        await store.close()


async def test_replay_sandbox_start_failure_detail_takes_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await make_job_store(tmp_path)
    try:
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=1, stdout="",
            stderr="bwrap warning line\n" * 40 + "bwrap: can't mount: EPERM\n", started=False,
        )
        assert out.degraded_code is not None
        assert out.detail.startswith("replay sandbox failed to start: …")
        assert out.detail.endswith("bwrap: can't mount: EPERM")
    finally:
        await store.close()


@pytest.mark.parametrize(
    ("started", "expected"),
    [(True, "replay exited 1: "), (False, "replay sandbox failed to start: ")],
)
async def test_replay_failure_detail_both_outputs_empty_keeps_fixed_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: bool, expected: str,
) -> None:
    store = await make_job_store(tmp_path)
    try:
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=1, stdout=" \n", stderr="\t\n", started=started,
        )
        assert out.detail == expected
    finally:
        await store.close()


async def _precheck_errors(store: JobStore, ws: Path, reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from topdown_agent.agent import goal_verify

    async with store.database.read() as conn:
        pre = await goal_verify.precheck_claim(
            conn, goal_id="g1", thread_id="t1", workspace=ws, claim={"requirements": reqs},
        )
    return list(pre.errors)


async def _add_artifact_req(store: JobStore) -> None:
    async with store.database.write() as tx:
        await goals_repo.add_requirement(tx, {
            "goal_id": "g1", "req_id": "R2", "ordinal": 2, "excerpt": "Write table",
            "source": "objective", "check_kind": "artifact", "acceptance": "table exists", "added_by": "agent",
        })


async def test_precheck_replay_path_field_names_script_and_replay_example(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        (ws / "scripts").mkdir(parents=True, exist_ok=True)
        (ws / "scripts" / "chk.py").write_text("print('MEAN=42.5')\n")
        reqs = [{"id": "R1", "outcome": "met", "evidence": [{
            "kind": "replay", "path": "scripts/chk.py", "inputs": [str(summary.relative_to(ws))],
            "expect": {"MEAN": "42.5"},
        }]}]
        errs = await _precheck_errors(store, ws, reqs)
        bad = [e for e in errs if e["req_id"] == "R1" and e.get("field") == "script"]
        assert bad, errs
        assert "'script'" in bad[0]["message"] and "not 'path'" in bad[0]["message"]
        assert '"kind": "replay"' in bad[0]["example"] and '"script"' in bad[0]["example"]
        assert '"kind": "run"' not in bad[0]["example"]
    finally:
        await store.close()


async def test_precheck_replay_empty_inputs_error_uses_replay_example(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, _summary = await _seed_replay_env(store, tmp_path)
        (ws / "scripts").mkdir(parents=True, exist_ok=True)
        (ws / "scripts" / "chk.py").write_text("print('MEAN=42.5')\n")
        reqs = [{"id": "R1", "outcome": "met", "evidence": [{
            "kind": "replay", "script": "scripts/chk.py", "inputs": [], "expect": {"MEAN": "42.5"},
        }]}]
        errs = await _precheck_errors(store, ws, reqs)
        bad = [e for e in errs if e["code"] == "replay_not_grounded"]
        assert bad and bad[0].get("field") == "inputs" and '"kind": "replay"' in bad[0]["example"], errs
    finally:
        await store.close()


async def test_precheck_artifact_requirement_with_kind_artifact_says_use_file(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        await _add_artifact_req(store)
        rel = str(summary.relative_to(ws))
        reqs = [{"id": "R2", "outcome": "met", "evidence": [{"kind": "artifact", "path": rel}]}]
        errs = [e for e in await _precheck_errors(store, ws, reqs) if e["req_id"] == "R2"]
        assert errs, errs
        assert all("kind='file'" in e["message"] and '"kind": "file"' in e["example"] for e in errs), errs
    finally:
        await store.close()


async def _add_req_kind(store: JobStore, req_id: str, check_kind: str) -> None:
    async with store.database.write() as tx:
        await goals_repo.add_requirement(tx, {
            "goal_id": "g1", "req_id": req_id, "ordinal": 3, "excerpt": "Judge", "source": "objective",
            "check_kind": check_kind, "acceptance": "judged", "added_by": "agent",
        })


async def test_precheck_judgment_requirement_wrong_evidence_gets_judgment_example(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        await _add_req_kind(store, "R3", "judgment")
        reqs = [{"id": "R3", "outcome": "met", "evidence": [{"kind": "file", "path": str(summary.relative_to(ws))}]}]
        errs = [e for e in await _precheck_errors(store, ws, reqs) if e["req_id"] == "R3"]
        assert errs, errs
        ex = errs[0]["example"]
        assert '"kind": "judgment"' in ex and '"refs": ["<req_id>#<idx>"]' in ex and '"kind": "run"' not in ex, errs
    finally:
        await store.close()


async def test_precheck_gap_outcome_without_gap_evidence_gets_gap_example(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        reqs = [{"id": "R1", "outcome": "gap", "evidence": [{"kind": "file", "path": str(summary.relative_to(ws))}]}]
        errs = [e for e in await _precheck_errors(store, ws, reqs) if e["code"] == "evidence_kind_mismatch"]
        assert errs, errs
        assert "kind='gap'" in errs[0]["message"] and "<want>" not in errs[0]["message"], errs
        assert '"kind": "gap"' in errs[0]["example"] and '"attempts"' in errs[0]["example"], errs
        assert '"why"' in errs[0]["example"] and '"kind": "run"' not in errs[0]["example"], errs
    finally:
        await store.close()


async def test_precheck_valid_replay_and_file_evidence_pass(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, summary = await _seed_replay_env(store, tmp_path)
        await _add_artifact_req(store)
        (ws / "scripts").mkdir(parents=True, exist_ok=True)
        (ws / "scripts" / "chk.py").write_text("print('MEAN=42.5')\n")
        rel = str(summary.relative_to(ws))
        reqs = [
            {"id": "R1", "outcome": "met", "evidence": [{
                "kind": "replay", "script": "scripts/chk.py", "inputs": [rel], "expect": {"MEAN": "42.5"},
            }]},
            {"id": "R2", "outcome": "met", "evidence": [{"kind": "file", "path": rel}]},
        ]
        assert await _precheck_errors(store, ws, reqs) == []
    finally:
        await store.close()


def test_update_goal_schema_documents_replay_and_file_evidence() -> None:
    from topdown_agent.agent.tools.goal import UpdateGoalSchema

    desc = UpdateGoalSchema.model_fields["requirements"].description or ""
    tokens = ("'kind':'replay'", "script", "inputs", "expect", "appears_in", "'kind':'file'", "never 'artifact'")
    for token in (*tokens, "not path"):
        assert token in desc, token


async def test_replay_missing_key_json_stdout_reports_no_kv_lines_and_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await make_job_store(tmp_path)
    try:
        payload = '{"sample1_proteoforms": 12}'
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=0, stdout=payload + "\n", stderr="", started=True,
        )
        assert out.code == "replay_mismatch"
        assert out.detail.startswith("replay output missing key MEAN")
        assert "no KEY=VALUE lines parsed" in out.detail
        assert out.detail.endswith(payload)
    finally:
        await store.close()


async def test_replay_missing_key_lists_parsed_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = await make_job_store(tmp_path)
    try:
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=0, stdout="a=1\nb=2\n", stderr="", started=True,
        )
        assert out.code == "replay_mismatch"
        assert "missing key MEAN" in out.detail
        assert "parsed keys: a, b" in out.detail
        assert "no KEY=VALUE" not in out.detail
    finally:
        await store.close()


async def test_replay_missing_key_lists_at_most_ten_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = await make_job_store(tmp_path)
    try:
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=0, stdout="".join(f"k{i}={i}\n" for i in range(15)),
            stderr="", started=True,
        )
        listed = out.detail.split("parsed keys: ", 1)[1].split(" (stdout)", 1)[0]
        assert listed == ", ".join(f"k{i}" for i in range(10))
    finally:
        await store.close()


async def test_replay_missing_key_long_stdout_takes_200_char_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await make_job_store(tmp_path)
    try:
        stdout = "".join(f"progress step {i:04d}\n" for i in range(120)) + "last line marker\n"
        assert len(stdout) > 2000
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=0, stdout=stdout, stderr="", started=True,
        )
        tail = out.detail.split("(stdout): ", 1)[1]
        assert tail.startswith("…")
        assert len(tail) == 201
        assert tail.endswith("last line marker")
    finally:
        await store.close()


async def test_replay_missing_key_empty_stdout_has_no_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = await make_job_store(tmp_path)
    try:
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=0, stdout=" \n", stderr="", started=True,
        )
        assert out.detail == "replay output missing key MEAN; no KEY=VALUE lines parsed"
    finally:
        await store.close()


async def test_replay_value_mismatch_detail_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = await make_job_store(tmp_path)
    try:
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=0, stdout="MEAN=99\n", stderr="", started=True,
        )
        assert out.code == "replay_mismatch"
        assert out.detail == "key MEAN expected '42.5', got '99'"
    finally:
        await store.close()


async def test_replay_missing_key_truncates_long_key_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = await make_job_store(tmp_path)
    try:
        out = await _run_replay_with_fake(
            store, tmp_path, monkeypatch, rc=0, stdout=f"{'k' * 100}=1\n", stderr="", started=True,
        )
        assert f"parsed keys: {'k' * 40} (stdout)" in out.detail
    finally:
        await store.close()


def test_parse_gap_attempt_extracts_annotated_and_object_refs_and_skips_plain_notes() -> None:
    from topdown_agent.agent import goal_replay

    annotated = goal_replay.parse_gap_attempt("run:e78f352206fa4cb5956c675bf26c6a48 (ProMex, 7 files; cancelled)")
    assert annotated.is_run_ref and annotated.run_id == "e78f352206fa4cb5956c675bf26c6a48"
    tight_paren = goal_replay.parse_gap_attempt("  run:run-42(note)  ")
    assert tight_paren.is_run_ref and tight_paren.run_id == "run-42"
    obj = goal_replay.parse_gap_attempt({"run_id": "run-obj-1", "note": "exceeded budget"})
    assert obj.is_run_ref and obj.run_id == "run-obj-1"
    note_only = goal_replay.parse_gap_attempt("Tried manual adjustment without launching a run")
    assert not note_only.is_run_ref and note_only.run_id == ""
    bad_prefix = goal_replay.parse_gap_attempt("run: (missing id)")
    assert bad_prefix.is_run_ref and bad_prefix.run_id == ""
    gap_ex = goal_replay._EVIDENCE_EXAMPLES["gap"]
    assert "operator" in gap_ex and '"run_id"' in gap_ex and "(note)" in gap_ex


async def test_precheck_gap_rejects_unknown_run_with_snippet_and_format(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, _ = await _seed_replay_env(store, tmp_path)
        reqs_unk = [{"id": "R1", "outcome": "gap", "evidence": [
            {"kind": "gap", "attempts": ["run:6c7ce292fa28"], "why": "missing id"},
        ]}]
        errs = await _precheck_errors(store, ws, reqs_unk)
        assert errs and errs[0]["code"] == "run_unknown", errs
        assert "run:6c7ce292fa28" in errs[0]["message"] and "run:<run_id>" in errs[0]["message"], errs
        assert "job_ref.id" in errs[0]["message"] or "runs" in errs[0]["message"], errs

        reqs_bad = [{"id": "R1", "outcome": "gap", "evidence": [
            {"kind": "gap", "attempts": ["run: (blank id)"], "why": "unparseable"},
        ]}]
        bad_errs = await _precheck_errors(store, ws, reqs_bad)
        assert bad_errs and bad_errs[0]["code"] == "run_unknown"
        assert "run: (blank id)" in bad_errs[0]["message"] and "run:<run_id>" in bad_errs[0]["message"]

        reqs_notes = [{"id": "R1", "outcome": "gap", "evidence": [
            {"kind": "gap", "attempts": ["Manual check 1", "Manual check 2"], "why": "only prose"},
        ]}]
        note_errs = await _precheck_errors(store, ws, reqs_notes)
        assert note_errs and note_errs[0]["code"] == "gap_attempts_insufficient", note_errs
    finally:
        await store.close()


async def test_precheck_gap_accepts_annotated_object_and_operator_cancel_not_agent_cancel(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        ws, _ = await _seed_replay_env(store, tmp_path)
        async with store.database.write() as tx:
            await run_table.insert_run(
                tx, run_id="r-uc", job_group_id="jg-uc", thread_id="t1", panel="top-down",
                kind="workflow", state=run_table.RUNNING, submitted_at=_ts(-15.0),
            )
            await run_table.apply_transition(
                tx, "r-uc", run_table.CANCELLED, reason="Exceeds time budget", end_reason=run_table.USER_CANCELLED,
            )
            await run_table.insert_run(
                tx, run_id="r-ag", job_group_id="jg-ag", thread_id="t1", panel="top-down",
                kind="workflow", state=run_table.RUNNING, submitted_at=_ts(-14.0),
            )
            await run_table.apply_transition(tx, "r-ag", run_table.CANCELLED, reason="Agent stopped")
        reqs_two = [{"id": "R1", "outcome": "gap", "evidence": [{"kind": "gap", "why": "two tries", "attempts": [
            "run:r1 (completed baseline)", {"run_id": "r-ag", "note": "agent stopped"}, "Pure explanatory note",
        ]}]}]
        assert await _precheck_errors(store, ws, reqs_two) == []
        reqs_uc = [{"id": "R1", "outcome": "gap", "evidence": [{"kind": "gap", "why": "operator stop", "attempts": [
            "run:r-uc (ProMex cancelled by operator)", "Additional manual context",
        ]}]}]
        assert await _precheck_errors(store, ws, reqs_uc) == []
        reqs_ag = [{"id": "R1", "outcome": "gap", "evidence": [{"kind": "gap", "why": "agent stop", "attempts": [
            "run:r-ag (agent aborted)",
        ]}]}]
        ag_errs = await _precheck_errors(store, ws, reqs_ag)
        assert ag_errs and ag_errs[0]["code"] == "gap_attempts_insufficient", ag_errs
    finally:
        await store.close()
