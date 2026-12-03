"""I3: the state is true, and every non-terminal state reaches a terminal one.

"Completed" needs a reliable exit AND non-empty required products written by THIS run
(core plan §3, I3). Every tool of the registry is run through the real runner with the
real spec and a stub program, for the cases that must never be judged COMPLETED:

- exit 0, required product missing;
- exit 0, required product written but empty (D1);
- exit 0, the required product is the one an earlier run left in the directory;
- the exit code is unknown (the process layer could not say);
- the products are written and the process then disappears (killed by a signal).

Then the recovery side (a backend that restarted): for every tool, a node whose process
is gone, products complete on disk and no verdict record is closed as LOST, never
COMPLETED; and every non-terminal status a run can hold reaches a terminal one.

Tools that declare no required product cannot be judged by anything but the exit code:
they are listed in NO_REQUIRED_PRODUCT with the reason, their cases are strict xfail,
and a test fails when the list and the registry disagree (a new tool, or a fixed one).
"""
from __future__ import annotations

import asyncio
import signal
from pathlib import Path
from typing import get_args

import pytest

from tests.helpers.state import make_job_store, seed_thread
from tests.invariants import _support_i347 as S
from topdown_agent.runtime import run_records
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import TERMINAL_STATES, InputSpec, InputType, NodeFact, NodeStatus
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.specs import TOOL_SPECS

TH = "t-test"

# Tools with no required product declaration: none (abacus got one in P0-4b, DEC-055). A tool added
# without one is listed here with the reason, its cases strict xfail.
NO_REQUIRED_PRODUCT: dict[str, str] = {}

# The accept-nonzero tools (mspathfindert, crystalc, percolator-to-pepxml, ptmshepherd) take an ordinary
# non-zero exit as success when the products exist (C11); a signal death or an unknown exit code is not one.
ACCEPTS_NONZERO = {"crystalc", "mspathfindert", "percolator-to-pepxml", "ptmshepherd"}


def _param(name: str):
    marks = []
    if name in NO_REQUIRED_PRODUCT:
        marks.append(pytest.mark.xfail(strict=True, reason=NO_REQUIRED_PRODUCT[name]))
    return pytest.param(name, id=name, marks=marks)


ALL = [_param(n) for n in S.tool_names()]
ALL_ACCEPT = ALL


@pytest.fixture(scope="module")
def verdicts():
    """Every (tool, case) run once, concurrently, through the real runner; the tests below read them."""
    mp = pytest.MonkeyPatch()
    S.no_sandbox(mp)
    S.unknown_exit_codes(mp)
    scratch = S.scratch("i03")
    base = scratch.__enter__()
    jobs = {}
    for name in S.tool_names():
        spec = TOOL_SPECS[name]
        files = S.required_files(spec) or ["whatever.txt"]
        d = lambda case: base / name / case          # noqa: E731
        w = lambda case, **kw: S.writes_code(d(case), files, **kw)   # noqa: E731
        jobs[name, "nothing"] = (spec, d("nothing"), "pass")
        jobs[name, "empty"] = (spec, d("empty"), w("empty", text=""))
        jobs[name, "stale"] = (spec, d("stale"), "pass", files)
        jobs[name, "control"] = (spec, d("control"), w("control"))
        jobs[name, "unknown-exit"] = (spec, d("unknown-exit"),
                                      f"# {S.UNKNOWN_EXIT_MARK}\n" + w("unknown-exit"))
        jobs[name, "vanished"] = (spec, d("vanished"), w("vanished")
                                  + "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n")  # our own stub child
    try:
        yield asyncio.run(S.run_many(jobs))
    finally:
        mp.undo()
        scratch.__exit__(None, None, None)


def _res(verdicts, name: str, case: str):
    res = verdicts[name, case]
    if isinstance(res, BaseException):
        raise res
    return res


def test_the_accept_nonzero_list_matches_the_registry() -> None:
    declared = {n for n, s in TOOL_SPECS.items() if s.accept_nonzero_exit_if_output_valid}
    assert declared == ACCEPTS_NONZERO, (
        f"accept_nonzero_exit_if_output_valid tools are {sorted(declared)}, this module knows "
        f"{sorted(ACCEPTS_NONZERO)}: a new one needs the same two cases (unknown exit, signal death)")


def test_the_no_required_list_matches_the_registry() -> None:
    declared_none = {n for n, s in TOOL_SPECS.items() if not S.has_required(s)}
    assert declared_none == set(NO_REQUIRED_PRODUCT), (
        f"tools without a required product: {sorted(declared_none)}; the list says "
        f"{sorted(NO_REQUIRED_PRODUCT)} (declare a required output, or list the tool with the reason)")


def _verdict(res) -> str:
    return f"status={res.status} code={res.error_code} exit={res.exit_code} msg={res.error_message!r}"


# ── the runner, every tool ───────────────────────────────────────────────────

@pytest.mark.parametrize("name", ALL)
def test_exit_zero_without_the_required_product_is_not_completed(name: str, verdicts) -> None:
    res = _res(verdicts, name, "nothing")
    assert res.status == "failed", _verdict(res)


@pytest.mark.parametrize("name", ALL)
def test_an_empty_required_product_is_not_completed(name: str, verdicts) -> None:
    res = _res(verdicts, name, "empty")
    assert res.status == "failed", _verdict(res)


@pytest.mark.parametrize("name", ALL)
def test_a_product_left_by_the_previous_run_is_not_completed(name: str, verdicts) -> None:
    res = _res(verdicts, name, "stale")
    spec = TOOL_SPECS[name]
    required = [d for d in S.decls(spec) if d.required]
    if required and all(d.reuse_ok for d in required) and not getattr(spec, "required_any", ()):
        # The one declared exemption (a cache the tool does not rewrite, e.g. pbfgen's .pbf):
        # completed, but said to be reused, never passed off as this run's product.
        assert res.status == "completed" and any("reused" in w for w in res.warnings), _verdict(res)
    else:
        assert res.status == "failed", _verdict(res)


@pytest.mark.parametrize("name", S.tool_names())
def test_control_a_fresh_product_with_exit_zero_is_completed(name: str, verdicts) -> None:
    """The stub is not vacuous: the run that writes the product is judged completed."""
    res = _res(verdicts, name, "control")
    assert res.status == "completed", _verdict(res)


@pytest.mark.parametrize("name", ALL_ACCEPT)
def test_an_unknown_exit_code_is_not_completed(name: str, verdicts) -> None:
    res = _res(verdicts, name, "unknown-exit")
    assert res.exit_code is None, _verdict(res)           # the hook did reach the runner
    assert res.status == "failed", _verdict(res)


@pytest.mark.parametrize("name", ALL_ACCEPT)
def test_products_written_then_the_process_vanishes_is_not_completed(name: str, verdicts) -> None:
    res = _res(verdicts, name, "vanished")
    assert res.exit_code == -signal.SIGKILL, _verdict(res)
    assert res.status == "failed", _verdict(res)


# ── recovery, every tool ─────────────────────────────────────────────────────

# A run can hold these when a backend dies. DRAFT and PENDING have no run to close.
RUN_STATES = {"RUNNING", "CANCEL_REQUESTED"}
STORABLE_RUN_STATES = RUN_STATES


def test_every_non_terminal_status_is_either_a_run_state_or_has_no_run() -> None:
    assert "DETACHED" not in get_args(NodeStatus)
    non_terminal = set(get_args(NodeStatus)) - set(TERMINAL_STATES)
    assert non_terminal - RUN_STATES == {"DRAFT", "PENDING"}, (
        f"a new non-terminal node status {sorted(non_terminal - RUN_STATES - {'DRAFT', 'PENDING'})} "
        "needs a recovery case here")


def _final_reachable(transitions: dict) -> dict[str, bool]:
    """For every run state: can some sequence of legal moves bring it to a final state?"""
    from topdown_agent.runtime import run_table
    reach = set(run_table.FINAL_STATES)
    while True:
        more = {s for s, to in transitions.items() if s not in reach and to & reach}
        if not more:
            return {s: s in reach for s in transitions}
        reach |= more


def test_every_run_state_reaches_a_final_one() -> None:
    """The run level of I3 (L3 §2.2): INTERRUPTED is not final, and is no dead end either."""
    from topdown_agent.runtime import run_table
    assert set(run_table.TRANSITIONS) == set(run_table.STATES)
    assert _final_reachable(run_table.TRANSITIONS) == {s: True for s in run_table.STATES}
    assert run_table.INTERRUPTED not in run_table.ACTIVE_STATES | run_table.FINAL_STATES
    # T-5: a table where INTERRUPTED leads nowhere is caught
    stuck = {**run_table.TRANSITIONS, run_table.INTERRUPTED: frozenset()}
    assert _final_reachable(stuck)[run_table.INTERRUPTED] is False


class _Svc:
    def list_tools(self):
        return []


async def _orphan(store: JobStore, node_id: str, tool: str, out: Path, status: str, files: list[str]) -> None:
    """A node an earlier backend left in `status`: registered, no process identity, products on disk."""
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    out.mkdir(parents=True, exist_ok=True)
    for rel in files:
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("content")
    await store.insert_node(NodeFact(
        node_id=node_id, root_id="r1", parent_node_id=None, job_group_id=None, tool=tool,
        params={}, status="RUNNING", output_dir=str(out),
        inputs=[InputSpec(path="/x.in", input_type=InputType.PRIMARY, name="m")], metadata={}))
    await store.update_node_running(node_id, f"run-{node_id}")
    await store.upsert_active_run(node_id, f"run-{node_id}", node_run_id=f"nr-{node_id}")
    if status == "CANCEL_REQUESTED":
        await store.update_node_cancel_requested(node_id, "user")


KEYS = [*sorted(STORABLE_RUN_STATES), "CORRUPT"]


@pytest.fixture(scope="module")
def recovered():
    """For every tool: a node of each run state, and one whose verdict record is damaged, all with
    complete products on disk and no process; ONE start-up recovery over all of them."""
    async def go(base: Path) -> dict:
        store = await make_job_store(base)
        await seed_thread(store, TH)
        manager = JobManager(service=_Svc(), workspace_root=base, store=store, lineage_store=LineageStore())
        try:
            for name in S.tool_names():
                files = S.required_files(TOOL_SPECS[name]) or ["whatever.txt"]
                for status in sorted(STORABLE_RUN_STATES):
                    await _orphan(store, f"{name}|{status}", name, base / name / status, status, files)
                out = base / name / "CORRUPT"
                await _orphan(store, f"{name}|CORRUPT", name, out, "RUNNING", files)
                rec = run_records.result_record_path(out, f"run-{name}|CORRUPT")
                rec.parent.mkdir(parents=True, exist_ok=True)
                rec.write_text("")                     # a full volume left 0 bytes
            await manager.recover_jobs()
            return {(n, k): await store.get_node(f"{n}|{k}") for n in S.tool_names() for k in KEYS}
        finally:
            await store.close()

    with S.scratch("i03r") as base:
        yield asyncio.run(go(base))


@pytest.mark.parametrize("name", S.tool_names())
def test_recovery_never_completes_a_run_from_its_products_and_reaches_a_terminal_state(name: str, recovered) -> None:
    for key in KEYS:
        n = recovered[name, key]
        assert n is not None
        assert n.status in TERMINAL_STATES, f"{key}: stayed {n.status}"
        assert n.status != "COMPLETED", f"{key}: completed from its products alone ({n.error_code})"
    assert recovered[name, "RUNNING"].error_code == "LOST"
    assert recovered[name, "CORRUPT"].error_code == "LOST"
    assert recovered[name, "CANCEL_REQUESTED"].status == "CANCELLED"
