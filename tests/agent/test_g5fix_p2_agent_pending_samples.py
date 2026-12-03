"""FIX-P2 ② / DEC-176: the agent cannot run the spectra of a sample list still waiting for the
user — not from a tab without the list (run_workflow), not in a multi-tab start, not through
AutoSearch (which does not go through plan_run). A caller that does not say who it is counts as
the agent (``RunRequest.by_user`` defaults to False): only the workbench routes say "the user".
⑰: files outside the list still run; once the user confirms or discards, they run again.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.agent.test_run_workflow import CFG, TID, _edit, _run, _tab, _tool, adapter  # noqa: F401
from tests.agent.test_run_workflow_multitab import _variants
from topdown_agent.path_bounds import path_key
from topdown_agent.runtime import sample_manifest as sm


async def _propose(adapter, files: list[Path]) -> dict:  # noqa: F811
    key = path_key(Path(adapter._workspace_root).resolve())
    return await sm.propose(adapter._jm._store, project_key=key, name="inferred",
                            rows=[{"file": str(f)} for f in files])


def _raw(tmp_path: Path, name: str) -> Path:
    p = tmp_path / name
    p.write_text("x")
    return p


def _refused(env: dict) -> bool:
    return "SAMPLES_UNCONFIRMED" in json.dumps(env, ensure_ascii=False)


@pytest.mark.asyncio
async def test_run_workflow_from_a_tab_without_the_list_is_refused(adapter, tmp_path) -> None:  # noqa: F811
    a = _raw(tmp_path, "a.raw")
    await _propose(adapter, [a, _raw(tmp_path, "b.raw")])
    tab = await _tab(adapter)
    env = await _run(adapter, action="start", tab_id=tab, datasets=[str(a)])
    assert env["ok"] is False and _refused(env), env


@pytest.mark.asyncio
async def test_a_multi_tab_start_is_refused(adapter, tmp_path) -> None:  # noqa: F811
    a = _raw(tmp_path, "a.raw")
    await _propose(adapter, [a])
    ids = await _variants(adapter, 2)
    env = await _run(adapter, action="start", tab_ids=ids, datasets=[str(a)])
    assert env["ok"] is False and _refused(env), env


@pytest.mark.asyncio
async def test_a_caller_that_does_not_say_who_it_is_counts_as_the_agent(adapter, tmp_path) -> None:  # noqa: F811
    from topdown_agent.runtime.plan_run import RunRequest, plan_run
    a = _raw(tmp_path, "a.raw")
    await _propose(adapter, [a])
    steps = [{"step_id": "c", "tool": "msconvert"}]
    agent = await plan_run(adapter, RunRequest(thread_id=TID, steps=steps, raw_paths=[str(a)]),
                           submitting=True)
    assert "SAMPLES_UNCONFIRMED" in agent.codes()
    user = await plan_run(adapter, RunRequest(thread_id=TID, steps=steps, raw_paths=[str(a)],
                                              by_user=True), submitting=True)
    assert "SAMPLES_UNCONFIRMED" not in user.codes()


@pytest.mark.asyncio
async def test_files_outside_the_list_and_decided_lists_are_not_held(adapter, tmp_path) -> None:  # noqa: F811
    """⑰: the rule holds only the files of a version still waiting."""
    from topdown_agent.runtime.plan_run import RunRequest, plan_run
    a, other = _raw(tmp_path, "a.raw"), _raw(tmp_path, "other.raw")
    rec = await _propose(adapter, [a])
    steps = [{"step_id": "c", "tool": "msconvert"}]

    async def codes(path: Path) -> list[str]:
        plan = await plan_run(adapter, RunRequest(thread_id=TID, steps=steps, raw_paths=[str(path)]),
                              submitting=True)
        return plan.codes()
    assert "SAMPLES_UNCONFIRMED" not in await codes(other)
    assert "SAMPLES_UNCONFIRMED" in await codes(a)
    await sm.decide(adapter._jm._store, rec["manifest_id"], rec["version"], to=sm.DISCARDED, actor="user")
    assert "SAMPLES_UNCONFIRMED" not in await codes(a)


@pytest.mark.asyncio
async def test_autosearch_on_a_file_of_the_list_is_refused(adapter, tmp_path, monkeypatch) -> None:  # noqa: F811
    a, other = _raw(tmp_path, "a.mzML"), _raw(tmp_path, "other.mzML")
    (tmp_path / "db.fasta").write_text(">p\nAAAA\n")
    await _propose(adapter, [a])
    started: list[dict] = []

    class _SM:
        async def start_run(self, **kw):
            started.append(kw)
            raise RuntimeError("stub: not started")

    import topdown_agent.runtime.experimentalist.agent_bridge as bridge
    monkeypatch.setattr(bridge, "SweepManager", lambda *a, **k: _SM())
    tool = _tool(adapter, "start_autosearch")
    held = json.loads(await tool.ainvoke({"fasta_path": str(tmp_path / "db.fasta"), "goal_value": 1.0,
                                          "mzml_path": str(a)}, CFG))
    assert held["ok"] is False and held["error_code"] == "SAMPLES_UNCONFIRMED", held
    assert started == []
    free = json.loads(await tool.ainvoke({"fasta_path": str(tmp_path / "db.fasta"), "goal_value": 1.0,
                                          "mzml_path": str(other)}, CFG))
    assert free.get("error_code") != "SAMPLES_UNCONFIRMED" and len(started) == 1, free


@pytest.mark.asyncio
async def test_proposing_the_list_again_does_not_free_the_files_of_the_earlier_version(
        adapter, tmp_path) -> None:  # noqa: F811
    """DEC-177 ② (review B R1): v1 {a, b} still waits for the user; the agent proposes the
    same-named list again as v2 {c}. Only the latest version was looked at, so a ran — the agent
    had discarded its own proposal by re-proposing. Every version still waiting holds its files."""
    from topdown_agent.runtime.plan_run import RunRequest, plan_run
    a, b, c = _raw(tmp_path, "a.raw"), _raw(tmp_path, "b.raw"), _raw(tmp_path, "c.raw")
    v1 = await _propose(adapter, [a, b])
    v2 = await _propose(adapter, [c])
    assert v2["version"] == v1["version"] + 1
    steps = [{"step_id": "c", "tool": "msconvert"}]

    async def codes(path: Path) -> list[str]:
        plan = await plan_run(adapter, RunRequest(thread_id=TID, steps=steps, raw_paths=[str(path)]),
                              submitting=True)
        return plan.codes()
    assert "SAMPLES_UNCONFIRMED" in await codes(a)
    assert "SAMPLES_UNCONFIRMED" in await codes(c)
    await sm.decide(adapter._jm._store, v1["manifest_id"], v1["version"], to=sm.DISCARDED, actor="user")
    assert "SAMPLES_UNCONFIRMED" not in await codes(a)          # ⑰: decided versions free their files
    assert "SAMPLES_UNCONFIRMED" in await codes(c)


@pytest.mark.asyncio
async def test_autosearch_with_a_path_relative_to_the_workspace_is_refused(
        adapter, tmp_path, monkeypatch) -> None:  # noqa: F811
    """DEC-177 ④ (review A): a relative path was resolved against the server's cwd, not the
    workspace, and so never matched the list."""
    a = _raw(tmp_path, "a.mzML")
    await _propose(adapter, [a])
    started: list[dict] = []

    class _SM:
        async def start_run(self, **kw):
            started.append(kw)
            raise RuntimeError("stub: not started")

    import topdown_agent.runtime.experimentalist.agent_bridge as bridge
    monkeypatch.setattr(bridge, "SweepManager", lambda *a, **k: _SM())
    monkeypatch.chdir(tmp_path.parent)              # the cwd is not the workspace
    tool = _tool(adapter, "start_autosearch")
    for arg in ("mzml_path", "dataset_path"):
        held = json.loads(await tool.ainvoke({"fasta_path": "db.fasta", "goal_value": 1.0,
                                              arg: "a.mzML"}, CFG))
        assert held.get("error_code") == "SAMPLES_UNCONFIRMED", (arg, held)
    assert started == []


@pytest.mark.asyncio
@pytest.mark.parametrize("newer", ["agent_reproposes_then_user_confirms", "user_saves_newer",
                                   "agent_proposes_newer_left_pending"])
async def test_a_pending_version_is_let_go_once_the_user_confirmed_a_later_one(
        adapter, tmp_path, newer) -> None:  # noqa: F811
    """DEC-178 (reviews A and B, R5): v1 still 'proposed', but the user has since confirmed a later
    version of the same list (or saved one, which is confirmed as written) — v1 no longer holds.
    Only the user's confirmation lets it go: a newer proposal by the agent does not (B1, ⑰)."""
    from topdown_agent.runtime.plan_run import pending_sample_lists
    a, b = _raw(tmp_path, "a.raw"), _raw(tmp_path, "b.raw")
    store = adapter._jm._store
    v1 = await _propose(adapter, [a, b])
    if newer == "agent_reproposes_then_user_confirms":
        v2 = await _propose(adapter, [a])
        await sm.decide(store, v2["manifest_id"], v2["version"], to=sm.CONFIRMED, actor="user")
    elif newer == "user_saves_newer":
        await sm.create_version(store, v1["manifest_id"], base_version=v1["version"],
                                rows=[{"file": str(a)}], origin="user")
    else:
        await _propose(adapter, [a])
    held = await pending_sample_lists(adapter, TID, [str(a), str(b)])
    if newer == "agent_proposes_newer_left_pending":
        assert {h["version"] for h in held} == {1, 2}, held
    else:
        assert held == [], held
