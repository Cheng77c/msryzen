"""g6fixR1 (DEC-357 R1): AutoSearch budget guidance, the start-time check, the cancel reason in the end notice.

Guidance texts are read as the model receives them. The start check is driven through the tool with
earlier runs of the same inputs left in the thread's run folder; no search is started.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.agent import test_run_workflow
from tests.agent.test_autosearch_wake import TID, search  # noqa: F401
from tests.agent.test_autosearch_wake import _start as _wake_start
from tests.agent.test_run_workflow import CFG
from tests.helpers.state import seed_thread, state_env
from topdown_agent.agent.tools.sweep import StartSweepRunSchema, build_sweep_tools
from topdown_agent.runtime.experimentalist import agent_bridge as bridge
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
from topdown_agent.runtime.experimentalist.trials import Trial

ROOT = Path(__file__).resolve().parents[2]
adapter = test_run_workflow.adapter


# ── guidance text ────────────────────────────────────────────────────────────

def _wall_desc() -> str:
    return StartSweepRunSchema.model_fields["max_wall_clock_hours"].description


def test_budget_text_no_longer_says_start_short_and_names_the_floor() -> None:
    d = _wall_desc()
    assert "先设较短" not in d and "较短预算" not in d, d
    assert "基线" in d and "一轮搜索" in d, d
    assert "留出留出" not in d and "留出验证" in d, d
    assert StartSweepRunSchema.model_fields["max_wall_clock_hours"].default == 6.0


def test_skill_card_example_does_not_hint_at_a_short_budget() -> None:
    card = (ROOT / "topdown_agent/skills/autosearch/SKILL.md").read_text(encoding="utf-8")
    assert "一小时" not in card
    assert not re.search(r"(最多|最长|只用|仅用)[^。\n]{0,8}(\d+|[一二两三四五六七八九十]+)\s*(小时|分钟|h\b)", card), card


# ── estimate from earlier runs ───────────────────────────────────────────────

def estimate_first_round(*a, **k):
    from topdown_agent.runtime.experimentalist.budget_estimate import estimate_first_round as f
    return f(*a, **k)


def _prior(root: Path, name: str, *, mzml: str = "in.mzML", fasta: str = "db.fasta", baseline_s: float = 3600.0,
           cycles: list[float] | None = None, cached: bool = False) -> None:
    d = root / name
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"run_id": name, "mzml_path": mzml, "fasta_path": fasta}))
    t = Trial(trial_id="t0", cycle_id=0, config={}, split="A", pfm=5.0, role="baseline",
              cost_seconds={"topfd": baseline_s * 0.75, "toppic": baseline_s * 0.25},
              cached={"topfd": cached})
    CheckpointManager(d).save(RunState(run_id=name, cycle_id=len(cycles or []), trials=[t.to_dict()],
                                       baseline_id="t0", cycle_wall_hours=list(cycles or [])))


def test_estimate_is_baseline_plus_the_mean_recorded_round(tmp_path) -> None:
    _prior(tmp_path, "prev", baseline_s=3600, cycles=[0.2, 0.4])
    est = estimate_first_round(tmp_path, mzml_path="in.mzML", fasta_path="db.fasta")
    assert est is not None and est["run_ids"] == ["prev"]
    assert est["baseline_hours"] == pytest.approx(1.0) and est["round_hours"] == pytest.approx(0.3)
    assert est["hours"] == pytest.approx(1.3)


def test_estimate_without_a_recorded_round_counts_the_baseline_only(tmp_path) -> None:
    _prior(tmp_path, "prev", baseline_s=7200)
    est = estimate_first_round(tmp_path, mzml_path="in.mzML", fasta_path="db.fasta")
    assert est["hours"] == pytest.approx(2.0) and est["round_hours"] is None


def test_estimate_ignores_other_inputs_and_cached_baselines(tmp_path) -> None:
    _prior(tmp_path, "other-input", mzml="else.mzML")
    _prior(tmp_path, "other-db", fasta="else.fasta")
    _prior(tmp_path, "warm", cached=True)
    assert estimate_first_round(tmp_path, mzml_path="in.mzML", fasta_path="db.fasta") is None
    assert estimate_first_round(tmp_path / "nowhere", mzml_path="in.mzML", fasta_path="db.fasta") is None


def test_estimate_takes_the_smallest_of_several_runs(tmp_path) -> None:
    _prior(tmp_path, "slow", baseline_s=10800)
    _prior(tmp_path, "fast", baseline_s=3600)
    est = estimate_first_round(tmp_path, mzml_path="in.mzML", fasta_path="db.fasta")
    assert est["run_ids"] == ["fast"] and est["hours"] == pytest.approx(1.0)


# ── start check through the tool ─────────────────────────────────────────────

@pytest.fixture
def started(adapter, monkeypatch, tmp_path):
    calls: list[dict] = []
    for name in ("db.fasta", "in.mzML"):
        (tmp_path / name).touch()

    class _SM:
        async def start_run(self, **kw):
            calls.append(kw)
            rid = f"new-run-{len(calls)}"
            out = Path(kw["outputs_root"]) / rid
            return SimpleNamespace(run_id=rid, pid=1, outputs_dir=out,
                                   log_path=out / "runner.log", config_path=out / "config.yaml")

        async def register_end_notice(self, *a, **k):
            pass

    monkeypatch.setattr(bridge, "SweepManager", lambda *a, **k: _SM())
    tool = next(t for t in build_sweep_tools(adapter) if t.name == "start_autosearch")

    async def call(**kw) -> dict:
        args = {"fasta_path": "db.fasta", "mzml_path": "in.mzML", "goal_value": 10, **kw}
        return json.loads(await tool.ainvoke(args, CFG))

    return SimpleNamespace(calls=calls, call=call, adapter=adapter)


async def test_start_resolves_fixed_params_and_registers_an_external_dataset_once(started, tmp_path):
    run_adapter = started.adapter
    thread_id = CFG["configurable"]["thread_id"]
    ws = tmp_path / "workspace"
    ws.mkdir()
    await seed_thread(run_adapter._jm._store, thread_id, ws)
    sources = tmp_path / "sources"
    sources.mkdir()
    spectra = sources / "ions_ms2.msalign"
    spectra.touch()
    (ws / "alias.msalign").symlink_to(spectra)
    (ws / "db.fasta").touch()
    (ws / "mods.txt").write_text("fixture")
    fixed_params = {"toppic": {"fixed_mod": "C57", "variable_ptm_file_name": "mods.txt"}}
    for path in ("../sources/ions_ms2.msalign", "alias.msalign"):
        result = await started.call(mode="toppic", dataset_path=path, mzml_path=None, fixed_params=fixed_params)
        assert result["ok"], result
        called = started.calls[-1]
        assert called["dataset_path"] == str(spectra)
        assert called["fasta_path"] == str(ws / "db.fasta")
        assert called["fixed_params"] == {
            "toppic": {"fixed_mod": "C57", "variable_ptm_file_name": str(ws / "mods.txt")},
        }
        assert set((await run_adapter.path_context(thread_id)).roots.values()) == {ws, sources}
    assert fixed_params["toppic"]["variable_ptm_file_name"] == "mods.txt"


@pytest.mark.parametrize("location", ["other-thread", "credentials"])
async def test_start_autosearch_refuses_protected_fixed_file_params(started, tmp_path, monkeypatch, location):
    state = state_env(monkeypatch, tmp_path)
    thread_id = CFG["configurable"]["thread_id"]
    if location == "other-thread":
        monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(tmp_path / "threads"))
        store = started.adapter._jm._store
        own = await seed_thread(store, thread_id, tmp_path / "threads" / "own")
        protected = await seed_thread(store, "other", tmp_path / "threads" / "other")
        own.mkdir(parents=True)
        protected.mkdir()
        (own / "db.fasta").touch()
        (own / "in.mzML").touch()
    else:
        monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
        protected = state / "secrets" / "models"
        protected.mkdir(parents=True)
    path = protected / "mods.txt"
    path.write_text("fixture")
    before = (await started.adapter.path_context(thread_id)).roots
    result = await started.call(fixed_params={"toppic": {"variable_ptm_file_name": str(path)}})
    assert not result["ok"] and result["error_code"] == "INPUT_REFUSED", result
    assert not started.calls
    assert (await started.adapter.path_context(thread_id)).roots == before


async def _with_history(started, tmp_path, **prior) -> None:
    first = await started.call()                        # learn where this thread's runs live
    assert first["ok"], first
    call = started.calls[-1]
    _prior(Path(call["outputs_root"]), "prev", mzml=call["mzml_path"], fasta=call["fasta_path"], **prior)
    started.calls.clear()


async def test_budget_below_the_estimate_is_refused_with_the_figures(started, tmp_path) -> None:
    await _with_history(started, tmp_path, baseline_s=7200, cycles=[0.5])
    env = await started.call(max_wall_clock_hours=2.0)
    assert env["ok"] is False and env["error_code"] == "BUDGET_TOO_SHORT", env
    assert started.calls == []
    assert "2.5" in env["message"] and "prev" in env["message"]
    assert env["data"]["estimate_hours"] == pytest.approx(2.5)
    assert env["data"]["suggested_min_hours"] >= 2.5


async def test_budget_covering_the_estimate_starts(started, tmp_path) -> None:
    await _with_history(started, tmp_path, baseline_s=7200, cycles=[0.5])
    env = await started.call(max_wall_clock_hours=12.0)
    assert env["ok"] is True and len(started.calls) == 1, env


async def test_a_user_given_duration_starts_and_the_receipt_says_it_may_fall_short(started, tmp_path) -> None:
    await _with_history(started, tmp_path, baseline_s=7200, cycles=[0.5])
    env = await started.call(max_wall_clock_hours=1.0, budget_from_user=True)
    assert env["ok"] is True and len(started.calls) == 1, env
    assert "用户指定" in env["message"] and "可能不足以完成基线" in env["message"], env["message"]
    assert env["status"] == "background" and env["job_ref"]["kind"] == "autosearch", env


async def test_without_an_estimate_nothing_is_blocked_and_the_receipt_cautions(started) -> None:
    env = await started.call(max_wall_clock_hours=0.5)
    assert env["ok"] is True and len(started.calls) == 1, env
    assert "可能不足以完成基线" in env["message"], env["message"]


# ── cancel reason reaches the end notice ─────────────────────────────────────

def _esc(text: str) -> str:
    """The notice carries the envelope as ASCII-escaped JSON."""
    return json.dumps(text)[1:-1]


async def test_cancel_reason_is_in_the_end_notice(search) -> None:  # noqa: F811
    from tests.agent.test_run_wake import _until
    assert (await _wake_start(search))["ok"]
    (search.output / "abort_reason.json").write_text(json.dumps({"reason": "用户在界面取消", "at": "t"}),
                                                     encoding="utf-8")
    await search.store.update_run_state("neutral-search", "ABORTED", finished_at=True, expected_state="RUNNING")
    (search.output / "runner.done").touch()
    await _until(lambda: bool(search.client.created))
    text = search.client.created[0]["input"]["messages"][0]["content"]
    assert _esc("用户在界面取消") in text and "stop_reason=unknown" not in text, text


async def test_baseline_budget_note_is_in_the_end_notice(search) -> None:  # noqa: F811
    from tests.agent.test_run_wake import _until
    assert (await _wake_start(search))["ok"]
    (search.output / "results.json").write_text(json.dumps({
        "stop_reason": "budget_exhausted", "verification": {"decision": "default"},
        "outcome_note": "预算不足以完成基线：已用 2.00 h（预算 1.00 h）"}), encoding="utf-8")
    await search.store.update_run_state("neutral-search", "COMPLETED", finished_at=True, expected_state="RUNNING")
    (search.output / "runner.done").touch()
    await _until(lambda: bool(search.client.created))
    text = search.client.created[0]["input"]["messages"][0]["content"]
    assert _esc("预算不足以完成基线") in text, text
