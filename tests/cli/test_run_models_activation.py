"""The AutoSearch subprocess (cli/run.py) loads models.yaml and activates it (L10-F2)."""
from __future__ import annotations

import asyncio
import json
import sys
from io import StringIO
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.cli import run as cli_run
from topdown_agent.config import preflight
from topdown_agent.models import factory
from topdown_agent.runtime.experimentalist.controller import StubStage

CONFIG = """
dataset_path: /d.msalign
fasta_path: /f.fa
goal:
  threshold: { metric: pfm, op: ">=", value: 99999 }
budget:
  max_cpu_hours: 1
  max_wall_clock_hours: 1
  max_disk_gb: 1
run_id: f2-run
thread_id: t-f2
"""
NAMES = ("gap", "hypothesize", "design", "acquire", "execute", "reflect")


class _AuxStage:
    """A stage that needs the aux model, as the real pipeline stages do."""

    name = "gap"

    async def run(self, state, prior):
        from topdown_agent.models.factory import get_model
        get_model("aux")
        return await StubStage(name="gap").run(state, prior)


def _stages(outputs_dir=None):
    return [_AuxStage()] + [StubStage(name=n) for n in NAMES[1:]]


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    async def seed() -> Path:
        js = await make_job_store(tmp_path)
        try:
            return await seed_thread(js, "t-f2")
        finally:
            await js.close()
    workspace = asyncio.run(seed())
    monkeypatch.delenv("STAGES_STUB", raising=False)
    monkeypatch.delenv("STAGES_MODE", raising=False)
    monkeypatch.setattr(cli_run, "_make_stages", lambda cfg, out: _stages())
    monkeypatch.setattr(sys, "stdout", StringIO())
    factory.activate(None, state_dir=tmp_path, env_getter=lambda _n: None)
    cfg = tmp_path / "run.yaml"
    cfg.write_text(CONFIG)
    return tmp_path, cfg, workspace


def _spy(monkeypatch):
    sentinel = object()
    calls: list[tuple] = []
    monkeypatch.setattr(preflight, "load_models_config", lambda state_dir, *, env_getter: sentinel)
    monkeypatch.setattr(preflight, "activate",
                        lambda config, *, state_dir, env_getter: calls.append((config, state_dir)) or 1)
    return sentinel, calls


def test_start_activates_models_of_the_state_dir_once(env, monkeypatch) -> None:
    tmp_path, cfg, _ = env
    sentinel, calls = _spy(monkeypatch)
    cli_run.main(["--db", str(state_db_file(tmp_path)), "start", "--config", str(cfg), "--max-cycles", "1"])
    assert calls == [(sentinel, tmp_path / "state")]


def test_resume_activates_models_of_the_state_dir_once(env, monkeypatch) -> None:
    tmp_path, cfg, _ = env
    db = str(state_db_file(tmp_path))
    cli_run.main(["--db", db, "start", "--config", str(cfg), "--max-cycles", "1"])
    from topdown_agent.cli.run import main
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    async def force_paused() -> None:
        js = await make_job_store(tmp_path)
        try:
            await ExperimentalistStore(js).update_run_state("f2-run", "PAUSED", expected_state="COMPLETED")
        finally:
            await js.close()
    asyncio.run(force_paused())
    sentinel, calls = _spy(monkeypatch)
    rc = main(["--db", db, "resume", "f2-run", "--config", str(cfg), "--max-cycles", "1"])
    assert rc == 0
    assert calls == [(sentinel, tmp_path / "state")]


def test_without_models_yaml_the_degradation_names_not_configured(env, monkeypatch) -> None:
    tmp_path, cfg, workspace = env
    calls: list[Path] = []
    real = preflight.load_and_activate_models
    monkeypatch.setattr(preflight, "load_and_activate_models",
                        lambda state_dir, **kw: calls.append(state_dir) or real(state_dir, **kw))
    cli_run.main(["--db", str(state_db_file(tmp_path)), "start", "--config", str(cfg), "--max-cycles", "1"])
    results = json.loads((workspace / ".msryzen" / "runs" / "f2-run" / "results.json").read_text())
    assert calls == [tmp_path / "state"]
    assert results["degradation"]["failed_stage"] == "gap"
    assert "not_configured" in results["degradation"]["error"]


def _write_invalid(tmp_path: Path) -> None:
    (tmp_path / "state" / "config").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "config" / "models.yaml").write_text("models: [not, a, mapping]\n")


def _run_row(tmp_path: Path) -> dict:
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    async def get() -> dict:
        js = await make_job_store(tmp_path)
        try:
            return await ExperimentalistStore(js).get_run("f2-run")
        finally:
            await js.close()
    return asyncio.run(get())


def _assert_ended_visibly(tmp_path: Path, workspace: Path, capsys, rc: int) -> None:
    assert rc == 2
    assert "MODEL_CONFIG_INVALID" in capsys.readouterr().err
    results = json.loads((workspace / ".msryzen" / "runs" / "f2-run" / "results.json").read_text())
    assert results["degradation"]["error_code"] == "MODEL_CONFIG_INVALID"
    assert results["degradation"]["error"]
    assert _run_row(tmp_path)["state"] == "INTERRUPTED"


def test_start_with_invalid_models_yaml_ends_the_run_visibly(env, capsys) -> None:
    tmp_path, cfg, workspace = env
    _write_invalid(tmp_path)
    rc = cli_run.main(["--db", str(state_db_file(tmp_path)), "start", "--config", str(cfg),
                       "--max-cycles", "1"])
    _assert_ended_visibly(tmp_path, workspace, capsys, rc)


def test_resume_with_invalid_models_yaml_ends_the_run_visibly(env, capsys) -> None:
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
    tmp_path, cfg, workspace = env
    db = str(state_db_file(tmp_path))
    cli_run.main(["--db", db, "start", "--config", str(cfg), "--max-cycles", "1"])

    async def force_created() -> None:
        js = await make_job_store(tmp_path)
        try:
            await ExperimentalistStore(js).update_run_state("f2-run", "CREATED", expected_state="COMPLETED",
                                                            clear_finished_at=True)
        finally:
            await js.close()
    asyncio.run(force_created())
    capsys.readouterr()
    _write_invalid(tmp_path)
    rc = cli_run.main(["--db", db, "resume", "f2-run", "--config", str(cfg), "--max-cycles", "1",
                       "--from-bridge"])
    _assert_ended_visibly(tmp_path, workspace, capsys, rc)


def test_backend_runner_activates_the_deployment_state_dir(env, monkeypatch) -> None:
    from tests.helpers.state import state_env
    from topdown_agent.models.config import ModelConfigError
    tmp_path, cfg, _ = env
    state = state_env(monkeypatch, tmp_path)
    seen: list[Path] = []

    def activate(config, *, state_dir, env_getter):
        seen.append(state_dir)
        raise ModelConfigError([("models", "stop here")])
    monkeypatch.setattr(preflight, "load_models_config", lambda state_dir, *, env_getter: None)
    monkeypatch.setattr(preflight, "activate", activate)

    class FakeStore:
        def __init__(self, url, **_kw) -> None:
            self.updates: list = []

        async def get_run(self, run_id):
            return {"run_id": run_id, "state": "CREATED", "outputs_dir": str(tmp_path / "o" / run_id)}

        async def update_run_state(self, run_id, state, **kw):
            self.updates.append(state)

    monkeypatch.setattr(cli_run, "RemoteExperimentalistStore", FakeStore)
    rc = cli_run.main(["--backend", "http://127.0.0.1:1", "resume", "f2-run", "--config", str(cfg),
                       "--outputs", str(tmp_path / "o"), "--max-cycles", "1"])
    assert rc == 2
    assert seen == [state]


def test_stub_mode_does_not_touch_the_model_configuration(env, monkeypatch) -> None:
    tmp_path, cfg, _ = env
    monkeypatch.setenv("STAGES_STUB", "1")
    _, calls = _spy(monkeypatch)
    cli_run.main(["--db", str(state_db_file(tmp_path)), "start", "--config", str(cfg), "--max-cycles", "1"])
    assert calls == []
