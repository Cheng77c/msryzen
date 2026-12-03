"""Active model context-window compaction regression tests using synthetic inputs."""
from __future__ import annotations

import pytest

from tests.models.conftest import FAKE_KEY, OPENAI_RECORD, env_getter, record_dict
from topdown_agent.agent import compaction
from topdown_agent.agent.graph import _compact_model_info
from topdown_agent.models import factory
from topdown_agent.models.config import ModelRecord, ModelsConfig
from topdown_agent.models.secrets import write_secret


def _set_main_record(tmp_path, window: int | None, model: str = "single") -> None:
    state_dir = tmp_path / "state"
    write_secret(state_dir, "anthropic-main", FAKE_KEY)
    raw = record_dict(OPENAI_RECORD, model=model)
    raw["capabilities"]["context_window"] = window
    rec = ModelRecord.model_validate(raw)
    factory.activate(
        ModelsConfig.model_construct(version=1, models={"main": rec}),
        state_dir=state_dir,
        env_getter=env_getter,
    )


@pytest.mark.parametrize("window", [200_000, 1_000_000])
def test_compact_model_info_reflects_active_main_window(tmp_path, window):
    _set_main_record(tmp_path, window, model="claude-haiku-4-5")
    try:
        model_id, resolved_window = _compact_model_info()
        assert (model_id, resolved_window) == ("claude-haiku-4-5", window)
        trigger = compaction.compute_compaction_budgets(window)["trigger_tokens"]
        assert trigger < window
    finally:
        factory.activate(None, state_dir=tmp_path / "state", env_getter=env_getter)


def test_compact_model_info_falls_back_when_unconfigured(tmp_path):
    factory.activate(None, state_dir=tmp_path / "state", env_getter=env_getter)
    assert _compact_model_info() == ("builtin", None)
