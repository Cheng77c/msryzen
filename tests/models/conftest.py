"""Shared builders for model-access tests: valid raw records and activation of test configurations."""
from __future__ import annotations

import copy
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.models import factory
from topdown_agent.models.config import ModelRecord, ModelsConfig, Timeouts
from topdown_agent.models.secrets import write_secret

FAKE_KEY = "sk-test-not-a-real-key-0000"
ENV = {"TEST_MODEL_KEY": "env-test-key-1111"}

ANTHROPIC_RECORD: dict[str, Any] = {
    "protocol": "anthropic",
    "provider": "anthropic",
    "model": "claude-haiku-5-5",
    "base_url": "https://api.anthropic.com",
    "api_key": "secret:anthropic-main",
    "timeout": {"connect": 10, "idle": 240, "total": 900},
    "reasoning": {"effort": "medium", "display": "omitted"},
    "capabilities": {
        "tool_calling": True,
        "parallel_tool_calls": True,
        "vision": True,
        "context_window": 1000000,
        "max_output_tokens": 32000,
        "reasoning": "adaptive",
        "reasoning_field": None,
        "strict_tools": True,
        "input_examples": True,
        "defer_loading": True,
        "prompt_cache": "explicit",
    },
}

OPENAI_RECORD: dict[str, Any] = {
    "protocol": "openai_compat",
    "provider": "openai",
    "model": "gpt-test",
    "base_url": "https://api.openai.example/v1",
    "api_key": "env:TEST_MODEL_KEY",
    "timeout": {"connect": 10, "idle": 120, "total": 900},
    "reasoning": {"effort": "high", "display": None},
    "capabilities": {
        "tool_calling": True,
        "parallel_tool_calls": False,
        "vision": False,
        "context_window": 128000,
        "max_output_tokens": 8192,
        "reasoning": "effort",
        "reasoning_field": None,
        "strict_tools": False,
        "input_examples": False,
        "defer_loading": False,
        "prompt_cache": "implicit",
    },
}

DEEPSEEK_RECORD: dict[str, Any] = {
    **copy.deepcopy(OPENAI_RECORD),
    "provider": "deepseek",
    "model": "deepseek-reasoner",
    "base_url": "https://api.deepseek.example",
    "reasoning": {"effort": None, "display": None},
}
DEEPSEEK_RECORD["capabilities"].update(reasoning="field", reasoning_field="reasoning_content")

GEMINI_RECORD: dict[str, Any] = {
    **copy.deepcopy(OPENAI_RECORD),
    "protocol": "gemini",
    "provider": "google",
    "model": "gemini-3-flash-preview",
    "base_url": "https://generativelanguage.googleapis.com",
    "reasoning": {"effort": None, "display": None},
}
GEMINI_RECORD["capabilities"].update(vision=True, reasoning="none")


def record_dict(base: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """A deep copy of ``base`` with top-level fields replaced."""
    out = copy.deepcopy(base)
    out.update(copy.deepcopy(overrides))
    return out


PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")


@pytest.fixture(autouse=True)
def no_ambient_proxy(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """SDK clients honour proxy variables; fake services and mock transports must be reached directly."""
    if request.node.get_closest_marker("model") is not None:
        return
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


def env_getter(name: str) -> str | None:
    return ENV.get(name)


@pytest.fixture
def state_dir(tmp_path: Path) -> Path:
    """A state dir holding secret ``anthropic-main``."""
    root = tmp_path / "state"
    write_secret(root, "anthropic-main", FAKE_KEY)
    return root


def scaled(record: ModelRecord, *, connect: float, idle: float, total: float) -> ModelRecord:
    """``record`` with test-scale timeouts that the load rules would reject (validation bypassed)."""
    return record.model_copy(update={"timeout": Timeouts.model_construct(connect=connect, idle=idle, total=total)})


@pytest.fixture
def activate_records(state_dir: Path) -> Iterator[Callable[[dict[str, ModelRecord]], None]]:
    """Activate a role->record mapping as the factory's configuration; deactivates afterwards."""

    def _activate(records: dict[str, ModelRecord]) -> None:
        config = ModelsConfig.model_construct(version=1, models=records)
        factory.activate(config, state_dir=state_dir, env_getter=env_getter)

    yield _activate
    factory.activate(None, state_dir=state_dir, env_getter=env_getter)
