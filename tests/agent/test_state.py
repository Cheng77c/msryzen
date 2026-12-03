"""DeltaChannel wiring for `AgentState.messages` (docs/design/m9-session-state.md §1).

These are guard tests, not behaviour tests: they exist so that an upstream
rename or a well-meaning revert to `add_messages` fails here instead of
silently restoring quadratic checkpoint growth (or, worse, leaving threads
readable but empty).
"""
from __future__ import annotations

import subprocess
import sys
import typing
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.channels.delta import DeltaChannel

from topdown_agent.agent import state as state_mod
from topdown_agent.agent.state import MESSAGES_SNAPSHOT_FREQUENCY, AgentState

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_delta_reducer_is_importable_under_its_upstream_name() -> None:
    """T1 — the reducer is private and marked Experimental upstream."""
    from langgraph.graph.message import _messages_delta_reducer

    assert state_mod._delta_reducer is _messages_delta_reducer
    assert _messages_delta_reducer.__name__ == "_messages_delta_reducer"


def test_messages_uses_delta_channel_at_the_measured_cadence() -> None:
    """T2 — channel type and snapshot cadence are both load-bearing."""
    hints = typing.get_type_hints(AgentState, include_extras=True)
    metadata = typing.get_args(hints["messages"])[1:]
    channels = [m for m in metadata if isinstance(m, DeltaChannel)]
    assert len(channels) == 1, metadata
    assert channels[0].snapshot_frequency == MESSAGES_SNAPSHOT_FREQUENCY == 20


def test_delta_reducer_appends_overwrites_and_removes() -> None:
    """T3 — the three write shapes this graph actually produces."""
    reducer = state_mod._delta_reducer

    appended = reducer([], [[HumanMessage(content="hi", id="h1")]])
    assert [m.id for m in appended] == ["h1"]

    both = reducer(appended, [[AIMessage(content="first", id="a1")]])
    assert [m.id for m in both] == ["h1", "a1"]

    # same id → replaced in place, position preserved
    replaced = reducer(both, [[AIMessage(content="second", id="a1")]])
    assert [m.id for m in replaced] == ["h1", "a1"]
    assert replaced[1].content == "second"

    # RemoveMessage with a known id → tombstoned (heal.py's only removal shape)
    removed = reducer(replaced, [[RemoveMessage(id="a1")]])
    assert [m.id for m in removed] == ["h1"]


def test_no_remove_all_messages_anywhere_in_the_source() -> None:
    """T6 — `REMOVE_ALL_MESSAGES` is the one unsupported shape we could hit."""
    # Production code only — this file names the constant to explain itself.
    proc = subprocess.run(
        ["git", "grep", "-l", "REMOVE_ALL_MESSAGES", "--", "topdown_agent", "scripts"],
        cwd=_REPO_ROOT, capture_output=True, text=True,
    )
    assert proc.stdout.strip() == "", (
        "_messages_delta_reducer does not implement REMOVE_ALL_MESSAGES; "
        f"found it in:\n{proc.stdout}"
    )
    assert proc.returncode in (0, 1), proc.stderr


def test_llm_input_messages_stays_untracked() -> None:
    """The other half of the checkpoint-size fix (33292ab) must not regress."""
    from langgraph.channels.untracked_value import UntrackedValue

    hints = typing.get_type_hints(AgentState, include_extras=True)
    metadata = typing.get_args(hints["llm_input_messages"])[1:]
    assert any(isinstance(m, UntrackedValue) for m in metadata), metadata


def test_state_module_imports_without_langgraph_api() -> None:
    """state.py must stay importable in plain-CLI environments."""
    proc = subprocess.run(
        [sys.executable, "-c", "import topdown_agent.agent.state"],
        cwd=_REPO_ROOT, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
