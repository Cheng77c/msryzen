"""Observable completion-review inputs and their session lifecycle."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, messages_to_dict
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_edit_workflow import adapter
from tests.agent.test_g6fix11b_manifest_recheck import _conversation, _needs_confirmation
from tests.helpers.state import state_db_file, state_env
from tests.helpers.request_scope import compile_test_graph
from topdown_agent.agent import continuation, goal, hooks, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.db.bootstrap import data_dir_of
from topdown_agent.runtime import session_data, session_delete

COMPLETE = {"status": "complete", "remaining": [], "next_step": "", "blocker": "",
            "deliverables": [], "candidate_consistent": True}
CFG = {"configurable": {"thread_id": "snapshot-session", "ui_lang": "en"}, "recursion_limit": 100}


class Model:
    def __init__(self, reviews):
        self.answers = iter(reviews)
        self.review_inputs = []
        self.normal_calls = 0

    def bind_tools(self, *args, **kwargs):
        return self

    def bind(self, **kwargs):
        return self

    async def ainvoke(self, messages, config=None, **kwargs):
        if any("Ordinary task completion review" in str(m.content) for m in messages):
            self.review_inputs.append(messages_to_dict(messages))
            answer = next(self.answers)
            if isinstance(answer, BaseException):
                raise answer
            return AIMessage(content=json.dumps(answer) if isinstance(answer, dict) else answer)
        self.normal_calls += 1
        return AIMessage(content="The requested summary is ready.")


@pytest.fixture
def make_graph(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(workspace))
    monkeypatch.delenv("STUDIO_REVIEW_SNAPSHOTS", raising=False)
    monkeypatch.setenv("STUDIO_CHAT_MODEL_RETRY_BASE_SECONDS", "0")
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    adapter = AgentAdapter(Mock(), Mock(), workspace)
    for name in ("build_tree_context_cached", "build_recent_user_ops_block", "build_canvas_summary",
                 "build_unresolved_failures_block", "build_active_sweeps_block"):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)

    def build(answers):
        model = Model(answers)
        graph = compile_test_graph(build_agent_graph(model, [], adapter), checkpointer=MemorySaver())
        return graph, model
    build.adapter = adapter
    return build


async def run_graph(make_graph, answers):
    graph, model = make_graph(answers)
    state = {"messages": [HumanMessage(content="Provide a brief summary.", id="turn-1")],
             "approval_mode": "auto"}
    result = await graph.ainvoke(state, CFG)
    return result, model


def records(tmp_path):
    paths = list((tmp_path / "state" / "completion_reviews").rglob("*.jsonl"))
    assert len(paths) == 1, "completion-review snapshots were not persisted"
    return [json.loads(line) for line in paths[0].read_text(encoding="utf-8").splitlines()]


def test_snapshot_path_failure_does_not_break_workspace_protection(tmp_path, monkeypatch, caplog):
    from topdown_agent.service import sandbox
    from topdown_agent.workspace import review_snapshot_paths
    db = state_db_file(tmp_path)
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(review_snapshot_paths, "path_for", Mock(side_effect=OSError("state path unavailable")))
    assert str(db) in sandbox.product_secret_paths()
    assert "review snapshot" in caplog.text.lower()


def _bwrap_mount_layers(argv: list[str]) -> list[tuple[str, str]]:
    """Extract ordered mount operations (kind, dst) from a bwrap argv."""
    import os
    from pathlib import Path

    layers: list[tuple[str, str]] = []
    start = 0
    for idx, tok in enumerate(argv):
        if os.path.basename(tok) == "bwrap":
            start = idx + 1
            break
    i = start
    two_arg = {"--ro-bind", "--bind", "--setenv", "--symlink", "--ro-bind-try", "--bind-try"}
    one_arg = {
        "--tmpfs", "--dir", "--dev", "--proc", "--chdir", "--unsetenv",
        "--seccomp", "--add-seccomp-fd", "--dev-bind",
    }
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            break
        if tok in two_arg and i + 2 < len(argv):
            if tok == "--ro-bind":
                layers.append(("ro", argv[i + 2]))
            elif tok == "--bind":
                layers.append(("rw", argv[i + 2]))
            i += 3
            continue
        if tok in one_arg and i + 1 < len(argv):
            if tok == "--tmpfs":
                layers.append(("tmpfs", argv[i + 1]))
            i += 2
            continue
        i += 1
    return layers


def _effective_mount_kind(argv: list[str], target: Path) -> str | None:
    """Return the final mount kind covering *target* ('ro', 'rw', or 'tmpfs')."""
    from pathlib import Path

    kind: str | None = None
    for layer_kind, dst in _bwrap_mount_layers(argv):
        dst_path = Path(dst)
        if target == dst_path or target.is_relative_to(dst_path):
            kind = layer_kind
    return kind


@pytest.mark.asyncio
async def test_p1_1_relative_env_paths_under_blockbuster_keep_protection(monkeypatch, tmp_path: Path):
    """P1-1: relative STUDIO_WORKSPACE / STUDIO_STATE_DIR must not raise BlockingError
    or degrade review snapshot protection on the event loop."""
    from langgraph_runtime_inmem.queue import _enable_blockbuster

    from topdown_agent.agent import sensitive_paths
    from topdown_agent.service import sandbox
    from topdown_agent.workspace import review_snapshot_paths

    monkeypatch.setenv("STUDIO_WORKSPACE", "rel-ws")
    monkeypatch.setenv("STUDIO_STATE_DIR", "rel-state")

    bb = _enable_blockbuster()
    try:
        secret_strs = sandbox.product_secret_paths()
        deny_strs = sandbox.default_deny_read()
        agent_secrets = sensitive_paths.product_secret_paths()
        assert review_snapshot_paths.storage_directories()
    finally:
        bb.deactivate()

    expected_dir = str(review_snapshot_paths.Path(review_snapshot_paths._INITIAL_CWD)
                       / data_dir_of(review_snapshot_paths.Path("rel-state"))
                       / "completion_reviews")
    assert expected_dir in secret_strs
    assert expected_dir in deny_strs
    assert any(str(p) == expected_dir for p in agent_secrets)


def test_p1_1_sandbox_product_secret_paths_does_not_swallow_unexpected_error(monkeypatch, tmp_path: Path):
    """P1-1: unexpected errors (such as BlockingError or RuntimeError) in storage_directories
    must propagate instead of silently dropping snapshot protection."""
    from topdown_agent.service import sandbox
    from topdown_agent.workspace import review_snapshot_paths

    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))

    def boom():
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(review_snapshot_paths, "storage_directories", boom)
    with pytest.raises(RuntimeError, match="unexpected failure"):
        sandbox.product_secret_paths()


def test_p2_2_lexical_dotdot_normalization_and_locked_read(monkeypatch, tmp_path: Path):
    """P2-2: PureWindowsPath .. segments are normalized lexically and read() locks paths."""
    from pathlib import PureWindowsPath

    from topdown_agent.agent import review_snapshot
    from topdown_agent.workspace import review_snapshot_paths

    # .. folds inside ws -> native-path error on non-Windows host
    with pytest.raises(ValueError, match="native path"):
        review_snapshot_paths.path_for(
            "t1",
            db_path=PureWindowsPath(r"C:\other\..\ws\jobs.db"),
            workspace=PureWindowsPath(r"C:\ws"),
        )

    # .. folds outside ws -> uses configured db directory directly
    out = review_snapshot_paths.path_for(
        "t1",
        db_path=PureWindowsPath(r"C:\ws\..\outside\jobs.db"),
        workspace=PureWindowsPath(r"C:\ws"),
    )
    assert out == PureWindowsPath(r"C:\outside\completion_reviews") / out.name

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))

    locked_calls: list[list[Path]] = []
    orig_locked = review_snapshot._locked_paths

    def spy_locked(paths, selected=None, workspace_root=None):
        locked_calls.append(list(paths))
        return orig_locked(paths, selected=selected, workspace_root=workspace_root)

    monkeypatch.setattr(review_snapshot, "_locked_paths", spy_locked)
    assert review_snapshot.read("never-created") == []
    assert len(locked_calls) == 1
    assert not (tmp_path / "state" / "completion_reviews").exists()


def test_p2_3_cli_redaction_skips_short_and_digit_only_env_values(monkeypatch):
    """P2-3: short or digit-only env values do not corrupt timestamps/numbers via substring replace."""
    from topdown_agent.cli.review_snapshots import _redact_environment_values

    monkeypatch.setenv("FOO_TOKEN", "1")
    monkeypatch.setenv("BAR_SECRET", "123456")
    monkeypatch.setenv("REAL_API_KEY", "sk-real-secret-value-999")

    record = {
        "ts": "2026-11-13T12:34:56+00:00",
        "text": "cmd FOO_TOKEN=1 plain 123456 key=sk-real-secret-value-999",
    }
    redacted = _redact_environment_values(record)
    assert redacted["ts"] == "2026-11-13T12:34:56+00:00"
    assert "FOO_TOKEN=[redacted]" in redacted["text"]
    assert "plain 123456" in redacted["text"]
    assert "sk-real-secret-value-999" not in redacted["text"]


