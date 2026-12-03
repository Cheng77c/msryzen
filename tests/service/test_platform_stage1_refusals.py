"""Stage 1 on Windows: the execution entries not yet on the launcher refuse
without trying (design §9).

The first batch of stage 2 (desk-S2B1) moved the tool runner, the Python
kernel, user hooks, MCP servers, the AutoSearch TopPIC runner, the tools
doctor and the philosopher preparation onto `platform_layer.proc`; their
Windows path is pinned in test_platform_stage2_launcher_entries.py. The second
(desk-S2B2) moved the agent's bash (test_platform_stage2_launcher_entries.py
too), and desk-S2B3 the sweep runner (tests/runtime/experimentalist/
test_runner_launch.py). What is left here is the terminal, which is not
offered on Windows at all.

The test flips the tools module's `IS_WINDOWS`, so it runs unchanged on both;
on Linux it also checks the known negative — offered where it can run.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ON_WINDOWS = sys.platform == "win32"


class _Adapter:
    def __init__(self, root: Path) -> None:
        self._workspace_root = root


# ── terminal ────────────────────────────────────────────────────────────────

def test_terminal_is_not_offered_on_windows(tmp_path, monkeypatch) -> None:
    from topdown_agent.agent import tools as agent_tools

    monkeypatch.setattr(agent_tools, "IS_WINDOWS", True)
    names = {t.name for t in agent_tools.build_agent_tools(_Adapter(tmp_path))}
    assert "terminal" not in names and "bash" in names
    if not _ON_WINDOWS:  # known negative: offered where it can run
        monkeypatch.setattr(agent_tools, "IS_WINDOWS", False)
        assert "terminal" in {t.name for t in agent_tools.build_agent_tools(_Adapter(tmp_path))}
