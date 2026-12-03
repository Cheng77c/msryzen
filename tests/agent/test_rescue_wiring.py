"""C1: build_agent_graph must accept a rescue_hook and forward it."""
from __future__ import annotations

import inspect

from topdown_agent.agent.graph import build_agent_graph


def test_build_agent_graph_accepts_rescue_hook():
    sig = inspect.signature(build_agent_graph)
    assert "rescue_hook" in sig.parameters
