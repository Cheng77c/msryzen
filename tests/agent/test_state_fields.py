"""Pin the approved_call_ids state field exists and skip flag is gone."""
from topdown_agent.agent.state import AgentState


def test_approved_call_ids_declared():
    assert "approved_call_ids" in AgentState.__annotations__


def test_skip_flag_removed():
    assert "skip_next_submit_approval" not in AgentState.__annotations__
